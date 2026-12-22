//! AV1 comparisons.

use std::sync::{Arc, OnceLock};

use ffmpeg_rs::bitstream::av1::{Dpb, Frame, Parser, TileGroup, Unit, obus};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder};
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, PixelFormat};

use crate::common::{DEFAULTS, Stream, assert_same_syntax, corrupt, encode_streams, join};

const FRAMES: usize = 24;

const AOM: EncoderOptions<'static> = EncoderOptions {
    name: "libaom-av1",
    private: &[("cpu-used", "8")],
    ..DEFAULTS
};

/// Streams that together use most header fields that encoders produce.
fn streams() -> &'static [Stream] {
    static STREAMS: OnceLock<Vec<Stream>> = OnceLock::new();
    STREAMS.get_or_init(encode_all_streams)
}

fn encode_all_streams() -> Vec<Stream> {
    let svt = EncoderOptions {
        name: "libsvtav1",
        private: &[("preset", "10"), ("svtav1-params", "lp=2")],
        ..DEFAULTS
    };
    let vaapi = EncoderOptions {
        name: "av1_vaapi",
        format: PixelFormat::Nv12,
        ..DEFAULTS
    };
    let configs = [
        AOM,
        EncoderOptions {
            private: &[
                ("usage", "realtime"),
                ("cpu-used", "8"),
                ("lag-in-frames", "0"),
            ],
            ..AOM
        },
        EncoderOptions {
            width: 1366,
            height: 768,
            private: &[
                ("cpu-used", "8"),
                ("tiles", "4x2"),
                (
                    "aom-params",
                    "enable-qm=1:deltaq-mode=1:enable-tpl-model=1:sb-size=64",
                ),
            ],
            ..AOM
        },
        // Film grain, segmentation, and a timing model.
        EncoderOptions {
            private: &[
                ("cpu-used", "8"),
                ("aq-mode", "1"),
                ("aom-params", "film-grain-test=2:timing-info=model"),
            ],
            ..AOM
        },
        EncoderOptions {
            format: PixelFormat::Yuv444p,
            private: &[("cpu-used", "8"), ("aom-params", "tune-content=screen")],
            ..AOM
        },
        svt,
        EncoderOptions {
            width: 1920,
            height: 1080,
            private: &[
                ("preset", "10"),
                (
                    "svtav1-params",
                    "lp=2:tile-columns=1:tile-rows=1:film-grain=8",
                ),
            ],
            ..svt
        },
        // Low delay with screen content tools.
        EncoderOptions {
            private: &[
                ("preset", "10"),
                ("svtav1-params", "lp=2:pred-struct=1:rc=2:tbr=500k:scm=1"),
            ],
            ..svt
        },
        // Reference frames with other sizes. SVT-AV1 exceeds the maximum size of its sequence header
        // if the height is not divisible by eight.
        EncoderOptions {
            height: 184,
            private: &[
                ("preset", "10"),
                ("svtav1-params", "lp=2:resize-mode=3:superres-mode=2"),
            ],
            ..svt
        },
        EncoderOptions {
            height: 184,
            private: &[
                ("preset", "10"),
                ("svtav1-params", "lp=2:resize-mode=2:resize-denom=12"),
            ],
            ..svt
        },
        vaapi,
        EncoderOptions {
            width: 1920,
            height: 1080,
            private: &[("rc_mode", "CBR"), ("async_depth", "1"), ("tiles", "2x2")],
            ..vaapi
        },
    ];
    encode_streams(&configs, FRAMES)
}

fn units(packets: &[EncodedPacket]) -> Vec<&[u8]> {
    packets
        .iter()
        .flat_map(|p| obus(&p.data))
        .map(Result::unwrap)
        .collect()
}

pub fn assert_syntax_matches_ffmpeg(packets: &[EncodedPacket]) {
    let mut parser = Parser::new();
    assert_same_syntax(Codec::Av1, packets, &units(packets), |obu| {
        !matches!(parser.parse(obu).unwrap(), Unit::Other(_))
    });
}

#[test]
fn headers_match_ffmpeg_trace() {
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        assert_syntax_matches_ffmpeg(packets);
    }
}

/// Returns the payload of an OBU that has a size field.
fn payload(obu: &[u8]) -> &[u8] {
    let size_position = 1 + usize::from(obu[0] >> 2 & 1);
    let size_length = 1 + obu[size_position..]
        .iter()
        .position(|byte| byte & 0x80 == 0)
        .unwrap();
    &obu[size_position + size_length..]
}

/// Parses and writes headers like an encoder and collects the result.
#[derive(Default)]
pub struct Rewriter {
    parser: Parser,
    references: Dpb<Arc<Frame>>,
    current: Option<Arc<Frame>>,
    tiles: Vec<Vec<u8>>,
}

impl Rewriter {
    /// Writes the headers of an OBU and the tiles again, and checks that they are the same.
    pub fn rewrite(&mut self, obu: &[u8], out: &mut Vec<u8>) {
        let start = out.len();
        match self.parser.parse(obu).unwrap() {
            Unit::Sequence(sequence) => {
                sequence.write(out).unwrap();
                assert_eq!(payload(&out[start..]), payload(obu));
            }
            Unit::Frame(frame, tiles) => {
                let packed = frame
                    .header
                    .write(&frame.sequence, &self.references)
                    .unwrap();
                assert_eq!(packed.frame, frame);
                let written = payload(&packed.data);
                let header_bits = packed.bit_length - (packed.data.len() - written.len()) * 8;
                let expected = payload(obu);
                let (bytes, rest) = (header_bits / 8, header_bits % 8);
                assert_eq!(written[..bytes], expected[..bytes]);
                if rest > 0 {
                    assert_eq!((written[bytes] ^ expected[bytes]) >> (8 - rest), 0);
                }
                out.extend(packed.data);
                if self
                    .references
                    .begin_picture(&frame.header, &mut Vec::new())
                    .unwrap()
                {
                    self.current = Some(frame);
                }
                if let Some(tiles) = tiles {
                    self.rewrite_tiles(&tiles, obu, out);
                }
            }
            Unit::TileGroup(tiles) => self.rewrite_tiles(&tiles, obu, out),
            Unit::Other(_) => out.extend(obu),
        }
    }

    /// Collects the tiles of a frame and writes them as one tile group.
    fn rewrite_tiles(&mut self, group: &TileGroup, obu: &[u8], out: &mut Vec<u8>) {
        assert_eq!(usize::from(group.tg_start), self.tiles.len());
        let tiles = group.tiles.iter().map(|tile| obu[tile.clone()].to_vec());
        self.tiles.extend(tiles);
        assert_eq!(usize::from(group.tg_end) + 1, self.tiles.len());
        if !group.is_last {
            return;
        }
        let start = out.len();
        let frame = self.current.take().unwrap();
        let tiles = std::mem::take(&mut self.tiles);
        let tiles: Vec<&[u8]> = tiles.iter().map(Vec::as_slice).collect();
        frame.write_tile_group(&tiles, out).unwrap();
        if group.tg_start == 0 {
            assert!(obu.ends_with(payload(&out[start..])));
        }
        self.references.end_picture(frame, &mut Vec::new()).unwrap();
    }
}

#[test]
fn rewritten_streams_are_identical() {
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        let mut rewriter = Rewriter::default();
        let mut decoders = [(); 2].map(|()| OracleDecoder::new(Codec::Av1).unwrap());
        for packet in packets {
            let mut data = Vec::new();
            for obu in obus(&packet.data) {
                rewriter.rewrite(obu.unwrap(), &mut data);
            }
            let [expected, actual] = [
                decoders[0].decode(&packet.data, packet.pts_us).unwrap(),
                decoders[1].decode(&data, packet.pts_us).unwrap(),
            ];
            assert_eq!(actual.len(), 1, "output must not be delayed");
            let size = |frame: &CpuFrame| (frame.width(), frame.height());
            assert_eq!(size(&actual[0].frame), size(&expected[0].frame));
            assert_eq!(actual[0].pts_us, expected[0].pts_us);
            for plane in 0..actual[0].frame.plane_count() {
                assert!(actual[0].frame.plane(plane) == expected[0].frame.plane(plane));
            }
        }
    }
}

/// Decodes `packets` with FFmpeg and [`Dpb`], and checks that the output is the same. Returns the
/// number of shown frames that were hidden before.
fn assert_same_output(packets: &[EncodedPacket]) -> usize {
    let mut hidden_frames = 0;
    let mut decoder = OracleDecoder::new(Codec::Av1).unwrap();
    let mut parser = Parser::new();
    let mut dpb = Dpb::new();
    for packet in packets {
        let mut output = Vec::new();
        let mut is_keyframe = false;
        for obu in obus(&packet.data) {
            let Unit::Frame(frame, _) = parser.parse(obu.unwrap()).unwrap() else {
                continue;
            };
            let header = &frame.header;
            is_keyframe |= header.is_keyframe();
            if dpb.begin_picture(header, &mut output).unwrap() {
                if !header.frame_type.is_intra() {
                    let references = dpb.references(header).unwrap();
                    let hints = references.map(|frame: &Arc<Frame>| frame.header.order_hint);
                    assert_eq!(hints, header.order_hints);
                }
                dpb.end_picture(Arc::clone(&frame), &mut output).unwrap();
            }
        }
        assert_eq!(is_keyframe, packet.is_keyframe);
        let expected = decoder.decode(&packet.data, packet.pts_us).unwrap();
        assert_eq!((output.len(), expected.len()), (1, 1));
        let size = output[0].header.size;
        let expected = &expected[0].frame;
        assert_eq!(
            (size.upscaled_width, size.frame_height),
            (expected.width(), expected.height())
        );
        hidden_frames += usize::from(!output[0].header.show_frame);
    }
    hidden_frames
}

#[test]
fn dpb_matches_ffmpeg_decoder() {
    let mut hidden_frames = 0;
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        hidden_frames += assert_same_output(packets);
    }
    assert!(hidden_frames > 20, "hidden frames are not covered");
}

#[test]
fn resolution_changes_match_ffmpeg_decoder() {
    assert_same_output(&join(streams()));
}

#[test]
fn corrupted_streams_do_not_panic() {
    for Stream { packets, .. } in streams() {
        let mut parser = Parser::new();
        let mut dpb = Dpb::new();
        let mut output = Vec::new();
        corrupt(packets, |data| {
            for obu in obus(data) {
                let Ok(obu) = obu else { break };
                let Ok(Unit::Frame(frame, _)) = parser.parse(obu) else {
                    continue;
                };
                if let Ok(true) = dpb.begin_picture(&frame.header, &mut output) {
                    let _ = dpb.references(&frame.header);
                    let _ = dpb.end_picture((), &mut output);
                }
            }
            output.clear();
        });
    }
}

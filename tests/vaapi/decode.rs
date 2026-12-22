//! Decoder comparisons. Decoding is exactly specified, so all pixels have to be equal.

use std::sync::Arc;

use ffmpeg_rs::bitstream::{av1, h264, hevc};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder};
use ffmpeg_rs::{Codec, DecodedFrame, EncodedPacket, Error, PixelFormat, VideoDecoder};

use crate::backend::{Decoder, DecoderConfig, Display};
use crate::common::{DEFAULTS, Random, Stream, encode, encode_streams, join, time_and_size};
use crate::{HAS_H264_B_FRAMES, lock_hardware_for_decoding, nv12_planes, open};

fn decoder(display: &Display, codec: Codec) -> Decoder {
    let config = DecoderConfig {
        codec,
        low_delay: false,
    };
    Decoder::new(display, config).unwrap()
}

fn decode_all(decoder: &mut Decoder, packets: &[EncodedPacket]) -> Vec<DecodedFrame> {
    let mut frames = Vec::new();
    for packet in packets {
        frames.extend(decoder.decode(&packet.data, packet.pts_us).unwrap());
    }
    frames.extend(decoder.flush().unwrap());
    frames
}

fn assert_same_frames(name: &str, actual: &[DecodedFrame], expected: &[DecodedFrame]) {
    let info = |frames: &[DecodedFrame]| frames.iter().map(time_and_size).collect::<Vec<_>>();
    assert_eq!(info(actual), info(expected), "{name}");
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.frame.format(), PixelFormat::Nv12);
        assert!(
            nv12_planes(&actual.frame) == nv12_planes(&expected.frame),
            "{name}: frame {i} has different samples"
        );
    }
}

/// Decodes all streams on their own, and also as one stream that changes its resolution. The
/// decoders run in parallel on the same [`Display`].
fn assert_decodes_like_ffmpeg(codec: Codec, frames: usize, configs: &[EncoderOptions<'_>]) {
    let Some(display) = open(codec, Display::decoders) else {
        return;
    };
    let mut streams = encode_streams(configs, frames);
    let joined = join(&streams);
    streams.push(Stream {
        name: "all streams".into(),
        size: streams[0].size,
        packets: joined,
    });
    let _guard = lock_hardware_for_decoding();
    std::thread::scope(|scope| {
        for Stream {
            name,
            size,
            packets,
        } in &streams
        {
            let display = &display;
            scope.spawn(move || {
                let expected = OracleDecoder::new(codec).unwrap().decode_all(packets);
                let actual = decode_all(&mut decoder(display, codec), packets);
                assert_same_frames(name, &actual, &expected.unwrap());
                assert_eq!(actual.len(), packets.len(), "{name}");
                // FFmpeg's AV1 encoders for AMD pad the picture without saying so in the stream.
                if !name.contains("av1_vaapi") && !name.contains("av1_amf") {
                    assert_eq!(time_and_size(&actual[0]), (0, *size), "{name}");
                }
            });
        }
    });
}

#[test]
fn h264_matches_ffmpeg() {
    let x264 = EncoderOptions {
        name: "libx264",
        ..DEFAULTS
    };
    let params = |params| [("x264-params", params)];
    let b_frames = |count| if HAS_H264_B_FRAMES { count } else { 0 };
    assert_decodes_like_ffmpeg(
        Codec::H264,
        40,
        &[
            x264,
            EncoderOptions {
                private: &[("preset", "ultrafast"), ("tune", "zerolatency")],
                ..x264
            },
            EncoderOptions {
                private: &[("profile", "baseline")],
                ..x264
            },
            // Reordering, references among B-frames, and weighted prediction.
            EncoderOptions {
                max_b_frames: b_frames(3),
                gop_size: 30,
                private: &params("ref=4:b-pyramid=normal:weightp=2:weightb=1:direct=temporal"),
                ..x264
            },
            EncoderOptions {
                width: 1920,
                height: 1080,
                max_b_frames: b_frames(5),
                private: &params("ref=2:b-pyramid=strict:b-adapt=0:direct=spatial"),
                ..x264
            },
            // Several slices per picture, coded with CAVLC.
            EncoderOptions {
                width: 1366,
                height: 768,
                private: &params("slices=4:cabac=0:deblock=-1,2:constrained-intra=1"),
                ..x264
            },
            // Scaling lists.
            EncoderOptions {
                private: &params("cqm=jvt"),
                ..x264
            },
            EncoderOptions {
                max_b_frames: b_frames(2),
                private: &params("cqm8i=1,2,3:cqm8p=20,8,7:cqm4p=9,8,7,6,5,4,3,2,1,2,3,4,5,6,7,8"),
                ..x264
            },
            EncoderOptions {
                name: "h264_vaapi",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "h264_amf",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "h264_nvenc",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "h264_nvenc",
                format: PixelFormat::Nv12,
                width: 1920,
                height: 1080,
                max_b_frames: b_frames(2),
                private: &[("preset", "p7"), ("b_ref_mode", "middle")],
                ..DEFAULTS
            },
        ],
    );
}

/// Writes a file with scaling lists that are not symmetric, in the format of x265.
fn hevc_scaling_lists() -> String {
    let mut text = String::new();
    for (size, count) in [(4, 16), (8, 64), (16, 64), (32, 64)] {
        for (i, prediction) in ["INTRA", "INTER"].into_iter().enumerate() {
            for (c, component) in ["LUMA", "CHROMAU", "CHROMAV"].into_iter().enumerate() {
                let name = format!("{prediction}{size}X{size}_{component}");
                let base = 10 + size / 4 + 2 * i + c;
                let values: Vec<_> = (0..count).map(|n| (base + n / 2).to_string()).collect();
                text += &format!("{name} =\n{},\n", values.join(","));
                if size >= 16 {
                    text += &format!("{name}_DC =\n{base},\n");
                }
            }
        }
    }
    let path = concat!(env!("CARGO_TARGET_TMPDIR"), "/scaling_lists.txt");
    std::fs::write(path, text).unwrap();
    // Colons and backslashes, which absolute paths on Windows contain, have a special meaning in the
    // parameters. Tests run in the directory of the package.
    let relative = path.strip_prefix(env!("CARGO_MANIFEST_DIR"));
    relative.map_or(path, |path| &path[1..]).replace('\\', "/")
}

#[test]
fn hevc_matches_ffmpeg() {
    let x265 = EncoderOptions {
        name: "libx265",
        private: &[("x265-params", "log-level=none")],
        ..DEFAULTS
    };
    let params = |params| [("x265-params", params)];
    let scaling_lists = format!("log-level=none:scaling-list={}", hevc_scaling_lists());
    assert_decodes_like_ffmpeg(
        Codec::Hevc,
        40,
        &[
            x265,
            EncoderOptions {
                private: &[
                    ("preset", "ultrafast"),
                    ("tune", "zerolatency"),
                    ("x265-params", "log-level=none"),
                ],
                ..x265
            },
            // Random access points that are followed by pictures before them, long-term references,
            // and weighted prediction.
            EncoderOptions {
                max_b_frames: 4,
                gop_size: 10,
                private: &params("log-level=none:open-gop=1:weightb=1:ref=4:b-adapt=0"),
                ..x265
            },
            EncoderOptions {
                width: 1920,
                height: 1080,
                max_b_frames: 3,
                private: &params("log-level=none:b-adapt=0:temporal-layers=3:ref=3"),
                ..x265
            },
            // Several slices per picture, with entry points.
            EncoderOptions {
                width: 1366,
                height: 768,
                private: &params(
                    "log-level=none:slices=4:wpp=1:deblock=-1,2:cbqpoffs=2:crqpoffs=-3",
                ),
                ..x265
            },
            EncoderOptions {
                private: &params("log-level=none:scaling-list=default:tskip=1:amp=1:rect=1"),
                ..x265
            },
            EncoderOptions {
                private: &params(&scaling_lists),
                ..x265
            },
            // FFmpeg's software decoder has a bug in the chroma deblocking filter for blocks of this
            // size: its output does not match the checksums of x265, but that of the hardware does.
            EncoderOptions {
                private: &params(
                    "log-level=none:ctu=16:min-cu-size=16:constrained-intra=1:deblock=0:sao=0",
                ),
                ..x265
            },
            // Transquant bypass.
            EncoderOptions {
                private: &params("log-level=none:lossless=1"),
                ..x265
            },
            EncoderOptions {
                name: "hevc_vaapi",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "hevc_amf",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "hevc_nvenc",
                format: PixelFormat::Nv12,
                width: 1366,
                height: 768,
                ..DEFAULTS
            },
            EncoderOptions {
                name: "hevc_nvenc",
                format: PixelFormat::Nv12,
                width: 1920,
                height: 1080,
                private: &[("preset", "p7"), ("tune", "ull")],
                ..DEFAULTS
            },
        ],
    );
}

#[test]
fn av1_matches_ffmpeg() {
    let aom = EncoderOptions {
        name: "libaom-av1",
        private: &[("cpu-used", "8")],
        ..DEFAULTS
    };
    let svt = EncoderOptions {
        name: "libsvtav1",
        private: &[("preset", "10"), ("svtav1-params", "lp=2")],
        ..DEFAULTS
    };
    assert_decodes_like_ffmpeg(
        Codec::Av1,
        20,
        &[
            aom,
            EncoderOptions {
                private: &[
                    ("usage", "realtime"),
                    ("cpu-used", "8"),
                    ("lag-in-frames", "0"),
                ],
                ..aom
            },
            // Tiles, quantizer matrices, and quantizer changes.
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
                ..aom
            },
            // Segmentation.
            EncoderOptions {
                private: &[("cpu-used", "6"), ("aq-mode", "1")],
                ..aom
            },
            EncoderOptions {
                private: &[
                    ("cpu-used", "8"),
                    ("aom-params", "tune-content=screen:enable-intrabc=1"),
                ],
                ..aom
            },
            svt,
            EncoderOptions {
                width: 1920,
                height: 1080,
                private: &[
                    ("preset", "10"),
                    ("svtav1-params", "lp=2:tile-columns=1:tile-rows=1"),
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
            // Film grain.
            EncoderOptions {
                private: &[("preset", "10"), ("svtav1-params", "lp=2:film-grain=20")],
                ..svt
            },
            EncoderOptions {
                private: &[("cpu-used", "8"), ("aom-params", "film-grain-test=2")],
                ..aom
            },
            // Super-resolution, and reference frames of other sizes.
            EncoderOptions {
                height: 184,
                private: &[
                    ("preset", "10"),
                    ("svtav1-params", "lp=2:resize-mode=3:superres-mode=2"),
                ],
                ..svt
            },
            EncoderOptions {
                name: "av1_vaapi",
                format: PixelFormat::Nv12,
                width: 1920,
                height: 1080,
                private: &[("tiles", "2x2")],
                ..DEFAULTS
            },
            EncoderOptions {
                name: "av1_amf",
                format: PixelFormat::Nv12,
                width: 1920,
                height: 1080,
                ..DEFAULTS
            },
        ],
    );
}

/// Returns a stream without reordering that has a keyframe every 12 frames.
fn low_delay_stream(codec: Codec, count: usize) -> Vec<EncodedPacket> {
    let options = match codec {
        Codec::H264 => EncoderOptions {
            name: "libx264",
            private: &[("preset", "veryfast"), ("tune", "zerolatency")],
            ..DEFAULTS
        },
        Codec::Hevc => EncoderOptions {
            name: "libx265",
            private: &[
                ("preset", "ultrafast"),
                ("tune", "zerolatency"),
                ("x265-params", "log-level=none"),
            ],
            ..DEFAULTS
        },
        Codec::Av1 => EncoderOptions {
            name: "libaom-av1",
            private: &[
                ("usage", "realtime"),
                ("cpu-used", "8"),
                ("lag-in-frames", "0"),
            ],
            ..DEFAULTS
        },
    };
    encode(&options, count).unwrap()
}

/// Runs a test for every codec that the hardware can decode.
fn for_each_codec(test: impl Fn(&Display, Codec) + Sync) {
    std::thread::scope(|scope| {
        for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
            let test = &test;
            scope.spawn(move || {
                let _guard = lock_hardware_for_decoding();
                if let Some(display) = open(codec, Display::decoders) {
                    test(&display, codec);
                }
            });
        }
    });
}

#[test]
fn low_delay_outputs_every_frame_immediately() {
    for_each_codec(|display, codec| {
        let config = DecoderConfig {
            codec,
            low_delay: true,
        };
        let mut decoder = Decoder::new(display, config).unwrap();
        assert_eq!(decoder.codec(), codec);
        for packet in low_delay_stream(codec, 24) {
            let frames = decoder.decode(&packet.data, packet.pts_us).unwrap();
            let times: Vec<_> = frames.iter().map(|frame| frame.pts_us).collect();
            assert_eq!(times, [packet.pts_us], "{codec:?}");
        }
        assert!(decoder.flush().unwrap().is_empty());
    });
}

#[test]
fn decoding_resumes_at_keyframe_after_loss() {
    for_each_codec(|display, codec| {
        let packets = low_delay_stream(codec, 24);
        let expected = OracleDecoder::new(codec).unwrap().decode_all(&packets);
        let expected = expected.unwrap();
        let mut decoder = decoder(display, codec);
        let mut frames = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            if i == 5 {
                if codec == Codec::Av1 {
                    // The loss is not visible in the stream.
                    frames.extend(decoder.flush().unwrap());
                }
                continue;
            }
            let result = decoder.decode(&packet.data, packet.pts_us);
            if (6..12).contains(&i) {
                assert_eq!(result.unwrap_err(), Error::MissingReference, "{codec:?}");
            } else {
                frames.extend(result.unwrap());
            }
        }
        frames.extend(decoder.flush().unwrap());
        let expected = [&expected[..5], &expected[12..]].concat();
        assert_same_frames(&format!("{codec:?}"), &frames, &expected);
    });
}

/// Damages packets, and checks that the decoder works again after a keyframe.
#[test]
fn decoder_recovers_from_corruption() {
    for_each_codec(|display, codec| {
        let packets = low_delay_stream(codec, 24);
        let expected = OracleDecoder::new(codec).unwrap().decode_all(&packets);
        let expected = &expected.unwrap()[12..];
        let mut decoder = decoder(display, codec);
        let mut random = Random::new();
        // Few attempts, because broken data could make the hardware hang.
        for _ in 0..4 {
            for packet in &packets[..12] {
                let mut data = packet.data.clone();
                if random.one_in(4) {
                    data.truncate(random.below(data.len()));
                } else {
                    for _ in 0..=random.below(3) {
                        let i = random.below(data.len());
                        data[i] ^= 1 << random.below(8);
                    }
                }
                // Errors in the coded samples are not detected.
                let _ = decoder.decode(&data, packet.pts_us);
            }
            let _ = decoder.flush();
            let frames = decode_all(&mut decoder, &packets[12..]);
            assert_same_frames(&format!("{codec:?}"), &frames, expected);
        }
    });
}

#[test]
fn oversized_and_unsupported_streams_are_rejected() {
    let _guard = lock_hardware_for_decoding();
    let rejected = |codec: Codec, stream: &[u8]| {
        let display = open(codec, Display::decoders)?;
        Some(decoder(&display, codec).decode(stream, 0).unwrap_err())
    };

    let h264_stream = |width: u32, bit_depth: u8| {
        let mut sps = h264::Sps::new(100, 62, width, 128, 1).unwrap();
        sps.bit_depth_luma_minus8 = bit_depth - 8;
        let pps = h264::Pps::default();
        let header = h264::SliceHeader {
            nal_ref_idc: 1,
            idr_pic_flag: true,
            slice_type: 7,
            ..Default::default()
        };
        let mut stream = Vec::new();
        sps.write(&mut stream).unwrap();
        pps.write(&sps, &mut stream).unwrap();
        stream.extend(header.write(&sps, &pps).unwrap().data);
        stream
    };
    if let Some(error) = rejected(Codec::H264, &h264_stream(16_384, 8)) {
        assert!(matches!(error, Error::InvalidDimensions { .. }), "{error}");
    }
    if let Some(error) = rejected(Codec::H264, &h264_stream(128, 10)) {
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
    }

    let sps = hevc::Sps::new(186, 16_384, 128, (8, 8), 1).unwrap();
    let pps = hevc::Pps::default();
    let header = hevc::SliceHeader {
        nal_type: hevc::NalType::IDR_N_LP,
        first_slice_segment_in_pic_flag: true,
        slice_type: 2,
        ..Default::default()
    };
    let mut stream = Vec::new();
    sps.write(&mut stream).unwrap();
    pps.write(&mut stream).unwrap();
    stream.extend(header.write(&sps, &pps).unwrap().data);
    if let Some(error) = rejected(Codec::Hevc, &stream) {
        assert!(matches!(error, Error::InvalidDimensions { .. }), "{error}");
    }

    let av1_stream = |size: u32, high_bitdepth: bool| {
        let mut sequence = av1::SequenceHeader::new(19, size, size).unwrap();
        sequence.color_config.high_bitdepth = high_bitdepth;
        let header = av1::FrameHeader {
            show_frame: true,
            ..Default::default()
        };
        let mut stream = Vec::new();
        sequence.write(&mut stream).unwrap();
        let packed = header.write(&Arc::new(sequence), &av1::Dpb::new()).unwrap();
        stream.extend(packed.data);
        let tiles = vec![&[0xaa; 20][..]; packed.frame.header.tile_info.tile_count()];
        packed.frame.write_tile_group(&tiles, &mut stream).unwrap();
        stream
    };
    if let Some(error) = rejected(Codec::Av1, &av1_stream(16_384, false)) {
        assert!(matches!(error, Error::InvalidDimensions { .. }), "{error}");
    }
    if let Some(error) = rejected(Codec::Av1, &av1_stream(128, true)) {
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
    }
}

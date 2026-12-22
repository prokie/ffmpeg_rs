//! H.264 comparisons.

use std::sync::OnceLock;

use ffmpeg_rs::bitstream::h264::{
    Dpb, MemoryManagement, Parser, Pps, RefPicListModification, ReferenceKind, Slice, SliceHeader,
    Sps, Unit,
};
use ffmpeg_rs::bitstream::{SliceKind, nal_units};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder, capture_log, picture_numbers};
use ffmpeg_rs::{Codec, EncodedPacket, Error, PixelFormat};

use crate::common::{
    DEFAULTS, Random, SliceWriter, Stream, assert_same_syntax, corrupt, encode, encode_streams,
    join, time_and_size,
};

const FRAMES: usize = 40;

/// Progressive streams that together use all supported header fields.
fn streams() -> &'static [Stream] {
    static STREAMS: OnceLock<Vec<Stream>> = OnceLock::new();
    STREAMS.get_or_init(encode_all_streams)
}

fn encode_all_streams() -> Vec<Stream> {
    let x264 = EncoderOptions {
        name: "libx264",
        ..DEFAULTS
    };
    let params = |params| [("x264-params", params)];
    let configs = [
        x264,
        EncoderOptions {
            private: &[("preset", "ultrafast"), ("tune", "zerolatency")],
            ..x264
        },
        // Reordering, references among B-frames, and weighted prediction.
        EncoderOptions {
            max_b_frames: 3,
            gop_size: 30,
            private: &params("ref=4:b-pyramid=normal:weightp=2:weightb=1:direct=temporal"),
            ..x264
        },
        EncoderOptions {
            width: 1920,
            height: 1080,
            max_b_frames: 5,
            private: &params("ref=2:b-pyramid=strict:b-adapt=0"),
            ..x264
        },
        // Several slices per picture, coded with CAVLC.
        EncoderOptions {
            width: 1366,
            height: 768,
            private: &params("slices=4:cabac=0:deblock=-1,2:constrained-intra=1"),
            ..x264
        },
        EncoderOptions {
            format: PixelFormat::Yuv444p,
            private: &params("cqm=jvt:sar=4/3:fullrange=off:videoformat=pal"),
            ..x264
        },
        EncoderOptions {
            private: &params("cqm8i=1,2,3:cqm4p=9,8,7,6,5,4,3,2,1,2,3,4,5,6,7,8"),
            ..x264
        },
        EncoderOptions {
            private: &params("nal-hrd=cbr:vbv-maxrate=2000:vbv-bufsize=2000:bitrate=2000"),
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
            name: "h264_vaapi",
            format: PixelFormat::Nv12,
            private: &[("rc_mode", "CBR"), ("async_depth", "1")],
            ..DEFAULTS
        },
        EncoderOptions {
            name: "h264_nvenc",
            format: PixelFormat::Nv12,
            width: 1366,
            height: 768,
            max_b_frames: 2,
            private: &[("preset", "p7")],
            ..DEFAULTS
        },
    ];
    encode_streams(&configs, FRAMES)
}

fn units(packets: &[EncodedPacket]) -> Vec<&[u8]> {
    packets.iter().flat_map(|p| nal_units(&p.data)).collect()
}

/// Parses all slices of a packet.
fn slices(parser: &mut Parser, packet: &[u8]) -> Vec<Slice> {
    nal_units(packet)
        .filter_map(|nal| match parser.parse(nal).unwrap() {
            Unit::Slice(slice) => Some(*slice),
            _ => None,
        })
        .collect()
}

fn assert_syntax_matches_ffmpeg(packets: &[EncodedPacket]) {
    let mut parser = Parser::new();
    assert_same_syntax(Codec::H264, packets, &units(packets), |nal| {
        !matches!(parser.parse(nal).unwrap(), Unit::Other(_))
    });
}

#[test]
fn headers_match_ffmpeg_trace() {
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        assert_syntax_matches_ffmpeg(packets);
    }
}

#[test]
fn interlaced_headers_match_ffmpeg_trace() {
    let options = EncoderOptions {
        name: "libx264",
        max_b_frames: 2,
        private: &[("x264-params", "tff=1")],
        ..DEFAULTS
    };
    let packets = encode(&options, FRAMES).unwrap();
    assert_syntax_matches_ffmpeg(&packets);
    let slice = slices(&mut Parser::new(), &packets[0].data).remove(0);
    let result = Dpb::<()>::new(false).begin_picture(&slice, &mut Vec::new());
    assert!(matches!(result, Err(Error::Unsupported(_))));
}

#[test]
fn rewritten_headers_are_identical() {
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        // Our writer spells out the end of scaling lists that x264 abbreviates.
        let is_abbreviated = name.contains("cqm4p");
        let mut parser = Parser::new();
        let mut active_sps = None;
        for nal in units(packets) {
            let mut out = Vec::new();
            match parser.parse(nal).unwrap() {
                Unit::Sps(sps) => active_sps.insert(sps).write(&mut out).unwrap(),
                Unit::Pps(pps) => pps.write(active_sps.as_ref().unwrap(), &mut out).unwrap(),
                Unit::Slice(slice) => {
                    let packed = slice.header.write(&slice.sps, &slice.pps).unwrap();
                    // Compare the bits before the slice data.
                    let position = slice.data_position;
                    let bits = position.header_bits + 8 * position.emulation_prevention_bytes;
                    assert_eq!(packed.bit_length, 32 + bits);
                    let (written, unused) = (&packed.data[4..], bits.wrapping_neg() % 8);
                    let (last, start) = written.split_last().unwrap();
                    assert_eq!(start, &nal[..start.len()]);
                    assert_eq!(*last, nal[start.len()] >> unused << unused);
                    continue;
                }
                Unit::Other(_) => continue,
            }
            if is_abbreviated {
                let written = nal_units(&out).next().unwrap();
                let (before, after) = (parser.parse(nal), parser.parse(written));
                assert_eq!(format!("{before:?}"), format!("{after:?}"));
            } else {
                assert_eq!(nal_units(&out).collect::<Vec<_>>(), [nal]);
            }
        }
    }
}

/// Returns the short-term and long-term references that FFmpeg logged last, as `(frame_num, poc)`.
fn logged_references(log: &[String]) -> [Vec<(u16, i32)>; 2] {
    let list = |title: &str| {
        let start = log.iter().rposition(|line| line == title).unwrap();
        log[start + 1..]
            .iter()
            .map_while(|line| {
                let (_, rest) = line.split_once(" fn:")?;
                let (frame_num, rest) = rest.split_once(" poc:")?;
                let (poc, _) = rest.split_once(' ')?;
                Some((frame_num.parse().unwrap(), poc.parse().unwrap()))
            })
            .collect()
    };
    [list("short term list:"), list("long term list:")]
}

#[test]
fn dpb_matches_ffmpeg_decoder() {
    let mut reordered_streams = 0;
    let mut modified_lists = 0;
    for Stream {
        name,
        size,
        packets,
    } in streams()
    {
        println!("{name}");
        let expected_pocs = picture_numbers(Codec::H264, packets).unwrap();
        let mut decoder = OracleDecoder::new(Codec::H264).unwrap();
        let mut expected_output = Vec::new();
        let mut parser = Parser::new();
        let mut dpb = Dpb::new(false);
        let mut output = Vec::new();
        let mut poc_base = 0;
        for (packet, expected_poc) in packets.iter().zip(expected_pocs) {
            let slices = slices(&mut parser, &packet.data);
            assert!(
                slices
                    .windows(2)
                    .all(|s| !s[1].header.starts_new_picture(&s[0].header))
            );
            let first = &slices[0];
            assert_eq!(first.header.idr_pic_flag, packet.is_keyframe);
            assert_eq!(first.sps.display_size(), *size);
            let poc = dpb.begin_picture(first, &mut output).unwrap();
            assert_eq!(poc.frame(), expected_poc);
            for slice in &slices {
                let lists = dpb.ref_pic_lists(slice).unwrap();
                for (list, len) in lists.iter().zip(slice.header.num_ref_idx_active()) {
                    assert_eq!(list.len(), len);
                    assert!(list.iter().all(Option::is_some));
                }
                if slice.header.kind() == SliceKind::B {
                    assert!(lists[0][0].unwrap().poc.frame() < poc.frame());
                    assert!(lists[1][0].unwrap().poc.frame() > poc.frame());
                }
                modified_lists += usize::from(
                    slice
                        .header
                        .ref_pic_list_modification
                        .iter()
                        .any(|l| !l.is_empty()),
                );
            }
            dpb.end_picture(packet.pts_us, &mut output).unwrap();

            let (frames, log) = capture_log(|| decoder.decode(&packet.data, packet.pts_us));
            expected_output.extend(frames.unwrap().iter().map(|f| f.pts_us));
            if first.header.nal_ref_idc != 0 {
                let [mut short_term, long_term] = [false, true].map(|is_long_term| {
                    dpb.references()
                        .filter(|r| (r.kind != ReferenceKind::ShortTerm) == is_long_term)
                        .map(|r| (r.frame_num, r.poc.frame()))
                        .collect::<Vec<_>>()
                });
                // FFmpeg lists the newest reference first, and doesn't start counting at zero.
                short_term.reverse();
                let mut logged = logged_references(&log);
                if first.header.idr_pic_flag {
                    poc_base = logged[0][0].1;
                }
                for (_, poc) in logged.iter_mut().flatten() {
                    *poc -= poc_base;
                }
                assert_eq!([short_term, long_term], logged);
            }
            if first.sps.max_num_reorder_frames() == 0 {
                assert_eq!(output.last(), Some(&packet.pts_us), "output is delayed");
            }
        }
        dpb.flush(&mut output);
        expected_output.extend(decoder.flush().unwrap().iter().map(|f| f.pts_us));
        assert_eq!(output, expected_output);
        assert_eq!(output.len(), FRAMES);
        reordered_streams += usize::from(!packets.is_sorted_by_key(|p| p.pts_us));
    }
    assert!(reordered_streams >= 2, "B-frames are not covered");
    assert!(modified_lists > 0, "list modifications are not covered");
}

#[test]
fn resolution_changes_match_ffmpeg_decoder() {
    let packets = join(streams());
    let mut decoder = OracleDecoder::new(Codec::H264).unwrap();
    let expected: Vec<_> = decoder.decode_all(&packets).unwrap();
    let mut parser = Parser::new();
    let mut dpb = Dpb::new(false);
    let mut output = Vec::new();
    for packet in &packets {
        let slice = slices(&mut parser, &packet.data).remove(0);
        dpb.begin_picture(&slice, &mut output).unwrap();
        let picture = (packet.pts_us, slice.sps.display_size());
        dpb.end_picture(picture, &mut output).unwrap();
    }
    dpb.flush(&mut output);
    let expected: Vec<_> = expected.iter().map(time_and_size).collect();
    assert_eq!(output, expected);
    assert_eq!(output.len(), packets.len());
}

#[test]
fn missing_packets_are_detected() {
    let options = EncoderOptions {
        name: "libx264",
        ..DEFAULTS
    };
    let packets = encode(&options, FRAMES).unwrap();
    let mut parser = Parser::new();
    let mut dpb = Dpb::new(false);
    let mut output = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        let slice = slices(&mut parser, &packet.data).remove(0);
        if i == 5 {
            continue;
        }
        let result = dpb.begin_picture(&slice, &mut output);
        if (6..12).contains(&i) {
            assert_eq!(result, Err(Error::MissingReference));
        } else {
            result.unwrap();
            dpb.end_picture(packet.pts_us, &mut output).unwrap();
        }
    }
    assert_eq!(output.len(), FRAMES - 7);
}

/// Checks that pictures after a new parameter set are rejected if the keyframe that it belongs to is
/// missing.
#[test]
fn new_parameters_require_keyframe() {
    let small = EncoderOptions {
        name: "libx264",
        ..DEFAULTS
    };
    let large = EncoderOptions {
        width: 640,
        height: 360,
        ..small
    };
    let [first, second] = [small, large].map(|options| encode(&options, FRAMES).unwrap());
    let mut parser = Parser::new();
    let mut dpb = Dpb::new(false);
    let mut output = Vec::new();
    // The next picture has the expected number, so only the parameters show that it is wrong.
    let slice = slices(&mut parser, &first[0].data).remove(0);
    dpb.begin_picture(&slice, &mut output).unwrap();
    dpb.end_picture((), &mut output).unwrap();
    for (i, packet) in second.iter().enumerate() {
        let slice = slices(&mut parser, &packet.data).remove(0);
        if i == 0 {
            continue;
        }
        let result = dpb.begin_picture(&slice, &mut output);
        if i < 12 {
            assert_eq!(result, Err(Error::MissingReference));
        } else {
            result.unwrap();
            dpb.end_picture((), &mut output).unwrap();
        }
    }
}

#[test]
fn corrupted_streams_do_not_panic() {
    for Stream { packets, .. } in streams() {
        let mut parser = Parser::new();
        let mut dpb = Dpb::new(false);
        let mut output = Vec::new();
        corrupt(packets, |data| {
            for nal in nal_units(data) {
                let Ok(Unit::Slice(slice)) = parser.parse(nal) else {
                    continue;
                };
                if dpb.begin_picture(&slice, &mut output).is_ok() {
                    let _ = dpb.ref_pic_lists(&slice);
                    let _ = dpb.end_picture((), &mut output);
                }
                assert!(dpb.references().count() <= 32);
            }
            output.clear();
        });
    }
}

/// Contents of a 16x16 block in a generated picture.
#[derive(Clone, Copy)]
enum Macroblock {
    /// Uncompressed block with this luma value.
    Solid(u8),
    /// Copy of the block in the reference picture with this index in list 0.
    Copy(u8),
}

/// Returns a slice that covers the whole picture.
fn generate_slice(header: &SliceHeader, sps: &Sps, pps: &Pps, blocks: &[Macroblock]) -> Vec<u8> {
    let is_intra = header.kind() == SliceKind::I;
    let mut writer = SliceWriter::new(&header.write(sps, pps).unwrap());
    for block in blocks {
        if !is_intra {
            writer.ue(0); // mb_skip_run
        }
        match *block {
            Macroblock::Solid(luma) => {
                writer.ue(if is_intra { 25 } else { 30 }); // mb_type I_PCM
                writer.align();
                writer.solid(luma, 256);
                writer.solid(128, 128);
            }
            Macroblock::Copy(index) => {
                writer.ue(0); // mb_type P_L0_16x16
                match header.num_ref_idx_active()[0] {
                    1 => {}
                    2 => writer.bits(1, u32::from(index ^ 1)),
                    _ => writer.ue(index.into()),
                }
                writer.ue(0); // mvd_l0
                writer.ue(0);
                writer.ue(0); // coded_block_pattern
            }
        }
    }
    writer.finish()
}

#[test]
fn generated_headers_decode_with_ffmpeg() {
    for (width, height) in [(1920, 1080), (1366, 768), (320, 180), (16, 16), (2, 2)] {
        for profile_idc in [66, 77, 100] {
            let sps = Sps::new(profile_idc, 40, width, height, 1).unwrap();
            let pps = Pps::default();
            let blocks = width.div_ceil(16) as usize * height.div_ceil(16) as usize;
            let mut decoder = OracleDecoder::new(Codec::H264).unwrap();
            for i in 0..4u8 {
                let is_idr = i % 3 == 0;
                let header = SliceHeader {
                    nal_ref_idc: 1,
                    idr_pic_flag: is_idr,
                    slice_type: if is_idr { 7 } else { 5 },
                    frame_num: (i % 3).into(),
                    ..SliceHeader::default()
                };
                let mut packet = Vec::new();
                let block = if is_idr {
                    sps.write(&mut packet).unwrap();
                    pps.write(&sps, &mut packet).unwrap();
                    Macroblock::Solid(50 + i)
                } else {
                    Macroblock::Copy(0)
                };
                packet.extend(generate_slice(&header, &sps, &pps, &vec![block; blocks]));
                let frames = decoder.decode(&packet, i.into()).unwrap();
                assert_eq!(frames.len(), 1, "output must not be delayed");
                let frame = &frames[0].frame;
                assert_eq!((frame.width(), frame.height()), (width, height));
                assert!(frame.plane(0).iter().all(|&luma| luma == 50 + i / 3 * 3));
            }
        }
    }
    assert!(Sps::new(66, 40, 321, 180, 1).is_err());
    assert!(Sps::new(66, 40, 0, 180, 1).is_err());
}

/// `MaxFrameNum` in [`random_reference_structures_match_ffmpeg`].
const MAX_FRAME_NUM: u16 = 16;

/// Codes `PicNum(from) - PicNum(to) - 1`, wrapped to `0..MAX_FRAME_NUM`.
fn pic_num_difference(from: u16, to: u16) -> u32 {
    u32::from((from + 2 * MAX_FRAME_NUM - to - 1) % MAX_FRAME_NUM)
}

/// Returns whether a stream may use long-term references. The generator uses up to two, and
/// streams are only valid if there is space for a short-term reference besides them.
fn has_long_term(sps: &Sps) -> bool {
    sps.max_num_ref_frames > 2
}

/// Returns random operations on the pictures in `references`, which are identified by
/// `frame_num`. Returns `None` if that would leave no space for the current picture.
fn random_operations(
    random: &mut Random,
    header: &SliceHeader,
    mut references: Vec<(u16, ReferenceKind)>,
    sps: &Sps,
) -> Option<Vec<MemoryManagement>> {
    let new = |operation| MemoryManagement {
        memory_management_control_operation: operation,
        ..MemoryManagement::default()
    };
    // FFmpeg doesn't restart the picture order count after operation 5. That makes no difference if
    // the transmitted bits are in the lower half of their range (0 to 15).
    if header.pic_order_cnt_lsb < 8 && random.one_in(6) {
        let mut operations = vec![new(5)];
        if has_long_term(sps) && random.one_in(2) {
            operations.push(new(6));
        }
        return Some(operations);
    }
    let mut operations = Vec::new();
    for _ in 0..random.below(4) {
        let i = random.below(references.len() + 1);
        let mut operation = new(4);
        if i == references.len() {
            let limit = random.below(3) as u8;
            operation.max_long_term_frame_idx_plus1 = limit;
            references.retain(|r| !matches!(r.1, ReferenceKind::LongTerm(idx) if idx >= limit));
        } else if let (_, ReferenceKind::LongTerm(idx)) = references[i] {
            operation = new(2);
            operation.long_term_pic_num = idx.into();
            references.remove(i);
        } else {
            let (reference, _) = references.remove(i);
            operation = new(1);
            if has_long_term(sps) && random.one_in(2) {
                let idx = random.below(2) as u8;
                operation = new(3);
                operation.long_term_frame_idx = idx;
                references.retain(|r| r.1 != ReferenceKind::LongTerm(idx));
                references.push((reference, ReferenceKind::LongTerm(idx)));
            }
            operation.difference_of_pic_nums_minus1 =
                pic_num_difference(header.frame_num, reference);
        }
        operations.push(operation);
    }
    (references.len() < sps.max_num_ref_frames.into()).then_some(operations)
}

/// Returns modifications that move random pictures from `references` to the start of the list.
fn random_modifications(
    random: &mut Random,
    frame_num: u16,
    references: &[(u16, ReferenceKind)],
    count: usize,
) -> Vec<RefPicListModification> {
    let mut predicted = frame_num;
    let mut modification = || {
        let (idc, value) = match references[random.below(references.len())] {
            (_, ReferenceKind::LongTerm(idx)) => (2, idx.into()),
            (reference, _) => {
                let previous = std::mem::replace(&mut predicted, reference);
                if random.one_in(2) {
                    (0, pic_num_difference(previous, reference))
                } else {
                    (1, pic_num_difference(reference, previous))
                }
            }
        };
        RefPicListModification {
            modification_of_pic_nums_idc: idc,
            value,
        }
    };
    (0..count).map(|_| modification()).collect()
}

/// Generates random reference structures, including long-term references and missing pictures.
/// Every block of a predicted picture copies another entry of the reference list, so that the
/// decoded pixels show whether FFmpeg has the same list.
#[test]
fn random_reference_structures_match_ffmpeg() {
    const BLOCKS: usize = 6;
    type Picture = (u64, [u8; BLOCKS]);

    let mut random = Random::new();
    let mut operations = [0; 7];
    let mut copies = [0; 2];
    for stream in 0..150u8 {
        let mut sps = Sps::new(77, 40, 16 * BLOCKS as u32, 16, stream / 3 % 5 + 1).unwrap();
        sps.pic_order_cnt_type = stream % 3;
        sps.log2_max_frame_num_minus4 = 0;
        sps.log2_max_pic_order_cnt_lsb_minus4 = 0;
        if sps.pic_order_cnt_type == 1 {
            sps.offset_for_ref_frame = vec![2, 4, 3];
            sps.offset_for_non_ref_pic = 1;
            sps.offset_for_top_to_bottom_field = 1;
        }
        sps.gaps_in_frame_num_value_allowed_flag = true;
        let pps = Pps {
            deblocking_filter_control_present_flag: true,
            ..Pps::default()
        };
        let mut parameter_sets = Vec::new();
        sps.write(&mut parameter_sets).unwrap();
        pps.write(&sps, &mut parameter_sets).unwrap();

        let mut decoder = OracleDecoder::new(Codec::H264).unwrap();
        let mut parser = Parser::new();
        let mut dpb: Dpb<Picture> = Dpb::new(false);
        let mut output = Vec::new();
        let mut previous = SliceHeader::default();
        let mut prev_ref_frame_num = 0;
        let mut poc_lsb = 0;
        for index in 0..60 {
            let context = format!("stream {stream}, picture {index}");
            let is_idr = index == 0 || random.one_in(25);
            let mut has_gap = false;
            // Consecutive non-reference pictures would have the same picture order count.
            let is_reference = is_idr || previous.nal_ref_idc == 0 || !random.one_in(4);
            let mut header = SliceHeader {
                nal_ref_idc: is_reference.into(),
                idr_pic_flag: is_idr,
                slice_type: 7,
                disable_deblocking_filter_idc: 1,
                ..SliceHeader::default()
            };
            if is_idr {
                header.idr_pic_id = (index % 2) as u16;
                header.long_term_reference_flag = has_long_term(&sps) && random.one_in(3);
                poc_lsb = 0;
            } else {
                // FFmpeg doesn't notice gaps after non-reference pictures.
                let may_have_gap = previous.nal_ref_idc != 0 && random.one_in(8);
                let mut missing = if may_have_gap {
                    random.below(4) as u16
                } else {
                    0
                };
                if sps.pic_order_cnt_type != 0 {
                    // FFmpeg computes a wrong picture order count if `frame_num` wraps to zero
                    // within a gap.
                    missing = missing.min(MAX_FRAME_NUM - 1 - prev_ref_frame_num);
                }
                has_gap = missing > 0;
                // The missing pictures count as reference pictures.
                prev_ref_frame_num = (prev_ref_frame_num + missing) % MAX_FRAME_NUM;
                header.frame_num = (prev_ref_frame_num + 1) % MAX_FRAME_NUM;
                poc_lsb = (poc_lsb + 2) % 16;
            }
            if sps.pic_order_cnt_type == 0 {
                header.pic_order_cnt_lsb = poc_lsb;
            }

            // Missing pictures push out references when this picture begins.
            let references: Vec<_> = {
                let mut packet = parameter_sets.clone();
                packet.extend(generate_slice(&header, &sps, &pps, &[]));
                let mut dpb = dpb.clone();
                let slice = slices(&mut parser, &packet).remove(0);
                dpb.begin_picture(&slice, &mut Vec::new()).unwrap();
                dpb.references().map(|r| (r.frame_num, r.kind)).collect()
            };
            if is_reference && !is_idr && random.one_in(3) {
                header.memory_management =
                    random_operations(&mut random, &header, references.clone(), &sps);
            }
            if !references.is_empty() && !random.one_in(3) {
                let count = 1 + random.below(references.len() + 1);
                header.slice_type = 5;
                header.num_ref_idx_active_override_flag = true;
                header.num_ref_idx_active_minus1[0] = count as u8 - 1;
                let changes = random.below(count + 1);
                header.ref_pic_list_modification[0] =
                    random_modifications(&mut random, header.frame_num, &references, changes);
            }

            let mut packet = if is_idr {
                parameter_sets.clone()
            } else {
                Vec::new()
            };
            packet.extend(generate_slice(&header, &sps, &pps, &[]));
            let slice = slices(&mut parser, &packet).remove(0);
            assert_eq!(slice.header, header, "{context}");
            dpb.begin_picture(&slice, &mut output).unwrap();
            if is_idr || has_gap {
                assert_eq!(dpb.has_inferred_references(), has_gap, "{context}");
            }
            let [list, _] = dpb.ref_pic_lists(&slice).unwrap();
            let mut luma = [0; BLOCKS];
            let blocks: [Macroblock; BLOCKS] = std::array::from_fn(|i| {
                let entry = i % list.len().max(1);
                if let Some(Some(reference)) = list.get(entry) {
                    copies[usize::from(reference.kind != ReferenceKind::ShortTerm)] += 1;
                    luma[i] = reference.picture.1[i];
                    Macroblock::Copy(entry as u8)
                } else {
                    luma[i] = 20 + random.below(200) as u8;
                    Macroblock::Solid(luma[i])
                }
            });
            dpb.end_picture((index, luma), &mut output).unwrap();

            let mut packet = if is_idr {
                parameter_sets.clone()
            } else {
                Vec::new()
            };
            packet.extend(generate_slice(&header, &sps, &pps, &blocks));
            let frames = decoder.decode(&packet, index).unwrap();
            let decoded: Vec<Picture> = frames
                .iter()
                .map(|f| {
                    // One sample of each block. Blocks are uniform if they are copied correctly.
                    let luma = std::array::from_fn(|i| f.frame.plane(0)[16 * i + 5]);
                    (f.pts_us, luma)
                })
                .collect();
            assert_eq!(output, decoded, "{context}: {header:?}");
            output.clear();

            let used = header.memory_management.iter().flatten();
            for operation in used.map(|o| o.memory_management_control_operation) {
                operations[usize::from(operation)] += 1;
                if operation == 5 {
                    header.frame_num = 0;
                    poc_lsb = 0;
                }
            }
            if is_reference {
                prev_ref_frame_num = header.frame_num;
            }
            previous = header;
        }
    }
    println!("operations: {operations:?}, short-term and long-term copies: {copies:?}");
    assert!(operations[1..].iter().all(|&count| count > 50));
    assert!(copies.iter().all(|&count| count > 1000));
}

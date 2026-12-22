//! HEVC comparisons.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use ffmpeg_rs::bitstream::hevc::{
    BitstreamRestriction, ChromaQpOffsetList, ChromaWeight, CpbEntry, DeblockingFilterControl, Dpb,
    Hrd, HrdCommon, HrdSubLayer, HrdSubPic, LongTermRefPic, LumaWeight, NalType, Parser, Pcm, Pps,
    PpsRangeExtension, PredWeight, PredWeightTable, Profile, RefPicSetPrediction, ReferenceUse,
    ScalingList, ScalingListData, ShortTermRef, ShortTermRefPicSet, Slice, SliceHeader,
    SliceLongTermRef, Sps, SpsRangeExtension, SubLayerOrderingEntry, SubLayerProfile, TileSizes,
    Tiles, TimingInfo, Unit, Vps, VpsHrd, Window,
};
use ffmpeg_rs::bitstream::{ChromaLocInfo, SliceKind, nal_units};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder, capture_log, picture_numbers};
use ffmpeg_rs::{Codec, EncodedPacket, Error, PixelFormat};

use crate::common::{
    DEFAULTS, Random, SliceWriter, Stream, assert_same_syntax, corrupt, encode, encode_streams,
    join, time_and_size,
};

const FRAMES: usize = 40;

const X265: EncoderOptions<'static> = EncoderOptions {
    name: "libx265",
    private: &[("x265-params", "log-level=none")],
    ..DEFAULTS
};

/// Settings for a stream with CRA pictures and pictures that refer across them.
const OPEN_GOP: EncoderOptions<'static> = EncoderOptions {
    max_b_frames: 4,
    private: &[(
        "x265-params",
        "log-level=none:open-gop=1:b-adapt=0:ref=4:weightb=1:b-pyramid=1:scenecut=0",
    )],
    ..X265
};

/// Streams that together use most header fields that encoders produce.
fn streams() -> &'static [Stream] {
    static STREAMS: OnceLock<Vec<Stream>> = OnceLock::new();
    STREAMS.get_or_init(encode_all_streams)
}

fn encode_all_streams() -> Vec<Stream> {
    let params = |params| [("x265-params", params)];
    let vaapi = EncoderOptions {
        name: "hevc_vaapi",
        format: PixelFormat::Nv12,
        ..DEFAULTS
    };
    let configs = [
        X265,
        EncoderOptions {
            private: &[
                ("preset", "ultrafast"),
                ("tune", "zerolatency"),
                ("x265-params", "log-level=none"),
            ],
            ..X265
        },
        OPEN_GOP,
        EncoderOptions {
            width: 1920,
            height: 1080,
            max_b_frames: 3,
            private: &params("log-level=none:b-adapt=0:temporal-layers=3:ref=3"),
            ..X265
        },
        // Several slices per picture, with entry points.
        EncoderOptions {
            width: 1366,
            height: 768,
            private: &params("log-level=none:slices=4:wpp=1:deblock=-1,2:cbqpoffs=2:crqpoffs=-3"),
            ..X265
        },
        EncoderOptions {
            format: PixelFormat::Yuv444p,
            private: &params("log-level=none:scaling-list=default:sar=4:range=limited:tskip=1"),
            ..X265
        },
        EncoderOptions {
            private: &params(
                "log-level=none:hrd=1:vbv-maxrate=2000:vbv-bufsize=2000:bitrate=2000:aud=1:ctu=16",
            ),
            ..X265
        },
        EncoderOptions {
            width: 1366,
            height: 768,
            ..vaapi
        },
        EncoderOptions {
            private: &[("rc_mode", "CBR"), ("async_depth", "1")],
            ..vaapi
        },
        EncoderOptions {
            name: "hevc_nvenc",
            width: 1366,
            height: 768,
            private: &[("preset", "p7")],
            ..vaapi
        },
    ];
    encode_streams(&configs, FRAMES)
}

fn units(packets: &[EncodedPacket]) -> Vec<&[u8]> {
    packets.iter().flat_map(|p| nal_units(&p.data)).collect()
}

/// Parses all slice segments of a packet.
fn slices(parser: &mut Parser, packet: &[u8]) -> Vec<Slice> {
    nal_units(packet)
        .filter_map(|nal| match parser.parse(nal) {
            Ok(Unit::Slice(slice)) => Some(*slice),
            Ok(_) => None,
            Err(error) => panic!("{error} in {:02x?}", &nal[..nal.len().min(64)]),
        })
        .collect()
}

fn assert_syntax_matches_ffmpeg(packets: &[EncodedPacket]) {
    let mut parser = Parser::new();
    assert_same_syntax(Codec::Hevc, packets, &units(packets), |nal| {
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

/// Checks that writing the parsed header `unit` results in the same bytes as `nal`.
fn assert_rewritten(unit: &Unit, nal: &[u8]) {
    let mut out = Vec::new();
    match unit {
        Unit::Vps(vps) => vps.write(&mut out).unwrap(),
        Unit::Sps(sps) => sps.write(&mut out).unwrap(),
        Unit::Pps(pps) => pps.write(&mut out).unwrap(),
        Unit::Slice(slice) => {
            let packed = slice.header.write(&slice.sps, &slice.pps).unwrap();
            let written = &packed.data[4..];
            assert_eq!(packed.bit_length, packed.data.len() * 8);
            assert_eq!(written, &nal[..written.len()]);
            let position = slice.data_position;
            assert_eq!(
                written.len(),
                position.header_bits / 8 + position.emulation_prevention_bytes
            );
            return;
        }
        Unit::Other(_) => return,
    }
    assert_eq!(nal_units(&out).collect::<Vec<_>>(), [nal]);
}

#[test]
fn rewritten_headers_are_identical() {
    for Stream { name, packets, .. } in streams() {
        println!("{name}");
        let mut parser = Parser::new();
        for nal in units(packets) {
            assert_rewritten(&parser.parse(nal).unwrap(), nal);
        }
    }
}

/// Headers with fields that the encoders above don't use.
fn unusual_headers() -> (Vps, Sps, Pps, SliceHeader) {
    let short_term = |deltas: &[i32]| {
        let entry = |&delta_poc: &i32| ShortTermRef {
            delta_poc,
            used_by_curr_pic: delta_poc % 2 != 0,
        };
        let (negative, positive) = deltas.iter().partition(|&&delta| delta < 0);
        let convert = |list: Vec<i32>| list.iter().map(entry).collect();
        ShortTermRefPicSet {
            negative: convert(negative),
            positive: convert(positive),
            prediction: None,
        }
    };
    let cpb = CpbEntry {
        bit_rate_value_minus1: 1234,
        cpb_size_value_minus1: 567,
        cpb_size_du_value_minus1: 89,
        bit_rate_du_value_minus1: 10,
        cbr_flag: true,
    };
    let hrd = Hrd {
        common: HrdCommon {
            nal_hrd_parameters_present_flag: true,
            vcl_hrd_parameters_present_flag: true,
            sub_pic: Some(HrdSubPic {
                tick_divisor_minus2: 3,
                du_cpb_removal_delay_increment_length_minus1: 4,
                sub_pic_cpb_params_in_pic_timing_sei_flag: true,
                dpb_output_delay_du_length_minus1: 5,
                cpb_size_du_scale: 6,
            }),
            bit_rate_scale: 1,
            cpb_size_scale: 2,
            initial_cpb_removal_delay_length_minus1: 23,
            au_cpb_removal_delay_length_minus1: 15,
            dpb_output_delay_length_minus1: 7,
        },
        sub_layers: vec![
            HrdSubLayer {
                low_delay_hrd_flag: true,
                nal_cpbs: vec![cpb],
                vcl_cpbs: vec![cpb],
                ..HrdSubLayer::default()
            },
            HrdSubLayer {
                fixed_pic_rate_within_cvs_flag: true,
                elemental_duration_in_tc_minus1: 9,
                cpb_cnt_minus1: 1,
                nal_cpbs: vec![cpb; 2],
                vcl_cpbs: vec![cpb; 2],
                ..HrdSubLayer::default()
            },
        ],
    };
    let timing_info = Some(TimingInfo {
        num_units_in_tick: 1001,
        time_scale: 60_000,
        num_ticks_poc_diff_one_minus1: Some(2),
    });
    let mut scaling = ScalingListData::default();
    for (size, lists) in scaling.lists.iter_mut().enumerate() {
        let len: u8 = if size == 0 { 16 } else { 64 };
        lists[0] = ScalingList::Custom {
            // Only transmitted for the larger sizes.
            dc: if size > 1 { 20 } else { 16 },
            coefficients: (0..len).map(|i| 255 - 3 * i).collect(),
        };
        lists[3] = ScalingList::Predicted(1);
    }

    let mut sps = Sps::new(120, 854, 480, (16, 16), 4).unwrap();
    sps.sps_max_sub_layers_minus1 = 1;
    sps.profile_tier_level.general.profile_idc = 4;
    sps.profile_tier_level.general.constraint_flags = 0x9e80_0000_0000;
    sps.profile_tier_level.sub_layers = vec![SubLayerProfile {
        profile: Some(Profile::MAIN),
        level_idc: Some(93),
    }];
    let ordering = SubLayerOrderingEntry {
        max_dec_pic_buffering_minus1: 5,
        max_num_reorder_pics: 2,
        max_latency_increase_plus1: 3,
    };
    sps.sub_layer_ordering.entries = vec![ordering; 2];
    sps.scaling_list_enabled_flag = true;
    sps.scaling_list_data = Some(scaling.clone());
    sps.amp_enabled_flag = true;
    sps.sample_adaptive_offset_enabled_flag = true;
    sps.pcm = Some(Pcm {
        pcm_sample_bit_depth_luma_minus1: 7,
        pcm_sample_bit_depth_chroma_minus1: 6,
        log2_min_pcm_luma_coding_block_size_minus3: 0,
        log2_diff_max_min_pcm_luma_coding_block_size: 2,
        pcm_loop_filter_disabled_flag: true,
    });
    let predicted = ShortTermRefPicSet {
        prediction: Some(RefPicSetPrediction {
            delta_idx_minus1: 0,
            delta_rps_sign: true,
            abs_delta_rps_minus1: 0,
            flags: vec![(true, true), (false, true), (false, false), (true, true)],
        }),
        negative: vec![
            ShortTermRef {
                delta_poc: -1,
                used_by_curr_pic: true,
            },
            ShortTermRef {
                delta_poc: -2,
                used_by_curr_pic: true,
            },
            ShortTermRef {
                delta_poc: -4,
                used_by_curr_pic: false,
            },
        ],
        positive: Vec::new(),
    };
    sps.short_term_ref_pic_sets = vec![short_term(&[-1, -3, 2]), predicted.clone()];
    sps.long_term_ref_pics_present_flag = true;
    sps.long_term_ref_pics = [(5, true), (9, false), (200, true)]
        .map(|(lsb, is_used)| LongTermRefPic {
            lt_ref_pic_poc_lsb_sps: lsb,
            used_by_curr_pic_lt_sps_flag: is_used,
        })
        .to_vec();
    sps.sps_temporal_mvp_enabled_flag = true;
    sps.strong_intra_smoothing_enabled_flag = true;
    sps.range_extension = Some(SpsRangeExtension {
        implicit_rdpcm_enabled_flag: true,
        high_precision_offsets_enabled_flag: true,
        ..SpsRangeExtension::default()
    });
    let vui = sps.vui.as_mut().unwrap();
    vui.aspect_ratio_idc = Some(255);
    (vui.sar_width, vui.sar_height) = (4, 3);
    vui.overscan_appropriate = Some(true);
    vui.chroma_loc_info = Some(ChromaLocInfo {
        chroma_sample_loc_type_top_field: 2,
        chroma_sample_loc_type_bottom_field: 1,
    });
    vui.default_display_window = Some(Window {
        left: 1,
        right: 2,
        top: 3,
        bottom: 4,
    });
    vui.timing_info = timing_info;
    vui.hrd = Some(hrd.clone());
    vui.bitstream_restriction = Some(BitstreamRestriction {
        tiles_fixed_structure_flag: true,
        min_spatial_segmentation_idc: 77,
        max_bytes_per_pic_denom: 2,
        max_bits_per_min_cu_denom: 1,
        log2_max_mv_length_horizontal: 15,
        log2_max_mv_length_vertical: 14,
        ..BitstreamRestriction::default()
    });

    let mut vps = Vps::new(&sps);
    vps.vps_max_layer_id = 2;
    vps.layer_id_included = vec![0b101 << 61, 0b111 << 61];
    vps.timing_info = timing_info;
    vps.hrds = [(0, true), (1, false), (2, true)]
        .map(|(index, is_common_present)| VpsHrd {
            hrd_layer_set_idx: index,
            cprms_present_flag: is_common_present,
            hrd: hrd.clone(),
        })
        .to_vec();

    let pps = Pps {
        dependent_slice_segments_enabled_flag: true,
        output_flag_present_flag: true,
        num_extra_slice_header_bits: 2,
        sign_data_hiding_enabled_flag: true,
        cabac_init_present_flag: true,
        num_ref_idx_default_active_minus1: [1, 2],
        init_qp_minus26: -7,
        transform_skip_enabled_flag: true,
        diff_cu_qp_delta_depth: Some(2),
        pps_cb_qp_offset: -4,
        pps_cr_qp_offset: 5,
        pps_slice_chroma_qp_offsets_present_flag: true,
        weighted_pred_flag: true,
        weighted_bipred_flag: true,
        tiles: Some(Tiles {
            num_tile_columns_minus1: 2,
            num_tile_rows_minus1: 1,
            explicit_sizes: Some(TileSizes {
                column_width_minus1: vec![3, 4],
                row_height_minus1: vec![2],
            }),
            loop_filter_across_tiles_enabled_flag: true,
        }),
        pps_loop_filter_across_slices_enabled_flag: true,
        deblocking_filter_control: Some(DeblockingFilterControl {
            deblocking_filter_override_enabled_flag: true,
            pps_deblocking_filter_disabled_flag: false,
            pps_beta_offset_div2: -2,
            pps_tc_offset_div2: 3,
        }),
        scaling_list_data: Some(scaling),
        lists_modification_present_flag: true,
        log2_parallel_merge_level_minus2: 1,
        slice_segment_header_extension_present_flag: true,
        range_extension: Some(PpsRangeExtension {
            log2_max_transform_skip_block_size_minus2: 1,
            cross_component_prediction_enabled_flag: false,
            chroma_qp_offset_list: Some(ChromaQpOffsetList {
                diff_cu_chroma_qp_offset_depth: 1,
                offsets: vec![[1, -2], [3, -4]],
            }),
            log2_sao_offset_scale_luma: 0,
            log2_sao_offset_scale_chroma: 0,
        }),
        ..Pps::default()
    };

    let weight = PredWeight {
        luma: Some(LumaWeight {
            delta_luma_weight: -5,
            luma_offset: 100,
        }),
        chroma: Some(
            [ChromaWeight {
                delta_chroma_weight: 6,
                delta_chroma_offset: -300,
            }; 2],
        ),
    };
    let header = SliceHeader {
        nal_type: NalType::TRAIL_R,
        temporal_id: 1,
        slice_segment_address: 17,
        slice_type: 0,
        pic_output_flag: true,
        slice_pic_order_cnt_lsb: 40,
        short_term_ref_pic_set: ShortTermRefPicSet {
            prediction: Some(RefPicSetPrediction {
                delta_idx_minus1: 1,
                ..predicted.prediction.clone().unwrap()
            }),
            ..predicted
        },
        long_term_ref_pics: vec![
            SliceLongTermRef {
                lt_idx_sps: Some(2),
                poc_lsb_lt: 200,
                used_by_curr_pic_lt_flag: true,
                delta_poc_msb_cycle_lt: Some(1),
            },
            SliceLongTermRef {
                lt_idx_sps: None,
                poc_lsb_lt: 33,
                used_by_curr_pic_lt_flag: true,
                delta_poc_msb_cycle_lt: None,
            },
        ],
        slice_temporal_mvp_enabled_flag: true,
        slice_sao_luma_flag: true,
        num_ref_idx_active_override_flag: true,
        num_ref_idx_active_minus1: [2, 1],
        list_entry: [Some(vec![3, 0, 1]), Some(vec![2, 2])],
        mvd_l1_zero_flag: true,
        cabac_init_flag: true,
        collocated_ref_idx: 1,
        pred_weight_table: Some(PredWeightTable {
            luma_log2_weight_denom: 6,
            delta_chroma_log2_weight_denom: -1,
            weights: [
                vec![weight, PredWeight::default(), weight],
                vec![PredWeight::default(), weight],
            ],
        }),
        five_minus_max_num_merge_cand: 2,
        slice_qp_delta: -9,
        slice_cb_qp_offset: 1,
        slice_cr_qp_offset: -1,
        cu_chroma_qp_offset_enabled_flag: true,
        deblocking_filter_override_flag: true,
        slice_beta_offset_div2: 4,
        slice_tc_offset_div2: -4,
        slice_loop_filter_across_slices_enabled_flag: true,
        offset_len_minus1: 9,
        entry_point_offset_minus1: vec![1000, 3, 77],
        slice_segment_header_extension: vec![0, 0, 1],
        ..SliceHeader::default()
    };
    (vps, sps, pps, header)
}

#[test]
fn unusual_headers_match_ffmpeg_trace() {
    let (mut vps, sps, pps, mut header) = unusual_headers();
    // FFmpeg reads the common HRD fields as zero if they are inherited from the previous entry.
    vps.hrds[1].cprms_present_flag = true;
    let mut data = Vec::new();
    vps.write(&mut data).unwrap();
    sps.write(&mut data).unwrap();
    pps.write(&mut data).unwrap();
    // The trailing bytes stand for the slice data.
    data.extend(header.write(&sps, &pps).unwrap().data);
    data.extend([0xff, 0x80]);
    let mut dependent = header.clone();
    dependent.dependent_slice_segment_flag = true;
    dependent.slice_segment_address = 30;
    dependent.entry_point_offset_minus1 = vec![5];
    dependent.slice_segment_header_extension = vec![9];
    data.extend(dependent.write(&sps, &pps).unwrap().data);
    data.extend([0xff, 0x80]);
    let packet = EncodedPacket {
        data,
        pts_us: 0,
        is_keyframe: true,
    };
    assert_syntax_matches_ffmpeg(std::slice::from_ref(&packet));

    let mut parser = Parser::new();
    let mut parsed = Vec::new();
    for nal in nal_units(&packet.data) {
        let unit = parser.parse(nal).unwrap();
        assert_rewritten(&unit, nal);
        parsed.push(unit);
    }
    // Not transmitted for these headers, but copied from the PPS or inferred.
    header.slice_deblocking_filter_disabled_flag = false;
    let [
        Unit::Vps(v),
        Unit::Sps(s),
        Unit::Pps(p),
        Unit::Slice(first),
        Unit::Slice(second),
    ] = &parsed[..]
    else {
        panic!("unexpected units: {parsed:?}");
    };
    assert_eq!((&**v, &**s, &**p), (&vps, &sps, &pps));
    assert_eq!(first.header, header);
    assert_eq!(second.header, dependent);
}

/// Decodes `packets` with FFmpeg and [`Dpb`], and checks that the output is the same.
fn assert_same_output(packets: &[EncodedPacket], low_delay: bool) -> usize {
    let expected_pocs = picture_numbers(Codec::Hevc, packets).unwrap();
    let mut decoder = OracleDecoder::new(Codec::Hevc).unwrap();
    let mut expected_output = Vec::new();
    let mut parser = Parser::new();
    let mut dpb = Dpb::new(low_delay);
    let mut output = Vec::new();
    let mut skipped = 0;
    for (packet, expected_poc) in packets.iter().zip(expected_pocs) {
        let frames = decoder.decode(&packet.data, packet.pts_us);
        expected_output.extend(frames.unwrap().iter().map(time_and_size));

        let slices = slices(&mut parser, &packet.data);
        let first = &slices[0];
        assert!(first.header.first_slice_segment_in_pic_flag);
        assert_eq!(first.header.nal_type.is_irap(), packet.is_keyframe);
        let Some(poc) = dpb.begin_picture(first, &mut output).unwrap() else {
            skipped += 1;
            continue;
        };
        assert_eq!(poc, expected_poc);
        for slice in &slices {
            let lists = dpb.ref_pic_lists(slice).unwrap();
            for (list, len) in lists.iter().zip(slice.header.num_ref_idx_active()) {
                assert_eq!(list.len(), len);
                assert!(list.iter().all(|r| r.usage != ReferenceUse::Later));
            }
            if slice.header.kind() == SliceKind::P {
                assert!(lists[0][0].poc < poc);
            }
        }
        let picture = (packet.pts_us, first.sps.display_size());
        dpb.end_picture(picture, &mut output).unwrap();
        if first
            .sps
            .sub_layer_ordering
            .entries
            .last()
            .unwrap()
            .max_num_reorder_pics
            == 0
        {
            assert_eq!(output.last(), Some(&picture), "output is delayed");
        }
    }
    dpb.flush(&mut output);
    expected_output.extend(decoder.flush().unwrap().iter().map(time_and_size));
    assert_eq!(output, expected_output);
    assert_eq!(output.len(), packets.len() - skipped);
    skipped
}

#[test]
fn dpb_matches_ffmpeg_decoder() {
    let mut reordered_streams = 0;
    for Stream {
        name,
        size,
        packets,
    } in streams()
    {
        println!("{name}");
        let slice = slices(&mut Parser::new(), &packets[0].data).remove(0);
        assert_eq!(slice.sps.display_size(), *size);
        assert_eq!(assert_same_output(packets, false), 0);
        reordered_streams += usize::from(!packets.is_sorted_by_key(|p| p.pts_us));
    }
    assert!(reordered_streams >= 2, "B-frames are not covered");
}

#[test]
fn resolution_changes_match_ffmpeg_decoder() {
    assert_same_output(&join(streams()), false);
}

#[test]
fn decoding_can_start_at_cra_picture() {
    let packets = encode(&OPEN_GOP, FRAMES).unwrap();
    let start = packets.iter().rposition(|p| p.is_keyframe).unwrap();
    assert!(start > 0);
    let skipped = assert_same_output(&packets[start..], false);
    assert!(skipped > 0, "no leading pictures are covered");
}

#[test]
fn missing_packets_are_detected() {
    let packets = encode(&X265, FRAMES).unwrap();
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
            result.unwrap().unwrap();
            dpb.end_picture(packet.pts_us, &mut output).unwrap();
        }
    }
    assert_eq!(output.len(), FRAMES - 7);
}

/// Checks that pictures after a new parameter set are rejected if the keyframe that it belongs to is
/// missing.
#[test]
fn new_parameters_require_keyframe() {
    let large = EncoderOptions {
        width: 640,
        height: 360,
        ..X265
    };
    let [first, second] = [X265, large].map(|options| encode(&options, FRAMES).unwrap());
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
    let (vps, sps, pps, header) = unusual_headers();
    let mut data = Vec::new();
    vps.write(&mut data).unwrap();
    sps.write(&mut data).unwrap();
    pps.write(&mut data).unwrap();
    data.extend(header.write(&sps, &pps).unwrap().data);
    let unusual = vec![
        EncodedPacket {
            data,
            pts_us: 0,
            is_keyframe: true,
        };
        FRAMES
    ];
    let streams = streams().iter().map(|s| &s.packets).chain([&unusual]);
    for packets in streams {
        let mut parser = Parser::new();
        let mut dpb = Dpb::new(false);
        let mut output = Vec::new();
        corrupt(packets, |data| {
            for nal in nal_units(data) {
                let Ok(Unit::Slice(slice)) = parser.parse(nal) else {
                    continue;
                };
                if let Ok(Some(_)) = dpb.begin_picture(&slice, &mut output) {
                    let _ = dpb.ref_pic_lists(&slice);
                    let _ = dpb.end_picture((), &mut output);
                }
                assert!(dpb.references().count() <= 64);
            }
            output.clear();
        });
    }
}

/// `rangeTabLps` for the highest range (table 9-52), by `pStateIdx`. The generated streams never
/// need the other columns.
const RANGE_LPS: [u32; 63] = [
    240, 227, 216, 205, 195, 185, 175, 166, 158, 150, 142, 135, 128, 122, 116, 110, 104, 99, 94,
    89, 85, 80, 76, 72, 69, 65, 62, 59, 56, 53, 50, 48, 45, 43, 41, 39, 37, 35, 33, 31, 30, 28, 27,
    25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 14, 13, 12, 12, 11, 11, 10, 9,
];

/// Minimal arithmetic encoder (section 9.3.4) for generated slices.
struct Cabac {
    writer: SliceWriter,
    low: u32,
    range: u32,
    outstanding: u32,
    is_first_bit: bool,
}

impl Cabac {
    fn new(header: &SliceHeader, sps: &Sps, pps: &Pps) -> Self {
        Self {
            writer: SliceWriter::new(&header.write(sps, pps).unwrap()),
            low: 0,
            range: 510,
            outstanding: 0,
            is_first_bit: true,
        }
    }

    fn put(&mut self, bit: u32) {
        if !std::mem::take(&mut self.is_first_bit) {
            self.writer.bits(1, bit);
        }
        for _ in 0..std::mem::take(&mut self.outstanding) {
            self.writer.bits(1, 1 - bit);
        }
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(1);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// Encodes a bin whose context is in `state`.
    fn bin(&mut self, state: usize, is_most_probable: bool) {
        assert_eq!(self.range >> 6 & 3, 3);
        self.range -= RANGE_LPS[state];
        if !is_most_probable {
            self.low += self.range;
            self.range = RANGE_LPS[state];
        }
        self.renormalize();
    }

    /// Encodes a bin that ends the arithmetic code if it is one, except for the last bit of the
    /// code, which is always one.
    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
        }
        self.renormalize();
        if bin {
            self.put(self.low >> 9 & 1);
            self.writer.bits(1, self.low >> 8 & 1);
            (self.low, self.range, self.is_first_bit) = (0, 510, true);
        }
    }
}

/// Changes `sps` so that pictures consist of uncompressed blocks of 16x16 pixels.
fn use_pcm_blocks(sps: &mut Sps) {
    sps.log2_min_luma_coding_block_size_minus3 = 1;
    sps.log2_diff_max_min_luma_coding_block_size = 0;
    sps.log2_diff_max_min_luma_transform_block_size = 2;
    sps.max_transform_hierarchy_depth_inter = 0;
    sps.max_transform_hierarchy_depth_intra = 0;
    sps.pcm = Some(Pcm {
        pcm_sample_bit_depth_luma_minus1: 7,
        pcm_sample_bit_depth_chroma_minus1: 7,
        log2_min_pcm_luma_coding_block_size_minus3: 1,
        log2_diff_max_min_pcm_luma_coding_block_size: 0,
        pcm_loop_filter_disabled_flag: true,
    });
}

/// Returns an I slice in which all pixels have the same luma value.
fn solid_picture(header: &SliceHeader, sps: &Sps, pps: &Pps, luma: u8) -> Vec<u8> {
    let mut cabac = Cabac::new(header, sps, pps);
    let (width, height) = sps.coded_size();
    let blocks = width as usize / 16 * (height as usize / 16);
    for block in 0..blocks {
        // `part_mode` is 2Nx2N, which becomes more probable every time.
        cabac.bin(block.min(62), true);
        cabac.terminate(true); // pcm_flag
        cabac.writer.bits(1, 1);
        cabac.writer.align();
        cabac.writer.solid(luma, 256);
        cabac.writer.solid(128, 128);
        cabac.terminate(block + 1 == blocks); // end_of_slice_segment_flag
    }
    cabac.writer.finish()
}

/// Returns a P or B slice with one block that copies the first entry of the reference lists.
fn copy_picture(header: &SliceHeader, sps: &Sps, pps: &Pps) -> Vec<u8> {
    assert_eq!(sps.coded_size(), (16, 16));
    let mut cabac = Cabac::new(header, sps, pps);
    cabac.bin(15, false); // cu_skip_flag
    cabac.terminate(true); // end_of_slice_segment_flag
    cabac.writer.finish()
}

#[test]
fn generated_headers_decode_with_ffmpeg() {
    for (width, height) in [(1920, 1080), (1366, 768), (320, 180), (16, 16), (2, 2)] {
        let mut sps = Sps::new(120, width, height, (64, 16), 1).unwrap();
        use_pcm_blocks(&mut sps);
        let pps = Pps::default();
        let mut decoder = OracleDecoder::new(Codec::Hevc).unwrap();
        let mut frame_count = 0;
        for i in 0..4u8 {
            let is_idr = i % 3 == 0;
            let header = SliceHeader {
                nal_type: if is_idr {
                    NalType::IDR_N_LP
                } else {
                    NalType::TRAIL_R
                },
                first_slice_segment_in_pic_flag: true,
                slice_type: 2,
                slice_pic_order_cnt_lsb: if is_idr { 0 } else { i.into() },
                ..SliceHeader::default()
            };
            let mut packet = Vec::new();
            if is_idr {
                Vps::new(&sps).write(&mut packet).unwrap();
                sps.write(&mut packet).unwrap();
                pps.write(&mut packet).unwrap();
            }
            packet.extend(solid_picture(&header, &sps, &pps, 50 + i));
            let mut frames = decoder.decode(&packet, i.into()).unwrap();
            if i == 3 {
                frames.extend(decoder.flush().unwrap());
            }
            for frame in frames {
                assert_eq!(frame.pts_us, frame_count);
                frame_count += 1;
                let luma = 50 + frame.pts_us as u8;
                let frame = frame.frame;
                assert_eq!((frame.width(), frame.height()), (width, height));
                assert!(frame.plane(0).iter().all(|&sample| sample == luma));
            }
        }
        assert_eq!(frame_count, 4);
    }
    assert!(Sps::new(120, 1920, 1080, (16, 12), 1).is_err());
    assert!(Sps::new(120, 1920, 1081, (16, 16), 1).is_err());
}

/// Generates random reference structures with reordering and long-term references. Predicted
/// pictures are the average of the first entry of each reference list, so that the decoded pixels
/// show whether FFmpeg has the same lists.
#[test]
fn random_reference_structures_match_ffmpeg() {
    const MAX_REFS: usize = 5;
    let mut random = Random::new();
    let mut uses = [0; 3];
    let mut predicted_sets = 0;
    for stream in 0..150 {
        let mut sps = Sps::new(120, 16, 16, (16, 16), 8).unwrap();
        use_pcm_blocks(&mut sps);
        sps.log2_max_pic_order_cnt_lsb_minus4 = 0;
        sps.sub_layer_ordering.entries[0].max_num_reorder_pics = 3;
        sps.long_term_ref_pics_present_flag = true;
        // Every set of nearby pictures can be predicted from this one.
        let nearby = |delta_poc| ShortTermRef {
            delta_poc,
            used_by_curr_pic: true,
        };
        sps.short_term_ref_pic_sets = vec![ShortTermRefPicSet {
            negative: (1..=7).map(|i| nearby(-i)).collect(),
            positive: (1..=5).map(nearby).collect(),
            prediction: None,
        }];
        let pps = Pps {
            lists_modification_present_flag: true,
            ..Pps::default()
        };
        let mut parameter_sets = Vec::new();
        Vps::new(&sps).write(&mut parameter_sets).unwrap();
        sps.write(&mut parameter_sets).unwrap();
        pps.write(&mut parameter_sets).unwrap();

        // Picture order counts in decoding order: groups of up to four pictures are shuffled.
        let mut pocs = vec![0];
        while pocs.len() < 60 {
            if random.one_in(12) {
                pocs.push(0); // New sequence.
                continue;
            }
            let mut group: Vec<i32> = (1..=1 + random.below(4) as i32).collect();
            let last_idr = pocs.iter().rposition(|&poc| poc == 0).unwrap();
            let base = *pocs[last_idr..].iter().max().unwrap();
            while !group.is_empty() {
                pocs.push(base + group.swap_remove(random.below(group.len())));
            }
        }

        let mut decoder = OracleDecoder::new(Codec::Hevc).unwrap();
        let mut parser = Parser::new();
        let mut dpb: Dpb<(u64, u8)> = Dpb::new(false);
        let mut output = Vec::new();
        let mut decoded = Vec::new();
        let mut expected = BTreeMap::new();
        for (index, &poc) in pocs.iter().enumerate() {
            let context = format!("stream {stream}, picture {index}, order count {poc}");
            let is_idr = poc == 0;
            let mut header = SliceHeader {
                nal_type: if is_idr {
                    NalType::IDR_N_LP
                } else {
                    NalType::TRAIL_R
                },
                first_slice_segment_in_pic_flag: true,
                slice_type: 2,
                pic_output_flag: true,
                slice_pic_order_cnt_lsb: (poc % 16) as u16,
                ..SliceHeader::default()
            };
            if !is_idr {
                let mut available: Vec<_> =
                    dpb.references().map(|r| (r.poc, r.is_long_term)).collect();
                while available.len() > MAX_REFS || (available.len() > 1 && random.one_in(4)) {
                    available.swap_remove(random.below(available.len()));
                }
                // FFmpeg also finds pictures that only wait for output, unlike the specification.
                let mut all: Vec<i32> = pocs[index.saturating_sub(8)..index].to_vec();
                all.extend(dpb.references().map(|r| r.poc));
                for (reference, is_long_term) in available {
                    let is_used = !random.one_in(4);
                    let delta = reference - poc;
                    if !is_long_term && !random.one_in(6) {
                        let entry = ShortTermRef {
                            delta_poc: delta,
                            used_by_curr_pic: is_used,
                        };
                        let set = &mut header.short_term_ref_pic_set;
                        let list = if delta < 0 {
                            &mut set.negative
                        } else {
                            &mut set.positive
                        };
                        list.push(entry);
                        list.sort_by_key(|r| r.delta_poc.abs());
                        continue;
                    }
                    // The cycle cannot be negative, which rules out some later pictures.
                    let cycle = u32::try_from(poc / 16 - reference / 16).ok();
                    let lsb = reference % 16;
                    let is_ambiguous = all.iter().any(|&p| p != reference && p % 16 == lsb);
                    if is_ambiguous && cycle.is_none() {
                        continue;
                    }
                    header.long_term_ref_pics.push(SliceLongTermRef {
                        lt_idx_sps: None,
                        poc_lsb_lt: lsb as u16,
                        used_by_curr_pic_lt_flag: is_used,
                        delta_poc_msb_cycle_lt: cycle.filter(|_| is_ambiguous || random.one_in(2)),
                    });
                }
                // Cycles are transmitted relative to the entry before, so they must not decrease.
                let references = &mut header.long_term_ref_pics;
                references.sort_by_key(|r| r.delta_poc_msb_cycle_lt.unwrap_or(0));
                let mut sum = 0;
                for cycle in references
                    .iter_mut()
                    .filter_map(|r| r.delta_poc_msb_cycle_lt.as_mut())
                {
                    *cycle -= sum;
                    sum += *cycle;
                }

                if random.one_in(2) {
                    predicted_sets +=
                        usize::from(predict_set(&mut header.short_term_ref_pic_set, &sps));
                }
                let short_term = header.short_term_ref_pic_set.iter();
                let long_term = header.long_term_ref_pics.iter();
                let count = short_term.filter(|r| r.used_by_curr_pic).count()
                    + long_term.filter(|r| r.used_by_curr_pic_lt_flag).count();
                if count > 0 && !random.one_in(4) {
                    header.slice_type = random.below(2) as u8;
                    header.five_minus_max_num_merge_cand = 4;
                    header.num_ref_idx_active_override_flag = true;
                    let lists = if header.kind() == SliceKind::B { 2 } else { 1 };
                    for list in 0..lists {
                        let len = 1 + random.below(6);
                        header.num_ref_idx_active_minus1[list] = len as u8 - 1;
                        if count > 1 && random.one_in(2) {
                            let entries = (0..len).map(|_| random.below(count) as u8);
                            header.list_entry[list] = Some(entries.collect());
                        }
                    }
                }
            }
            let mut packet = if is_idr {
                parameter_sets.clone()
            } else {
                Vec::new()
            };
            let mut luma = 20 + random.below(200) as u8;
            packet.extend(if header.kind() == SliceKind::I {
                solid_picture(&header, &sps, &pps, luma)
            } else {
                copy_picture(&header, &sps, &pps)
            });

            let slice = slices(&mut parser, &packet).remove(0);
            header.collocated_from_l0_flag = slice.header.collocated_from_l0_flag;
            assert_eq!(slice.header, header, "{context}");
            assert_eq!(
                dpb.begin_picture(&slice, &mut output),
                Ok(Some(poc)),
                "{context}"
            );
            let [list0, list1] = dpb.ref_pic_lists(&slice).unwrap();
            if let Some(first) = list0.first() {
                let second = list1.first().unwrap_or(first);
                luma = first.picture.1.midpoint(second.picture.1)
                    + (first.picture.1 ^ second.picture.1) % 2;
                for reference in [first, second] {
                    uses[match reference.usage {
                        ReferenceUse::ShortTermBefore => 0,
                        ReferenceUse::ShortTermAfter => 1,
                        _ => 2,
                    }] += 1;
                }
            }
            dpb.end_picture((index as u64, luma), &mut output).unwrap();
            expected.insert(index as u64, luma);

            let (frames, log) = capture_log(|| decoder.decode(&packet, index as u64));
            let frames = frames.unwrap_or_else(|e| panic!("{context}: {e}, {log:?}"));
            decoded.extend(frames.iter().map(|f| (f.pts_us, f.frame.plane(0)[0])));
            for line in log {
                assert!(!line.contains("Could not find ref"), "{context}: {line}");
            }
        }
        let frames = decoder.flush().unwrap();
        decoded.extend(frames.iter().map(|f| (f.pts_us, f.frame.plane(0)[0])));
        for (pts_us, luma) in &decoded {
            assert_eq!(luma, &expected[pts_us], "stream {stream}, picture {pts_us}");
        }
        dpb.flush(&mut output);
        assert_eq!(output, decoded, "stream {stream}");
        assert_eq!(output.len(), pocs.len());
    }
    println!("references before, after, and long-term: {uses:?}, predicted sets: {predicted_sets}");
    assert!(uses.iter().all(|&count| count > 500));
    assert!(predicted_sets > 500);
}

/// Codes `set` relative to the set in `sps` if possible. Returns whether it was.
fn predict_set(set: &mut ShortTermRefPicSet, sps: &Sps) -> bool {
    let base = &sps.short_term_ref_pic_sets[0];
    let own = ShortTermRef::default();
    let flags: Vec<_> = base
        .iter()
        .chain([&own])
        .map(|r| {
            let found = set.iter().find(|t| t.delta_poc == r.delta_poc - 1);
            (found.is_some_and(|t| t.used_by_curr_pic), found.is_some())
        })
        .collect();
    if flags.iter().filter(|f| f.1).count() != set.iter().count() {
        return false;
    }
    set.prediction = Some(RefPicSetPrediction {
        delta_idx_minus1: 0,
        delta_rps_sign: true,
        abs_delta_rps_minus1: 0,
        flags,
    });
    true
}

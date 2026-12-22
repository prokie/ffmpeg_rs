//! AV1 headers with fields that encoders rarely use.

use std::sync::Arc;

use ffmpeg_rs::bitstream::ColourDescription;
use ffmpeg_rs::bitstream::av1::{
    ColorConfig, DecoderModelInfo, DeltaLfParams, DeltaQParams, Dpb, FilmGrainParams, Frame,
    FrameHeader, FrameIdLengths, FrameSize, FrameType, GlobalMotion, GlobalMotionType,
    LoopFilterParams, LoopRestorationParams, OperatingParameters, OperatingPoint, OrderHintInfo,
    PRIMARY_REF_NONE, Parser, QuantizationParams, SegmentationParams, SequenceHeader,
    ShowExistingFrame, TileInfo, TimingInfo, Unit, obus,
};
use ffmpeg_rs::{EncodedPacket, Error, MAX_DIMENSION};

use crate::av1::{Rewriter, assert_syntax_matches_ffmpeg};
use crate::common::corrupt;

type Headers = (Arc<SequenceHeader>, Vec<FrameHeader>);

/// 12-bit 4:2:2 with temporal layers, decoder model, and frame ids. The second frame copies most
/// state from the keyframe.
fn layered_headers() -> Headers {
    let operating_point = |idc| OperatingPoint {
        operating_point_idc: idc,
        seq_level_idx: 13,
        seq_tier: true,
        parameters: Some(OperatingParameters {
            decoder_buffer_delay: 1000,
            encoder_buffer_delay: 7,
            low_delay_mode_flag: true,
        }),
        initial_display_delay_minus_1: Some(5),
    };
    let sequence = SequenceHeader {
        seq_profile: 2,
        timing_info: Some(TimingInfo {
            num_units_in_display_tick: 1001,
            time_scale: 60_000,
            num_ticks_per_picture_minus_1: None,
            decoder_model_info: Some(DecoderModelInfo {
                buffer_delay_length_minus_1: 11,
                num_units_in_decoding_tick: 99,
                buffer_removal_time_length_minus_1: 14,
                frame_presentation_time_length_minus_1: 20,
            }),
        }),
        initial_display_delay_present_flag: true,
        // Two temporal layers.
        operating_points: vec![operating_point(0x103), operating_point(0x101)],
        frame_id_lengths: Some(FrameIdLengths {
            delta_frame_id_length_minus_2: 3,
            additional_frame_id_length_minus_1: 6,
        }),
        order_hint_info: Some(OrderHintInfo {
            enable_jnt_comp: true,
            enable_ref_frame_mvs: true,
            order_hint_bits_minus_1: 5,
        }),
        seq_force_screen_content_tools: Some(true),
        seq_force_integer_mv: Some(false),
        enable_warped_motion: true,
        enable_superres: true,
        enable_restoration: true,
        color_config: ColorConfig {
            high_bitdepth: true,
            twelve_bit: true,
            subsampling_y: false,
            color_range: true,
            separate_uv_delta_q: true,
            ..ColorConfig::default()
        },
        film_grain_params_present: true,
        ..SequenceHeader::new(13, 5000, 2600).unwrap()
    };

    let mut segmentation_params = SegmentationParams {
        segmentation_enabled: true,
        ..SegmentationParams::default()
    };
    segmentation_params.features[0] = [
        Some(-255),
        Some(63),
        None,
        Some(-1),
        Some(0),
        Some(7),
        Some(0),
        Some(0),
    ];
    segmentation_params.features[7][0] = Some(100);
    let film_grain = FilmGrainParams {
        grain_seed: 0xabcd,
        points_y: vec![[0, 1], [2, 200], [255, 3]],
        points_cb: vec![[9, 9]],
        points_cr: vec![[1, 2], [3, 4]],
        grain_scaling_minus_8: 3,
        ar_coeff_lag: 2,
        ar_coeffs_y_plus_128: (100..112).collect(),
        ar_coeffs_cb_plus_128: (0..13).collect(),
        ar_coeffs_cr_plus_128: (200..213).collect(),
        ar_coeff_shift_minus_6: 1,
        grain_scale_shift: 2,
        cb_mult: 1,
        cb_luma_mult: 2,
        cb_offset: 500,
        cr_mult: 3,
        cr_luma_mult: 4,
        cr_offset: 256,
        overlap_flag: true,
        ..FilmGrainParams::default()
    };
    let key = FrameHeader {
        show_frame: true,
        frame_presentation_time: 123_456,
        current_frame_id: 4090,
        order_hint: 60,
        buffer_removal_time: Some(vec![333, 444]),
        frame_size_override_flag: true,
        size: FrameSize {
            upscaled_width: 4801,
            frame_height: 2599,
            coded_denom: Some(3),
            render_and_frame_size_different: true,
            render_width: 65_536,
            render_height: 1,
            ..FrameSize::default()
        },
        // The coded width is 3201, which is 51 superblocks.
        tile_info: TileInfo {
            uniform_tile_spacing_flag: false,
            widths_in_sbs: vec![1, 20, 13, 17],
            heights_in_sbs: vec![7, 13, 21],
            context_update_tile_id: 11,
            tile_size_bytes_minus_1: 2,
            ..TileInfo::default()
        },
        quantization_params: QuantizationParams {
            base_q_idx: 77,
            delta_q_y_dc: -64,
            diff_uv_delta: true,
            delta_q_u_dc: 1,
            delta_q_u_ac: 0,
            delta_q_v_dc: 63,
            delta_q_v_ac: -3,
            using_qmatrix: true,
            qm_y: 1,
            qm_u: 15,
            qm_v: 9,
        },
        segmentation_params,
        delta_q_params: Some(DeltaQParams {
            delta_q_res: 2,
            delta_lf: Some(DeltaLfParams {
                delta_lf_res: 1,
                delta_lf_multi: true,
            }),
        }),
        loop_filter_params: LoopFilterParams {
            loop_filter_level: [63, 0, 5, 6],
            loop_filter_sharpness: 7,
            loop_filter_delta_enabled: true,
            loop_filter_delta_update: true,
            update_ref_delta: 0b1000_0010,
            loop_filter_ref_deltas: [1, -63, 0, 0, -1, 0, -1, 40],
            update_mode_delta: 0b10,
            loop_filter_mode_deltas: [0, -5],
        },
        lr_params: LoopRestorationParams {
            lr_type: [1, 3, 0],
            lr_unit_shift: 2,
            lr_uv_shift: false,
        },
        film_grain_params: Some(film_grain),
        ..FrameHeader::default()
    };

    let inter = FrameHeader {
        temporal_id: 1,
        frame_type: FrameType::Inter,
        show_frame: false,
        showable_frame: true,
        current_frame_id: 4095,
        order_hint: 62,
        primary_ref_frame: 2,
        refresh_frame_flags: 0b0101_0000,
        frame_refs_short_signaling: true,
        size: FrameSize {
            found_ref: Some(4),
            ..key.size
        },
        interpolation_filter: 4,
        is_motion_mode_switchable: true,
        use_ref_frame_mvs: true,
        segmentation_params: SegmentationParams {
            segmentation_update_map: true,
            segmentation_temporal_update: true,
            ..segmentation_params
        },
        loop_filter_params: LoopFilterParams {
            update_ref_delta: 1,
            loop_filter_ref_deltas: [-7, -63, 0, 0, -1, 0, -1, 40],
            update_mode_delta: 0,
            ..key.loop_filter_params
        },
        tx_mode_select: true,
        reference_select: true,
        allow_warped_motion: true,
        global_motion_params: [
            (
                GlobalMotionType::Translation,
                [-1 << 15, 3 << 14, 65_536, 0, 0, 65_536],
            ),
            (
                GlobalMotionType::RotZoom,
                [1024, -2048, 65_000, 600, -600, 65_000],
            ),
            (
                GlobalMotionType::Affine,
                [4096 << 10, -4096 << 10, 73_728, -8192, 8192, 57_344],
            ),
        ]
        .map(|(kind, params)| GlobalMotion { kind, params })
        .into_iter()
        .chain([GlobalMotion::default(); 4])
        .collect::<Vec<_>>()
        .try_into()
        .unwrap(),
        film_grain_params: Some(FilmGrainParams {
            grain_seed: 5,
            film_grain_params_ref_idx: Some(0),
            ..key.film_grain_params.clone().unwrap()
        }),
        ..key.clone()
    };
    let resilient = FrameHeader {
        frame_type: FrameType::Switch,
        temporal_id: 0,
        show_frame: true,
        // The numbers wrap around.
        current_frame_id: 5,
        order_hint: 1,
        ref_order_hint: [60, 60, 60, 60, 62, 60, 62, 60],
        ref_frame_idx: [0, 1, 2, 3, 4, 5, 6],
        frame_refs_short_signaling: false,
        film_grain_params: None,
        ..inter.clone()
    };
    let show_existing = FrameHeader {
        show_existing_frame: Some(ShowExistingFrame {
            frame_to_show_map_idx: 6,
            display_frame_id: 4095,
        }),
        frame_presentation_time: 77,
        ..FrameHeader::default()
    };
    (
        Arc::new(sequence),
        vec![key, inter, show_existing, resilient],
    )
}

/// 8-bit 4:2:0 without order hints and with tools for screen content. Starts with a hidden keyframe.
fn screen_content_headers() -> Headers {
    let sequence = SequenceHeader {
        use_128x128_superblock: true,
        enable_filter_intra: true,
        enable_intra_edge_filter: true,
        enable_interintra_compound: true,
        enable_masked_compound: true,
        enable_dual_filter: true,
        enable_cdef: false,
        enable_restoration: true,
        timing_info: Some(TimingInfo {
            num_units_in_display_tick: 1,
            time_scale: 60,
            num_ticks_per_picture_minus_1: Some(5),
            decoder_model_info: None,
        }),
        order_hint_info: None,
        color_config: ColorConfig {
            chroma_sample_position: 2,
            ..ColorConfig::default()
        },
        film_grain_params_present: true,
        ..SequenceHeader::new(5, 640, 360).unwrap()
    };
    let film_grain = FilmGrainParams {
        points_y: vec![[128, 0]],
        chroma_scaling_from_luma: true,
        ar_coeffs_cb_plus_128: vec![0],
        ar_coeffs_cr_plus_128: vec![255],
        clip_to_restricted_range: true,
        ..FilmGrainParams::default()
    };
    let hidden_key = FrameHeader {
        showable_frame: true,
        error_resilient_mode: true,
        disable_cdf_update: true,
        allow_screen_content_tools: true,
        force_integer_mv: true,
        refresh_frame_flags: 1,
        allow_intrabc: true,
        quantization_params: QuantizationParams {
            delta_q_y_dc: 3,
            ..QuantizationParams::default()
        },
        film_grain_params: Some(film_grain.clone()),
        ..FrameHeader::default()
    };
    // Stores the keyframe in all slots.
    let shown_key = FrameHeader {
        show_existing_frame: Some(ShowExistingFrame::default()),
        ..FrameHeader::default()
    };
    let mut segmentation_params = SegmentationParams {
        segmentation_enabled: true,
        segmentation_update_map: true,
        segmentation_update_data: true,
        ..SegmentationParams::default()
    };
    segmentation_params.features[3][0] = Some(12);
    let inter = FrameHeader {
        frame_type: FrameType::Inter,
        show_frame: true,
        allow_screen_content_tools: true,
        frame_size_override_flag: true,
        size: FrameSize {
            upscaled_width: 638,
            frame_height: 358,
            ..FrameSize::default()
        },
        refresh_frame_flags: 0b10,
        ref_frame_idx: [7, 6, 5, 4, 3, 2, 1],
        allow_high_precision_mv: true,
        interpolation_filter: 2,
        disable_frame_end_update_cdf: true,
        quantization_params: QuantizationParams {
            base_q_idx: 1,
            ..QuantizationParams::default()
        },
        segmentation_params,
        loop_filter_params: LoopFilterParams {
            loop_filter_level: [0, 1, 0, 0],
            loop_filter_delta_enabled: true,
            loop_filter_delta_update: true,
            update_ref_delta: 0xff,
            loop_filter_ref_deltas: [0; 8],
            update_mode_delta: 0b11,
            ..LoopFilterParams::default()
        },
        reduced_tx_set: true,
        film_grain_params: Some(FilmGrainParams {
            points_y: Vec::new(),
            ..film_grain
        }),
        ..FrameHeader::default()
    };
    let intra_only = FrameHeader {
        frame_type: FrameType::IntraOnly,
        show_frame: true,
        disable_cdf_update: true,
        tile_info: TileInfo {
            tile_cols_log2: 2,
            tile_rows_log2: 1,
            context_update_tile_id: 5,
            tile_size_bytes_minus_1: 3,
            ..TileInfo::default()
        },
        quantization_params: QuantizationParams {
            base_q_idx: 255,
            ..QuantizationParams::default()
        },
        lr_params: LoopRestorationParams {
            lr_type: [2, 0, 1],
            lr_unit_shift: 1,
            lr_uv_shift: true,
        },
        ..FrameHeader::default()
    };
    let lossless = FrameHeader {
        frame_type: FrameType::Inter,
        show_frame: true,
        error_resilient_mode: true,
        ref_frame_idx: [1; 7],
        reference_select: true,
        ..FrameHeader::default()
    };
    let headers = vec![hidden_key, shown_key, inter, intra_only, lossless];
    (Arc::new(sequence), headers)
}

/// 10-bit still picture without color.
fn still_picture_headers() -> Headers {
    let sequence = SequenceHeader {
        still_picture: true,
        reduced_still_picture_header: true,
        order_hint_info: None,
        color_config: ColorConfig {
            high_bitdepth: true,
            mono_chrome: true,
            ..ColorConfig::default()
        },
        film_grain_params_present: true,
        ..SequenceHeader::new(31, MAX_DIMENSION, 2).unwrap()
    };
    let key = FrameHeader {
        film_grain_params: Some(FilmGrainParams {
            points_y: (0..14).map(|i| [i * 18, i]).collect(),
            ar_coeff_lag: 3,
            ar_coeffs_y_plus_128: (0..24).collect(),
            ..FilmGrainParams::default()
        }),
        ..FrameHeader::default()
    };
    (Arc::new(sequence), vec![key])
}

/// RGB with film grain in one plane.
fn rgb_headers() -> Headers {
    let sequence = SequenceHeader {
        seq_profile: 1,
        still_picture: true,
        color_config: ColorConfig {
            color_description: Some(ColourDescription {
                colour_primaries: 1,
                transfer_characteristics: 13,
                matrix_coefficients: 0,
            }),
            color_range: true,
            subsampling_x: false,
            subsampling_y: false,
            separate_uv_delta_q: true,
            ..ColorConfig::default()
        },
        film_grain_params_present: true,
        ..SequenceHeader::new(8, 2, 2160).unwrap()
    };
    let key = FrameHeader {
        show_frame: true,
        quantization_params: QuantizationParams {
            base_q_idx: 128,
            using_qmatrix: true,
            ..QuantizationParams::default()
        },
        delta_q_params: Some(DeltaQParams::default()),
        film_grain_params: Some(FilmGrainParams {
            points_cb: vec![[0, 0], [1, 255]],
            ..FilmGrainParams::default()
        }),
        ..FrameHeader::default()
    };
    (Arc::new(sequence), vec![key])
}

/// Writes frames with the given headers and meaningless tiles.
fn write_frames((sequence, headers): &Headers) -> Vec<EncodedPacket> {
    let mut data = Vec::new();
    sequence.write(&mut data).unwrap();
    let mut references = Dpb::new();
    let mut packets = Vec::new();
    for header in headers {
        let packed = header.write(sequence, &references).unwrap();
        data.extend(packed.data);
        let header = &packed.frame.header;
        if references.begin_picture(header, &mut Vec::new()).unwrap() {
            let tiles = vec![&[0xaa; 20][..]; header.tile_info.tile_count()];
            packed.frame.write_tile_group(&tiles, &mut data).unwrap();
            references
                .end_picture(packed.frame, &mut Vec::new())
                .unwrap();
        }
        packets.push(EncodedPacket {
            data: std::mem::take(&mut data),
            pts_us: 0,
            is_keyframe: packets.is_empty(),
        });
    }
    packets
}

/// Compares the headers with FFmpeg, parses and rewrites them, and returns the parsed ones.
fn check_headers(headers: &Headers) -> Vec<Arc<Frame>> {
    let packets = write_frames(headers);
    assert_syntax_matches_ffmpeg(&packets);
    let mut rewriter = Rewriter::default();
    let mut parser = Parser::new();
    let mut frames = Vec::new();
    for packet in &packets {
        let mut rewritten = Vec::new();
        for obu in obus(&packet.data).map(Result::unwrap) {
            rewriter.rewrite(obu, &mut rewritten);
            match parser.parse(obu).unwrap() {
                Unit::Sequence(sequence) => assert_eq!(sequence, headers.0),
                Unit::Frame(frame, _) => frames.push(frame),
                _ => {}
            }
        }
        assert_eq!(rewritten, packet.data);
    }
    assert_eq!(frames.len(), headers.1.len());
    frames
}

#[test]
fn unusual_headers_match_ffmpeg_trace() {
    let frames = check_headers(&screen_content_headers());
    let [key, shown_key, inter, intra_only, lossless] = [0, 1, 2, 3, 4].map(|i| &frames[i].header);
    assert_eq!(
        (key.refresh_frame_flags, shown_key.refresh_frame_flags),
        (1, 0xff)
    );
    assert_eq!(shown_key.film_grain_params, key.film_grain_params);
    assert!(key.allow_intrabc && key.disable_frame_end_update_cdf);
    assert_eq!(inter.ref_frame_idx, [7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(inter.loop_filter_params.loop_filter_ref_deltas, [0; 8]);
    assert_eq!(intra_only.tile_info.widths_in_sbs, [2, 2, 1]);
    assert_eq!(intra_only.tile_info.heights_in_sbs, [2, 1]);
    assert!(lossless.coded_lossless() && !inter.coded_lossless());

    let frames = check_headers(&still_picture_headers());
    assert!(frames[0].header.show_frame);
    // Tiles are at most 4096 pixels wide.
    assert_eq!(frames[0].header.tile_info.widths_in_sbs, [64; 4]);
    check_headers(&rgb_headers());
}

/// Checks that frames after a new sequence header are rejected if the keyframe that it belongs to is
/// missing.
#[test]
fn new_parameters_require_keyframe() {
    let mut sequence = SequenceHeader::new(8, 320, 180).unwrap();
    sequence.timing_info = Some(TimingInfo {
        num_units_in_display_tick: 1,
        time_scale: 60,
        num_ticks_per_picture_minus_1: Some(0),
        decoder_model_info: Some(DecoderModelInfo {
            buffer_delay_length_minus_1: 4,
            num_units_in_decoding_tick: 1,
            buffer_removal_time_length_minus_1: 4,
            frame_presentation_time_length_minus_1: 4,
        }),
    });
    sequence.operating_points[0].parameters = Some(OperatingParameters::default());
    let key = FrameHeader {
        show_frame: true,
        ..FrameHeader::default()
    };
    let inter = FrameHeader {
        frame_type: FrameType::Inter,
        order_hint: 1,
        ..key.clone()
    };
    let headers = vec![key, inter];
    let larger = SequenceHeader::new(8, 640, 360).unwrap();
    let [packets, larger] = [sequence.clone(), larger]
        .map(|sequence| write_frames(&(Arc::new(sequence), headers.clone())));
    let sequence_obu =
        |packet: &EncodedPacket| obus(&packet.data).next().unwrap().unwrap().to_vec();

    let mut parser = Parser::new();
    let mut parse =
        |data: &[u8]| obus(data).try_for_each(|obu| parser.parse(obu.unwrap()).map(drop));
    parse(&packets[0].data).unwrap();
    // The sequence header can be repeated at any time, also with other operating parameters.
    let parameters = sequence.operating_points[0].parameters.as_mut().unwrap();
    parameters.decoder_buffer_delay = 9;
    let mut repeated = Vec::new();
    sequence.write(&mut repeated).unwrap();
    assert_ne!(repeated, sequence_obu(&packets[0]));
    parse(&repeated).unwrap();
    parse(&packets[1].data).unwrap();
    parse(&sequence_obu(&larger[0])).unwrap();
    assert_eq!(parse(&larger[1].data), Err(Error::MissingReference));
    parse(&larger[0].data).unwrap();
    parse(&larger[1].data).unwrap();
}

#[test]
fn corrupted_headers_do_not_panic() {
    for headers in [
        layered_headers(),
        screen_content_headers(),
        still_picture_headers(),
        rgb_headers(),
    ] {
        let mut parser = Parser::new();
        corrupt(&write_frames(&headers), |data| {
            for obu in obus(data).map_while(Result::ok) {
                let _ = parser.parse(obu);
            }
        });
    }
}

#[test]
fn headers_of_layers_match_ffmpeg_trace() {
    let headers = layered_headers();
    let frames = check_headers(&headers);
    let headers = headers.1;
    let [key, inter, shown, resilient] = [0, 1, 2, 3].map(|i| &frames[i].header);
    // Fields that are inferred, or not transmitted for this sequence.
    assert_eq!(
        *key,
        FrameHeader {
            error_resilient_mode: true,
            allow_screen_content_tools: true,
            primary_ref_frame: PRIMARY_REF_NONE,
            refresh_frame_flags: 0xff,
            size: FrameSize {
                frame_width: 3201,
                ..headers[0].size
            },
            tile_info: TileInfo {
                tile_cols_log2: 2,
                tile_rows_log2: 2,
                ..headers[0].tile_info.clone()
            },
            segmentation_params: SegmentationParams {
                segmentation_update_map: true,
                segmentation_update_data: true,
                ..headers[0].segmentation_params
            },
            ..headers[0].clone()
        }
    );
    assert_eq!(inter.segmentation_params, headers[1].segmentation_params);
    assert_eq!(inter.loop_filter_params, headers[1].loop_filter_params);
    assert_eq!(inter.global_motion_params, headers[1].global_motion_params);
    assert_eq!(inter.film_grain_params, headers[1].film_grain_params);
    assert_eq!(inter.size.render_width, 65_536);
    assert_eq!(shown.film_grain_params, inter.film_grain_params);
    assert_eq!(
        (shown.frame_presentation_time, shown.refresh_frame_flags),
        (77, 0)
    );
    assert_eq!(resilient.order_hints, [60, 60, 60, 60, 62, 60, 62]);
    assert_eq!(resilient.primary_ref_frame, PRIMARY_REF_NONE);
}

/// Checks that hardware encoders find the fields that they change at the returned positions.
#[test]
fn field_positions_are_correct() {
    let (sequence, headers) = layered_headers();
    let packed = headers[0].write(&sequence, &Dpb::new()).unwrap();
    let read = |position: usize, bits: usize| {
        (position..position + bits).fold(0, |value, i| {
            value << 1 | u32::from(packed.data[i / 8] >> (7 - i % 8) & 1)
        })
    };
    let positions = packed.positions;
    assert_eq!(read(positions.base_q_idx, 8), 77);
    assert_eq!(read(positions.segmentation_params, 2), 0b11);
    assert_eq!(read(positions.loop_filter_params, 12), 63 << 6);
    // Damping, number of strengths, and one set of strengths.
    assert_eq!(
        positions.cdef_params_end - positions.cdef_params,
        2 + 2 + 12
    );
    assert_eq!(read(packed.bit_length, 1), 1, "trailing bit");
    let size = &packed.data[packed.obu_size_position..][..4];
    let size = (0..4).fold(0, |sum, i| sum | usize::from(size[i] & 0x7f) << (7 * i));
    assert_eq!(size, packed.data.len() - packed.obu_size_position - 4);
}

#[test]
fn invalid_headers_are_rejected() {
    let sequence = Arc::new(SequenceHeader::new(8, 320, 180).unwrap());
    assert!(SequenceHeader::new(8, 321, 180).is_err());
    assert!(SequenceHeader::new(8, 0, 180).is_err());
    let references = Dpb::new();
    let inter = FrameHeader {
        frame_type: FrameType::Inter,
        ..FrameHeader::default()
    };
    assert_eq!(
        inter.write(&sequence, &references).err(),
        Some(Error::MissingReference)
    );
    let mut key = FrameHeader {
        frame_size_override_flag: true,
        ..FrameHeader::default()
    };
    (key.size.upscaled_width, key.size.frame_height) = (322, 180);
    let error = Error::InvalidSyntax {
        element: "frame_width_minus_1",
        value: 321,
    };
    assert_eq!(key.write(&sequence, &references).err(), Some(error));

    let mut parser = Parser::new();
    let key = FrameHeader {
        show_frame: true,
        ..FrameHeader::default()
    };
    let packed = key.write(&sequence, &references).unwrap();
    assert!(matches!(
        parser.parse(&packed.data),
        Err(Error::MissingParameterSet { .. })
    ));
}

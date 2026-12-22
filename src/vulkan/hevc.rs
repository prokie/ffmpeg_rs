//! HEVC parameter sets in the form that Vulkan expects.

use std::ptr;

use super::ffi::*;
use crate::bitstream::hevc::{
    Pps, ProfileTierLevel, ResolvedScalingLists, ShortTermRef, ShortTermRefPicSet, Sps,
    SubLayerOrdering, TimingInfo, fill_tile_sizes,
};

/// Values of `general_level_idc` in the order of `StdVideoH265LevelIdc`.
const LEVELS: [u8; 13] = [30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186];

/// The parameter sets that belong to a picture.
pub(super) struct ParameterSets<'a> {
    pub(super) vps: &'a StdVideoH265VideoParameterSet,
    pub(super) sps: &'a StdVideoH265SequenceParameterSet,
    pub(super) pps: &'a StdVideoH265PictureParameterSet,
}

/// Calls `access` with the parameter sets, whose pointers are valid until it returns. The VPS
/// contains nothing that is not in the SPS.
pub(super) fn with_parameter_sets<R>(
    sps: &Sps,
    pps: &Pps,
    access: impl FnOnce(&ParameterSets<'_>) -> R,
) -> R {
    let profile = profile_tier_level(&sps.profile_tier_level);
    let ordering = ordering(&sps.sub_layer_ordering);
    let timing = sps.vui.as_ref().and_then(|vui| vui.timing_info);
    let vps = StdVideoH265VideoParameterSet {
        flags: StdVideoH265VpsFlags {
            vps_temporal_id_nesting_flag: sps.sps_temporal_id_nesting_flag.into(),
            vps_sub_layer_ordering_info_present_flag: sps
                .sub_layer_ordering
                .sub_layer_ordering_info_present_flag
                .into(),
            ..Default::default()
        }
        .pack(),
        vps_video_parameter_set_id: sps.sps_video_parameter_set_id,
        vps_max_sub_layers_minus1: sps.sps_max_sub_layers_minus1,
        pDecPicBufMgr: &ordering,
        pProfileTierLevel: &profile,
        ..Default::default()
    };

    // Lists can be the default ones or refer to other lists. The PPS gets the final ones.
    let lists = ResolvedScalingLists::new(sps, pps).map(|lists| StdVideoH265ScalingLists {
        ScalingList4x4: lists.lists_4x4,
        ScalingList8x8: lists.lists_8x8,
        ScalingList16x16: lists.lists_16x16,
        ScalingList32x32: lists.lists_32x32,
        ScalingListDCCoef16x16: lists.dc_16x16,
        ScalingListDCCoef32x32: lists.dc_32x32,
    });
    let lists = lists.as_ref().map_or(ptr::null(), ptr::from_ref);
    let short_term: Vec<_> = sps
        .short_term_ref_pic_sets
        .iter()
        .map(reference_set)
        .collect();
    let mut long_term = StdVideoH265LongTermRefPicsSps::default();
    for (i, picture) in sps.long_term_ref_pics.iter().enumerate().take(32) {
        long_term.used_by_curr_pic_lt_sps_flag |=
            u32::from(picture.used_by_curr_pic_lt_sps_flag) << i;
        long_term.lt_ref_pic_poc_lsb_sps[i] = picture.lt_ref_pic_poc_lsb_sps.into();
    }
    let vui = sps.vui.as_ref().map(|_| vui(sps, timing));
    let window = sps.conformance_window.unwrap_or_default();
    let pcm = sps.pcm.as_ref();
    let std_sps = StdVideoH265SequenceParameterSet {
        flags: StdVideoH265SpsFlags {
            sps_temporal_id_nesting_flag: sps.sps_temporal_id_nesting_flag.into(),
            separate_colour_plane_flag: sps.separate_colour_plane_flag.into(),
            conformance_window_flag: sps.conformance_window.is_some().into(),
            sps_sub_layer_ordering_info_present_flag: sps
                .sub_layer_ordering
                .sub_layer_ordering_info_present_flag
                .into(),
            scaling_list_enabled_flag: sps.scaling_list_enabled_flag.into(),
            sps_scaling_list_data_present_flag: 0,
            amp_enabled_flag: sps.amp_enabled_flag.into(),
            sample_adaptive_offset_enabled_flag: sps.sample_adaptive_offset_enabled_flag.into(),
            pcm_enabled_flag: pcm.is_some().into(),
            pcm_loop_filter_disabled_flag: pcm
                .is_some_and(|p| p.pcm_loop_filter_disabled_flag)
                .into(),
            long_term_ref_pics_present_flag: sps.long_term_ref_pics_present_flag.into(),
            sps_temporal_mvp_enabled_flag: sps.sps_temporal_mvp_enabled_flag.into(),
            strong_intra_smoothing_enabled_flag: sps.strong_intra_smoothing_enabled_flag.into(),
            vui_parameters_present_flag: vui.is_some().into(),
            ..Default::default()
        }
        .pack(),
        chroma_format_idc: sps.chroma_format_idc.into(),
        pic_width_in_luma_samples: sps.pic_width_in_luma_samples.into(),
        pic_height_in_luma_samples: sps.pic_height_in_luma_samples.into(),
        sps_video_parameter_set_id: sps.sps_video_parameter_set_id,
        sps_max_sub_layers_minus1: sps.sps_max_sub_layers_minus1,
        sps_seq_parameter_set_id: sps.sps_seq_parameter_set_id,
        bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
        log2_min_luma_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_luma_transform_block_size: sps
            .log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
        num_short_term_ref_pic_sets: short_term.len() as u8,
        num_long_term_ref_pics_sps: sps.long_term_ref_pics.len() as u8,
        pcm_sample_bit_depth_luma_minus1: pcm.map_or(0, |p| p.pcm_sample_bit_depth_luma_minus1),
        pcm_sample_bit_depth_chroma_minus1: pcm.map_or(0, |p| p.pcm_sample_bit_depth_chroma_minus1),
        log2_min_pcm_luma_coding_block_size_minus3: pcm
            .map_or(0, |p| p.log2_min_pcm_luma_coding_block_size_minus3),
        log2_diff_max_min_pcm_luma_coding_block_size: pcm
            .map_or(0, |p| p.log2_diff_max_min_pcm_luma_coding_block_size),
        conf_win_left_offset: window.left.into(),
        conf_win_right_offset: window.right.into(),
        conf_win_top_offset: window.top.into(),
        conf_win_bottom_offset: window.bottom.into(),
        pProfileTierLevel: &profile,
        pDecPicBufMgr: &ordering,
        pShortTermRefPicSet: short_term.as_ptr(),
        pLongTermRefPicsSps: &long_term,
        pSequenceParameterSetVui: vui.as_ref().map_or(ptr::null(), ptr::from_ref),
        ..Default::default()
    };
    let mut std_pps = picture_parameter_set(sps, pps);
    std_pps.pScalingLists = lists;
    let has_lists = StdVideoH265PpsFlags {
        pps_scaling_list_data_present_flag: (!lists.is_null()).into(),
        ..Default::default()
    };
    std_pps.flags |= has_lists.pack();
    access(&ParameterSets {
        vps: &vps,
        sps: &std_sps,
        pps: &std_pps,
    })
}

fn profile_tier_level(profile: &ProfileTierLevel) -> StdVideoH265ProfileTierLevel {
    let general = &profile.general;
    // The first of the constraint flags is the highest of 48 bits.
    let has_constraint = |i: u32| (general.constraint_flags >> (47 - i) & 1) as u32;
    let level = LEVELS
        .iter()
        .position(|&level| level >= profile.general_level_idc);
    StdVideoH265ProfileTierLevel {
        flags: StdVideoH265ProfileTierLevelFlags {
            general_tier_flag: general.tier_flag.into(),
            general_progressive_source_flag: has_constraint(0),
            general_interlaced_source_flag: has_constraint(1),
            general_non_packed_constraint_flag: has_constraint(2),
            general_frame_only_constraint_flag: has_constraint(3),
        }
        .pack(),
        general_profile_idc: general.profile_idc.into(),
        general_level_idc: level.unwrap_or(LEVELS.len() - 1) as u32,
    }
}

fn ordering(ordering: &SubLayerOrdering) -> StdVideoH265DecPicBufMgr {
    let mut out = StdVideoH265DecPicBufMgr::default();
    // If only the values of the highest layer are present, they apply to all layers.
    for i in 0..7 {
        let entry = ordering.entries.get(i).copied();
        let entry = entry.unwrap_or_else(|| ordering.highest());
        out.max_latency_increase_plus1[i] = entry.max_latency_increase_plus1;
        out.max_dec_pic_buffering_minus1[i] = entry.max_dec_pic_buffering_minus1;
        out.max_num_reorder_pics[i] = entry.max_num_reorder_pics;
    }
    out
}

/// Converts a set without the prediction from other sets that it may have been coded with.
pub(super) fn reference_set(set: &ShortTermRefPicSet) -> StdVideoH265ShortTermRefPicSet {
    let mut out = StdVideoH265ShortTermRefPicSet {
        num_negative_pics: set.negative.len() as u8,
        num_positive_pics: set.positive.len() as u8,
        ..Default::default()
    };
    let fill = |pictures: &[ShortTermRef], deltas: &mut [u16; 16], used: &mut u16| {
        let mut previous = 0;
        for (i, picture) in pictures.iter().enumerate().take(16) {
            deltas[i] = (picture.delta_poc - previous)
                .unsigned_abs()
                .saturating_sub(1) as u16;
            *used |= u16::from(picture.used_by_curr_pic) << i;
            previous = picture.delta_poc;
        }
    };
    fill(
        &set.negative,
        &mut out.delta_poc_s0_minus1,
        &mut out.used_by_curr_pic_s0_flag,
    );
    fill(
        &set.positive,
        &mut out.delta_poc_s1_minus1,
        &mut out.used_by_curr_pic_s1_flag,
    );
    out
}

/// Returns the VUI parameters except those for buffering models, which decoding doesn't need.
fn vui(sps: &Sps, timing: Option<TimingInfo>) -> StdVideoH265SequenceParameterSetVui {
    let vui = sps.vui.clone().unwrap_or_default();
    let signal = vui.video_signal_type;
    let colour = signal.and_then(|signal| signal.colour_description);
    let chroma = vui.chroma_loc_info;
    let ticks = timing.and_then(|timing| timing.num_ticks_poc_diff_one_minus1);
    let window = vui.default_display_window.unwrap_or_default();
    let restriction = vui.bitstream_restriction.as_ref();
    StdVideoH265SequenceParameterSetVui {
        flags: StdVideoH265SpsVuiFlags {
            aspect_ratio_info_present_flag: vui.aspect_ratio_idc.is_some().into(),
            overscan_info_present_flag: vui.overscan_appropriate.is_some().into(),
            overscan_appropriate_flag: vui.overscan_appropriate.unwrap_or(false).into(),
            video_signal_type_present_flag: signal.is_some().into(),
            video_full_range_flag: signal.is_some_and(|s| s.video_full_range_flag).into(),
            colour_description_present_flag: colour.is_some().into(),
            chroma_loc_info_present_flag: chroma.is_some().into(),
            neutral_chroma_indication_flag: vui.neutral_chroma_indication_flag.into(),
            field_seq_flag: vui.field_seq_flag.into(),
            frame_field_info_present_flag: vui.frame_field_info_present_flag.into(),
            default_display_window_flag: vui.default_display_window.is_some().into(),
            vui_timing_info_present_flag: timing.is_some().into(),
            vui_poc_proportional_to_timing_flag: ticks.is_some().into(),
            vui_hrd_parameters_present_flag: 0,
            bitstream_restriction_flag: restriction.is_some().into(),
            tiles_fixed_structure_flag: restriction
                .is_some_and(|r| r.tiles_fixed_structure_flag)
                .into(),
            motion_vectors_over_pic_boundaries_flag: restriction
                .is_some_and(|r| r.motion_vectors_over_pic_boundaries_flag)
                .into(),
            restricted_ref_pic_lists_flag: restriction
                .is_some_and(|r| r.restricted_ref_pic_lists_flag)
                .into(),
        }
        .pack(),
        aspect_ratio_idc: vui.aspect_ratio_idc.unwrap_or(0).into(),
        sar_width: vui.sar_width,
        sar_height: vui.sar_height,
        video_format: signal.map_or(5, |s| s.video_format),
        colour_primaries: colour.map_or(2, |c| c.colour_primaries),
        transfer_characteristics: colour.map_or(2, |c| c.transfer_characteristics),
        matrix_coeffs: colour.map_or(2, |c| c.matrix_coefficients),
        chroma_sample_loc_type_top_field: chroma.map_or(0, |c| c.chroma_sample_loc_type_top_field),
        chroma_sample_loc_type_bottom_field: chroma
            .map_or(0, |c| c.chroma_sample_loc_type_bottom_field),
        def_disp_win_left_offset: window.left,
        def_disp_win_right_offset: window.right,
        def_disp_win_top_offset: window.top,
        def_disp_win_bottom_offset: window.bottom,
        vui_num_units_in_tick: timing.map_or(0, |t| t.num_units_in_tick),
        vui_time_scale: timing.map_or(0, |t| t.time_scale),
        vui_num_ticks_poc_diff_one_minus1: ticks.unwrap_or(0),
        min_spatial_segmentation_idc: restriction.map_or(0, |r| r.min_spatial_segmentation_idc),
        max_bytes_per_pic_denom: restriction.map_or(0, |r| r.max_bytes_per_pic_denom),
        max_bits_per_min_cu_denom: restriction.map_or(0, |r| r.max_bits_per_min_cu_denom),
        log2_max_mv_length_horizontal: restriction.map_or(0, |r| r.log2_max_mv_length_horizontal),
        log2_max_mv_length_vertical: restriction.map_or(0, |r| r.log2_max_mv_length_vertical),
        ..Default::default()
    }
}

/// Converts everything except the scaling lists.
fn picture_parameter_set(sps: &Sps, pps: &Pps) -> StdVideoH265PictureParameterSet {
    let tiles = pps.tiles.as_ref();
    let deblocking = pps.deblocking_filter_control.as_ref();
    let mut out = StdVideoH265PictureParameterSet {
        flags: StdVideoH265PpsFlags {
            dependent_slice_segments_enabled_flag: pps.dependent_slice_segments_enabled_flag.into(),
            output_flag_present_flag: pps.output_flag_present_flag.into(),
            sign_data_hiding_enabled_flag: pps.sign_data_hiding_enabled_flag.into(),
            cabac_init_present_flag: pps.cabac_init_present_flag.into(),
            constrained_intra_pred_flag: pps.constrained_intra_pred_flag.into(),
            transform_skip_enabled_flag: pps.transform_skip_enabled_flag.into(),
            cu_qp_delta_enabled_flag: pps.diff_cu_qp_delta_depth.is_some().into(),
            pps_slice_chroma_qp_offsets_present_flag: pps
                .pps_slice_chroma_qp_offsets_present_flag
                .into(),
            weighted_pred_flag: pps.weighted_pred_flag.into(),
            weighted_bipred_flag: pps.weighted_bipred_flag.into(),
            transquant_bypass_enabled_flag: pps.transquant_bypass_enabled_flag.into(),
            tiles_enabled_flag: tiles.is_some().into(),
            entropy_coding_sync_enabled_flag: pps.entropy_coding_sync_enabled_flag.into(),
            uniform_spacing_flag: tiles.is_some_and(|t| t.explicit_sizes.is_none()).into(),
            loop_filter_across_tiles_enabled_flag: tiles
                .is_some_and(|t| t.loop_filter_across_tiles_enabled_flag)
                .into(),
            pps_loop_filter_across_slices_enabled_flag: pps
                .pps_loop_filter_across_slices_enabled_flag
                .into(),
            deblocking_filter_control_present_flag: deblocking.is_some().into(),
            deblocking_filter_override_enabled_flag: deblocking
                .is_some_and(|d| d.deblocking_filter_override_enabled_flag)
                .into(),
            pps_deblocking_filter_disabled_flag: deblocking
                .is_some_and(|d| d.pps_deblocking_filter_disabled_flag)
                .into(),
            lists_modification_present_flag: pps.lists_modification_present_flag.into(),
            slice_segment_header_extension_present_flag: pps
                .slice_segment_header_extension_present_flag
                .into(),
            ..Default::default()
        }
        .pack(),
        pps_pic_parameter_set_id: pps.pps_pic_parameter_set_id,
        pps_seq_parameter_set_id: pps.pps_seq_parameter_set_id,
        sps_video_parameter_set_id: sps.sps_video_parameter_set_id,
        num_extra_slice_header_bits: pps.num_extra_slice_header_bits,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_default_active_minus1[0],
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_default_active_minus1[1],
        init_qp_minus26: pps.init_qp_minus26,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth.unwrap_or(0),
        pps_cb_qp_offset: pps.pps_cb_qp_offset,
        pps_cr_qp_offset: pps.pps_cr_qp_offset,
        pps_beta_offset_div2: deblocking.map_or(0, |d| d.pps_beta_offset_div2),
        pps_tc_offset_div2: deblocking.map_or(0, |d| d.pps_tc_offset_div2),
        log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
        ..Default::default()
    };
    if let Some(tiles) = tiles {
        out.num_tile_columns_minus1 = tiles.num_tile_columns_minus1;
        out.num_tile_rows_minus1 = tiles.num_tile_rows_minus1;
        let (width, height) = sps.size_in_ctbs();
        let sizes = tiles.explicit_sizes.as_ref();
        fill_tile_sizes(
            &mut out.column_width_minus1,
            sizes.map(|sizes| &*sizes.column_width_minus1),
            tiles.num_tile_columns_minus1,
            width,
        );
        fill_tile_sizes(
            &mut out.row_height_minus1,
            sizes.map(|sizes| &*sizes.row_height_minus1),
            tiles.num_tile_rows_minus1,
            height,
        );
    }
    out
}

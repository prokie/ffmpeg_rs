//! H.264 parameter sets in the form that Vulkan expects.

use std::ptr;

use super::ffi::*;
use crate::bitstream::h264::{Pps, ResolvedScalingLists, Sps};

/// Values of `level_idc` in the order of `StdVideoH264LevelIdc`.
const LEVELS: [u8; 19] = [
    10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
];

/// Calls `access` with the parameter sets, whose pointers are valid until it returns.
pub(super) fn with_parameter_sets<R>(
    sps: &Sps,
    pps: &Pps,
    access: impl FnOnce(&StdVideoH264SequenceParameterSet, &StdVideoH264PictureParameterSet) -> R,
) -> R {
    let vui = sps.vui.as_ref().map(|_| vui(sps));
    let crop = sps.frame_cropping.unwrap_or_default();
    let has_constraint = |i: u8| u32::from(sps.constraint_set_flags >> (7 - i) & 1);
    let level = LEVELS.iter().position(|&level| level >= sps.level_idc);
    let std_sps = StdVideoH264SequenceParameterSet {
        flags: StdVideoH264SpsFlags {
            constraint_set0_flag: has_constraint(0),
            constraint_set1_flag: has_constraint(1),
            constraint_set2_flag: has_constraint(2),
            constraint_set3_flag: has_constraint(3),
            constraint_set4_flag: has_constraint(4),
            constraint_set5_flag: has_constraint(5),
            direct_8x8_inference_flag: sps.direct_8x8_inference_flag.into(),
            mb_adaptive_frame_field_flag: sps.mb_adaptive_frame_field_flag.into(),
            frame_mbs_only_flag: sps.frame_mbs_only_flag.into(),
            delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero_flag.into(),
            separate_colour_plane_flag: sps.separate_colour_plane_flag.into(),
            gaps_in_frame_num_value_allowed_flag: sps.gaps_in_frame_num_value_allowed_flag.into(),
            qpprime_y_zero_transform_bypass_flag: sps.qpprime_y_zero_transform_bypass_flag.into(),
            frame_cropping_flag: sps.frame_cropping.is_some().into(),
            // The scaling lists are in the PPS, see below.
            seq_scaling_matrix_present_flag: 0,
            vui_parameters_present_flag: vui.is_some().into(),
        }
        .pack(),
        profile_idc: sps.profile_idc.into(),
        level_idc: level.unwrap_or(LEVELS.len() - 1) as u32,
        chroma_format_idc: sps.chroma_format_idc.into(),
        seq_parameter_set_id: sps.seq_parameter_set_id,
        bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
        log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4,
        pic_order_cnt_type: sps.pic_order_cnt_type.into(),
        offset_for_non_ref_pic: sps.offset_for_non_ref_pic,
        offset_for_top_to_bottom_field: sps.offset_for_top_to_bottom_field,
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        num_ref_frames_in_pic_order_cnt_cycle: sps.offset_for_ref_frame.len() as u8,
        max_num_ref_frames: sps.max_num_ref_frames,
        pic_width_in_mbs_minus1: sps.pic_width_in_mbs_minus1.into(),
        pic_height_in_map_units_minus1: sps.pic_height_in_map_units_minus1.into(),
        frame_crop_left_offset: crop.left.into(),
        frame_crop_right_offset: crop.right.into(),
        frame_crop_top_offset: crop.top.into(),
        frame_crop_bottom_offset: crop.bottom.into(),
        pOffsetForRefFrame: sps.offset_for_ref_frame.as_ptr(),
        pSequenceParameterSetVui: vui.as_ref().map_or(ptr::null(), ptr::from_ref),
        ..Default::default()
    };

    let high = pps.high.as_ref();
    // Lists can be inherited from the SPS or from other lists. The PPS gets the final ones.
    let has_lists =
        sps.scaling_matrix.is_some() || high.is_some_and(|h| h.scaling_matrix.is_some());
    let lists = has_lists.then(|| {
        let lists = ResolvedScalingLists::new(sps, pps);
        StdVideoH264ScalingLists {
            // One bit for each of the lists.
            scaling_list_present_mask: 0xfff,
            use_default_scaling_matrix_mask: 0,
            ScalingList4x4: lists.lists_4x4,
            ScalingList8x8: lists.lists_8x8,
        }
    });
    let std_pps = StdVideoH264PictureParameterSet {
        flags: StdVideoH264PpsFlags {
            transform_8x8_mode_flag: high.is_some_and(|h| h.transform_8x8_mode_flag).into(),
            redundant_pic_cnt_present_flag: pps.redundant_pic_cnt_present_flag.into(),
            constrained_intra_pred_flag: pps.constrained_intra_pred_flag.into(),
            deblocking_filter_control_present_flag: pps
                .deblocking_filter_control_present_flag
                .into(),
            weighted_pred_flag: pps.weighted_pred_flag.into(),
            bottom_field_pic_order_in_frame_present_flag: pps
                .bottom_field_pic_order_in_frame_present_flag
                .into(),
            entropy_coding_mode_flag: pps.entropy_coding_mode_flag.into(),
            pic_scaling_matrix_present_flag: has_lists.into(),
        }
        .pack(),
        seq_parameter_set_id: pps.seq_parameter_set_id,
        pic_parameter_set_id: pps.pic_parameter_set_id,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_default_active_minus1[0],
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_default_active_minus1[1],
        weighted_bipred_idc: pps.weighted_bipred_idc.into(),
        pic_init_qp_minus26: pps.pic_init_qp_minus26,
        pic_init_qs_minus26: pps.pic_init_qs_minus26,
        chroma_qp_index_offset: pps.chroma_qp_index_offset,
        second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset(),
        pScalingLists: lists.as_ref().map_or(ptr::null(), ptr::from_ref),
    };
    access(&std_sps, &std_pps)
}

/// Returns the VUI parameters except those for buffering models, which decoding doesn't need.
fn vui(sps: &Sps) -> StdVideoH264SequenceParameterSetVui {
    let vui = sps.vui.clone().unwrap_or_default();
    let signal = vui.video_signal_type;
    let colour = signal.and_then(|signal| signal.colour_description);
    let timing = vui.timing_info;
    let restriction = vui.bitstream_restriction;
    let chroma = vui.chroma_loc_info;
    StdVideoH264SequenceParameterSetVui {
        flags: StdVideoH264SpsVuiFlags {
            aspect_ratio_info_present_flag: vui.aspect_ratio_idc.is_some().into(),
            overscan_info_present_flag: vui.overscan_appropriate.is_some().into(),
            overscan_appropriate_flag: vui.overscan_appropriate.unwrap_or(false).into(),
            video_signal_type_present_flag: signal.is_some().into(),
            video_full_range_flag: signal.is_some_and(|s| s.video_full_range_flag).into(),
            color_description_present_flag: colour.is_some().into(),
            chroma_loc_info_present_flag: chroma.is_some().into(),
            timing_info_present_flag: timing.is_some().into(),
            fixed_frame_rate_flag: timing.is_some_and(|t| t.fixed_frame_rate_flag).into(),
            bitstream_restriction_flag: restriction.is_some().into(),
            nal_hrd_parameters_present_flag: 0,
            vcl_hrd_parameters_present_flag: 0,
        }
        .pack(),
        aspect_ratio_idc: vui.aspect_ratio_idc.unwrap_or(0).into(),
        sar_width: vui.sar_width,
        sar_height: vui.sar_height,
        video_format: signal.map_or(5, |s| s.video_format),
        colour_primaries: colour.map_or(2, |c| c.colour_primaries),
        transfer_characteristics: colour.map_or(2, |c| c.transfer_characteristics),
        matrix_coefficients: colour.map_or(2, |c| c.matrix_coefficients),
        num_units_in_tick: timing.map_or(0, |t| t.num_units_in_tick),
        time_scale: timing.map_or(0, |t| t.time_scale),
        max_num_reorder_frames: restriction.map_or(0, |r| r.max_num_reorder_frames),
        max_dec_frame_buffering: restriction.map_or(0, |r| r.max_dec_frame_buffering),
        chroma_sample_loc_type_top_field: chroma.map_or(0, |c| c.chroma_sample_loc_type_top_field),
        chroma_sample_loc_type_bottom_field: chroma
            .map_or(0, |c| c.chroma_sample_loc_type_bottom_field),
        ..Default::default()
    }
}

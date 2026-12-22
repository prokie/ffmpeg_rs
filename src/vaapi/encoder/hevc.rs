//! HEVC encoder.

use super::{CodecEncoder, EncoderConfig, Hardware, Job, Picture};
use crate::bitstream::hevc::{
    NalType, Pps, ShortTermRef, ShortTermRefPicSet, SliceHeader, Sps, TimingInfo, Vps,
};
use crate::bitstream::levels;
use crate::error::Result;
use crate::vaapi::ffi::*;

const B_SLICE: u8 = 0;
const P_SLICE: u8 = 1;
const I_SLICE: u8 = 2;

pub(super) struct Encoder {
    sps: Sps,
    pps: Pps,
    /// The hardware has no P-slices, only B-slices that can have the same picture in both lists.
    is_bidirectional: bool,
}

/// Coding tools and block sizes that an encoder uses. The headers have to match them.
struct Tools {
    features: HevcEncFeatures,
    log2_ctb_size: u8,
    log2_min_cb_size: u8,
    log2_max_tb_size: u8,
    log2_min_tb_size: u8,
    /// How often transform blocks are split.
    max_transform_depths: [u8; 2],
}

impl Tools {
    fn new(hardware: &Hardware<'_>) -> Self {
        let features = hardware.attribute(VAConfigAttribEncHEVCFeatures);
        let sizes = hardware.attribute(VAConfigAttribEncHEVCBlockSizes);
        let mut tools = Self {
            // These are the tools of old Intel drivers, which don't report them.
            features: HevcEncFeatures {
                amp: 1,
                sao: 1,
                temporal_mvp: 1,
                cu_qp_delta: 1,
                ..Default::default()
            },
            log2_ctb_size: 5,
            log2_min_cb_size: 4,
            log2_max_tb_size: 5,
            log2_min_tb_size: 2,
            max_transform_depths: [0; 2],
        };
        if let Some(features) = features {
            tools.features = HevcEncFeatures::unpack(features);
        }
        if let Some(sizes) = sizes {
            let sizes = HevcEncBlockSizes::unpack(sizes);
            tools.log2_ctb_size = sizes.log2_max_coding_tree_block_size_minus3 as u8 + 3;
            tools.log2_min_cb_size = sizes.log2_min_luma_coding_block_size_minus3 as u8 + 3;
            tools.log2_max_tb_size = sizes.log2_max_luma_transform_block_size_minus2 as u8 + 2;
            tools.log2_min_tb_size = sizes.log2_min_luma_transform_block_size_minus2 as u8 + 2;
            tools.max_transform_depths = [
                sizes.max_max_transform_hierarchy_depth_inter as u8,
                sizes.max_max_transform_hierarchy_depth_intra as u8,
            ];
        }
        // The attribute has no space for the value 4, so AMD's driver reports 0 instead.
        let max_depth = tools.log2_ctb_size.saturating_sub(tools.log2_min_tb_size);
        for depth in &mut tools.max_transform_depths {
            if *depth == 0 || *depth > max_depth {
                *depth = max_depth;
            }
        }
        tools
    }
}

impl Encoder {
    pub(super) fn new(hardware: &Hardware<'_>, config: &EncoderConfig) -> Result<Self> {
        let tools = Tools::new(hardware);
        let features = &tools.features;
        let min_cb_size = 1 << tools.log2_min_cb_size;
        let alignment = (
            hardware.alignment.0.max(min_cb_size),
            hardware.alignment.1.max(min_cb_size),
        );
        let previous = ShortTermRef {
            delta_poc: -1,
            used_by_curr_pic: true,
        };
        let mut sps = Sps {
            log2_min_luma_coding_block_size_minus3: tools.log2_min_cb_size - 3,
            log2_diff_max_min_luma_coding_block_size: tools
                .log2_ctb_size
                .saturating_sub(tools.log2_min_cb_size),
            log2_min_luma_transform_block_size_minus2: tools.log2_min_tb_size - 2,
            log2_diff_max_min_luma_transform_block_size: tools
                .log2_max_tb_size
                .saturating_sub(tools.log2_min_tb_size),
            max_transform_hierarchy_depth_inter: tools.max_transform_depths[0],
            max_transform_hierarchy_depth_intra: tools.max_transform_depths[1],
            amp_enabled_flag: features.amp != 0,
            sample_adaptive_offset_enabled_flag: features.sao != 0,
            sps_temporal_mvp_enabled_flag: features.temporal_mvp != 0,
            strong_intra_smoothing_enabled_flag: features.strong_intra_smoothing != 0,
            short_term_ref_pic_sets: vec![ShortTermRefPicSet {
                negative: vec![previous],
                ..ShortTermRefPicSet::default()
            }],
            ..Sps::new(0, config.width, config.height, alignment, 1)?
        };
        if let Some(vui) = &mut sps.vui {
            vui.timing_info = Some(TimingInfo {
                num_units_in_tick: 1,
                time_scale: config.frame_rate,
                num_ticks_poc_diff_one_minus1: None,
            });
        }
        let pps = Pps {
            // Hiding signs costs quality in hardware encoders, so it is only used if necessary.
            sign_data_hiding_enabled_flag: features.sign_data_hiding == 2,
            transform_skip_enabled_flag: features.transform_skip != 0,
            // The encoder changes the quantizer within pictures to control the bitrate.
            diff_cu_qp_delta_depth: (features.cu_qp_delta != 0).then_some(0),
            pps_loop_filter_across_slices_enabled_flag: true,
            ..Pps::default()
        };
        let directions = hardware.attribute(VAConfigAttribPredictionDirection);
        Ok(Self {
            sps,
            pps,
            is_bidirectional: directions.unwrap_or(0) & VA_PREDICTION_DIRECTION_BI_NOT_EMPTY != 0,
        })
    }

    fn sequence_parameters(&self, config: &EncoderConfig) -> VAEncSequenceParameterBufferHEVC {
        let sps = &self.sps;
        let profile = &sps.profile_tier_level;
        let vui = sps.vui.clone().unwrap_or_default();
        let timing = vui.timing_info.unwrap_or_default();
        VAEncSequenceParameterBufferHEVC {
            general_profile_idc: profile.general.profile_idc,
            general_level_idc: profile.general_level_idc,
            general_tier_flag: profile.general.tier_flag.into(),
            intra_period: config.keyframe_interval_hint(),
            intra_idr_period: config.keyframe_interval_hint(),
            ip_period: 1,
            bits_per_second: config.bitrate,
            pic_width_in_luma_samples: sps.pic_width_in_luma_samples,
            pic_height_in_luma_samples: sps.pic_height_in_luma_samples,
            seq_fields: HevcEncSeqFields {
                chroma_format_idc: sps.chroma_format_idc.into(),
                strong_intra_smoothing_enabled_flag: sps.strong_intra_smoothing_enabled_flag.into(),
                amp_enabled_flag: sps.amp_enabled_flag.into(),
                sample_adaptive_offset_enabled_flag: sps.sample_adaptive_offset_enabled_flag.into(),
                sps_temporal_mvp_enabled_flag: sps.sps_temporal_mvp_enabled_flag.into(),
                low_delay_seq: 1,
                ..Default::default()
            }
            .pack(),
            log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
            log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
            log2_min_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
            log2_diff_max_min_transform_block_size: sps.log2_diff_max_min_luma_transform_block_size,
            max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
            max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
            vui_parameters_present_flag: sps.vui.is_some().into(),
            vui_fields: HevcEncVuiFields {
                vui_timing_info_present_flag: vui.timing_info.is_some().into(),
                ..Default::default()
            }
            .pack(),
            vui_num_units_in_tick: timing.num_units_in_tick,
            vui_time_scale: timing.time_scale,
            ..Default::default()
        }
    }

    fn picture_parameters(
        &self,
        header: &SliceHeader,
        picture: &Picture,
    ) -> VAEncPictureParameterBufferHEVC {
        let pps = &self.pps;
        let mut references = [VAPictureHEVC::INVALID; 15];
        references[0] = reference(picture);
        VAEncPictureParameterBufferHEVC {
            decoded_curr_pic: va_picture(picture.reconstructed, picture.index, 0),
            reference_frames: references,
            coded_buf: picture.coded,
            // The index of the picture that motion vectors are predicted from.
            collocated_ref_pic_index: if header.slice_temporal_mvp_enabled_flag {
                0
            } else {
                0xff
            },
            pic_init_qp: pps.init_qp_minus26.wrapping_add(26).cast_unsigned(),
            diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth.unwrap_or(0),
            slice_pic_parameter_set_id: pps.pps_pic_parameter_set_id,
            nal_unit_type: header.nal_type.0,
            pic_fields: HevcEncPicFields {
                idr_pic_flag: header.nal_type.is_idr().into(),
                coding_type: if header.nal_type.is_idr() { 1 } else { 2 },
                reference_pic_flag: 1,
                sign_data_hiding_enabled_flag: pps.sign_data_hiding_enabled_flag.into(),
                transform_skip_enabled_flag: pps.transform_skip_enabled_flag.into(),
                cu_qp_delta_enabled_flag: pps.diff_cu_qp_delta_depth.is_some().into(),
                pps_loop_filter_across_slices_enabled_flag: pps
                    .pps_loop_filter_across_slices_enabled_flag
                    .into(),
                ..Default::default()
            }
            .pack(),
            ..Default::default()
        }
    }

    fn slice_parameters(
        &self,
        header: &SliceHeader,
        picture: &Picture,
    ) -> VAEncSliceParameterBufferHEVC {
        let (columns, rows) = self.sps.size_in_ctbs();
        let mut references = [VAPictureHEVC::INVALID; 15];
        references[0] = reference(picture);
        VAEncSliceParameterBufferHEVC {
            num_ctu_in_slice: columns * rows,
            slice_type: header.slice_type,
            slice_pic_parameter_set_id: header.slice_pic_parameter_set_id,
            ref_pic_list0: references,
            ref_pic_list1: if header.slice_type == B_SLICE {
                references
            } else {
                [VAPictureHEVC::INVALID; 15]
            },
            max_num_merge_cand: 5 - header.five_minus_max_num_merge_cand,
            slice_fields: HevcEncSliceFields {
                last_slice_of_pic_flag: 1,
                slice_temporal_mvp_enabled_flag: header.slice_temporal_mvp_enabled_flag.into(),
                slice_sao_luma_flag: header.slice_sao_luma_flag.into(),
                slice_sao_chroma_flag: header.slice_sao_chroma_flag.into(),
                slice_loop_filter_across_slices_enabled_flag: header
                    .slice_loop_filter_across_slices_enabled_flag
                    .into(),
                collocated_from_l0_flag: header.collocated_from_l0_flag.into(),
                ..Default::default()
            }
            .pack(),
            ..Default::default()
        }
    }
}

/// Returns the reference picture, which is invalid for keyframes.
fn reference(picture: &Picture) -> VAPictureHEVC {
    let flags = VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE;
    picture.reference.map_or(VAPictureHEVC::INVALID, |id| {
        va_picture(id, picture.index - 1, flags)
    })
}

fn va_picture(picture_id: VASurfaceID, index: u32, flags: u32) -> VAPictureHEVC {
    VAPictureHEVC {
        picture_id,
        pic_order_cnt: index.cast_signed(),
        flags,
        ..VAPictureHEVC::INVALID
    }
}

impl CodecEncoder for Encoder {
    fn coded_size(&self) -> (u32, u32) {
        self.sps.coded_size()
    }

    fn add_sequence(&mut self, job: &mut Job<'_>, config: &EncoderConfig) -> Result<()> {
        let level = levels::hevc(self.sps.coded_size(), config.frame_rate, config.bitrate);
        let profile = &mut self.sps.profile_tier_level;
        (profile.general_level_idc, profile.general.tier_flag) = level;
        job.add(&self.sequence_parameters(config))
    }

    fn add_picture(&mut self, job: &mut Job<'_>, picture: &Picture) -> Result<()> {
        let is_keyframe = picture.reference.is_none();
        let (sps, pps) = (&self.sps, &self.pps);
        let has_sao = sps.sample_adaptive_offset_enabled_flag;
        let header = SliceHeader {
            nal_type: if is_keyframe {
                NalType::IDR_W_RADL
            } else {
                NalType::TRAIL_R
            },
            first_slice_segment_in_pic_flag: true,
            slice_type: match is_keyframe {
                true => I_SLICE,
                false if self.is_bidirectional => B_SLICE,
                false => P_SLICE,
            },
            pic_output_flag: true,
            slice_pic_order_cnt_lsb: (picture.index % sps.max_poc_lsb().cast_unsigned()) as u16,
            short_term_ref_pic_set_idx: (!is_keyframe).then_some(0),
            slice_temporal_mvp_enabled_flag: !is_keyframe && sps.sps_temporal_mvp_enabled_flag,
            slice_sao_luma_flag: has_sao,
            slice_sao_chroma_flag: has_sao,
            collocated_from_l0_flag: true,
            slice_loop_filter_across_slices_enabled_flag: pps
                .pps_loop_filter_across_slices_enabled_flag,
            ..SliceHeader::default()
        };
        job.add(&self.picture_parameters(&header, picture))?;
        if is_keyframe {
            let mut headers = Vec::new();
            Vps::new(sps).write(&mut headers)?;
            sps.write(&mut headers)?;
            pps.write(&mut headers)?;
            job.add_header(VAEncPackedHeaderSequence, &headers, headers.len() * 8)?;
        }
        let packed = header.write(sps, pps)?;
        job.add_header(VAEncPackedHeaderSlice, &packed.data, packed.bit_length)?;
        job.add(&self.slice_parameters(&header, picture))
    }
}

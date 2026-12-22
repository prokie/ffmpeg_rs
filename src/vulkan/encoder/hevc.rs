//! HEVC encoder.

use std::ffi::c_void;
use std::ptr;

use super::{CodecEncoder, CodecInfo, Picture};
use crate::bitstream::hevc::{Pps, ShortTermRef, ShortTermRefPicSet, Sps, TimingInfo};
use crate::bitstream::levels;
use crate::common::EncoderConfig;
use crate::error::Result;
use crate::vulkan::ffi::*;
use crate::vulkan::hevc::with_parameter_sets;
use crate::vulkan::memory::Object;
use crate::vulkan::session::VideoSession;

const P_SLICE: u32 = 1;
const I_SLICE: u32 = 2;

pub(super) struct Encoder {
    sps: Sps,
    pps: Pps,
}

impl Encoder {
    pub(super) fn new(config: &EncoderConfig) -> Result<Self> {
        let previous = ShortTermRef {
            delta_poc: -1,
            used_by_curr_pic: true,
        };
        let mut sps = Sps {
            // Blocks from 8x8 to 32x32, and transforms from 4x4 to 32x32.
            log2_min_luma_coding_block_size_minus3: 0,
            log2_diff_max_min_luma_coding_block_size: 2,
            log2_min_luma_transform_block_size_minus2: 0,
            log2_diff_max_min_luma_transform_block_size: 3,
            max_transform_hierarchy_depth_inter: 3,
            max_transform_hierarchy_depth_intra: 3,
            amp_enabled_flag: true,
            sample_adaptive_offset_enabled_flag: true,
            short_term_ref_pic_sets: vec![ShortTermRefPicSet {
                negative: vec![previous],
                ..ShortTermRefPicSet::default()
            }],
            ..Sps::new(0, config.width, config.height, (8, 8), 1)?
        };
        if let Some(vui) = &mut sps.vui {
            vui.timing_info = Some(TimingInfo {
                num_units_in_tick: 1,
                time_scale: config.frame_rate,
                num_ticks_poc_diff_one_minus1: None,
            });
        }
        let pps = Pps {
            // The encoder changes the quantizer within pictures to control the bitrate.
            diff_cu_qp_delta_depth: Some(0),
            pps_loop_filter_across_slices_enabled_flag: true,
            ..Pps::default()
        };
        Ok(Self { sps, pps })
    }
}

fn picture_type(index: u32) -> u32 {
    match index {
        0 => STD_VIDEO_H265_PICTURE_TYPE_IDR,
        _ => STD_VIDEO_H265_PICTURE_TYPE_P,
    }
}

fn reference_info(index: u32) -> StdVideoEncodeH265ReferenceInfo {
    StdVideoEncodeH265ReferenceInfo {
        pic_type: picture_type(index),
        PicOrderCntVal: index.cast_signed(),
        ..Default::default()
    }
}

impl CodecEncoder for Encoder {
    fn coded_size(&self) -> (u32, u32) {
        self.sps.coded_size()
    }

    fn begin_sequence(&mut self, config: &EncoderConfig) -> bool {
        let new = levels::hevc(self.sps.coded_size(), config.frame_rate, config.bitrate);
        let profile = &mut self.sps.profile_tier_level;
        let old = (profile.general_level_idc, profile.general.tier_flag);
        (profile.general_level_idc, profile.general.tier_flag) = new;
        old != new
    }

    fn create_parameters(
        &self,
        session: &VideoSession,
        quality: &VkVideoEncodeQualityLevelInfoKHR,
    ) -> Result<Object> {
        with_parameter_sets(&self.sps, &self.pps, |sets| {
            let sets = VkVideoEncodeH265SessionParametersAddInfoKHR {
                stdVPSCount: 1,
                pStdVPSs: sets.vps,
                stdSPSCount: 1,
                pStdSPSs: sets.sps,
                stdPPSCount: 1,
                pStdPPSs: sets.pps,
                ..Default::default()
            };
            let info = VkVideoEncodeH265SessionParametersCreateInfoKHR {
                pNext: ptr::from_ref(quality).cast(),
                maxStdVPSCount: 1,
                maxStdSPSCount: 1,
                maxStdPPSCount: 1,
                pParametersAddInfo: &sets,
                ..Default::default()
            };
            // SAFETY: the session encodes HEVC, and all pointers are valid.
            unsafe { session.create_parameters(ptr::from_ref(&info).cast()) }
        })
    }

    fn select_parameters(
        &self,
        access: &mut dyn FnMut(*const c_void) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let info = VkVideoEncodeH265SessionParametersGetInfoKHR {
            writeStdVPS: VK_TRUE,
            writeStdSPS: VK_TRUE,
            writeStdPPS: VK_TRUE,
            stdVPSId: self.sps.sps_video_parameter_set_id.into(),
            stdSPSId: self.sps.sps_seq_parameter_set_id.into(),
            stdPPSId: self.pps.pps_pic_parameter_set_id.into(),
            ..Default::default()
        };
        access(ptr::from_ref(&info).cast())
    }

    fn describe_picture(
        &self,
        picture: &Picture,
        access: &mut dyn FnMut(&CodecInfo) -> Result<()>,
    ) -> Result<()> {
        let is_keyframe = picture.reference.is_none();
        let mut lists = StdVideoEncodeH265ReferenceListsInfo {
            RefPicList0: [STD_VIDEO_NO_REFERENCE_PICTURE; 15],
            RefPicList1: [STD_VIDEO_NO_REFERENCE_PICTURE; 15],
            ..Default::default()
        };
        lists.RefPicList0[0] = picture.reference.unwrap_or(STD_VIDEO_NO_REFERENCE_PICTURE);
        let std_info = StdVideoEncodeH265PictureInfo {
            flags: StdVideoEncodeH265PictureInfoFlags {
                is_reference: 1,
                IrapPicFlag: is_keyframe.into(),
                pic_output_flag: 1,
                // The only set in the SPS is the one with the previous picture.
                short_term_ref_pic_set_sps_flag: (!is_keyframe).into(),
                ..Default::default()
            }
            .pack(),
            pic_type: picture_type(picture.index),
            sps_video_parameter_set_id: self.sps.sps_video_parameter_set_id,
            pps_seq_parameter_set_id: self.pps.pps_seq_parameter_set_id,
            pps_pic_parameter_set_id: self.pps.pps_pic_parameter_set_id,
            PicOrderCntVal: picture.index.cast_signed(),
            pRefLists: &lists,
            ..Default::default()
        };
        let header = StdVideoEncodeH265SliceSegmentHeader {
            flags: StdVideoEncodeH265SliceSegmentHeaderFlags {
                first_slice_segment_in_pic_flag: 1,
                slice_sao_luma_flag: 1,
                slice_sao_chroma_flag: 1,
                collocated_from_l0_flag: 1,
                slice_loop_filter_across_slices_enabled_flag: 1,
                ..Default::default()
            }
            .pack(),
            slice_type: if is_keyframe { I_SLICE } else { P_SLICE },
            MaxNumMergeCand: 5,
            ..Default::default()
        };
        let slice = VkVideoEncodeH265NaluSliceSegmentInfoKHR {
            pStdSliceSegmentHeader: &header,
            ..Default::default()
        };
        let info = VkVideoEncodeH265PictureInfoKHR {
            naluSliceSegmentEntryCount: 1,
            pNaluSliceSegmentEntries: &slice,
            pStdPictureInfo: &std_info,
            ..Default::default()
        };
        let references = [picture.index, picture.index.saturating_sub(1)].map(reference_info);
        let [setup, reference] = [0, 1].map(|i| VkVideoEncodeH265DpbSlotInfoKHR {
            pStdReferenceInfo: &references[i],
            ..Default::default()
        });
        access(&CodecInfo {
            picture: ptr::from_ref(&info).cast(),
            setup: ptr::from_ref(&setup).cast(),
            reference: ptr::from_ref(&reference).cast(),
        })
    }
}

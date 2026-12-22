//! H.264 encoder.

use std::ffi::c_void;
use std::ptr;

use super::{CodecEncoder, CodecInfo, Picture};
use crate::bitstream::h264::{Pps, PpsHigh, Sps, TimingInfo};
use crate::bitstream::levels;
use crate::common::EncoderConfig;
use crate::error::Result;
use crate::vulkan::ffi::*;
use crate::vulkan::h264::with_parameter_sets;
use crate::vulkan::memory::Object;
use crate::vulkan::session::VideoSession;

const P_SLICE: u32 = 0;
const I_SLICE: u32 = 2;

pub(super) struct Encoder {
    sps: Sps,
    pps: Pps,
    /// Consecutive IDR pictures need different identifiers.
    idr_pic_id: u16,
}

impl Encoder {
    pub(super) fn new(config: &EncoderConfig) -> Result<Self> {
        let mut sps = Sps::new(100, 0, config.width, config.height, 1)?;
        if let Some(vui) = &mut sps.vui {
            vui.timing_info = Some(TimingInfo {
                num_units_in_tick: 1,
                // One tick is the duration of a field.
                time_scale: config.frame_rate * 2,
                fixed_frame_rate_flag: false,
            });
        }
        let pps = Pps {
            entropy_coding_mode_flag: true,
            deblocking_filter_control_present_flag: true,
            high: Some(PpsHigh {
                transform_8x8_mode_flag: true,
                ..PpsHigh::default()
            }),
            ..Pps::default()
        };
        Ok(Self {
            sps,
            pps,
            idr_pic_id: 0,
        })
    }

    fn reference_info(&self, index: u32) -> StdVideoEncodeH264ReferenceInfo {
        StdVideoEncodeH264ReferenceInfo {
            primary_pic_type: picture_type(index),
            FrameNum: index % self.sps.max_frame_num(),
            PicOrderCnt: picture_order(index),
            ..Default::default()
        }
    }
}

fn picture_type(index: u32) -> u32 {
    match index {
        0 => STD_VIDEO_H264_PICTURE_TYPE_IDR,
        _ => STD_VIDEO_H264_PICTURE_TYPE_P,
    }
}

/// Returns the picture order count. Decoders calculate it in this way, because
/// `pic_order_cnt_type` is 2.
fn picture_order(index: u32) -> i32 {
    (index * 2).cast_signed()
}

impl CodecEncoder for Encoder {
    fn coded_size(&self) -> (u32, u32) {
        self.sps.coded_size()
    }

    fn begin_sequence(&mut self, config: &EncoderConfig) -> bool {
        let size = (config.width, config.height);
        let profile = self.sps.profile_idc;
        let level = levels::h264(profile, size, config.frame_rate, config.bitrate);
        self.idr_pic_id ^= 1;
        std::mem::replace(&mut self.sps.level_idc, level) != level
    }

    fn create_parameters(
        &self,
        session: &VideoSession,
        quality: &VkVideoEncodeQualityLevelInfoKHR,
    ) -> Result<Object> {
        with_parameter_sets(&self.sps, &self.pps, |sps, pps| {
            let sets = VkVideoEncodeH264SessionParametersAddInfoKHR {
                stdSPSCount: 1,
                pStdSPSs: sps,
                stdPPSCount: 1,
                pStdPPSs: pps,
                ..Default::default()
            };
            let info = VkVideoEncodeH264SessionParametersCreateInfoKHR {
                pNext: ptr::from_ref(quality).cast(),
                maxStdSPSCount: 1,
                maxStdPPSCount: 1,
                pParametersAddInfo: &sets,
                ..Default::default()
            };
            // SAFETY: the session encodes H.264, and all pointers are valid.
            unsafe { session.create_parameters(ptr::from_ref(&info).cast()) }
        })
    }

    fn select_parameters(
        &self,
        access: &mut dyn FnMut(*const c_void) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let info = VkVideoEncodeH264SessionParametersGetInfoKHR {
            writeStdSPS: VK_TRUE,
            writeStdPPS: VK_TRUE,
            stdSPSId: self.sps.seq_parameter_set_id.into(),
            stdPPSId: self.pps.pic_parameter_set_id.into(),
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
        let mut lists = StdVideoEncodeH264ReferenceListsInfo {
            RefPicList0: [STD_VIDEO_NO_REFERENCE_PICTURE; 32],
            RefPicList1: [STD_VIDEO_NO_REFERENCE_PICTURE; 32],
            ..Default::default()
        };
        lists.RefPicList0[0] = picture.reference.unwrap_or(STD_VIDEO_NO_REFERENCE_PICTURE);
        let std_info = StdVideoEncodeH264PictureInfo {
            flags: StdVideoEncodeH264PictureInfoFlags {
                IdrPicFlag: is_keyframe.into(),
                is_reference: 1,
                ..Default::default()
            }
            .pack(),
            seq_parameter_set_id: self.sps.seq_parameter_set_id,
            pic_parameter_set_id: self.pps.pic_parameter_set_id,
            idr_pic_id: if is_keyframe { self.idr_pic_id } else { 0 },
            primary_pic_type: picture_type(picture.index),
            frame_num: picture.index % self.sps.max_frame_num(),
            PicOrderCnt: picture_order(picture.index),
            pRefLists: &lists,
            ..Default::default()
        };
        let header = StdVideoEncodeH264SliceHeader {
            slice_type: if is_keyframe { I_SLICE } else { P_SLICE },
            ..Default::default()
        };
        let slice = VkVideoEncodeH264NaluSliceInfoKHR {
            pStdSliceHeader: &header,
            ..Default::default()
        };
        let info = VkVideoEncodeH264PictureInfoKHR {
            naluSliceEntryCount: 1,
            pNaluSliceEntries: &slice,
            pStdPictureInfo: &std_info,
            ..Default::default()
        };
        let references = [picture.index, picture.index.saturating_sub(1)];
        let references = references.map(|index| self.reference_info(index));
        let [setup, reference] = [0, 1].map(|i| VkVideoEncodeH264DpbSlotInfoKHR {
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

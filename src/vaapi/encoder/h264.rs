//! H.264 encoder.

use super::{CodecEncoder, EncoderConfig, Hardware, Job, Picture};
use crate::bitstream::h264::{Pps, PpsHigh, SliceHeader, Sps, TimingInfo};
use crate::bitstream::levels;
use crate::error::Result;
use crate::vaapi::ffi::*;

const P_SLICE: u8 = 0;
const I_SLICE: u8 = 2;

pub(super) struct Encoder {
    sps: Sps,
    pps: Pps,
    /// Consecutive IDR pictures need different identifiers.
    idr_pic_id: u16,
}

impl Encoder {
    pub(super) fn new(hardware: &Hardware<'_>, config: &EncoderConfig) -> Result<Self> {
        let is_high = hardware.profile == VAProfileH264High;
        let profile_idc = if is_high {
            100
        } else if hardware.profile == VAProfileH264Main {
            77
        } else {
            66
        };
        let mut sps = Sps::new(profile_idc, 0, config.width, config.height, 1)?;
        if let Some(vui) = &mut sps.vui {
            vui.timing_info = Some(TimingInfo {
                num_units_in_tick: 1,
                // One tick is the duration of a field.
                time_scale: config.frame_rate * 2,
                fixed_frame_rate_flag: false,
            });
        }
        let pps = Pps {
            entropy_coding_mode_flag: profile_idc != 66,
            deblocking_filter_control_present_flag: true,
            high: is_high.then_some(PpsHigh {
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

    fn sequence_parameters(&self, config: &EncoderConfig) -> VAEncSequenceParameterBufferH264 {
        let sps = &self.sps;
        let (width, height) = sps.coded_size();
        let vui = sps.vui.clone().unwrap_or_default();
        let timing = vui.timing_info.unwrap_or_default();
        let restriction = vui.bitstream_restriction.unwrap_or_default();
        let crop = sps.frame_cropping.unwrap_or_default();
        VAEncSequenceParameterBufferH264 {
            seq_parameter_set_id: sps.seq_parameter_set_id,
            level_idc: sps.level_idc,
            intra_period: config.keyframe_interval_hint(),
            intra_idr_period: config.keyframe_interval_hint(),
            ip_period: 1,
            bits_per_second: config.bitrate,
            max_num_ref_frames: sps.max_num_ref_frames.into(),
            picture_width_in_mbs: (width / 16) as u16,
            picture_height_in_mbs: (height / 16) as u16,
            seq_fields: H264EncSeqFields {
                chroma_format_idc: sps.chroma_format_idc.into(),
                frame_mbs_only_flag: sps.frame_mbs_only_flag.into(),
                direct_8x8_inference_flag: sps.direct_8x8_inference_flag.into(),
                log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4.into(),
                pic_order_cnt_type: sps.pic_order_cnt_type.into(),
                log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4.into(),
                ..Default::default()
            }
            .pack(),
            frame_cropping_flag: sps.frame_cropping.is_some().into(),
            frame_crop_left_offset: crop.left.into(),
            frame_crop_right_offset: crop.right.into(),
            frame_crop_top_offset: crop.top.into(),
            frame_crop_bottom_offset: crop.bottom.into(),
            vui_parameters_present_flag: sps.vui.is_some().into(),
            vui_fields: H264EncVuiFields {
                timing_info_present_flag: vui.timing_info.is_some().into(),
                bitstream_restriction_flag: vui.bitstream_restriction.is_some().into(),
                log2_max_mv_length_horizontal: restriction.log2_max_mv_length_horizontal.into(),
                log2_max_mv_length_vertical: restriction.log2_max_mv_length_vertical.into(),
                fixed_frame_rate_flag: timing.fixed_frame_rate_flag.into(),
                motion_vectors_over_pic_boundaries_flag: restriction
                    .motion_vectors_over_pic_boundaries_flag
                    .into(),
                ..Default::default()
            }
            .pack(),
            num_units_in_tick: timing.num_units_in_tick,
            time_scale: timing.time_scale,
            ..Default::default()
        }
    }

    fn picture_parameters(&self, picture: &Picture) -> VAEncPictureParameterBufferH264 {
        let pps = &self.pps;
        let high = pps.high.as_ref();
        let mut references = [VAPictureH264::INVALID; 16];
        references[0] = self.reference(picture);
        VAEncPictureParameterBufferH264 {
            CurrPic: self.va_picture(picture.reconstructed, picture.index, 0),
            ReferenceFrames: references,
            coded_buf: picture.coded,
            pic_parameter_set_id: pps.pic_parameter_set_id,
            seq_parameter_set_id: pps.seq_parameter_set_id,
            frame_num: self.frame_num(picture.index),
            pic_init_qp: pps.pic_init_qp_minus26.wrapping_add(26).cast_unsigned(),
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
            second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset(),
            pic_fields: H264EncPicFields {
                idr_pic_flag: picture.reference.is_none().into(),
                reference_pic_flag: 1,
                entropy_coding_mode_flag: pps.entropy_coding_mode_flag.into(),
                transform_8x8_mode_flag: high.is_some_and(|h| h.transform_8x8_mode_flag).into(),
                deblocking_filter_control_present_flag: pps
                    .deblocking_filter_control_present_flag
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
    ) -> VAEncSliceParameterBufferH264 {
        let (width, height) = self.sps.coded_size();
        let mut references = [VAPictureH264::INVALID; 32];
        references[0] = self.reference(picture);
        VAEncSliceParameterBufferH264 {
            macroblock_address: header.first_mb_in_slice,
            num_macroblocks: width / 16 * (height / 16),
            macroblock_info: VA_INVALID_ID,
            slice_type: header.slice_type,
            pic_parameter_set_id: header.pic_parameter_set_id,
            idr_pic_id: header.idr_pic_id,
            RefPicList0: references,
            RefPicList1: [VAPictureH264::INVALID; 32],
            ..Default::default()
        }
    }

    /// Returns the reference picture, which is invalid for keyframes.
    fn reference(&self, picture: &Picture) -> VAPictureH264 {
        let flags = VA_PICTURE_H264_SHORT_TERM_REFERENCE;
        picture.reference.map_or(VAPictureH264::INVALID, |id| {
            self.va_picture(id, picture.index - 1, flags)
        })
    }

    fn va_picture(&self, picture_id: VASurfaceID, index: u32, flags: u32) -> VAPictureH264 {
        // This is how decoders calculate it, because `pic_order_cnt_type` is 2.
        let order = (index * 2).cast_signed();
        VAPictureH264 {
            picture_id,
            frame_idx: self.frame_num(index).into(),
            flags,
            TopFieldOrderCnt: order,
            BottomFieldOrderCnt: order,
            ..VAPictureH264::INVALID
        }
    }

    fn frame_num(&self, index: u32) -> u16 {
        (index % self.sps.max_frame_num()) as u16
    }
}

impl CodecEncoder for Encoder {
    fn coded_size(&self) -> (u32, u32) {
        self.sps.coded_size()
    }

    fn add_sequence(&mut self, job: &mut Job<'_>, config: &EncoderConfig) -> Result<()> {
        self.sps.level_idc = levels::h264(
            self.sps.profile_idc,
            (config.width, config.height),
            config.frame_rate,
            config.bitrate,
        );
        self.idr_pic_id ^= 1;
        job.add(&self.sequence_parameters(config))
    }

    fn add_picture(&mut self, job: &mut Job<'_>, picture: &Picture) -> Result<()> {
        let is_keyframe = picture.reference.is_none();
        job.add(&self.picture_parameters(picture))?;
        if is_keyframe {
            let mut headers = Vec::new();
            self.sps.write(&mut headers)?;
            self.pps.write(&self.sps, &mut headers)?;
            job.add_header(VAEncPackedHeaderSequence, &headers, headers.len() * 8)?;
        }
        let header = SliceHeader {
            nal_ref_idc: if is_keyframe { 3 } else { 2 },
            idr_pic_flag: is_keyframe,
            slice_type: if is_keyframe { I_SLICE } else { P_SLICE },
            frame_num: self.frame_num(picture.index),
            idr_pic_id: if is_keyframe { self.idr_pic_id } else { 0 },
            ..SliceHeader::default()
        };
        let packed = header.write(&self.sps, &self.pps)?;
        job.add_header(VAEncPackedHeaderSlice, &packed.data, packed.bit_length)?;
        job.add(&self.slice_parameters(&header, picture))
    }
}

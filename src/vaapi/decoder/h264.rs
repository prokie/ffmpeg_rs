//! H.264 decoding.

use std::sync::Arc;

use super::{CodecDecoder, DecodedSurface, Job, Session, raster_order};
use crate::bitstream::h264::{
    Dpb, Parser, PicOrderCnt, PredWeightTable, Reference, ReferenceKind, ResolvedScalingLists,
    Slice, SliceHeader, Sps, Unit,
};
use crate::bitstream::nal_units;
use crate::codec::Codec;
use crate::error::{Error, Result};
use crate::vaapi::display::{Display, profiles};
use crate::vaapi::ffi::*;
use crate::vaapi::surface::SurfaceFrame;

pub(super) struct Decoder {
    display: Display,
    parser: Parser,
    dpb: Dpb<DecodedSurface>,
    session: Option<Session>,
}

/// A picture whose slices are being collected.
struct Picture {
    job: Job,
    slice: Box<Slice>,
}

impl Decoder {
    pub(super) fn new(display: Display, low_delay: bool) -> Self {
        Self {
            display,
            parser: Parser::new(),
            dpb: Dpb::new(low_delay),
            session: None,
        }
    }

    fn begin_picture(&mut self, slice: &Slice, output: &mut Vec<DecodedSurface>) -> Result<Job> {
        let sps = &*slice.sps;
        check_supported(sps)?;
        if slice.header.first_mb_in_slice != 0 {
            // The start of the picture was lost.
            return Err(Error::MissingReference);
        }
        let poc = self.dpb.begin_picture(slice, output)?;
        // Baseline streams with features that Main does not have are rejected by the parser.
        let profiles = match sps.profile_idc {
            66 => profiles(Codec::H264),
            77 => &profiles(Codec::H264)[..2],
            _ => &profiles(Codec::H264)[..1],
        };
        let size = sps.coded_size();
        let session = Session::prepare(&mut self.session, &self.display, profiles, size)?;
        let target = Arc::new(session.surfaces.acquire()?);

        let mut parameters = picture_parameters(slice);
        parameters.CurrPic = VAPictureH264 {
            picture_id: target.id(),
            frame_idx: slice.header.frame_num.into(),
            flags: if slice.header.nal_ref_idc != 0 {
                VA_PICTURE_H264_SHORT_TERM_REFERENCE
            } else {
                0
            },
            ..position(poc)
        };
        parameters.ReferenceFrames.fill(VAPictureH264::INVALID);
        for (entry, reference) in parameters
            .ReferenceFrames
            .iter_mut()
            .zip(self.dpb.references())
        {
            *entry = va_reference(&reference);
        }
        let lists = ResolvedScalingLists::new(sps, &slice.pps);
        let zigzag = |diagonal: usize| diagonal.is_multiple_of(2);
        let matrices = VAIQMatrixBufferH264 {
            ScalingList4x4: lists.lists_4x4.map(|list| raster_order(&list, zigzag)),
            // The other lists are only for 4:4:4.
            ScalingList8x8: [0, 1].map(|i| raster_order(&lists.lists_8x8[i], zigzag)),
            va_reserved: [0; 4],
        };
        let buffers = vec![
            session.context.parameters(&parameters)?,
            session.context.parameters(&matrices)?,
        ];
        Ok(Job { target, buffers })
    }

    fn end_picture(
        &mut self,
        picture: Picture,
        pts_us: u64,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<()> {
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        let Job { target, buffers } = picture.job;
        session.context.render(&target, &buffers)?;
        let decoded = DecodedSurface {
            frame: SurfaceFrame::new(target, picture.slice.sps.crop_in_pixels()),
            pts_us,
        };
        self.dpb.end_picture(decoded, output)
    }

    fn add_slice(&self, job: &mut Job, slice: &Slice, nal: &[u8]) -> Result<()> {
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        let mut parameters = slice_parameters(&slice.header);
        parameters.slice_data_size = nal.len() as u32;
        parameters.slice_data_bit_offset = u16::try_from(slice.data_position.header_bits)
            .map_err(|_| Error::Unsupported("H.264 slice headers above 8 KiB"))?;
        let [list0, list1] = self.dpb.ref_pic_lists(slice)?;
        for (target, list) in [
            (&mut parameters.RefPicList0, list0),
            (&mut parameters.RefPicList1, list1),
        ] {
            target.fill(VAPictureH264::INVALID);
            for (target, reference) in target.iter_mut().zip(list) {
                if let Some(reference) = reference {
                    *target = va_reference(&reference);
                }
            }
        }
        job.add_slices(&session.context, &[parameters], nal)
    }
}

impl CodecDecoder for Decoder {
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<()> {
        let mut current: Option<Picture> = None;
        for nal in nal_units(packet) {
            let Unit::Slice(slice) = self.parser.parse(nal)? else {
                continue;
            };
            if slice.header.redundant_pic_cnt > 0 {
                continue;
            }
            let is_same_picture =
                |picture: &Picture| !slice.header.starts_new_picture(&picture.slice.header);
            let mut picture = match current.take() {
                Some(picture) if is_same_picture(&picture) => picture,
                previous => {
                    if let Some(previous) = previous {
                        self.end_picture(previous, pts_us, output)?;
                    }
                    Picture {
                        job: self.begin_picture(&slice, output)?,
                        slice: slice.clone(),
                    }
                }
            };
            self.add_slice(&mut picture.job, &slice, nal)?;
            picture.slice = slice;
            current = Some(picture);
        }
        match current {
            Some(picture) => self.end_picture(picture, pts_us, output),
            None => Ok(()),
        }
    }

    fn flush(&mut self, output: &mut Vec<DecodedSurface>) {
        self.dpb.flush(output);
    }
}

fn check_supported(sps: &Sps) -> Result<()> {
    if sps.chroma_format_idc != 1 {
        return Err(Error::Unsupported("H.264 chroma formats except 4:2:0"));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(Error::Unsupported("H.264 with more than 8 bits per sample"));
    }
    if sps.qpprime_y_zero_transform_bypass_flag {
        return Err(Error::Unsupported("lossless H.264"));
    }
    Ok(())
}

/// Returns a picture that only has a position in the output order.
fn position(poc: PicOrderCnt) -> VAPictureH264 {
    VAPictureH264 {
        flags: 0,
        TopFieldOrderCnt: poc.top,
        BottomFieldOrderCnt: poc.bottom,
        ..VAPictureH264::INVALID
    }
}

fn va_reference(reference: &Reference<'_, DecodedSurface>) -> VAPictureH264 {
    let (frame_idx, flags) = match reference.kind {
        ReferenceKind::ShortTerm => (
            reference.frame_num.into(),
            VA_PICTURE_H264_SHORT_TERM_REFERENCE,
        ),
        ReferenceKind::LongTerm(idx) => (idx.into(), VA_PICTURE_H264_LONG_TERM_REFERENCE),
    };
    VAPictureH264 {
        picture_id: reference.picture.frame.surface().id(),
        frame_idx,
        flags,
        ..position(reference.poc)
    }
}

fn picture_parameters(slice: &Slice) -> VAPictureParameterBufferH264 {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    let (width, height) = sps.coded_size();
    VAPictureParameterBufferH264 {
        picture_width_in_mbs_minus1: (width / 16 - 1) as u16,
        picture_height_in_mbs_minus1: (height / 16 - 1) as u16,
        num_ref_frames: sps.max_num_ref_frames,
        seq_fields: H264SeqFields {
            chroma_format_idc: sps.chroma_format_idc.into(),
            residual_colour_transform_flag: 0,
            gaps_in_frame_num_value_allowed_flag: sps.gaps_in_frame_num_value_allowed_flag.into(),
            frame_mbs_only_flag: sps.frame_mbs_only_flag.into(),
            mb_adaptive_frame_field_flag: sps.mb_adaptive_frame_field_flag.into(),
            direct_8x8_inference_flag: sps.direct_8x8_inference_flag.into(),
            // Table A-4.
            MinLumaBiPredSize8x8: (sps.level_idc >= 31).into(),
            log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4.into(),
            pic_order_cnt_type: sps.pic_order_cnt_type.into(),
            log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4.into(),
            delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero_flag.into(),
        }
        .pack(),
        pic_init_qp_minus26: pps.pic_init_qp_minus26,
        pic_init_qs_minus26: pps.pic_init_qs_minus26,
        chroma_qp_index_offset: pps.chroma_qp_index_offset,
        second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset(),
        pic_fields: H264PicFields {
            entropy_coding_mode_flag: pps.entropy_coding_mode_flag.into(),
            weighted_pred_flag: pps.weighted_pred_flag.into(),
            weighted_bipred_idc: pps.weighted_bipred_idc.into(),
            transform_8x8_mode_flag: pps
                .high
                .as_ref()
                .is_some_and(|high| high.transform_8x8_mode_flag)
                .into(),
            field_pic_flag: header.field_pic_flag.into(),
            constrained_intra_pred_flag: pps.constrained_intra_pred_flag.into(),
            pic_order_present_flag: pps.bottom_field_pic_order_in_frame_present_flag.into(),
            deblocking_filter_control_present_flag: pps
                .deblocking_filter_control_present_flag
                .into(),
            redundant_pic_cnt_present_flag: pps.redundant_pic_cnt_present_flag.into(),
            reference_pic_flag: (header.nal_ref_idc != 0).into(),
        }
        .pack(),
        frame_num: header.frame_num,
        ..Default::default()
    }
}

/// Returns the parameters of a slice, except its references and its data.
fn slice_parameters(header: &SliceHeader) -> VASliceParameterBufferH264 {
    let [l0, l1] = header.num_ref_idx_active();
    let mut parameters = VASliceParameterBufferH264 {
        slice_data_flag: VA_SLICE_DATA_FLAG_ALL,
        first_mb_in_slice: header.first_mb_in_slice as u16,
        slice_type: header.slice_type % 5,
        direct_spatial_mv_pred_flag: header.direct_spatial_mv_pred_flag.into(),
        num_ref_idx_l0_active_minus1: l0.saturating_sub(1) as u8,
        num_ref_idx_l1_active_minus1: l1.saturating_sub(1) as u8,
        cabac_init_idc: header.cabac_init_idc,
        slice_qp_delta: header.slice_qp_delta,
        disable_deblocking_filter_idc: header.disable_deblocking_filter_idc,
        slice_alpha_c0_offset_div2: header.slice_alpha_c0_offset_div2,
        slice_beta_offset_div2: header.slice_beta_offset_div2,
        ..Default::default()
    };
    if let Some(table) = &header.pred_weight_table {
        parameters.luma_log2_weight_denom = table.luma_log2_weight_denom;
        parameters.chroma_log2_weight_denom = table.chroma_log2_weight_denom;
        set_weights(&mut parameters.l0, table, 0);
        set_weights(&mut parameters.l1, table, 1);
    }
    parameters
}

fn set_weights(target: &mut H264Weights, table: &PredWeightTable, list: usize) {
    let weights = &table.weights[list];
    target.luma_weight_flag = (!weights.is_empty()).into();
    target.chroma_weight_flag = target.luma_weight_flag;
    for (i, weight) in weights.iter().enumerate().take(32) {
        let luma = weight.luma.map(|w| (w.weight.into(), w.offset.into()));
        (target.luma_weight[i], target.luma_offset[i]) =
            luma.unwrap_or((1 << table.luma_log2_weight_denom, 0));
        for component in 0..2 {
            let chroma = weight
                .chroma
                .map(|w| (w[component].weight.into(), w[component].offset.into()));
            (
                target.chroma_weight[i][component],
                target.chroma_offset[i][component],
            ) = chroma.unwrap_or((1 << table.chroma_log2_weight_denom, 0));
        }
    }
}

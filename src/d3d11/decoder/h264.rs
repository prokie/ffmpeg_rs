//! H.264 decoding.

use std::sync::Arc;

use super::{Buffer, CodecDecoder, DecodedTexture, Job, Session, Slices};
use crate::bitstream::h264::{Dpb, Parser, ReferenceKind, ResolvedScalingLists, Slice, Unit};
use crate::bitstream::{SliceKind, nal_units};
use crate::codec::Codec;
use crate::d3d11::device::Device;
use crate::d3d11::ffi::*;
use crate::d3d11::texture::TextureFrame;
use crate::error::{Error, Result};
use crate::hardware::check_h264;

pub(super) struct Decoder {
    device: Device,
    parser: Parser,
    dpb: Dpb<DecodedTexture>,
    session: Option<Session>,
}

/// A picture whose slices are being collected.
struct Picture {
    job: Job,
    parameters: DXVA_PicParams_H264,
    matrices: DXVA_Qmatrix_H264,
    slice: Box<Slice>,
    /// Whether all slices so far are I slices.
    is_intra: bool,
}

impl Decoder {
    pub(super) fn new(device: Device, low_delay: bool) -> Self {
        Self {
            device,
            parser: Parser::new(),
            dpb: Dpb::new(low_delay),
            session: None,
        }
    }

    fn begin_picture(
        &mut self,
        slice: &Slice,
        output: &mut Vec<DecodedTexture>,
    ) -> Result<Picture> {
        let sps = &*slice.sps;
        check_h264(sps)?;
        if slice.header.first_mb_in_slice != 0 {
            // The start of the picture was lost.
            return Err(Error::MissingReference);
        }
        let poc = self.dpb.begin_picture(slice, output)?;
        let session = Session::prepare(
            &mut self.session,
            &self.device,
            Codec::H264,
            sps.coded_size(),
            sps.max_dec_frame_buffering(),
        )?;
        let target = Arc::new(session.textures.acquire()?);

        let mut parameters = picture_parameters(slice);
        parameters.CurrPic = target.index() as DXVA_PicEntry;
        parameters.CurrFieldOrderCnt = [poc.top, poc.bottom];
        parameters.StatusReportFeedbackNumber = session.next_feedback_number();
        parameters.RefFrameList = [DXVA_INVALID_PICTURE; 16];
        for (i, reference) in self.dpb.references().enumerate().take(16) {
            let index = session.index_of(&reference.picture.frame)?;
            let (is_long_term, frame_num) = match reference.kind {
                ReferenceKind::ShortTerm => (0, reference.frame_num),
                ReferenceKind::LongTerm(idx) => (1, idx.into()),
            };
            parameters.RefFrameList[i] = index | is_long_term << 7;
            parameters.FieldOrderCntList[i] = [reference.poc.top, reference.poc.bottom];
            parameters.FrameNumList[i] = frame_num;
            // Both fields are used.
            parameters.UsedForReferenceFlags |= 3 << (2 * i);
        }
        let lists = ResolvedScalingLists::new(sps, &slice.pps);
        Ok(Picture {
            job: Job {
                target,
                slices: Slices::default(),
            },
            parameters,
            matrices: DXVA_Qmatrix_H264 {
                bScalingLists4x4: lists.lists_4x4,
                // The other lists are only for 4:4:4.
                bScalingLists8x8: [lists.lists_8x8[0], lists.lists_8x8[1]],
            },
            slice: Box::new(slice.clone()),
            is_intra: true,
        })
    }

    fn end_picture(
        &mut self,
        mut picture: Picture,
        pts_us: u64,
        output: &mut Vec<DecodedTexture>,
    ) -> Result<()> {
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        let sps = &*picture.slice.sps;
        let (width, height) = sps.coded_size();
        let mut flags = picture_flags(&picture.slice);
        flags.IntraPicFlag = picture.is_intra.into();
        picture.parameters.wBitFields = flags.pack();

        let Job { target, mut slices } = picture.job;
        let [locations, bitstream] = slices.finish(width / 16 * (height / 16));
        session.decode(
            &target,
            &[
                Buffer::parameters(&[picture.parameters]),
                Buffer::parameters(&[picture.matrices]),
                bitstream,
                locations,
            ],
        )?;
        let decoded = DecodedTexture {
            frame: TextureFrame::new(target, sps.coded_size(), sps.crop_in_pixels()),
            pts_us,
        };
        self.dpb.end_picture(decoded, output)
    }

    fn add_slice(&self, picture: &mut Picture, slice: Box<Slice>, nal: &[u8]) -> Result<()> {
        // The driver makes the reference lists itself, but doesn't tell if pictures are missing.
        self.dpb.ref_pic_lists(&slice)?;
        picture.is_intra &= slice.header.kind() == SliceKind::I;
        picture.job.slices.add(nal);
        picture.slice = slice;
        Ok(())
    }
}

impl CodecDecoder for Decoder {
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedTexture>,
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
                    self.begin_picture(&slice, output)?
                }
            };
            self.add_slice(&mut picture, slice, nal)?;
            current = Some(picture);
        }
        match current {
            Some(picture) => self.end_picture(picture, pts_us, output),
            None => Ok(()),
        }
    }

    fn flush(&mut self, output: &mut Vec<DecodedTexture>) {
        self.dpb.flush(output);
    }
}

/// Returns the parameters of a picture, except its flags, its number, and its references.
fn picture_parameters(slice: &Slice) -> DXVA_PicParams_H264 {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    let (width, height) = sps.coded_size();
    DXVA_PicParams_H264 {
        wFrameWidthInMbsMinus1: (width / 16 - 1) as u16,
        wFrameHeightInMbsMinus1: (height / 16 - 1) as u16,
        num_ref_frames: sps.max_num_ref_frames,
        // A value that tells the driver that this follows the final DXVA specification.
        Reserved16Bits: 3,
        pic_init_qs_minus26: pps.pic_init_qs_minus26,
        chroma_qp_index_offset: pps.chroma_qp_index_offset,
        second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset(),
        // The following fields are present.
        ContinuationFlag: 1,
        pic_init_qp_minus26: pps.pic_init_qp_minus26,
        num_ref_idx_l0_active_minus1: pps.num_ref_idx_default_active_minus1[0],
        num_ref_idx_l1_active_minus1: pps.num_ref_idx_default_active_minus1[1],
        frame_num: header.frame_num,
        log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4,
        pic_order_cnt_type: sps.pic_order_cnt_type,
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero_flag.into(),
        direct_8x8_inference_flag: sps.direct_8x8_inference_flag.into(),
        entropy_coding_mode_flag: pps.entropy_coding_mode_flag.into(),
        pic_order_present_flag: pps.bottom_field_pic_order_in_frame_present_flag.into(),
        deblocking_filter_control_present_flag: pps.deblocking_filter_control_present_flag.into(),
        redundant_pic_cnt_present_flag: pps.redundant_pic_cnt_present_flag.into(),
        ..Default::default()
    }
}

fn picture_flags(slice: &Slice) -> DXVA_PicParams_H264_Flags {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    DXVA_PicParams_H264_Flags {
        field_pic_flag: header.field_pic_flag.into(),
        MbaffFrameFlag: (sps.mb_adaptive_frame_field_flag && !header.field_pic_flag).into(),
        chroma_format_idc: sps.chroma_format_idc.into(),
        RefPicFlag: (header.nal_ref_idc != 0).into(),
        constrained_intra_pred_flag: pps.constrained_intra_pred_flag.into(),
        weighted_pred_flag: pps.weighted_pred_flag.into(),
        weighted_bipred_idc: pps.weighted_bipred_idc.into(),
        // There are no slice groups.
        MbsConsecutiveFlag: 1,
        frame_mbs_only_flag: sps.frame_mbs_only_flag.into(),
        transform_8x8_mode_flag: pps
            .high
            .as_ref()
            .is_some_and(|high| high.transform_8x8_mode_flag)
            .into(),
        // Table A-4.
        MinLumaBipredSize8x8Flag: (sps.level_idc >= 31).into(),
        ..Default::default()
    }
}

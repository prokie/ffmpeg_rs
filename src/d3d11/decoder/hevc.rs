//! HEVC decoding.

use std::sync::Arc;

use super::{Buffer, CodecDecoder, DecodedTexture, Job, Session, Slices};
use crate::bitstream::hevc::{
    Dpb, Parser, Pps, ResolvedScalingLists, Slice, Sps, Unit, fill_tile_sizes,
};
use crate::bitstream::nal_units;
use crate::codec::Codec;
use crate::d3d11::device::Device;
use crate::d3d11::ffi::*;
use crate::d3d11::texture::TextureFrame;
use crate::error::{Error, Result};
use crate::hardware::check_hevc;

pub(super) struct Decoder {
    device: Device,
    parser: Parser,
    dpb: Dpb<DecodedTexture>,
    session: Option<Session>,
}

/// A picture whose slices are being collected.
struct Picture {
    job: Job,
    parameters: DXVA_PicParams_HEVC,
    matrices: Option<DXVA_Qmatrix_HEVC>,
    sps: Arc<Sps>,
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

    /// Returns `None` if the picture has to be skipped.
    fn begin_picture(
        &mut self,
        slice: &Slice,
        output: &mut Vec<DecodedTexture>,
    ) -> Result<Option<Picture>> {
        let sps = &*slice.sps;
        check_hevc(sps, &slice.pps)?;
        let Some(poc) = self.dpb.begin_picture(slice, output)? else {
            return Ok(None);
        };
        let limits = sps.sub_layer_ordering.highest();
        let session = Session::prepare(
            &mut self.session,
            &self.device,
            Codec::Hevc,
            sps.coded_size(),
            usize::from(limits.max_dec_pic_buffering_minus1) + 1,
        )?;
        let target = Arc::new(session.textures.acquire()?);

        let mut parameters = picture_parameters(slice);
        parameters.CurrPic = target.index() as DXVA_PicEntry;
        parameters.CurrPicOrderCntVal = poc;
        parameters.StatusReportFeedbackNumber = session.next_feedback_number();
        parameters.RefPicList = [DXVA_INVALID_PICTURE; 15];
        // The indices of the pictures in `RefPicList`, without the flags.
        let mut indices = Vec::new();
        for (i, reference) in self.dpb.references().enumerate().take(15) {
            let index = session.index_of(&reference.picture.frame)?;
            parameters.RefPicList[i] = index | u8::from(reference.is_long_term) << 7;
            parameters.PicOrderCntValList[i] = reference.poc;
            indices.push(index);
        }
        let mut sets = [[DXVA_INVALID_PICTURE; 8]; 3];
        for (target, set) in sets.iter_mut().zip(self.dpb.reference_sets()) {
            for (target, reference) in target.iter_mut().zip(set) {
                let index = session.index_of(&reference.picture.frame)?;
                let position = indices.iter().position(|&other| other == index);
                *target = position.ok_or(Error::MissingReference)? as u8;
            }
        }
        [
            parameters.RefPicSetStCurrBefore,
            parameters.RefPicSetStCurrAfter,
            parameters.RefPicSetLtCurr,
        ] = sets;
        let matrices = ResolvedScalingLists::new(sps, &slice.pps).map(|lists| DXVA_Qmatrix_HEVC {
            ucScalingLists0: lists.lists_4x4,
            ucScalingLists1: lists.lists_8x8,
            ucScalingLists2: lists.lists_16x16,
            ucScalingLists3: lists.lists_32x32,
            ucScalingListDCCoefSizeID2: lists.dc_16x16,
            ucScalingListDCCoefSizeID3: lists.dc_32x32,
        });
        Ok(Some(Picture {
            job: Job {
                target,
                slices: Slices::default(),
            },
            parameters,
            matrices,
            sps: Arc::clone(&slice.sps),
        }))
    }

    fn end_picture(
        &mut self,
        picture: Picture,
        pts_us: u64,
        output: &mut Vec<DecodedTexture>,
    ) -> Result<()> {
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        let Job { target, mut slices } = picture.job;
        let parameters = [picture.parameters];
        let matrices = picture.matrices.as_slice();
        let mut buffers = vec![Buffer::parameters(&parameters)];
        if !matrices.is_empty() {
            buffers.push(Buffer::parameters(matrices));
        }
        buffers.extend(slices.finish(0));
        session.decode(&target, &buffers)?;
        let sps = &*picture.sps;
        let decoded = DecodedTexture {
            frame: TextureFrame::new(target, sps.coded_size(), sps.crop_in_pixels()),
            pts_us,
        };
        self.dpb.end_picture(decoded, output)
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
        let mut is_skipping = false;
        for nal in nal_units(packet) {
            let Unit::Slice(slice) = self.parser.parse(nal)? else {
                continue;
            };
            if slice.header.first_slice_segment_in_pic_flag {
                if let Some(previous) = current.take() {
                    self.end_picture(previous, pts_us, output)?;
                }
                current = self.begin_picture(&slice, output)?;
                is_skipping = current.is_none();
            }
            match &mut current {
                Some(picture) => {
                    // The driver makes the reference lists itself, but doesn't tell if pictures
                    // are missing.
                    self.dpb.ref_pic_lists(&slice)?;
                    picture.job.slices.add(nal);
                }
                None if is_skipping => {}
                // The start of the picture was lost.
                None => return Err(Error::MissingReference),
            }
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

/// Returns the parameters of a picture, except its number and its references.
fn picture_parameters(slice: &Slice) -> DXVA_PicParams_HEVC {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    let (width, height) = sps.coded_size();
    let min_block_log2_size = sps.log2_min_luma_coding_block_size_minus3 + 3;
    let deblocking = pps.deblocking_filter_control.as_ref();
    let mut parameters = DXVA_PicParams_HEVC {
        PicWidthInMinCbsY: (width >> min_block_log2_size) as u16,
        PicHeightInMinCbsY: (height >> min_block_log2_size) as u16,
        wFormatAndSequenceInfoFlags: DXVA_PicParams_HEVC_Format {
            chroma_format_idc: sps.chroma_format_idc.into(),
            separate_colour_plane_flag: sps.separate_colour_plane_flag.into(),
            bit_depth_luma_minus8: sps.bit_depth_luma_minus8.into(),
            bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8.into(),
            log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4.into(),
            // Optional hints.
            NoPicReorderingFlag: 0,
            NoBiPredFlag: 0,
        }
        .pack(),
        sps_max_dec_pic_buffering_minus1: sps
            .sub_layer_ordering
            .highest()
            .max_dec_pic_buffering_minus1,
        log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
        log2_min_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_transform_block_size: sps.log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
        num_short_term_ref_pic_sets: sps.short_term_ref_pic_sets.len() as u8,
        num_long_term_ref_pics_sps: sps.long_term_ref_pics.len() as u8,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_default_active_minus1[0],
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_default_active_minus1[1],
        init_qp_minus26: pps.init_qp_minus26,
        dwCodingParamToolFlags: sequence_flags(sps, pps).pack(),
        dwCodingSettingPicturePropertyFlags: picture_flags(slice).pack(),
        pps_cb_qp_offset: pps.pps_cb_qp_offset,
        pps_cr_qp_offset: pps.pps_cr_qp_offset,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth.unwrap_or(0),
        pps_beta_offset_div2: deblocking.map_or(0, |d| d.pps_beta_offset_div2),
        pps_tc_offset_div2: deblocking.map_or(0, |d| d.pps_tc_offset_div2),
        log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
        ..Default::default()
    };
    if header.short_term_ref_pic_set_idx.is_none() {
        // The set is in the slice header.
        parameters.wNumBitsForShortTermRPSInSlice = slice.short_term_ref_pic_set_bits as u16;
        if let Some(prediction) = &header.short_term_ref_pic_set.prediction {
            // There is one more entry, for the picture that the other set belongs to.
            parameters.ucNumDeltaPocsOfRefRpsIdx = prediction.flags.len().saturating_sub(1) as u8;
        }
    }
    if let Some(tiles) = &pps.tiles {
        parameters.num_tile_columns_minus1 = tiles.num_tile_columns_minus1;
        parameters.num_tile_rows_minus1 = tiles.num_tile_rows_minus1;
        if let Some(sizes) = &tiles.explicit_sizes {
            let (width, height) = sps.size_in_ctbs();
            let (mut columns, mut rows) = ([0; 19], [0; 21]);
            fill_tile_sizes(
                &mut columns,
                Some(&*sizes.column_width_minus1),
                tiles.num_tile_columns_minus1,
                width,
            );
            fill_tile_sizes(
                &mut rows,
                Some(&*sizes.row_height_minus1),
                tiles.num_tile_rows_minus1,
                height,
            );
            parameters.column_width_minus1 = columns;
            parameters.row_height_minus1 = rows;
        }
    }
    parameters
}

fn sequence_flags(sps: &Sps, pps: &Pps) -> DXVA_PicParams_HEVC_Tools {
    let pcm = sps.pcm.as_ref();
    DXVA_PicParams_HEVC_Tools {
        scaling_list_enabled_flag: sps.scaling_list_enabled_flag.into(),
        amp_enabled_flag: sps.amp_enabled_flag.into(),
        sample_adaptive_offset_enabled_flag: sps.sample_adaptive_offset_enabled_flag.into(),
        pcm_enabled_flag: pcm.is_some().into(),
        pcm_sample_bit_depth_luma_minus1: pcm
            .map_or(0, |p| p.pcm_sample_bit_depth_luma_minus1.into()),
        pcm_sample_bit_depth_chroma_minus1: pcm
            .map_or(0, |p| p.pcm_sample_bit_depth_chroma_minus1.into()),
        log2_min_pcm_luma_coding_block_size_minus3: pcm
            .map_or(0, |p| p.log2_min_pcm_luma_coding_block_size_minus3.into()),
        log2_diff_max_min_pcm_luma_coding_block_size: pcm
            .map_or(0, |p| p.log2_diff_max_min_pcm_luma_coding_block_size.into()),
        pcm_loop_filter_disabled_flag: pcm.is_some_and(|p| p.pcm_loop_filter_disabled_flag).into(),
        long_term_ref_pics_present_flag: sps.long_term_ref_pics_present_flag.into(),
        sps_temporal_mvp_enabled_flag: sps.sps_temporal_mvp_enabled_flag.into(),
        strong_intra_smoothing_enabled_flag: sps.strong_intra_smoothing_enabled_flag.into(),
        dependent_slice_segments_enabled_flag: pps.dependent_slice_segments_enabled_flag.into(),
        output_flag_present_flag: pps.output_flag_present_flag.into(),
        num_extra_slice_header_bits: pps.num_extra_slice_header_bits.into(),
        sign_data_hiding_enabled_flag: pps.sign_data_hiding_enabled_flag.into(),
        cabac_init_present_flag: pps.cabac_init_present_flag.into(),
    }
}

fn picture_flags(slice: &Slice) -> DXVA_PicParams_HEVC_Picture {
    let (pps, nal_type) = (&*slice.pps, slice.header.nal_type);
    let tiles = pps.tiles.as_ref();
    let deblocking = pps.deblocking_filter_control.as_ref();
    DXVA_PicParams_HEVC_Picture {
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
        IrapPicFlag: nal_type.is_irap().into(),
        IdrPicFlag: nal_type.is_idr().into(),
        IntraPicFlag: nal_type.is_irap().into(),
    }
}

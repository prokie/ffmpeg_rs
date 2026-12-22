//! HEVC decoding.

use std::sync::Arc;

use super::{CodecDecoder, DecodedSurface, Job, Session, raster_order};
use crate::bitstream::hevc::{
    Dpb, Parser, Pps, PredWeightTable, Reference, ReferenceUse, ResolvedScalingLists, Slice,
    SliceHeader, Sps, Unit,
};
use crate::bitstream::nal_units;
use crate::codec::Codec;
use crate::error::{Error, Result};
use crate::vaapi::display::{Display, profiles};
use crate::vaapi::ffi::*;
use crate::vaapi::surface::SurfaceFrame;

/// Marks unused entries of reference picture lists.
const NO_REFERENCE: u8 = 0xff;

pub(super) struct Decoder {
    display: Display,
    parser: Parser,
    dpb: Dpb<DecodedSurface>,
    session: Option<Session>,
}

/// A picture whose slices are being collected.
struct Picture<'a> {
    job: Job,
    sps: Arc<Sps>,
    /// Indices in `ReferenceFrames` refer to these surfaces.
    references: Vec<VASurfaceID>,
    slices: Vec<(VASliceParameterBufferHEVC, &'a [u8])>,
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

    /// Returns `None` if the picture has to be skipped.
    fn begin_picture<'a>(
        &mut self,
        slice: &Slice,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<Option<Picture<'a>>> {
        let sps = &*slice.sps;
        check_supported(sps, &slice.pps)?;
        let Some(poc) = self.dpb.begin_picture(slice, output)? else {
            return Ok(None);
        };
        let (profiles, size) = (profiles(Codec::Hevc), sps.coded_size());
        let session = Session::prepare(&mut self.session, &self.display, profiles, size)?;
        let target = Arc::new(session.surfaces.acquire()?);

        let mut parameters = picture_parameters(slice);
        parameters.CurrPic = VAPictureHEVC {
            picture_id: target.id(),
            pic_order_cnt: poc,
            flags: 0,
            ..VAPictureHEVC::INVALID
        };
        parameters.ReferenceFrames.fill(VAPictureHEVC::INVALID);
        let mut references = Vec::new();
        for (entry, reference) in parameters
            .ReferenceFrames
            .iter_mut()
            .zip(self.dpb.references())
        {
            *entry = va_reference(&reference);
            references.push(entry.picture_id);
        }
        let mut buffers = vec![session.context.parameters(&parameters)?];
        if let Some(lists) = ResolvedScalingLists::new(sps, &slice.pps) {
            let matrices = matrices(&lists);
            buffers.push(session.context.parameters(&matrices)?);
        }
        Ok(Some(Picture {
            job: Job { target, buffers },
            sps: Arc::clone(&slice.sps),
            references,
            slices: Vec::new(),
        }))
    }

    fn end_picture(
        &mut self,
        mut picture: Picture<'_>,
        pts_us: u64,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<()> {
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        if let Some((last, _)) = picture.slices.last_mut() {
            last.LongSliceFlags |= HevcLongSliceFlags {
                LastSliceOfPic: 1,
                ..Default::default()
            }
            .pack();
        }
        let mut job = picture.job;
        for (parameters, nal) in &picture.slices {
            job.add_slices(&session.context, std::slice::from_ref(parameters), nal)?;
        }
        session.context.render(&job.target, &job.buffers)?;
        let decoded = DecodedSurface {
            frame: SurfaceFrame::new(job.target, picture.sps.crop_in_pixels()),
            pts_us,
        };
        self.dpb.end_picture(decoded, output)
    }

    fn add_slice<'a>(&self, picture: &mut Picture<'a>, slice: &Slice, nal: &'a [u8]) -> Result<()> {
        let mut parameters = slice_parameters(&slice.header);
        parameters.slice_data_size = nal.len() as u32;
        let position = slice.data_position;
        parameters.slice_data_byte_offset = (position.header_bits / 8) as u32;
        parameters.slice_data_num_emu_prevn_bytes = position.emulation_prevention_bytes as u16;
        parameters.RefPicList = [[NO_REFERENCE; 15]; 2];
        let lists = self.dpb.ref_pic_lists(slice)?;
        for (target, list) in parameters.RefPicList.iter_mut().zip(lists) {
            for (target, reference) in target.iter_mut().zip(list) {
                let id = reference.picture.frame.surface().id();
                let index = picture.references.iter().position(|&other| other == id);
                *target = index.ok_or(Error::MissingReference)? as u8;
            }
        }
        picture.slices.push((parameters, nal));
        Ok(())
    }
}

impl CodecDecoder for Decoder {
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<()> {
        let mut current: Option<Picture<'_>> = None;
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
                Some(picture) => self.add_slice(picture, &slice, nal)?,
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

    fn flush(&mut self, output: &mut Vec<DecodedSurface>) {
        self.dpb.flush(output);
    }
}

fn check_supported(sps: &Sps, pps: &Pps) -> Result<()> {
    if sps.chroma_format_idc != 1 {
        return Err(Error::Unsupported("HEVC chroma formats except 4:2:0"));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(Error::Unsupported("HEVC with more than 8 bits per sample"));
    }
    // Streams may contain the extensions without using them.
    let has_extension = sps.range_extension.unwrap_or_default() != Default::default()
        || pps
            .range_extension
            .as_ref()
            .is_some_and(|e| *e != Default::default());
    if has_extension {
        return Err(Error::Unsupported("HEVC range extensions"));
    }
    Ok(())
}

fn va_reference(reference: &Reference<'_, DecodedSurface>) -> VAPictureHEVC {
    let usage = match reference.usage {
        ReferenceUse::ShortTermBefore => VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE,
        ReferenceUse::ShortTermAfter => VA_PICTURE_HEVC_RPS_ST_CURR_AFTER,
        ReferenceUse::LongTerm => VA_PICTURE_HEVC_RPS_LT_CURR,
        ReferenceUse::Later => 0,
    };
    let long_term = if reference.is_long_term {
        VA_PICTURE_HEVC_LONG_TERM_REFERENCE
    } else {
        0
    };
    VAPictureHEVC {
        picture_id: reference.picture.frame.surface().id(),
        pic_order_cnt: reference.poc,
        flags: usage | long_term,
        ..VAPictureHEVC::INVALID
    }
}

fn picture_parameters(slice: &Slice) -> VAPictureParameterBufferHEVC {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    let pcm = sps.pcm.as_ref();
    let tiles = pps.tiles.as_ref();
    let deblocking = pps.deblocking_filter_control.as_ref();
    let mut parameters = VAPictureParameterBufferHEVC {
        pic_width_in_luma_samples: sps.pic_width_in_luma_samples,
        pic_height_in_luma_samples: sps.pic_height_in_luma_samples,
        pic_fields: HevcPicFields {
            chroma_format_idc: sps.chroma_format_idc.into(),
            separate_colour_plane_flag: sps.separate_colour_plane_flag.into(),
            pcm_enabled_flag: pcm.is_some().into(),
            scaling_list_enabled_flag: sps.scaling_list_enabled_flag.into(),
            transform_skip_enabled_flag: pps.transform_skip_enabled_flag.into(),
            amp_enabled_flag: sps.amp_enabled_flag.into(),
            strong_intra_smoothing_enabled_flag: sps.strong_intra_smoothing_enabled_flag.into(),
            sign_data_hiding_enabled_flag: pps.sign_data_hiding_enabled_flag.into(),
            constrained_intra_pred_flag: pps.constrained_intra_pred_flag.into(),
            cu_qp_delta_enabled_flag: pps.diff_cu_qp_delta_depth.is_some().into(),
            weighted_pred_flag: pps.weighted_pred_flag.into(),
            weighted_bipred_flag: pps.weighted_bipred_flag.into(),
            transquant_bypass_enabled_flag: pps.transquant_bypass_enabled_flag.into(),
            tiles_enabled_flag: tiles.is_some().into(),
            entropy_coding_sync_enabled_flag: pps.entropy_coding_sync_enabled_flag.into(),
            pps_loop_filter_across_slices_enabled_flag: pps
                .pps_loop_filter_across_slices_enabled_flag
                .into(),
            loop_filter_across_tiles_enabled_flag: tiles
                .is_some_and(|t| t.loop_filter_across_tiles_enabled_flag)
                .into(),
            pcm_loop_filter_disabled_flag: pcm
                .is_some_and(|p| p.pcm_loop_filter_disabled_flag)
                .into(),
            // Optional hints.
            NoPicReorderingFlag: 0,
            NoBiPredFlag: 0,
        }
        .pack(),
        sps_max_dec_pic_buffering_minus1: sps
            .sub_layer_ordering
            .highest()
            .max_dec_pic_buffering_minus1,
        pcm_sample_bit_depth_luma_minus1: pcm.map_or(0, |p| p.pcm_sample_bit_depth_luma_minus1),
        pcm_sample_bit_depth_chroma_minus1: pcm.map_or(0, |p| p.pcm_sample_bit_depth_chroma_minus1),
        log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
        log2_min_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_transform_block_size: sps.log2_diff_max_min_luma_transform_block_size,
        log2_min_pcm_luma_coding_block_size_minus3: pcm
            .map_or(0, |p| p.log2_min_pcm_luma_coding_block_size_minus3),
        log2_diff_max_min_pcm_luma_coding_block_size: pcm
            .map_or(0, |p| p.log2_diff_max_min_pcm_luma_coding_block_size),
        max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
        max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
        init_qp_minus26: pps.init_qp_minus26,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth.unwrap_or(0),
        pps_cb_qp_offset: pps.pps_cb_qp_offset,
        pps_cr_qp_offset: pps.pps_cr_qp_offset,
        log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
        slice_parsing_fields: HevcSliceParsingFields {
            lists_modification_present_flag: pps.lists_modification_present_flag.into(),
            long_term_ref_pics_present_flag: sps.long_term_ref_pics_present_flag.into(),
            sps_temporal_mvp_enabled_flag: sps.sps_temporal_mvp_enabled_flag.into(),
            cabac_init_present_flag: pps.cabac_init_present_flag.into(),
            output_flag_present_flag: pps.output_flag_present_flag.into(),
            dependent_slice_segments_enabled_flag: pps.dependent_slice_segments_enabled_flag.into(),
            pps_slice_chroma_qp_offsets_present_flag: pps
                .pps_slice_chroma_qp_offsets_present_flag
                .into(),
            sample_adaptive_offset_enabled_flag: sps.sample_adaptive_offset_enabled_flag.into(),
            deblocking_filter_override_enabled_flag: deblocking
                .is_some_and(|d| d.deblocking_filter_override_enabled_flag)
                .into(),
            pps_disable_deblocking_filter_flag: deblocking
                .is_some_and(|d| d.pps_deblocking_filter_disabled_flag)
                .into(),
            slice_segment_header_extension_present_flag: pps
                .slice_segment_header_extension_present_flag
                .into(),
            RapPicFlag: header.nal_type.is_irap().into(),
            IdrPicFlag: header.nal_type.is_idr().into(),
            IntraPicFlag: header.nal_type.is_irap().into(),
        }
        .pack(),
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        num_short_term_ref_pic_sets: sps.short_term_ref_pic_sets.len() as u8,
        num_long_term_ref_pic_sps: sps.long_term_ref_pics.len() as u8,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_default_active_minus1[0],
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_default_active_minus1[1],
        pps_beta_offset_div2: deblocking.map_or(0, |d| d.pps_beta_offset_div2),
        pps_tc_offset_div2: deblocking.map_or(0, |d| d.pps_tc_offset_div2),
        num_extra_slice_header_bits: pps.num_extra_slice_header_bits,
        st_rps_bits: slice.short_term_ref_pic_set_bits as u32,
        ..Default::default()
    };
    if let Some(tiles) = tiles {
        parameters.num_tile_columns_minus1 = tiles.num_tile_columns_minus1;
        parameters.num_tile_rows_minus1 = tiles.num_tile_rows_minus1;
        let (width, height) = sps.size_in_ctbs();
        let sizes = tiles.explicit_sizes.as_ref();
        fill_tile_sizes(
            &mut parameters.column_width_minus1,
            sizes.map(|sizes| &*sizes.column_width_minus1),
            tiles.num_tile_columns_minus1,
            width,
        );
        fill_tile_sizes(
            &mut parameters.row_height_minus1,
            sizes.map(|sizes| &*sizes.row_height_minus1),
            tiles.num_tile_rows_minus1,
            height,
        );
    }
    parameters
}

/// Sets the sizes of tile columns or rows, which split `total` coding tree blocks. All sizes except
/// the last are in `explicit`, or the tiles have about the same size.
fn fill_tile_sizes(target: &mut [u16], explicit: Option<&[u16]>, count_minus1: u8, total: u32) {
    let count = u32::from(count_minus1) + 1;
    let mut start = 0;
    for (i, target) in (0..count).zip(target) {
        let explicit = explicit.and_then(|sizes| sizes.get(i as usize));
        let end = match explicit {
            Some(&size_minus1) => start + u32::from(size_minus1) + 1,
            // Equations 6-3 and 6-4.
            None => (i + 1) * total / count,
        };
        *target = end.saturating_sub(start + 1) as u16;
        start = end;
    }
}

fn matrices(lists: &ResolvedScalingLists) -> VAIQMatrixBufferHEVC {
    fn reorder<const N: usize>(list: [u8; N]) -> [u8; N] {
        raster_order(&list, |_| true)
    }
    VAIQMatrixBufferHEVC {
        ScalingList4x4: lists.lists_4x4.map(reorder),
        ScalingList8x8: lists.lists_8x8.map(reorder),
        ScalingList16x16: lists.lists_16x16.map(reorder),
        ScalingList32x32: lists.lists_32x32.map(reorder),
        ScalingListDC16x16: lists.dc_16x16,
        ScalingListDC32x32: lists.dc_32x32,
        va_reserved: [0; 4],
    }
}

/// Returns the parameters of a slice, except its references and its data.
fn slice_parameters(header: &SliceHeader) -> VASliceParameterBufferHEVC {
    let [l0, l1] = header.num_ref_idx_active();
    let mut parameters = VASliceParameterBufferHEVC {
        slice_data_flag: VA_SLICE_DATA_FLAG_ALL,
        slice_segment_address: header.slice_segment_address,
        LongSliceFlags: HevcLongSliceFlags {
            // Set when all slices are known.
            LastSliceOfPic: 0,
            dependent_slice_segment_flag: header.dependent_slice_segment_flag.into(),
            slice_type: header.slice_type.into(),
            color_plane_id: header.colour_plane_id.into(),
            slice_sao_luma_flag: header.slice_sao_luma_flag.into(),
            slice_sao_chroma_flag: header.slice_sao_chroma_flag.into(),
            mvd_l1_zero_flag: header.mvd_l1_zero_flag.into(),
            cabac_init_flag: header.cabac_init_flag.into(),
            slice_temporal_mvp_enabled_flag: header.slice_temporal_mvp_enabled_flag.into(),
            slice_deblocking_filter_disabled_flag: header
                .slice_deblocking_filter_disabled_flag
                .into(),
            collocated_from_l0_flag: header.collocated_from_l0_flag.into(),
            slice_loop_filter_across_slices_enabled_flag: header
                .slice_loop_filter_across_slices_enabled_flag
                .into(),
        }
        .pack(),
        collocated_ref_idx: if header.slice_temporal_mvp_enabled_flag {
            header.collocated_ref_idx
        } else {
            NO_REFERENCE
        },
        num_ref_idx_l0_active_minus1: l0.saturating_sub(1) as u8,
        num_ref_idx_l1_active_minus1: l1.saturating_sub(1) as u8,
        slice_qp_delta: header.slice_qp_delta,
        slice_cb_qp_offset: header.slice_cb_qp_offset,
        slice_cr_qp_offset: header.slice_cr_qp_offset,
        slice_beta_offset_div2: header.slice_beta_offset_div2,
        slice_tc_offset_div2: header.slice_tc_offset_div2,
        five_minus_max_num_merge_cand: header.five_minus_max_num_merge_cand,
        ..Default::default()
    };
    if let Some(table) = &header.pred_weight_table {
        parameters.luma_log2_weight_denom = table.luma_log2_weight_denom;
        parameters.delta_chroma_log2_weight_denom = table.delta_chroma_log2_weight_denom;
        parameters.l0 = weights(table, 0);
        parameters.l1 = weights(table, 1);
    }
    parameters
}

fn weights(table: &PredWeightTable, list: usize) -> HevcWeights {
    let mut out = HevcWeights::default();
    let chroma_log2_denom =
        i32::from(table.luma_log2_weight_denom) + i32::from(table.delta_chroma_log2_weight_denom);
    for (i, weight) in table.weights[list].iter().enumerate().take(15) {
        if let Some(luma) = weight.luma {
            out.delta_luma_weight[i] = luma.delta_luma_weight;
            out.luma_offset[i] = luma.luma_offset as i8;
        }
        for (component, chroma) in weight.chroma.iter().flatten().enumerate() {
            // `ChromaOffsetL0` (equation 7-56) for 8-bit samples.
            let factor = (1 << chroma_log2_denom) + i32::from(chroma.delta_chroma_weight);
            let offset = 128 + chroma.delta_chroma_offset - ((128 * factor) >> chroma_log2_denom);
            out.delta_chroma_weight[i][component] = chroma.delta_chroma_weight;
            out.ChromaOffset[i][component] = offset.clamp(-128, 127) as i8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::hevc::{ChromaWeight, PredWeight};

    #[test]
    fn tile_sizes_add_up() {
        let mut sizes = [0; 19];
        fill_tile_sizes(&mut sizes, None, 3, 30);
        assert_eq!(sizes[..5], [6, 7, 6, 7, 0]);
        fill_tile_sizes(&mut sizes, Some(&[0, 9]), 2, 30);
        assert_eq!(sizes[..3], [0, 9, 18]);
    }

    #[test]
    fn chroma_offsets_are_derived() {
        let chroma = |delta_chroma_weight, delta_chroma_offset| ChromaWeight {
            delta_chroma_weight,
            delta_chroma_offset,
        };
        let table = PredWeightTable {
            luma_log2_weight_denom: 6,
            delta_chroma_log2_weight_denom: 0,
            weights: [
                vec![PredWeight {
                    luma: None,
                    chroma: Some([chroma(0, 5), chroma(-32, 3)]),
                }],
                vec![],
            ],
        };
        // The offset is relative to a weight that keeps the middle of the sample range.
        assert_eq!(weights(&table, 0).ChromaOffset[0], [5, 67]);
        assert_eq!(weights(&table, 0).delta_chroma_weight[0], [0, -32]);
    }
}

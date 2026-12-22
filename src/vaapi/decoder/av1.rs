//! AV1 decoding.

use std::sync::Arc;

use super::{CodecDecoder, DecodedSurface, Job, Session};
use crate::bitstream::CropRect;
use crate::bitstream::av1::{
    Dpb, FilmGrainParams, Frame, FrameHeader, GlobalMotion, Parser, SegmentationParams,
    SequenceHeader, TileGroup, Unit, obus,
};
use crate::codec::Codec;
use crate::error::{Error, Result};
use crate::vaapi::display::{Display, profiles};
use crate::vaapi::ffi::*;
use crate::vaapi::surface::{PooledSurface, SurfaceFrame};

pub(super) struct Decoder {
    display: Display,
    parser: Parser,
    dpb: Dpb<Picture>,
    session: Option<Session>,
    current: Option<Current>,
}

/// A decoded picture.
#[derive(Clone)]
struct Picture {
    /// Used as reference.
    reconstruction: Arc<PooledSurface>,
    /// Used as output. This is another surface if the picture has film grain.
    display: SurfaceFrame,
}

/// A picture whose tiles are being collected.
struct Current {
    job: Job,
    frame: Arc<Frame>,
    display: Arc<PooledSurface>,
}

impl Decoder {
    pub(super) fn new(display: Display) -> Self {
        Self {
            display,
            parser: Parser::new(),
            dpb: Dpb::new(),
            session: None,
            current: None,
        }
    }

    /// Starts a frame, or outputs an existing one.
    fn begin_picture(&mut self, frame: Arc<Frame>, output: &mut Vec<Picture>) -> Result<()> {
        self.current = None;
        let Frame { header, sequence } = &*frame;
        check_supported(sequence)?;
        let size = surface_size(sequence);
        if self
            .session
            .as_ref()
            .is_some_and(|s| s.surfaces.size() != size)
        {
            // No frame of the new sequence refers to the old one.
            self.dpb = Dpb::new();
        }
        if !self.dpb.begin_picture(header, output)? {
            return Ok(());
        }
        let profiles = profiles(Codec::Av1);
        let session = Session::prepare(&mut self.session, &self.display, profiles, size)?;
        let target = Arc::new(session.surfaces.acquire()?);
        let mut parameters = picture_parameters(header, sequence);
        parameters.current_frame = target.id();
        let display = if header.film_grain_params.is_some() {
            Arc::new(session.surfaces.acquire()?)
        } else {
            Arc::clone(&target)
        };
        parameters.current_display_picture = display.id();
        parameters.ref_frame_map = self.dpb.slots().each_ref().map(|slot| {
            slot.as_ref()
                .map_or(VA_INVALID_ID, |picture| picture.reconstruction.id())
        });
        let buffers = vec![session.context.parameters(&parameters)?];
        self.current = Some(Current {
            job: Job { target, buffers },
            frame,
            display,
        });
        Ok(())
    }

    fn add_tiles(
        &mut self,
        group: &TileGroup,
        obu: &[u8],
        output: &mut Vec<Picture>,
    ) -> Result<()> {
        let mut current = self.current.take().ok_or(Error::MissingReference)?;
        let session = self.session.as_ref().ok_or(Error::MissingReference)?;
        let columns = current.frame.header.tile_info.widths_in_sbs.len() as u16;
        let tiles: Vec<_> = (group.tg_start..)
            .zip(&group.tiles)
            .map(|(index, range)| VASliceParameterBufferAV1 {
                slice_data_size: range.len() as u32,
                slice_data_offset: range.start as u32,
                slice_data_flag: VA_SLICE_DATA_FLAG_ALL,
                tile_row: index / columns,
                tile_column: index % columns,
                tg_start: group.tg_start,
                tg_end: group.tg_end,
                ..Default::default()
            })
            .collect();
        current.job.add_slices(&session.context, &tiles, obu)?;
        if !group.is_last {
            self.current = Some(current);
            return Ok(());
        }
        let Job { target, buffers } = current.job;
        session.context.render(&target, &buffers)?;
        let crop = crop(&current.frame.header, target.size());
        let picture = Picture {
            reconstruction: target,
            display: SurfaceFrame::new(current.display, crop),
        };
        self.dpb.end_picture(picture, output)
    }

    fn decode_pictures(&mut self, packet: &[u8], output: &mut Vec<Picture>) -> Result<()> {
        for obu in obus(packet) {
            let obu = obu?;
            match self.parser.parse(obu)? {
                Unit::Frame(frame, tiles) => {
                    self.begin_picture(frame, output)?;
                    if let Some(tiles) = tiles {
                        self.add_tiles(&tiles, obu, output)?;
                    }
                }
                Unit::TileGroup(tiles) => self.add_tiles(&tiles, obu, output)?,
                Unit::Sequence(_) | Unit::Other(_) => {}
            }
        }
        if self.current.take().is_some() {
            // The rest of the frame was lost.
            return Err(Error::Truncated {
                element: "tile_group_obu",
            });
        }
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
        let mut pictures = Vec::new();
        let result = self.decode_pictures(packet, &mut pictures);
        output.extend(pictures.into_iter().map(|picture| DecodedSurface {
            frame: picture.display,
            pts_us,
        }));
        result
    }

    fn flush(&mut self, _output: &mut Vec<DecodedSurface>) {
        // Nothing is delayed. Later frames must not refer to earlier ones.
        self.parser.forget_references();
        self.dpb = Dpb::new();
        self.current = None;
    }
}

fn check_supported(sequence: &SequenceHeader) -> Result<()> {
    let color = &sequence.color_config;
    if color.mono_chrome || !color.subsampling_x || !color.subsampling_y {
        return Err(Error::Unsupported("AV1 chroma formats except 4:2:0"));
    }
    if color.bit_depth() != 8 {
        return Err(Error::Unsupported("AV1 with more than 8 bits per sample"));
    }
    Ok(())
}

/// Returns the size of surfaces that all frames of a sequence fit into.
fn surface_size(sequence: &SequenceHeader) -> (u32, u32) {
    let (width, height) = sequence.max_size();
    (width.next_multiple_of(8), height.next_multiple_of(8))
}

/// Returns the part of a surface to remove, so that the visible picture is left.
///
/// Encoders that can only code multiples of a block size pad the picture, and store its real size
/// as render size. If the difference is larger, the render size is meant for scaling.
fn crop(header: &FrameHeader, surface: (u32, u32)) -> CropRect {
    /// Size of a superblock.
    const MAX_PADDING: u32 = 64;
    let size = &header.size;
    let frame = (size.upscaled_width, size.frame_height);
    let render = (size.render_width, size.render_height);
    let is_padded = |frame: u32, render: u32| render <= frame && frame - render < MAX_PADDING;
    let visible = if is_padded(frame.0, render.0) && is_padded(frame.1, render.1) {
        render
    } else {
        frame
    };
    CropRect {
        right: surface.0.saturating_sub(visible.0),
        bottom: surface.1.saturating_sub(visible.1),
        ..CropRect::default()
    }
}

fn picture_parameters(
    header: &FrameHeader,
    sequence: &SequenceHeader,
) -> VADecPictureParameterBufferAV1 {
    let color = &sequence.color_config;
    let order_hint = sequence.order_hint_info.unwrap_or_default();
    let tiles = &header.tile_info;
    let quantization = &header.quantization_params;
    let delta_q = header.delta_q_params;
    let delta_lf = delta_q.and_then(|delta_q| delta_q.delta_lf);
    let filter = &header.loop_filter_params;
    let [level_0, level_1, level_u, level_v] = filter.loop_filter_level;
    let cdef = &header.cdef_params;
    let restoration = &header.lr_params;
    // The driver numbers the filters like the specification does after parsing.
    let restoration_type = |plane: usize| [0, 3, 1, 2][usize::from(restoration.lr_type[plane])];
    let mut parameters = VADecPictureParameterBufferAV1 {
        profile: sequence.seq_profile,
        order_hint_bits_minus_1: order_hint.order_hint_bits_minus_1,
        bit_depth_idx: 0,
        matrix_coefficients: color
            .color_description
            .map_or(2, |description| description.matrix_coefficients),
        seq_info_fields: Av1SeqInfoFields {
            still_picture: sequence.still_picture.into(),
            use_128x128_superblock: sequence.use_128x128_superblock.into(),
            enable_filter_intra: sequence.enable_filter_intra.into(),
            enable_intra_edge_filter: sequence.enable_intra_edge_filter.into(),
            enable_interintra_compound: sequence.enable_interintra_compound.into(),
            enable_masked_compound: sequence.enable_masked_compound.into(),
            enable_dual_filter: sequence.enable_dual_filter.into(),
            enable_order_hint: sequence.order_hint_info.is_some().into(),
            enable_jnt_comp: order_hint.enable_jnt_comp.into(),
            enable_cdef: sequence.enable_cdef.into(),
            mono_chrome: color.mono_chrome.into(),
            color_range: color.color_range.into(),
            subsampling_x: color.subsampling_x.into(),
            subsampling_y: color.subsampling_y.into(),
            chroma_sample_position: 0, // Deprecated.
            film_grain_params_present: sequence.film_grain_params_present.into(),
        }
        .pack(),
        frame_width_minus1: (header.size.upscaled_width - 1) as u16,
        frame_height_minus1: (header.size.frame_height - 1) as u16,
        ref_frame_idx: header.ref_frame_idx,
        primary_ref_frame: header.primary_ref_frame,
        order_hint: header.order_hint,
        seg_info: segmentation(&header.segmentation_params),
        film_grain_info: header
            .film_grain_params
            .as_ref()
            .map(film_grain)
            .unwrap_or_default(),
        tile_cols: tiles.widths_in_sbs.len() as u8,
        tile_rows: tiles.heights_in_sbs.len() as u8,
        context_update_tile_id: tiles.context_update_tile_id,
        pic_info_fields: Av1PicInfoFields {
            frame_type: header.frame_type as u32,
            show_frame: header.show_frame.into(),
            showable_frame: header.showable_frame.into(),
            error_resilient_mode: header.error_resilient_mode.into(),
            disable_cdf_update: header.disable_cdf_update.into(),
            allow_screen_content_tools: header.allow_screen_content_tools.into(),
            force_integer_mv: (header.force_integer_mv || header.frame_type.is_intra()).into(),
            allow_intrabc: header.allow_intrabc.into(),
            use_superres: header.size.coded_denom.is_some().into(),
            allow_high_precision_mv: header.allow_high_precision_mv.into(),
            is_motion_mode_switchable: header.is_motion_mode_switchable.into(),
            use_ref_frame_mvs: header.use_ref_frame_mvs.into(),
            disable_frame_end_update_cdf: header.disable_frame_end_update_cdf.into(),
            uniform_tile_spacing_flag: tiles.uniform_tile_spacing_flag.into(),
            allow_warped_motion: header.allow_warped_motion.into(),
            large_scale_tile: 0,
        }
        .pack(),
        // `SUPERRES_NUM`, or `coded_denom + SUPERRES_DENOM_MIN`.
        superres_scale_denominator: header.size.coded_denom.map_or(8, |denom| denom + 9),
        interp_filter: header.interpolation_filter,
        filter_level: [level_0, level_1],
        filter_level_u: level_u,
        filter_level_v: level_v,
        loop_filter_info_fields: Av1LoopFilterFields {
            sharpness_level: filter.loop_filter_sharpness.into(),
            mode_ref_delta_enabled: filter.loop_filter_delta_enabled.into(),
            mode_ref_delta_update: filter.loop_filter_delta_update.into(),
        }
        .pack(),
        ref_deltas: filter.loop_filter_ref_deltas,
        mode_deltas: filter.loop_filter_mode_deltas,
        base_qindex: quantization.base_q_idx,
        y_dc_delta_q: quantization.delta_q_y_dc,
        u_dc_delta_q: quantization.delta_q_u_dc,
        u_ac_delta_q: quantization.delta_q_u_ac,
        v_dc_delta_q: quantization.delta_q_v_dc,
        v_ac_delta_q: quantization.delta_q_v_ac,
        qmatrix_fields: Av1QmatrixFields {
            using_qmatrix: quantization.using_qmatrix.into(),
            qm_y: quantization.qm_y.into(),
            qm_u: quantization.qm_u.into(),
            qm_v: quantization.qm_v.into(),
        }
        .pack(),
        mode_control_fields: Av1ModeControlFields {
            delta_q_present_flag: delta_q.is_some().into(),
            log2_delta_q_res: delta_q.map_or(0, |delta_q| delta_q.delta_q_res).into(),
            delta_lf_present_flag: delta_lf.is_some().into(),
            log2_delta_lf_res: delta_lf.map_or(0, |delta_lf| delta_lf.delta_lf_res).into(),
            delta_lf_multi: delta_lf
                .is_some_and(|delta_lf| delta_lf.delta_lf_multi)
                .into(),
            // `ONLY_4X4`, `TX_MODE_LARGEST`, or `TX_MODE_SELECT`.
            tx_mode: if header.coded_lossless() {
                0
            } else {
                1 + u32::from(header.tx_mode_select)
            },
            reference_select: header.reference_select.into(),
            reduced_tx_set_used: header.reduced_tx_set.into(),
            skip_mode_present: header.skip_mode_present.into(),
        }
        .pack(),
        cdef_damping_minus_3: cdef.cdef_damping_minus_3,
        cdef_bits: cdef.cdef_bits,
        cdef_y_strengths: cdef
            .strengths
            .map(|s| s.cdef_y_pri_strength << 2 | s.cdef_y_sec_strength),
        cdef_uv_strengths: cdef
            .strengths
            .map(|s| s.cdef_uv_pri_strength << 2 | s.cdef_uv_sec_strength),
        loop_restoration_fields: Av1LoopRestorationFields {
            yframe_restoration_type: restoration_type(0),
            cbframe_restoration_type: restoration_type(1),
            crframe_restoration_type: restoration_type(2),
            lr_unit_shift: restoration.lr_unit_shift.into(),
            lr_uv_shift: restoration.lr_uv_shift.into(),
        }
        .pack(),
        wm: header.global_motion_params.each_ref().map(warped_motion),
        ..Default::default()
    };
    let sizes = [
        (&mut parameters.width_in_sbs_minus_1, &tiles.widths_in_sbs),
        (&mut parameters.height_in_sbs_minus_1, &tiles.heights_in_sbs),
    ];
    for (target, sizes) in sizes {
        for (target, size) in target.iter_mut().zip(sizes) {
            *target = size - 1;
        }
    }
    parameters
}

fn segmentation(params: &SegmentationParams) -> VASegmentationStructAV1 {
    let mut out = VASegmentationStructAV1 {
        segment_info_fields: Av1SegmentInfoFields {
            enabled: params.segmentation_enabled.into(),
            update_map: params.segmentation_update_map.into(),
            temporal_update: params.segmentation_temporal_update.into(),
            update_data: params.segmentation_update_data.into(),
        }
        .pack(),
        ..Default::default()
    };
    for (segment, features) in params.features.iter().enumerate() {
        for (i, feature) in features.iter().enumerate() {
            if let Some(value) = *feature {
                out.feature_mask[segment] |= 1 << i;
                out.feature_data[segment][i] = value;
            }
        }
    }
    out
}

fn warped_motion(motion: &GlobalMotion) -> VAWarpedMotionParamsAV1 {
    let mut out = VAWarpedMotionParamsAV1 {
        wmtype: motion.kind as u32,
        invalid: (!motion.is_warp_valid()).into(),
        ..Default::default()
    };
    out.wmmat[..6].copy_from_slice(&motion.params);
    out
}

fn film_grain(grain: &FilmGrainParams) -> VAFilmGrainStructAV1 {
    let mut out = VAFilmGrainStructAV1 {
        film_grain_info_fields: Av1FilmGrainInfoFields {
            apply_grain: 1,
            chroma_scaling_from_luma: grain.chroma_scaling_from_luma.into(),
            grain_scaling_minus_8: grain.grain_scaling_minus_8.into(),
            ar_coeff_lag: grain.ar_coeff_lag.into(),
            ar_coeff_shift_minus_6: grain.ar_coeff_shift_minus_6.into(),
            grain_scale_shift: grain.grain_scale_shift.into(),
            overlap_flag: grain.overlap_flag.into(),
            clip_to_restricted_range: grain.clip_to_restricted_range.into(),
        }
        .pack(),
        grain_seed: grain.grain_seed,
        num_y_points: grain.points_y.len() as u8,
        num_cb_points: grain.points_cb.len() as u8,
        num_cr_points: grain.points_cr.len() as u8,
        cb_mult: grain.cb_mult,
        cb_luma_mult: grain.cb_luma_mult,
        cb_offset: grain.cb_offset,
        cr_mult: grain.cr_mult,
        cr_luma_mult: grain.cr_luma_mult,
        cr_offset: grain.cr_offset,
        ..Default::default()
    };
    copy_points(
        &grain.points_y,
        &mut out.point_y_value,
        &mut out.point_y_scaling,
    );
    copy_points(
        &grain.points_cb,
        &mut out.point_cb_value,
        &mut out.point_cb_scaling,
    );
    copy_points(
        &grain.points_cr,
        &mut out.point_cr_value,
        &mut out.point_cr_scaling,
    );
    copy_coefficients(&grain.ar_coeffs_y_plus_128, &mut out.ar_coeffs_y);
    copy_coefficients(&grain.ar_coeffs_cb_plus_128, &mut out.ar_coeffs_cb);
    copy_coefficients(&grain.ar_coeffs_cr_plus_128, &mut out.ar_coeffs_cr);
    out
}

fn copy_points(points: &[[u8; 2]], values: &mut [u8], scalings: &mut [u8]) {
    for ((&[value, scaling], to_value), to_scaling) in points.iter().zip(values).zip(scalings) {
        (*to_value, *to_scaling) = (value, scaling);
    }
}

fn copy_coefficients(plus_128: &[u8], out: &mut [i8]) {
    for (out, &value) in out.iter_mut().zip(plus_128) {
        *out = value.wrapping_sub(128).cast_signed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::av1::FrameSize;

    #[test]
    fn padding_is_cropped() {
        let visible = |frame: (u32, u32), render: (u32, u32)| {
            let header = FrameHeader {
                size: FrameSize {
                    upscaled_width: frame.0,
                    frame_height: frame.1,
                    render_width: render.0,
                    render_height: render.1,
                    ..FrameSize::default()
                },
                ..FrameHeader::default()
            };
            let surface = (1920, 1088);
            crop(&header, surface).apply(surface)
        };
        assert_eq!(visible((1920, 1088), (1920, 1080)), (1920, 1080));
        assert_eq!(visible((1920, 1088), (1920, 1088)), (1920, 1088));
        // Smaller frames that are supposed to be scaled.
        assert_eq!(visible((960, 540), (1920, 1080)), (960, 540));
        assert_eq!(visible((1920, 1080), (960, 540)), (1920, 1080));
    }
}

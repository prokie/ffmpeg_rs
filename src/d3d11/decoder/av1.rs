//! AV1 decoding.

use std::sync::Arc;

use super::{BITSTREAM_ALIGNMENT, Buffer, CodecDecoder, DecodedTexture, Session};
use crate::bitstream::av1::{
    Dpb, FilmGrainParams, Frame, FrameHeader, NUM_REF_FRAMES, Parser, SegmentationParams,
    SequenceHeader, TileGroup, Unit, obus,
};
use crate::codec::Codec;
use crate::d3d11::device::Device;
use crate::d3d11::ffi::*;
use crate::d3d11::texture::{PooledTexture, TextureFrame};
use crate::error::{Error, Result};
use crate::hardware::{av1_crop, av1_picture_size, check_av1};

pub(super) struct Decoder {
    device: Device,
    parser: Parser,
    dpb: Dpb<Picture>,
    session: Option<Session>,
    current: Option<Current>,
}

/// A decoded picture.
#[derive(Clone)]
struct Picture {
    /// This includes the film grain. The driver keeps the picture without it as reference.
    frame: TextureFrame,
    /// Size of the picture.
    size: (u32, u32),
}

/// A picture whose tiles are being collected.
struct Current {
    target: Arc<PooledTexture>,
    frame: Arc<Frame>,
    parameters: DXVA_PicParams_AV1,
    tiles: Vec<DXVA_Tile_AV1>,
    data: Vec<u8>,
}

impl Decoder {
    pub(super) fn new(device: Device) -> Self {
        Self {
            device,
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
        check_av1(sequence)?;
        let size = av1_picture_size(sequence);
        if self.session.as_ref().is_some_and(|s| s.size != size) {
            // No frame of the new sequence refers to the old one.
            self.dpb = Dpb::new();
        }
        if !self.dpb.begin_picture(header, output)? {
            return Ok(());
        }
        let session = Session::prepare(
            &mut self.session,
            &self.device,
            Codec::Av1,
            size,
            NUM_REF_FRAMES,
        )?;
        let target = Arc::new(session.textures.acquire()?);
        let mut parameters = picture_parameters(header, sequence);
        parameters.CurrPicTextureIndex = target.index() as u8;
        for (index, slot) in parameters
            .RefFrameMapTextureIndex
            .iter_mut()
            .zip(self.dpb.slots())
        {
            *index = match slot {
                Some(picture) => session.index_of(&picture.frame)?,
                None => DXVA_INVALID_PICTURE,
            };
        }
        for (i, reference) in parameters.frame_refs.iter_mut().enumerate() {
            let motion = &header.global_motion_params[i];
            *reference = DXVA_PicEntry_AV1 {
                wmmat: motion.params,
                GlobalMotionFlags: u8::from(!motion.is_warp_valid()) | (motion.kind as u8) << 1,
                Index: DXVA_INVALID_PICTURE,
                ..Default::default()
            };
            let slot = header.ref_frame_idx[i];
            if let Some(Some(picture)) = self.dpb.slots().get(usize::from(slot)) {
                (reference.width, reference.height) = picture.size;
                reference.Index = slot;
            }
        }
        self.current = Some(Current {
            target,
            frame,
            parameters,
            tiles: Vec::new(),
            data: Vec::new(),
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
        for (index, range) in (group.tg_start..).zip(&group.tiles) {
            current.tiles.push(DXVA_Tile_AV1 {
                DataOffset: current.data.len() as u32,
                DataSize: range.len() as u32,
                row: index / columns,
                column: index % columns,
                Reserved16Bits: 0,
                // Only for large-scale tile coding.
                anchor_frame: DXVA_INVALID_PICTURE,
                Reserved8Bits: 0,
            });
            current.data.extend(&obu[range.clone()]);
        }
        if !group.is_last {
            self.current = Some(current);
            return Ok(());
        }
        let Current {
            target,
            frame,
            parameters,
            tiles,
            mut data,
        } = current;
        data.resize(data.len().next_multiple_of(BITSTREAM_ALIGNMENT), 0);
        session.decode(
            &target,
            &[
                Buffer::parameters(&[parameters]),
                Buffer::bitstream(&data),
                Buffer::parameters(&tiles),
            ],
        )?;
        let size = &frame.header.size;
        let picture = Picture {
            size: (size.upscaled_width, size.frame_height),
            frame: TextureFrame::new(target, session.size, av1_crop(&frame.header, session.size)),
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
        output: &mut Vec<DecodedTexture>,
    ) -> Result<()> {
        let mut pictures = Vec::new();
        let result = self.decode_pictures(packet, &mut pictures);
        output.extend(pictures.into_iter().map(|picture| DecodedTexture {
            frame: picture.frame,
            pts_us,
        }));
        result
    }

    fn flush(&mut self, _output: &mut Vec<DecodedTexture>) {
        // Nothing is delayed. Later frames must not refer to earlier ones.
        self.parser.forget_references();
        self.dpb = Dpb::new();
        self.current = None;
    }
}

/// Returns the parameters of a picture, except for the current and the reference pictures.
fn picture_parameters(header: &FrameHeader, sequence: &SequenceHeader) -> DXVA_PicParams_AV1 {
    let color = &sequence.color_config;
    let tile_info = &header.tile_info;
    let mut tiles = DXVA_PicParams_AV1_Tiles {
        cols: tile_info.widths_in_sbs.len() as u8,
        rows: tile_info.heights_in_sbs.len() as u8,
        context_update_id: tile_info.context_update_tile_id,
        ..Default::default()
    };
    let (mut widths, mut heights) = ([0; 64], [0; 64]);
    for (target, sizes) in [
        (&mut widths, &tile_info.widths_in_sbs),
        (&mut heights, &tile_info.heights_in_sbs),
    ] {
        for (target, &size) in target.iter_mut().zip(sizes) {
            *target = size;
        }
    }
    (tiles.widths, tiles.heights) = (widths, heights);

    let cdef = &header.cdef_params;
    let strengths = cdef.strengths;
    DXVA_PicParams_AV1 {
        width: header.size.upscaled_width,
        height: header.size.frame_height,
        max_width: sequence.max_size().0,
        max_height: sequence.max_size().1,
        // `SUPERRES_NUM`, or `coded_denom + SUPERRES_DENOM_MIN`.
        superres_denom: header.size.coded_denom.map_or(8, |denom| denom + 9),
        bitdepth: color.bit_depth(),
        seq_profile: sequence.seq_profile,
        tiles,
        coding: coding_tools(header, sequence).pack(),
        format: DXVA_PicParams_AV1_Format {
            frame_type: header.frame_type as u32,
            show_frame: header.show_frame.into(),
            showable_frame: header.showable_frame.into(),
            subsampling_x: color.subsampling_x.into(),
            subsampling_y: color.subsampling_y.into(),
            mono_chrome: color.mono_chrome.into(),
        }
        .pack(),
        primary_ref_frame: header.primary_ref_frame,
        order_hint: header.order_hint,
        order_hint_bits: sequence
            .order_hint_info
            .map_or(0, |info| info.order_hint_bits_minus_1 + 1),
        loop_filter: loop_filter(header),
        quantization: quantization(header),
        cdef: DXVA_PicParams_AV1_Cdef {
            ControlFlags: cdef.cdef_damping_minus_3 | cdef.cdef_bits << 2,
            y_strengths: strengths.map(|s| s.cdef_y_pri_strength | s.cdef_y_sec_strength << 6),
            uv_strengths: strengths.map(|s| s.cdef_uv_pri_strength | s.cdef_uv_sec_strength << 6),
        },
        interp_filter: header.interpolation_filter,
        segmentation: segmentation(&header.segmentation_params),
        film_grain: header
            .film_grain_params
            .as_ref()
            .map(film_grain)
            .unwrap_or_default(),
        // Some drivers of NVIDIA don't decode if this has another value, according to FFmpeg.
        StatusReportFeedbackNumber: 0,
        ..Default::default()
    }
}

fn coding_tools(header: &FrameHeader, sequence: &SequenceHeader) -> DXVA_PicParams_AV1_Coding {
    let order_hint = sequence.order_hint_info.unwrap_or_default();
    DXVA_PicParams_AV1_Coding {
        use_128x128_superblock: sequence.use_128x128_superblock.into(),
        intra_edge_filter: sequence.enable_intra_edge_filter.into(),
        interintra_compound: sequence.enable_interintra_compound.into(),
        masked_compound: sequence.enable_masked_compound.into(),
        warped_motion: header.allow_warped_motion.into(),
        dual_filter: sequence.enable_dual_filter.into(),
        jnt_comp: order_hint.enable_jnt_comp.into(),
        screen_content_tools: header.allow_screen_content_tools.into(),
        integer_mv: (header.force_integer_mv || header.frame_type.is_intra()).into(),
        cdef: sequence.enable_cdef.into(),
        restoration: sequence.enable_restoration.into(),
        film_grain: sequence.film_grain_params_present.into(),
        intrabc: header.allow_intrabc.into(),
        high_precision_mv: header.allow_high_precision_mv.into(),
        switchable_motion_mode: header.is_motion_mode_switchable.into(),
        filter_intra: sequence.enable_filter_intra.into(),
        disable_frame_end_update_cdf: header.disable_frame_end_update_cdf.into(),
        disable_cdf_update: header.disable_cdf_update.into(),
        reference_mode: header.reference_select.into(),
        skip_mode: header.skip_mode_present.into(),
        reduced_tx_set: header.reduced_tx_set.into(),
        superres: header.size.coded_denom.is_some().into(),
        // `ONLY_4X4`, `TX_MODE_LARGEST`, or `TX_MODE_SELECT`.
        tx_mode: if header.coded_lossless() {
            0
        } else {
            1 + u32::from(header.tx_mode_select)
        },
        use_ref_frame_mvs: header.use_ref_frame_mvs.into(),
        enable_ref_frame_mvs: order_hint.enable_ref_frame_mvs.into(),
        // Only existing frames that are shown again don't do this.
        reference_frame_update: 1,
    }
}

fn loop_filter(header: &FrameHeader) -> DXVA_PicParams_AV1_LoopFilter {
    let filter = &header.loop_filter_params;
    let delta_lf = header.delta_q_params.and_then(|delta_q| delta_q.delta_lf);
    let restoration = &header.lr_params;
    let [level_0, level_1, level_u, level_v] = filter.loop_filter_level;
    let unit_size = |shift: u8| u16::from(6 + restoration.lr_unit_shift - shift);
    let uv_shift = restoration.lr_uv_shift.into();
    DXVA_PicParams_AV1_LoopFilter {
        filter_level: [level_0, level_1],
        filter_level_u: level_u,
        filter_level_v: level_v,
        sharpness_level: filter.loop_filter_sharpness,
        ControlFlags: DXVA_PicParams_AV1_LoopFilterFlags {
            mode_ref_delta_enabled: filter.loop_filter_delta_enabled.into(),
            mode_ref_delta_update: filter.loop_filter_delta_update.into(),
            delta_lf_multi: delta_lf.is_some_and(|d| d.delta_lf_multi).into(),
            delta_lf_present: delta_lf.is_some().into(),
        }
        .pack(),
        ref_deltas: filter.loop_filter_ref_deltas,
        mode_deltas: filter.loop_filter_mode_deltas,
        delta_lf_res: delta_lf.map_or(0, |d| d.delta_lf_res),
        // The driver numbers the filters like the specification does after parsing.
        frame_restoration_type: restoration
            .lr_type
            .map(|lr_type| [0, 3, 1, 2][usize::from(lr_type)]),
        log2_restoration_unit_size: if restoration.lr_type == [0; 3] {
            [8; 3]
        } else {
            [unit_size(0), unit_size(uv_shift), unit_size(uv_shift)]
        },
        Reserved16Bits: 0,
    }
}

fn quantization(header: &FrameHeader) -> DXVA_PicParams_AV1_Quantization {
    let params = &header.quantization_params;
    let delta_q = header.delta_q_params;
    let matrix = |level| if params.using_qmatrix { level } else { 0xff };
    DXVA_PicParams_AV1_Quantization {
        ControlFlags: delta_q.map_or(0, |delta_q| 1 | delta_q.delta_q_res << 1),
        base_qindex: params.base_q_idx,
        y_dc_delta_q: params.delta_q_y_dc,
        u_dc_delta_q: params.delta_q_u_dc,
        v_dc_delta_q: params.delta_q_v_dc,
        u_ac_delta_q: params.delta_q_u_ac,
        v_ac_delta_q: params.delta_q_v_ac,
        qm_y: matrix(params.qm_y),
        qm_u: matrix(params.qm_u),
        qm_v: matrix(params.qm_v),
        Reserved16Bits: 0,
    }
}

fn segmentation(params: &SegmentationParams) -> DXVA_PicParams_AV1_Segmentation {
    let (mut mask, mut data) = ([0; 8], [[0; 8]; 8]);
    for (segment, features) in params.features.iter().enumerate() {
        for (i, feature) in features.iter().enumerate() {
            if let Some(value) = *feature {
                mask[segment] |= 1 << i;
                data[segment][i] = value;
            }
        }
    }
    DXVA_PicParams_AV1_Segmentation {
        ControlFlags: DXVA_PicParams_AV1_SegmentationFlags {
            enabled: params.segmentation_enabled.into(),
            update_map: params.segmentation_update_map.into(),
            update_data: params.segmentation_update_data.into(),
            temporal_update: params.segmentation_temporal_update.into(),
        }
        .pack(),
        feature_mask: mask,
        feature_data: data,
        ..Default::default()
    }
}

fn film_grain(grain: &FilmGrainParams) -> DXVA_PicParams_AV1_FilmGrain {
    /// Copies a list into an array, whose other elements are zeros.
    fn array<T: Copy + Default, const N: usize>(list: &[T]) -> [T; N] {
        std::array::from_fn(|i| list.get(i).copied().unwrap_or_default())
    }
    DXVA_PicParams_AV1_FilmGrain {
        ControlFlags: DXVA_PicParams_AV1_FilmGrainFlags {
            apply_grain: 1,
            scaling_shift_minus8: grain.grain_scaling_minus_8.into(),
            chroma_scaling_from_luma: grain.chroma_scaling_from_luma.into(),
            ar_coeff_lag: grain.ar_coeff_lag.into(),
            ar_coeff_shift_minus6: grain.ar_coeff_shift_minus_6.into(),
            grain_scale_shift: grain.grain_scale_shift.into(),
            overlap_flag: grain.overlap_flag.into(),
            clip_to_restricted_range: grain.clip_to_restricted_range.into(),
            // Only possible for 4:4:4.
            matrix_coeff_is_identity: 0,
        }
        .pack(),
        grain_seed: grain.grain_seed,
        scaling_points_y: array(&grain.points_y),
        num_y_points: grain.points_y.len() as u8,
        scaling_points_cb: array(&grain.points_cb),
        num_cb_points: grain.points_cb.len() as u8,
        scaling_points_cr: array(&grain.points_cr),
        num_cr_points: grain.points_cr.len() as u8,
        ar_coeffs_y: array(&grain.ar_coeffs_y_plus_128),
        ar_coeffs_cb: array(&grain.ar_coeffs_cb_plus_128),
        ar_coeffs_cr: array(&grain.ar_coeffs_cr_plus_128),
        cb_mult: grain.cb_mult,
        cb_luma_mult: grain.cb_luma_mult,
        cr_mult: grain.cr_mult,
        cr_luma_mult: grain.cr_luma_mult,
        Reserved8Bits: 0,
        cb_offset: grain.cb_offset as i16,
        cr_offset: grain.cr_offset as i16,
    }
}

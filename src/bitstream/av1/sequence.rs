//! Sequence header OBU.

use super::obu::{ObuType, write_obu};
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, check};
use crate::bitstream::{ColourDescription, check_even_dimensions};
use crate::error::{Error, Result};
use crate::frame::MAX_DIMENSION;

/// Sequence header, which contains the settings that all frames up to the next one share.
///
/// Options that are `None` for "selected by each frame" stand for `SELECT_SCREEN_CONTENT_TOOLS` and
/// `SELECT_INTEGER_MV`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    /// Present if `timing_info_present_flag` is set.
    pub timing_info: Option<TimingInfo>,
    pub initial_display_delay_present_flag: bool,
    /// Up to 32 choices of layers to decode. There is always at least one.
    pub operating_points: Vec<OperatingPoint>,
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u32,
    pub max_frame_height_minus_1: u32,
    /// Present if `frame_id_numbers_present_flag` is set.
    pub frame_id_lengths: Option<FrameIdLengths>,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    /// Present if `enable_order_hint` is set.
    pub order_hint_info: Option<OrderHintInfo>,
    /// `None` if selected by each frame.
    pub seq_force_screen_content_tools: Option<bool>,
    /// `None` if selected by each frame.
    pub seq_force_integer_mv: Option<bool>,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub color_config: ColorConfig,
    pub film_grain_params_present: bool,
}

/// Frame rate and decoder model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    /// Present if `equal_picture_interval` is set.
    pub num_ticks_per_picture_minus_1: Option<u32>,
    /// Present if `decoder_model_info_present_flag` is set.
    pub decoder_model_info: Option<DecoderModelInfo>,
}

/// Units and field lengths of the decoder model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub num_units_in_decoding_tick: u32,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
}

/// A choice of spatial and temporal layers to decode, and the level this requires.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OperatingPoint {
    /// Bit `t` selects temporal layer `t`, and bit `8 + s` spatial layer `s`. Zero if the stream
    /// has no layers.
    pub operating_point_idc: u16,
    pub seq_level_idx: u8,
    pub seq_tier: bool,
    /// Present if `decoder_model_present_for_this_op` is set.
    pub parameters: Option<OperatingParameters>,
    /// Present if `initial_display_delay_present_for_this_op` is set.
    pub initial_display_delay_minus_1: Option<u8>,
}

impl OperatingPoint {
    /// Returns whether frames in the given layers are decoded for this operating point.
    pub(super) fn contains(self, temporal_id: u8, spatial_id: u8) -> bool {
        let idc = self.operating_point_idc;
        idc == 0 || (idc >> temporal_id & 1 != 0 && idc >> (spatial_id + 8) & 1 != 0)
    }
}

/// Decoder model of an operating point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OperatingParameters {
    pub decoder_buffer_delay: u32,
    pub encoder_buffer_delay: u32,
    pub low_delay_mode_flag: bool,
}

/// Lengths of the frame numbers that show when reference frames are missing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameIdLengths {
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
}

impl FrameIdLengths {
    /// Number of bits of a frame id (`idLen`).
    pub(super) fn id_bits(self) -> u32 {
        u32::from(self.additional_frame_id_length_minus_1 + self.delta_frame_id_length_minus_2) + 3
    }
}

/// Tools that need the output order of frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OrderHintInfo {
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub order_hint_bits_minus_1: u8,
}

/// Sample format and color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorConfig {
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub mono_chrome: bool,
    /// Present if `color_description_present_flag` is set.
    pub color_description: Option<ColourDescription>,
    pub color_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
}

impl Default for ColorConfig {
    /// Returns limited-range 8-bit 4:2:0 without color description.
    fn default() -> Self {
        Self {
            high_bitdepth: false,
            twelve_bit: false,
            mono_chrome: false,
            color_description: None,
            color_range: false,
            subsampling_x: true,
            subsampling_y: true,
            chroma_sample_position: 0,
            separate_uv_delta_q: false,
        }
    }
}

impl ColorConfig {
    /// Returns the number of bits per sample.
    #[must_use]
    pub fn bit_depth(&self) -> u8 {
        match (self.high_bitdepth, self.twelve_bit) {
            (false, _) => 8,
            (true, false) => 10,
            (true, true) => 12,
        }
    }
}

impl SequenceHeader {
    /// Creates a sequence header for 8-bit 4:2:0 BT.709 video of at most `width`x`height` pixels.
    ///
    /// `seq_level_idx` is `(major - 2) * 4 + minor`, e.g. 8 for level 4.0. Only coding tools that
    /// all encoders support are enabled.
    pub fn new(seq_level_idx: u8, width: u32, height: u32) -> Result<Self> {
        check_even_dimensions(width, height)?;
        Ok(Self {
            operating_points: vec![OperatingPoint {
                seq_level_idx,
                ..OperatingPoint::default()
            }],
            frame_width_bits_minus_1: (width - 1).max(1).ilog2() as u8,
            frame_height_bits_minus_1: (height - 1).max(1).ilog2() as u8,
            max_frame_width_minus_1: width - 1,
            max_frame_height_minus_1: height - 1,
            order_hint_info: Some(OrderHintInfo {
                order_hint_bits_minus_1: 7,
                ..OrderHintInfo::default()
            }),
            enable_cdef: true,
            color_config: ColorConfig {
                color_description: Some(ColourDescription::BT709),
                ..ColorConfig::default()
            },
            ..Self::default()
        })
    }

    /// Returns whether both headers can belong to the same coded video sequence, in which only the
    /// operating parameters can change.
    pub(super) fn is_same_sequence(&self, other: &Self) -> bool {
        let without_parameters = |sequence: &Self| {
            let mut sequence = sequence.clone();
            for point in &mut sequence.operating_points {
                point.parameters = None;
            }
            sequence
        };
        std::ptr::eq(self, other)
            || self == other
            || without_parameters(self) == without_parameters(other)
    }

    pub(super) fn parse(reader: &mut BitReader<'_>) -> Result<Self> {
        let mut sequence = Self::default();
        sequence_header(reader, &mut sequence)?;
        Ok(sequence)
    }

    /// Appends the sequence header OBU to `out`.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        sequence_header(&mut writer, &mut self.clone())?;
        writer.trailing_bits();
        write_obu(ObuType::SEQUENCE_HEADER, None, &writer.into_bytes(), out);
        Ok(())
    }

    /// Returns the largest width and height of a frame in pixels.
    #[must_use]
    pub fn max_size(&self) -> (u32, u32) {
        (
            self.max_frame_width_minus_1 + 1,
            self.max_frame_height_minus_1 + 1,
        )
    }

    /// Returns `OrderHintBits`, which is 0 if order hints are disabled.
    pub(super) fn order_hint_bits(&self) -> u32 {
        self.order_hint_info
            .map_or(0, |info| u32::from(info.order_hint_bits_minus_1) + 1)
    }

    /// Returns the signed distance between two order hints (`get_relative_dist`).
    pub(super) fn relative_distance(&self, a: u8, b: u8) -> i32 {
        let Some(sign_bit) = self.order_hint_bits().checked_sub(1) else {
            return 0;
        };
        let difference = i32::from(a) - i32::from(b);
        let sign = 1 << sign_bit;
        (difference & (sign - 1)) - (difference & sign)
    }
}

fn sequence_header<S: Syntax>(s: &mut S, seq: &mut SequenceHeader) -> Result<()> {
    s.u("seq_profile", 3, &mut seq.seq_profile)?;
    check("seq_profile", seq.seq_profile.into(), 0..=2)?;
    s.flag("still_picture", &mut seq.still_picture)?;
    s.flag(
        "reduced_still_picture_header",
        &mut seq.reduced_still_picture_header,
    )?;
    let is_reduced = seq.reduced_still_picture_header;
    if is_reduced {
        check("still_picture", seq.still_picture.into(), 1..=1)?;
        seq.timing_info = None;
        seq.initial_display_delay_present_flag = false;
        let mut seq_level_idx = seq
            .operating_points
            .first()
            .map_or(0, |op| op.seq_level_idx);
        s.u("seq_level_idx", 5, &mut seq_level_idx)?;
        seq.operating_points = vec![OperatingPoint {
            seq_level_idx,
            ..OperatingPoint::default()
        }];
    } else {
        if let Some(timing) = s.option("timing_info_present_flag", &mut seq.timing_info)? {
            timing_info(s, timing)?;
        }
        operating_points(s, seq)?;
    }

    s.u(
        "frame_width_bits_minus_1",
        4,
        &mut seq.frame_width_bits_minus_1,
    )?;
    s.u(
        "frame_height_bits_minus_1",
        4,
        &mut seq.frame_height_bits_minus_1,
    )?;
    let width_bits = u32::from(seq.frame_width_bits_minus_1) + 1;
    let height_bits = u32::from(seq.frame_height_bits_minus_1) + 1;
    s.u(
        "max_frame_width_minus_1",
        width_bits,
        &mut seq.max_frame_width_minus_1,
    )?;
    s.u(
        "max_frame_height_minus_1",
        height_bits,
        &mut seq.max_frame_height_minus_1,
    )?;
    let (width, height) = seq.max_size();
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::InvalidDimensions {
            width,
            height,
            reason: "dimension exceeds MAX_DIMENSION",
        });
    }
    if is_reduced {
        seq.frame_id_lengths = None;
    } else if let Some(ids) =
        s.option("frame_id_numbers_present_flag", &mut seq.frame_id_lengths)?
    {
        s.u(
            "delta_frame_id_length_minus_2",
            4,
            &mut ids.delta_frame_id_length_minus_2,
        )?;
        s.u(
            "additional_frame_id_length_minus_1",
            3,
            &mut ids.additional_frame_id_length_minus_1,
        )?;
        check("idLen", ids.id_bits().into(), 3..=16)?;
    }

    s.flag("use_128x128_superblock", &mut seq.use_128x128_superblock)?;
    s.flag("enable_filter_intra", &mut seq.enable_filter_intra)?;
    s.flag(
        "enable_intra_edge_filter",
        &mut seq.enable_intra_edge_filter,
    )?;
    if is_reduced {
        seq.enable_interintra_compound = false;
        seq.enable_masked_compound = false;
        seq.enable_warped_motion = false;
        seq.enable_dual_filter = false;
        seq.order_hint_info = None;
        seq.seq_force_screen_content_tools = None;
        seq.seq_force_integer_mv = None;
    } else {
        inter_tools(s, seq)?;
    }
    s.flag("enable_superres", &mut seq.enable_superres)?;
    s.flag("enable_cdef", &mut seq.enable_cdef)?;
    s.flag("enable_restoration", &mut seq.enable_restoration)?;
    color_config(s, &mut seq.color_config, seq.seq_profile)?;
    s.flag(
        "film_grain_params_present",
        &mut seq.film_grain_params_present,
    )
}

fn timing_info<S: Syntax>(s: &mut S, timing: &mut TimingInfo) -> Result<()> {
    s.u(
        "num_units_in_display_tick",
        32,
        &mut timing.num_units_in_display_tick,
    )?;
    s.u("time_scale", 32, &mut timing.time_scale)?;
    if let Some(ticks) = s.option(
        "equal_picture_interval",
        &mut timing.num_ticks_per_picture_minus_1,
    )? {
        s.ue("num_ticks_per_picture_minus_1", ticks, u32::MAX - 1)?;
    }
    if let Some(model) = s.option(
        "decoder_model_info_present_flag",
        &mut timing.decoder_model_info,
    )? {
        s.u(
            "buffer_delay_length_minus_1",
            5,
            &mut model.buffer_delay_length_minus_1,
        )?;
        s.u(
            "num_units_in_decoding_tick",
            32,
            &mut model.num_units_in_decoding_tick,
        )?;
        s.u(
            "buffer_removal_time_length_minus_1",
            5,
            &mut model.buffer_removal_time_length_minus_1,
        )?;
        s.u(
            "frame_presentation_time_length_minus_1",
            5,
            &mut model.frame_presentation_time_length_minus_1,
        )?;
    }
    Ok(())
}

fn operating_points<S: Syntax>(s: &mut S, seq: &mut SequenceHeader) -> Result<()> {
    let decoder_model = seq.timing_info.and_then(|timing| timing.decoder_model_info);
    let is_delay_present = &mut seq.initial_display_delay_present_flag;
    s.flag("initial_display_delay_present_flag", is_delay_present)?;
    let is_delay_present = *is_delay_present;
    let mut count_minus_1 = seq.operating_points.len() as i64 - 1;
    s.u("operating_points_cnt_minus_1", 5, &mut count_minus_1)?;
    seq.operating_points
        .resize(count_minus_1 as usize + 1, OperatingPoint::default());
    for op in &mut seq.operating_points {
        s.u("operating_point_idc", 12, &mut op.operating_point_idc)?;
        s.u("seq_level_idx", 5, &mut op.seq_level_idx)?;
        if op.seq_level_idx > 7 {
            s.flag("seq_tier", &mut op.seq_tier)?;
        } else {
            op.seq_tier = false;
        }
        if let Some(model) = decoder_model {
            let name = "decoder_model_present_for_this_op";
            if let Some(parameters) = s.option(name, &mut op.parameters)? {
                let bits = u32::from(model.buffer_delay_length_minus_1) + 1;
                s.u(
                    "decoder_buffer_delay",
                    bits,
                    &mut parameters.decoder_buffer_delay,
                )?;
                s.u(
                    "encoder_buffer_delay",
                    bits,
                    &mut parameters.encoder_buffer_delay,
                )?;
                s.flag("low_delay_mode_flag", &mut parameters.low_delay_mode_flag)?;
            }
        } else {
            op.parameters = None;
        }
        if is_delay_present {
            let name = "initial_display_delay_present_for_this_op";
            if let Some(delay) = s.option(name, &mut op.initial_display_delay_minus_1)? {
                s.u("initial_display_delay_minus_1", 4, delay)?;
            }
        } else {
            op.initial_display_delay_minus_1 = None;
        }
    }
    Ok(())
}

fn inter_tools<S: Syntax>(s: &mut S, seq: &mut SequenceHeader) -> Result<()> {
    s.flag(
        "enable_interintra_compound",
        &mut seq.enable_interintra_compound,
    )?;
    s.flag("enable_masked_compound", &mut seq.enable_masked_compound)?;
    s.flag("enable_warped_motion", &mut seq.enable_warped_motion)?;
    s.flag("enable_dual_filter", &mut seq.enable_dual_filter)?;
    if let Some(info) = s.option("enable_order_hint", &mut seq.order_hint_info)? {
        s.flag("enable_jnt_comp", &mut info.enable_jnt_comp)?;
        s.flag("enable_ref_frame_mvs", &mut info.enable_ref_frame_mvs)?;
    }
    selectable_flag(
        s,
        [
            "seq_choose_screen_content_tools",
            "seq_force_screen_content_tools",
        ],
        &mut seq.seq_force_screen_content_tools,
    )?;
    if seq.seq_force_screen_content_tools == Some(false) {
        seq.seq_force_integer_mv = None;
    } else {
        selectable_flag(
            s,
            ["seq_choose_integer_mv", "seq_force_integer_mv"],
            &mut seq.seq_force_integer_mv,
        )?;
    }
    if let Some(info) = &mut seq.order_hint_info {
        s.u(
            "order_hint_bits_minus_1",
            3,
            &mut info.order_hint_bits_minus_1,
        )?;
    }
    Ok(())
}

/// Codes a flag that is either the same for all frames, or `None` if every frame selects it.
fn selectable_flag<S: Syntax>(
    s: &mut S,
    [choose_name, force_name]: [&'static str; 2],
    value: &mut Option<bool>,
) -> Result<()> {
    let mut is_selected_by_frame = value.is_none();
    s.flag(choose_name, &mut is_selected_by_frame)?;
    if is_selected_by_frame {
        *value = None;
        Ok(())
    } else {
        s.flag(force_name, value.get_or_insert_default())
    }
}

fn color_config<S: Syntax>(s: &mut S, color: &mut ColorConfig, seq_profile: u8) -> Result<()> {
    /// sRGB coded without conversion to YUV, which is always full-range 4:4:4.
    const SRGB: ColourDescription = ColourDescription {
        colour_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
    };
    s.flag("high_bitdepth", &mut color.high_bitdepth)?;
    if seq_profile == 2 && color.high_bitdepth {
        s.flag("twelve_bit", &mut color.twelve_bit)?;
    } else {
        color.twelve_bit = false;
    }
    if seq_profile == 1 {
        color.mono_chrome = false;
    } else {
        s.flag("mono_chrome", &mut color.mono_chrome)?;
    }
    let name = "color_description_present_flag";
    if let Some(description) = s.option(name, &mut color.color_description)? {
        s.u("color_primaries", 8, &mut description.colour_primaries)?;
        s.u(
            "transfer_characteristics",
            8,
            &mut description.transfer_characteristics,
        )?;
        s.u(
            "matrix_coefficients",
            8,
            &mut description.matrix_coefficients,
        )?;
    }
    if !color.mono_chrome && color.color_description == Some(SRGB) {
        color.color_range = true;
        (color.subsampling_x, color.subsampling_y) = (false, false);
        if seq_profile != 1 && !color.twelve_bit {
            // These profiles have no 4:4:4.
            return Err(Error::InvalidSyntax {
                element: "matrix_coefficients",
                value: 0,
            });
        }
    } else {
        s.flag("color_range", &mut color.color_range)?;
        (color.subsampling_x, color.subsampling_y) = match seq_profile {
            _ if color.mono_chrome => (true, true),
            0 => (true, true),
            1 => (false, false),
            _ if color.twelve_bit => {
                s.flag("subsampling_x", &mut color.subsampling_x)?;
                if color.subsampling_x {
                    s.flag("subsampling_y", &mut color.subsampling_y)?;
                } else {
                    color.subsampling_y = false;
                }
                (color.subsampling_x, color.subsampling_y)
            }
            _ => (true, false),
        };
    }
    if color.mono_chrome {
        color.chroma_sample_position = 0;
        color.separate_uv_delta_q = false;
        return Ok(());
    }
    if color.subsampling_x && color.subsampling_y {
        s.u(
            "chroma_sample_position",
            2,
            &mut color.chroma_sample_position,
        )?;
    } else {
        color.chroma_sample_position = 0;
    }
    s.flag("separate_uv_delta_q", &mut color.separate_uv_delta_q)
}

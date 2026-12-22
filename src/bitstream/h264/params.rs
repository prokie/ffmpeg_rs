//! H.264 sequence and picture parameter sets (sections 7.3.2.1, 7.3.2.2, and annex E).

use crate::bitstream::check_even_dimensions;
use crate::bitstream::nal::write_nal;
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, check};
use crate::bitstream::vui::{ChromaLocInfo, CropRect, VideoSignalType, vui_common};
use crate::error::{Error, Result};
use crate::frame::MAX_DIMENSION;

use super::{NalType, Parser};

/// Highest `seq_parameter_set_id`.
pub(super) const MAX_SPS_ID: u32 = 31;

/// Sequence parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sps {
    pub profile_idc: u8,
    /// `constraint_set0_flag` (most significant bit) to `constraint_set5_flag`, then two zeros.
    pub constraint_set_flags: u8,
    pub level_idc: u8,
    pub seq_parameter_set_id: u8,
    /// 0 for monochrome, 1 for 4:2:0, 2 for 4:2:2, and 3 for 4:4:4.
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    /// Present if `seq_scaling_matrix_present_flag` is set.
    pub scaling_matrix: Option<ScalingMatrix>,
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_value_allowed_flag: bool,
    pub pic_width_in_mbs_minus1: u16,
    pub pic_height_in_map_units_minus1: u16,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    /// Present if `frame_cropping_flag` is set.
    pub frame_cropping: Option<FrameCropping>,
    /// Present if `vui_parameters_present_flag` is set.
    pub vui: Option<Vui>,
}

/// Rows and columns to remove from the decoded picture, in chroma sample units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameCropping {
    pub left: u16,
    pub right: u16,
    pub top: u16,
    pub bottom: u16,
}

/// Quantizer scaling lists of a parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScalingMatrix {
    /// Intra Y, Cb, Cr, then inter Y, Cb, Cr.
    pub lists_4x4: [ScalingList<16>; 6],
    /// Intra Y, inter Y, intra Cb, inter Cb, intra Cr, inter Cr.
    pub lists_8x8: [ScalingList<64>; 6],
}

/// One quantizer scaling list, in zigzag order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ScalingList<const N: usize> {
    /// Not transmitted. Falls back to another list.
    #[default]
    Fallback,
    /// The default list of the specification.
    Default,
    /// Transmitted values.
    Custom([u8; N]),
}

/// Video usability information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vui {
    /// `aspect_ratio_idc`, present if `aspect_ratio_info_present_flag` is set.
    pub aspect_ratio_idc: Option<u8>,
    /// Only transmitted if `aspect_ratio_idc` is 255 (`Extended_SAR`).
    pub sar_width: u16,
    pub sar_height: u16,
    /// `overscan_appropriate_flag`, present if `overscan_info_present_flag` is set.
    pub overscan_appropriate: Option<bool>,
    /// Present if `video_signal_type_present_flag` is set.
    pub video_signal_type: Option<VideoSignalType>,
    /// Present if `chroma_loc_info_present_flag` is set.
    pub chroma_loc_info: Option<ChromaLocInfo>,
    /// Present if `timing_info_present_flag` is set.
    pub timing_info: Option<TimingInfo>,
    /// Present if `nal_hrd_parameters_present_flag` is set.
    pub nal_hrd: Option<Hrd>,
    /// Present if `vcl_hrd_parameters_present_flag` is set.
    pub vcl_hrd: Option<Hrd>,
    pub low_delay_hrd_flag: bool,
    pub pic_struct_present_flag: bool,
    /// Present if `bitstream_restriction_flag` is set.
    pub bitstream_restriction: Option<BitstreamRestriction>,
}

/// Frame rate. The number of frames per second is `time_scale / (2 * num_units_in_tick)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimingInfo {
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: bool,
}

/// Hypothetical reference decoder parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hrd {
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    /// The `cpb_cnt_minus1 + 1` buffer descriptions.
    pub cpbs: Vec<CpbEntry>,
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub time_offset_length: u8,
}

/// One coded picture buffer in [`Hrd`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpbEntry {
    pub bit_rate_value_minus1: u32,
    pub cpb_size_value_minus1: u32,
    pub cbr_flag: bool,
}

/// Limits that let decoders use less memory and output pictures earlier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitstreamRestriction {
    pub motion_vectors_over_pic_boundaries_flag: bool,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_mb_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub max_num_reorder_frames: u8,
    pub max_dec_frame_buffering: u8,
}

impl Sps {
    /// Creates parameters for a progressive 8-bit 4:2:0 BT.709 stream without B-frames.
    ///
    /// `width` and `height` must be even. They don't have to be multiples of the macroblock size.
    pub fn new(
        profile_idc: u8,
        level_idc: u8,
        width: u32,
        height: u32,
        max_num_ref_frames: u8,
    ) -> Result<Self> {
        check_even_dimensions(width, height)?;
        let crop = |size: u32| ((size.next_multiple_of(16) - size) / 2) as u16;
        let cropping = FrameCropping {
            right: crop(width),
            bottom: crop(height),
            ..FrameCropping::default()
        };
        Ok(Self {
            profile_idc,
            // Baseline without the features that only it has, which nothing implements.
            constraint_set_flags: if profile_idc == 66 { 0b1100_0000 } else { 0 },
            level_idc,
            chroma_format_idc: 1,
            log2_max_frame_num_minus4: 4,
            // Output order is decoding order.
            pic_order_cnt_type: 2,
            max_num_ref_frames,
            pic_width_in_mbs_minus1: (width.div_ceil(16) - 1) as u16,
            pic_height_in_map_units_minus1: (height.div_ceil(16) - 1) as u16,
            frame_mbs_only_flag: true,
            direct_8x8_inference_flag: true,
            frame_cropping: (cropping != FrameCropping::default()).then_some(cropping),
            vui: Some(Vui {
                video_signal_type: Some(VideoSignalType::BT709_LIMITED),
                // Without this, decoders may delay their output by several frames.
                bitstream_restriction: Some(BitstreamRestriction {
                    motion_vectors_over_pic_boundaries_flag: true,
                    log2_max_mv_length_horizontal: 15,
                    log2_max_mv_length_vertical: 15,
                    max_num_reorder_frames: 0,
                    max_dec_frame_buffering: max_num_ref_frames,
                    ..BitstreamRestriction::default()
                }),
                ..Vui::default()
            }),
            ..Self::default()
        })
    }

    /// Returns the width and height of the decoded picture in pixels, before cropping.
    #[must_use]
    pub fn coded_size(&self) -> (u32, u32) {
        let field_factor = if self.frame_mbs_only_flag { 1 } else { 2 };
        (
            (u32::from(self.pic_width_in_mbs_minus1) + 1) * 16,
            (u32::from(self.pic_height_in_map_units_minus1) + 1) * 16 * field_factor,
        )
    }

    /// Returns the rows and columns to remove from the decoded picture, in pixels.
    #[must_use]
    pub fn crop_in_pixels(&self) -> CropRect {
        let crop = self.frame_cropping.unwrap_or_default();
        let unit_x = if matches!(self.chroma_array_type(), 1 | 2) {
            2
        } else {
            1
        };
        let unit_y = if self.chroma_array_type() == 1 { 2 } else { 1 }
            * if self.frame_mbs_only_flag { 1 } else { 2 };
        CropRect {
            left: u32::from(crop.left) * unit_x,
            right: u32::from(crop.right) * unit_x,
            top: u32::from(crop.top) * unit_y,
            bottom: u32::from(crop.bottom) * unit_y,
        }
    }

    /// Returns the width and height of the picture in pixels, after cropping.
    #[must_use]
    pub fn display_size(&self) -> (u32, u32) {
        self.crop_in_pixels().apply(self.coded_size())
    }

    /// Returns `ChromaArrayType`, which is 0 if color planes are coded separately.
    #[must_use]
    pub fn chroma_array_type(&self) -> u8 {
        if self.separate_colour_plane_flag {
            0
        } else {
            self.chroma_format_idc
        }
    }

    /// Returns `MaxFrameNum`.
    pub(super) fn max_frame_num(&self) -> u32 {
        1 << (self.log2_max_frame_num_minus4 + 4)
    }

    /// Returns the number of frames the decoded picture buffer has to hold.
    #[must_use]
    pub fn max_dec_frame_buffering(&self) -> usize {
        let restriction = self.vui.as_ref().and_then(|v| v.bitstream_restriction);
        let frames = restriction.map_or_else(
            || {
                if self.is_intra_only() {
                    0
                } else {
                    self.max_dpb_frames()
                }
            },
            |r| r.max_dec_frame_buffering.into(),
        );
        frames.max(self.max_num_ref_frames.into()).max(1)
    }

    /// Returns how many frames can precede a frame in decoding order and follow it in output
    /// order.
    #[must_use]
    pub fn max_num_reorder_frames(&self) -> usize {
        let restriction = self.vui.as_ref().and_then(|v| v.bitstream_restriction);
        match restriction {
            _ if self.pic_order_cnt_type == 2 || self.is_intra_only() => 0,
            Some(r) => r.max_num_reorder_frames.into(),
            None => self.max_dec_frame_buffering(),
        }
    }

    /// Returns whether the profile only allows IDR pictures.
    fn is_intra_only(&self) -> bool {
        self.profile_idc == 44
            || (matches!(self.profile_idc, 86 | 100 | 110 | 122 | 244)
                && self.constraint_set_flags & 0b0001_0000 != 0)
    }

    /// Returns `MaxDpbFrames` (table A-1).
    fn max_dpb_frames(&self) -> usize {
        let max_dpb_mbs = match self.level_idc {
            11 if self.constraint_set_flags & 0b0001_0000 != 0 => 396, // Level 1b
            0..=10 => 396,
            11 => 900,
            12..=20 => 2376,
            21 => 4752,
            22..=30 => 8100,
            31 => 18_000,
            32 => 20_480,
            33..=41 => 32_768,
            42 => 34_816,
            43..=50 => 110_400,
            51..=52 => 184_320,
            _ => 696_320,
        };
        let (width, height) = self.coded_size();
        (max_dpb_mbs / (width / 16 * (height / 16))).min(16) as usize
    }

    /// Appends the parameter set to an Annex-B byte stream.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        writer.u("nal_header", 8, &mut (3 << 5 | NalType::SPS.0))?;
        sps_syntax(&mut writer, &mut self.clone())?;
        writer.trailing_bits();
        write_nal(&writer.into_bytes(), out);
        Ok(())
    }

    /// Parses the parameter set after the NAL unit header.
    pub(super) fn parse(reader: &mut BitReader<'_>) -> Result<Self> {
        let mut sps = Self::default();
        sps_syntax(reader, &mut sps)?;
        let (width, height) = sps.coded_size();
        let crop = sps.crop_in_pixels();
        if width > MAX_DIMENSION
            || height > MAX_DIMENSION
            || crop.left + crop.right >= width
            || crop.top + crop.bottom >= height
        {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "SPS dimensions are too large or cropped to nothing",
            });
        }
        Ok(sps)
    }
}

/// Picture parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pps {
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub entropy_coding_mode_flag: bool,
    pub bottom_field_pic_order_in_frame_present_flag: bool,
    /// `num_ref_idx_l0_default_active_minus1` and `num_ref_idx_l1_default_active_minus1`.
    pub num_ref_idx_default_active_minus1: [u8; 2],
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    /// Fields that only the High profiles have.
    pub high: Option<PpsHigh>,
}

/// Fields of a [`Pps`] that only the High profiles have.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PpsHigh {
    pub transform_8x8_mode_flag: bool,
    /// Present if `pic_scaling_matrix_present_flag` is set.
    pub scaling_matrix: Option<ScalingMatrix>,
    pub second_chroma_qp_index_offset: i8,
}

impl Pps {
    /// Returns the offset between the luma and Cr quantizer parameters.
    #[must_use]
    pub fn second_chroma_qp_index_offset(&self) -> i8 {
        self.high.as_ref().map_or(self.chroma_qp_index_offset, |h| {
            h.second_chroma_qp_index_offset
        })
    }

    /// Appends the parameter set to an Annex-B byte stream. `sps` is the one it refers to.
    pub fn write(&self, sps: &Sps, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        writer.u("nal_header", 8, &mut (3 << 5 | NalType::PPS.0))?;
        let mut pps = self.clone();
        pps_ids(&mut writer, &mut pps)?;
        pps_syntax(&mut writer, &mut pps, sps)?;
        writer.trailing_bits();
        write_nal(&writer.into_bytes(), out);
        Ok(())
    }

    /// Parses the parameter set after the NAL unit header. `parser` has the SPS it refers to.
    pub(super) fn parse(reader: &mut BitReader<'_>, parser: &Parser) -> Result<Self> {
        let mut pps = Self::default();
        pps_ids(reader, &mut pps)?;
        let sps = parser.find_sps(pps.seq_parameter_set_id)?;
        pps_syntax(reader, &mut pps, sps)?;
        Ok(pps)
    }
}

/// Quantizer scaling lists after applying all fall-back rules, in zigzag order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedScalingLists {
    /// Intra Y, Cb, Cr, then inter Y, Cb, Cr.
    pub lists_4x4: [[u8; 16]; 6],
    /// Intra Y, inter Y, intra Cb, inter Cb, intra Cr, inter Cr.
    pub lists_8x8: [[u8; 64]; 6],
}

impl ResolvedScalingLists {
    /// Returns the scaling lists that apply to pictures that use `sps` and `pps`.
    #[must_use]
    pub fn new(sps: &Sps, pps: &Pps) -> Self {
        let defaults = Self {
            lists_4x4: std::array::from_fn(|i| DEFAULT_4X4[i / 3]),
            lists_8x8: std::array::from_fn(|i| DEFAULT_8X8[i % 2]),
        };
        let sequence = sps.scaling_matrix.as_ref().map_or(
            Self {
                lists_4x4: [[16; 16]; 6],
                lists_8x8: [[16; 64]; 6],
            },
            |matrix| Self::resolve(matrix, &defaults, &defaults),
        );
        match pps.high.as_ref().and_then(|h| h.scaling_matrix.as_ref()) {
            // Lists of the picture fall back to those of the sequence, if it has any.
            Some(matrix) if sps.scaling_matrix.is_some() => {
                Self::resolve(matrix, &sequence, &defaults)
            }
            Some(matrix) => Self::resolve(matrix, &defaults, &defaults),
            None => sequence,
        }
    }

    /// Applies table 7-2: the first list of each kind falls back to `fallback`, and the others to
    /// the list before them.
    fn resolve(matrix: &ScalingMatrix, fallback: &Self, defaults: &Self) -> Self {
        fn pick<const N: usize>(
            lists: &[ScalingList<N>; 6],
            fallback: &[[u8; N]; 6],
            defaults: &[[u8; N]; 6],
            is_first: impl Fn(usize) -> bool,
            step: usize,
        ) -> [[u8; N]; 6] {
            let mut out = *fallback;
            for i in 0..6 {
                out[i] = match &lists[i] {
                    ScalingList::Custom(list) => *list,
                    ScalingList::Default => defaults[i],
                    ScalingList::Fallback if is_first(i) => fallback[i],
                    ScalingList::Fallback => out[i - step],
                };
            }
            out
        }
        Self {
            lists_4x4: pick(
                &matrix.lists_4x4,
                &fallback.lists_4x4,
                &defaults.lists_4x4,
                |i| i % 3 == 0,
                1,
            ),
            lists_8x8: pick(
                &matrix.lists_8x8,
                &fallback.lists_8x8,
                &defaults.lists_8x8,
                |i| i < 2,
                2,
            ),
        }
    }
}

/// `Default_4x4_Intra` and `Default_4x4_Inter` (table 7-3).
const DEFAULT_4X4: [[u8; 16]; 2] = [
    [
        6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
    ],
    [
        10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
    ],
];

/// `Default_8x8_Intra` and `Default_8x8_Inter` (table 7-4).
const DEFAULT_8X8: [[u8; 64]; 2] = [
    [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25,
        25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31,
        31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22,
        22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27,
        27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

/// Returns whether SPSs with `profile_idc` contain chroma format and bit depth fields.
fn is_high_profile(profile_idc: u8) -> bool {
    matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    )
}

fn sps_syntax<S: Syntax>(s: &mut S, sps: &mut Sps) -> Result<()> {
    s.u("profile_idc", 8, &mut sps.profile_idc)?;
    s.u("constraint_set_flags", 8, &mut sps.constraint_set_flags)?;
    s.u("level_idc", 8, &mut sps.level_idc)?;
    s.ue(
        "seq_parameter_set_id",
        &mut sps.seq_parameter_set_id,
        MAX_SPS_ID,
    )?;
    if is_high_profile(sps.profile_idc) {
        s.ue("chroma_format_idc", &mut sps.chroma_format_idc, 3)?;
        if sps.chroma_format_idc == 3 {
            s.flag(
                "separate_colour_plane_flag",
                &mut sps.separate_colour_plane_flag,
            )?;
        }
        s.ue("bit_depth_luma_minus8", &mut sps.bit_depth_luma_minus8, 6)?;
        s.ue(
            "bit_depth_chroma_minus8",
            &mut sps.bit_depth_chroma_minus8,
            6,
        )?;
        s.flag(
            "qpprime_y_zero_transform_bypass_flag",
            &mut sps.qpprime_y_zero_transform_bypass_flag,
        )?;
        if let Some(matrix) =
            s.option("seq_scaling_matrix_present_flag", &mut sps.scaling_matrix)?
        {
            let count_8x8 = if sps.chroma_format_idc == 3 { 6 } else { 2 };
            scaling_matrix(s, "seq_scaling_list_present_flag", matrix, count_8x8)?;
        }
    } else {
        sps.chroma_format_idc = 1;
    }
    s.ue(
        "log2_max_frame_num_minus4",
        &mut sps.log2_max_frame_num_minus4,
        12,
    )?;
    s.ue("pic_order_cnt_type", &mut sps.pic_order_cnt_type, 2)?;
    if sps.pic_order_cnt_type == 0 {
        s.ue(
            "log2_max_pic_order_cnt_lsb_minus4",
            &mut sps.log2_max_pic_order_cnt_lsb_minus4,
            12,
        )?;
    } else if sps.pic_order_cnt_type == 1 {
        let range = -i32::MAX..=i32::MAX;
        s.flag(
            "delta_pic_order_always_zero_flag",
            &mut sps.delta_pic_order_always_zero_flag,
        )?;
        s.se(
            "offset_for_non_ref_pic",
            &mut sps.offset_for_non_ref_pic,
            range.clone(),
        )?;
        s.se(
            "offset_for_top_to_bottom_field",
            &mut sps.offset_for_top_to_bottom_field,
            range.clone(),
        )?;
        let mut count = sps.offset_for_ref_frame.len() as u32;
        s.ue("num_ref_frames_in_pic_order_cnt_cycle", &mut count, 255)?;
        sps.offset_for_ref_frame.resize(count as usize, 0);
        for offset in &mut sps.offset_for_ref_frame {
            s.se("offset_for_ref_frame", offset, range.clone())?;
        }
    }
    s.ue("max_num_ref_frames", &mut sps.max_num_ref_frames, 16)?;
    s.flag(
        "gaps_in_frame_num_allowed_flag",
        &mut sps.gaps_in_frame_num_value_allowed_flag,
    )?;
    let max_mbs = MAX_DIMENSION / 16;
    s.ue(
        "pic_width_in_mbs_minus1",
        &mut sps.pic_width_in_mbs_minus1,
        max_mbs - 1,
    )?;
    s.ue(
        "pic_height_in_map_units_minus1",
        &mut sps.pic_height_in_map_units_minus1,
        max_mbs - 1,
    )?;
    s.flag("frame_mbs_only_flag", &mut sps.frame_mbs_only_flag)?;
    if !sps.frame_mbs_only_flag {
        s.flag(
            "mb_adaptive_frame_field_flag",
            &mut sps.mb_adaptive_frame_field_flag,
        )?;
    }
    s.flag(
        "direct_8x8_inference_flag",
        &mut sps.direct_8x8_inference_flag,
    )?;
    if let Some(crop) = s.option("frame_cropping_flag", &mut sps.frame_cropping)? {
        s.ue("frame_crop_left_offset", &mut crop.left, MAX_DIMENSION)?;
        s.ue("frame_crop_right_offset", &mut crop.right, MAX_DIMENSION)?;
        s.ue("frame_crop_top_offset", &mut crop.top, MAX_DIMENSION)?;
        s.ue("frame_crop_bottom_offset", &mut crop.bottom, MAX_DIMENSION)?;
    }
    if let Some(vui) = s.option("vui_parameters_present_flag", &mut sps.vui)? {
        vui_syntax(s, vui)?;
    }
    Ok(())
}

fn scaling_matrix<S: Syntax>(
    s: &mut S,
    present_flag: &'static str,
    matrix: &mut ScalingMatrix,
    count_8x8: usize,
) -> Result<()> {
    for list in &mut matrix.lists_4x4 {
        scaling_list(s, present_flag, list)?;
    }
    for list in &mut matrix.lists_8x8[..count_8x8] {
        scaling_list(s, present_flag, list)?;
    }
    Ok(())
}

fn scaling_list<const N: usize, S: Syntax>(
    s: &mut S,
    present_flag: &'static str,
    list: &mut ScalingList<N>,
) -> Result<()> {
    let mut present = *list != ScalingList::Fallback;
    s.flag(present_flag, &mut present)?;
    if !present {
        return Ok(());
    }
    // A next value of zero ends the list: at the start it selects the default list, and later it
    // repeats the last value. The latter is never written.
    let (mut values, is_default) = match list {
        ScalingList::Custom(values) => (*values, false),
        _ => ([0; N], true),
    };
    let mut last = 8u8;
    let mut ended = false;
    for (i, value) in values.iter_mut().enumerate() {
        if !ended {
            let next = if is_default { 0 } else { *value };
            if !is_default {
                check("scaling_list", next.into(), 1..=255)?;
            }
            let mut delta = next.wrapping_sub(last) as i8;
            s.se("delta_scale", &mut delta, -128..=127)?;
            let next = last.wrapping_add(delta as u8);
            if next == 0 && i == 0 {
                *list = ScalingList::Default;
                return Ok(());
            }
            ended = next == 0;
            if !ended {
                last = next;
            }
        }
        *value = last;
    }
    *list = ScalingList::Custom(values);
    Ok(())
}

fn vui_syntax<S: Syntax>(s: &mut S, vui: &mut Vui) -> Result<()> {
    vui_common(
        s,
        &mut vui.aspect_ratio_idc,
        (&mut vui.sar_width, &mut vui.sar_height),
        &mut vui.overscan_appropriate,
        &mut vui.video_signal_type,
        &mut vui.chroma_loc_info,
    )?;
    if let Some(timing) = s.option("timing_info_present_flag", &mut vui.timing_info)? {
        s.u("num_units_in_tick", 32, &mut timing.num_units_in_tick)?;
        s.u("time_scale", 32, &mut timing.time_scale)?;
        s.flag("fixed_frame_rate_flag", &mut timing.fixed_frame_rate_flag)?;
    }
    if let Some(hrd) = s.option("nal_hrd_parameters_present_flag", &mut vui.nal_hrd)? {
        hrd_syntax(s, hrd)?;
    }
    if let Some(hrd) = s.option("vcl_hrd_parameters_present_flag", &mut vui.vcl_hrd)? {
        hrd_syntax(s, hrd)?;
    }
    if vui.nal_hrd.is_some() || vui.vcl_hrd.is_some() {
        s.flag("low_delay_hrd_flag", &mut vui.low_delay_hrd_flag)?;
    }
    s.flag("pic_struct_present_flag", &mut vui.pic_struct_present_flag)?;
    if let Some(r) = s.option("bitstream_restriction_flag", &mut vui.bitstream_restriction)? {
        s.flag(
            "motion_vectors_over_pic_boundaries_flag",
            &mut r.motion_vectors_over_pic_boundaries_flag,
        )?;
        s.ue(
            "max_bytes_per_pic_denom",
            &mut r.max_bytes_per_pic_denom,
            16,
        )?;
        s.ue("max_bits_per_mb_denom", &mut r.max_bits_per_mb_denom, 16)?;
        s.ue(
            "log2_max_mv_length_horizontal",
            &mut r.log2_max_mv_length_horizontal,
            16,
        )?;
        s.ue(
            "log2_max_mv_length_vertical",
            &mut r.log2_max_mv_length_vertical,
            16,
        )?;
        s.ue("max_num_reorder_frames", &mut r.max_num_reorder_frames, 16)?;
        s.ue(
            "max_dec_frame_buffering",
            &mut r.max_dec_frame_buffering,
            16,
        )?;
    }
    Ok(())
}

fn hrd_syntax<S: Syntax>(s: &mut S, hrd: &mut Hrd) -> Result<()> {
    let mut count_minus1 = hrd.cpbs.len().saturating_sub(1) as u32;
    s.ue("cpb_cnt_minus1", &mut count_minus1, 31)?;
    hrd.cpbs
        .resize(count_minus1 as usize + 1, CpbEntry::default());
    s.u("bit_rate_scale", 4, &mut hrd.bit_rate_scale)?;
    s.u("cpb_size_scale", 4, &mut hrd.cpb_size_scale)?;
    for cpb in &mut hrd.cpbs {
        s.ue(
            "bit_rate_value_minus1",
            &mut cpb.bit_rate_value_minus1,
            u32::MAX - 1,
        )?;
        s.ue(
            "cpb_size_value_minus1",
            &mut cpb.cpb_size_value_minus1,
            u32::MAX - 1,
        )?;
        s.flag("cbr_flag", &mut cpb.cbr_flag)?;
    }
    s.u(
        "initial_cpb_removal_delay_length_minus1",
        5,
        &mut hrd.initial_cpb_removal_delay_length_minus1,
    )?;
    s.u(
        "cpb_removal_delay_length_minus1",
        5,
        &mut hrd.cpb_removal_delay_length_minus1,
    )?;
    s.u(
        "dpb_output_delay_length_minus1",
        5,
        &mut hrd.dpb_output_delay_length_minus1,
    )?;
    s.u("time_offset_length", 5, &mut hrd.time_offset_length)
}

/// Codes the identifiers at the start of a PPS. The SPS has to be known to code the rest.
fn pps_ids<S: Syntax>(s: &mut S, pps: &mut Pps) -> Result<()> {
    s.ue("pic_parameter_set_id", &mut pps.pic_parameter_set_id, 255)?;
    s.ue(
        "seq_parameter_set_id",
        &mut pps.seq_parameter_set_id,
        MAX_SPS_ID,
    )
}

fn pps_syntax<S: Syntax>(s: &mut S, pps: &mut Pps, sps: &Sps) -> Result<()> {
    s.flag(
        "entropy_coding_mode_flag",
        &mut pps.entropy_coding_mode_flag,
    )?;
    s.flag(
        "bottom_field_pic_order_in_frame_present_flag",
        &mut pps.bottom_field_pic_order_in_frame_present_flag,
    )?;
    if s.exp_golomb("num_slice_groups_minus1", 0)? != 0 {
        return Err(Error::Unsupported("H.264 slice groups"));
    }
    let [l0, l1] = &mut pps.num_ref_idx_default_active_minus1;
    s.ue("num_ref_idx_l0_default_active_minus1", l0, 31)?;
    s.ue("num_ref_idx_l1_default_active_minus1", l1, 31)?;
    s.flag("weighted_pred_flag", &mut pps.weighted_pred_flag)?;
    s.u("weighted_bipred_idc", 2, &mut pps.weighted_bipred_idc)?;
    check("weighted_bipred_idc", pps.weighted_bipred_idc.into(), 0..=2)?;
    let min_qp = -26 - 6 * i32::from(sps.bit_depth_luma_minus8);
    s.se(
        "pic_init_qp_minus26",
        &mut pps.pic_init_qp_minus26,
        min_qp..=25,
    )?;
    s.se(
        "pic_init_qs_minus26",
        &mut pps.pic_init_qs_minus26,
        -26..=25,
    )?;
    s.se(
        "chroma_qp_index_offset",
        &mut pps.chroma_qp_index_offset,
        -12..=12,
    )?;
    s.flag(
        "deblocking_filter_control_present_flag",
        &mut pps.deblocking_filter_control_present_flag,
    )?;
    s.flag(
        "constrained_intra_pred_flag",
        &mut pps.constrained_intra_pred_flag,
    )?;
    s.flag(
        "redundant_pic_cnt_present_flag",
        &mut pps.redundant_pic_cnt_present_flag,
    )?;
    if s.more_rbsp_data(pps.high.is_some()) {
        let high = pps.high.get_or_insert_default();
        s.flag("transform_8x8_mode_flag", &mut high.transform_8x8_mode_flag)?;
        if let Some(matrix) =
            s.option("pic_scaling_matrix_present_flag", &mut high.scaling_matrix)?
        {
            let count_8x8 = match (high.transform_8x8_mode_flag, sps.chroma_format_idc) {
                (false, _) => 0,
                (true, 3) => 6,
                (true, _) => 2,
            };
            scaling_matrix(s, "pic_scaling_list_present_flag", matrix, count_8x8)?;
        }
        s.se(
            "second_chroma_qp_index_offset",
            &mut high.second_chroma_qp_index_offset,
            -12..=12,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_lists_follow_fallback_rules() {
        let flat = ResolvedScalingLists {
            lists_4x4: [[16; 16]; 6],
            lists_8x8: [[16; 64]; 6],
        };
        let mut sps = Sps::default();
        let mut pps = Pps::default();
        assert_eq!(ResolvedScalingLists::new(&sps, &pps), flat);

        let custom: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
        let mut matrix = ScalingMatrix::default();
        matrix.lists_4x4[1] = ScalingList::Custom(custom);
        matrix.lists_4x4[2] = ScalingList::Default;
        matrix.lists_8x8[2] = ScalingList::Custom([7; 64]);
        sps.scaling_matrix = Some(matrix);
        let sequence = ResolvedScalingLists::new(&sps, &pps);
        assert_eq!(
            sequence.lists_4x4,
            [
                DEFAULT_4X4[0],
                custom,
                DEFAULT_4X4[0],
                DEFAULT_4X4[1],
                DEFAULT_4X4[1],
                DEFAULT_4X4[1],
            ]
        );
        assert_eq!(
            sequence.lists_8x8,
            [
                DEFAULT_8X8[0],
                DEFAULT_8X8[1],
                [7; 64],
                DEFAULT_8X8[1],
                [7; 64],
                DEFAULT_8X8[1],
            ]
        );

        // The first list of each kind in a PPS falls back to the SPS.
        let mut matrix = ScalingMatrix::default();
        matrix.lists_4x4[0] = ScalingList::Custom([9; 16]);
        pps.high = Some(PpsHigh {
            scaling_matrix: Some(matrix),
            ..PpsHigh::default()
        });
        let picture = ResolvedScalingLists::new(&sps, &pps);
        assert_eq!(picture.lists_4x4[..3], [[9; 16]; 3]);
        assert_eq!(picture.lists_4x4[3..], [DEFAULT_4X4[1]; 3]);
        assert_eq!(picture.lists_8x8[0], DEFAULT_8X8[0]);
        assert_eq!(picture.lists_8x8[2], DEFAULT_8X8[0]);
        assert_eq!(picture.lists_8x8[3], DEFAULT_8X8[1]);
    }

    #[test]
    fn dpb_size_depends_on_level_and_dimensions() {
        let mut sps = Sps::new(100, 40, 1920, 1080, 1).unwrap();
        assert_eq!(sps.max_dec_frame_buffering(), 1);
        assert_eq!(sps.max_num_reorder_frames(), 0);
        sps.vui = None;
        assert_eq!(sps.max_dec_frame_buffering(), 4);
        assert_eq!(sps.max_num_reorder_frames(), 0);
        sps.pic_order_cnt_type = 0;
        assert_eq!(sps.max_num_reorder_frames(), 4);
    }
}

//! Video usability information that H.264 and HEVC have in common.

use super::syntax::Syntax;
use crate::error::Result;

/// Rows and columns to remove from each side of a decoded picture, in pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CropRect {
    /// Columns to remove on the left.
    pub left: u32,
    /// Columns to remove on the right.
    pub right: u32,
    /// Rows to remove at the top.
    pub top: u32,
    /// Rows to remove at the bottom.
    pub bottom: u32,
}

impl CropRect {
    /// Returns the size that is left of a `width`x`height` picture.
    pub(crate) fn apply(self, (width, height): (u32, u32)) -> (u32, u32) {
        (
            width.saturating_sub(self.left.saturating_add(self.right)),
            height.saturating_sub(self.top.saturating_add(self.bottom)),
        )
    }
}

/// Color information shared by H.264 and HEVC.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoSignalType {
    pub video_format: u8,
    pub video_full_range_flag: bool,
    /// Present if `colour_description_present_flag` is set.
    pub colour_description: Option<ColourDescription>,
}

impl VideoSignalType {
    /// Limited-range BT.709, the only color space this library converts to.
    pub const BT709_LIMITED: Self = Self {
        video_format: 5, // Unspecified, as opposed to PAL or NTSC.
        video_full_range_flag: false,
        colour_description: Some(ColourDescription::BT709),
    };
}

/// Color description codes, which H.264, HEVC, and AV1 share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourDescription {
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

impl ColourDescription {
    /// BT.709 primaries, transfer characteristics, and matrix coefficients.
    pub const BT709: Self = Self {
        colour_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
    };
}

impl Default for ColourDescription {
    /// Returns the code for "unspecified" in all fields.
    fn default() -> Self {
        Self {
            colour_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
        }
    }
}

/// Position of chroma samples relative to luma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChromaLocInfo {
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
}

/// Codes the part of the VUI that H.264 and HEVC have in common, up to the chroma location.
pub(crate) fn vui_common<S: Syntax>(
    s: &mut S,
    aspect_ratio_idc: &mut Option<u8>,
    sar: (&mut u16, &mut u16),
    overscan_appropriate: &mut Option<bool>,
    video_signal_type: &mut Option<VideoSignalType>,
    chroma_loc_info: &mut Option<ChromaLocInfo>,
) -> Result<()> {
    if let Some(idc) = s.option("aspect_ratio_info_present_flag", aspect_ratio_idc)? {
        s.u("aspect_ratio_idc", 8, idc)?;
        if *idc == 255 {
            s.u("sar_width", 16, sar.0)?;
            s.u("sar_height", 16, sar.1)?;
        }
    }
    if let Some(flag) = s.option("overscan_info_present_flag", overscan_appropriate)? {
        s.flag("overscan_appropriate_flag", flag)?;
    }
    if let Some(signal) = s.option("video_signal_type_present_flag", video_signal_type)? {
        s.u("video_format", 3, &mut signal.video_format)?;
        s.flag("video_full_range_flag", &mut signal.video_full_range_flag)?;
        if let Some(colour) = s.option(
            "colour_description_present_flag",
            &mut signal.colour_description,
        )? {
            s.u("colour_primaries", 8, &mut colour.colour_primaries)?;
            s.u(
                "transfer_characteristics",
                8,
                &mut colour.transfer_characteristics,
            )?;
            s.u("matrix_coefficients", 8, &mut colour.matrix_coefficients)?;
        }
    }
    if let Some(loc) = s.option("chroma_loc_info_present_flag", chroma_loc_info)? {
        s.ue(
            "chroma_sample_loc_type_top_field",
            &mut loc.chroma_sample_loc_type_top_field,
            5,
        )?;
        s.ue(
            "chroma_sample_loc_type_bottom_field",
            &mut loc.chroma_sample_loc_type_bottom_field,
            5,
        )?;
    }
    Ok(())
}

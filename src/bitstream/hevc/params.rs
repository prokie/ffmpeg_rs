//! HEVC video, sequence, and picture parameter sets (sections 7.3.2.1 to 7.3.2.3 and annex E).

use crate::bitstream::check_even_dimensions;
use crate::bitstream::nal::write_nal;
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, check};
use crate::bitstream::vui::{ChromaLocInfo, CropRect, VideoSignalType, vui_common};
use crate::error::{Error, Result};
use crate::frame::MAX_DIMENSION;

use super::NalType;
use super::rps::{ShortTermRefPicSet, short_term_ref_pic_set};
use super::scaling::{ScalingListData, scaling_list_data};

/// Highest `vps_video_parameter_set_id` and `sps_seq_parameter_set_id`.
const MAX_SPS_ID: u32 = 15;

/// Highest `pps_pic_parameter_set_id`.
pub(super) const MAX_PPS_ID: u32 = 63;

/// Most pictures that the decoded picture buffer can hold, including the current one.
pub(super) const MAX_DPB_SIZE: u32 = 16;

/// Video parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vps {
    pub vps_video_parameter_set_id: u8,
    pub vps_base_layer_internal_flag: bool,
    pub vps_base_layer_available_flag: bool,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub sub_layer_ordering: SubLayerOrdering,
    pub vps_max_layer_id: u8,
    /// `layer_id_included_flag` of the layer sets after the first one. The most significant bit
    /// of each entry belongs to layer 0.
    pub layer_id_included: Vec<u64>,
    /// Present if `vps_timing_info_present_flag` is set.
    pub timing_info: Option<TimingInfo>,
    pub hrds: Vec<VpsHrd>,
}

/// Hypothetical reference decoder parameters of one layer set in a [`Vps`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VpsHrd {
    pub hrd_layer_set_idx: u16,
    /// Whether the common information is transmitted instead of copied from the previous entry.
    pub cprms_present_flag: bool,
    pub hrd: Hrd,
}

/// Profile, tier, and level.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub general: Profile,
    pub general_level_idc: u8,
    /// One entry for each temporal sub-layer except the highest.
    pub sub_layers: Vec<SubLayerProfile>,
}

/// Profile and tier of a stream or a temporal sub-layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Profile {
    pub profile_space: u8,
    pub tier_flag: bool,
    pub profile_idc: u8,
    /// `profile_compatibility_flag`. The most significant bit belongs to profile 0.
    pub profile_compatibility_flags: u32,
    /// The 48 bits from `progressive_source_flag` to `inbld_flag`.
    pub constraint_flags: u64,
}

/// Profile and level of a temporal sub-layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubLayerProfile {
    /// Present if `sub_layer_profile_present_flag` is set.
    pub profile: Option<Profile>,
    /// `sub_layer_level_idc`, present if `sub_layer_level_present_flag` is set.
    pub level_idc: Option<u8>,
}

/// Buffer sizes needed to decode a stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubLayerOrdering {
    pub sub_layer_ordering_info_present_flag: bool,
    /// One entry for each temporal sub-layer if `sub_layer_ordering_info_present_flag` is set.
    /// Otherwise one entry for all of them.
    pub entries: Vec<SubLayerOrderingEntry>,
}

/// Buffer sizes needed to decode up to a temporal sub-layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubLayerOrderingEntry {
    pub max_dec_pic_buffering_minus1: u8,
    pub max_num_reorder_pics: u8,
    pub max_latency_increase_plus1: u32,
}

impl SubLayerOrdering {
    /// Returns the limits for the complete stream.
    pub(crate) fn highest(&self) -> SubLayerOrderingEntry {
        self.entries.last().copied().unwrap_or_default()
    }
}

/// Frame rate. The number of frames per second is `time_scale / num_units_in_tick`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimingInfo {
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    /// `num_ticks_poc_diff_one_minus1`, present if `poc_proportional_to_timing_flag` is set.
    pub num_ticks_poc_diff_one_minus1: Option<u32>,
}

/// Hypothetical reference decoder parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hrd {
    pub common: HrdCommon,
    /// One entry for each temporal sub-layer.
    pub sub_layers: Vec<HrdSubLayer>,
}

/// Parameters of an [`Hrd`] that apply to all temporal sub-layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HrdCommon {
    pub nal_hrd_parameters_present_flag: bool,
    pub vcl_hrd_parameters_present_flag: bool,
    /// Present if `sub_pic_hrd_params_present_flag` is set.
    pub sub_pic: Option<HrdSubPic>,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub au_cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
}

/// Parameters of an [`Hrd`] that operates on parts of pictures.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HrdSubPic {
    pub tick_divisor_minus2: u8,
    pub du_cpb_removal_delay_increment_length_minus1: u8,
    pub sub_pic_cpb_params_in_pic_timing_sei_flag: bool,
    pub dpb_output_delay_du_length_minus1: u8,
    pub cpb_size_du_scale: u8,
}

/// Parameters of an [`Hrd`] for one temporal sub-layer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HrdSubLayer {
    pub fixed_pic_rate_general_flag: bool,
    pub fixed_pic_rate_within_cvs_flag: bool,
    pub elemental_duration_in_tc_minus1: u16,
    pub low_delay_hrd_flag: bool,
    pub cpb_cnt_minus1: u8,
    /// Buffer descriptions for NAL units, if present.
    pub nal_cpbs: Vec<CpbEntry>,
    /// Buffer descriptions for slices only, if present.
    pub vcl_cpbs: Vec<CpbEntry>,
}

/// One coded picture buffer in [`HrdSubLayer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpbEntry {
    pub bit_rate_value_minus1: u32,
    pub cpb_size_value_minus1: u32,
    pub cpb_size_du_value_minus1: u32,
    pub bit_rate_du_value_minus1: u32,
    pub cbr_flag: bool,
}

/// Sequence parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sps {
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
    /// 0 for monochrome, 1 for 4:2:0, 2 for 4:2:2, and 3 for 4:4:4.
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    /// Present if `conformance_window_flag` is set.
    pub conformance_window: Option<Window>,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sub_layer_ordering: SubLayerOrdering,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled_flag: bool,
    /// Present if `sps_scaling_list_data_present_flag` is set.
    pub scaling_list_data: Option<ScalingListData>,
    pub amp_enabled_flag: bool,
    pub sample_adaptive_offset_enabled_flag: bool,
    /// Present if `pcm_enabled_flag` is set.
    pub pcm: Option<Pcm>,
    /// The `num_short_term_ref_pic_sets` sets that slices can choose from.
    pub short_term_ref_pic_sets: Vec<ShortTermRefPicSet>,
    pub long_term_ref_pics_present_flag: bool,
    /// The `num_long_term_ref_pics_sps` references that slices can choose from.
    pub long_term_ref_pics: Vec<LongTermRefPic>,
    pub sps_temporal_mvp_enabled_flag: bool,
    pub strong_intra_smoothing_enabled_flag: bool,
    /// Present if `vui_parameters_present_flag` is set.
    pub vui: Option<Vui>,
    /// Present if `sps_range_extension_flag` is set.
    pub range_extension: Option<SpsRangeExtension>,
}

/// Rows and columns to remove from the decoded picture, in chroma sample units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Window {
    pub left: u16,
    pub right: u16,
    pub top: u16,
    pub bottom: u16,
}

/// Format of uncompressed blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Pcm {
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: bool,
}

/// Long-term reference picture that is described in the [`Sps`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongTermRefPic {
    pub lt_ref_pic_poc_lsb_sps: u16,
    pub used_by_curr_pic_lt_sps_flag: bool,
}

/// Tools for formats other than 4:2:0 with 8 or 10 bits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpsRangeExtension {
    pub transform_skip_rotation_enabled_flag: bool,
    pub transform_skip_context_enabled_flag: bool,
    pub implicit_rdpcm_enabled_flag: bool,
    pub explicit_rdpcm_enabled_flag: bool,
    pub extended_precision_processing_flag: bool,
    pub intra_smoothing_disabled_flag: bool,
    pub high_precision_offsets_enabled_flag: bool,
    pub persistent_rice_adaptation_enabled_flag: bool,
    pub cabac_bypass_alignment_enabled_flag: bool,
}

/// Video usability information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vui {
    /// `aspect_ratio_idc`, present if `aspect_ratio_info_present_flag` is set.
    pub aspect_ratio_idc: Option<u8>,
    /// Only transmitted if `aspect_ratio_idc` is 255 (`EXTENDED_SAR`).
    pub sar_width: u16,
    pub sar_height: u16,
    /// `overscan_appropriate_flag`, present if `overscan_info_present_flag` is set.
    pub overscan_appropriate: Option<bool>,
    /// Present if `video_signal_type_present_flag` is set.
    pub video_signal_type: Option<VideoSignalType>,
    /// Present if `chroma_loc_info_present_flag` is set.
    pub chroma_loc_info: Option<ChromaLocInfo>,
    pub neutral_chroma_indication_flag: bool,
    pub field_seq_flag: bool,
    pub frame_field_info_present_flag: bool,
    /// Present if `default_display_window_flag` is set.
    pub default_display_window: Option<Window>,
    /// Present if `vui_timing_info_present_flag` is set.
    pub timing_info: Option<TimingInfo>,
    /// Present if `vui_hrd_parameters_present_flag` is set. Requires `timing_info`.
    pub hrd: Option<Hrd>,
    /// Present if `bitstream_restriction_flag` is set.
    pub bitstream_restriction: Option<BitstreamRestriction>,
}

/// Limits that a stream promises to keep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitstreamRestriction {
    pub tiles_fixed_structure_flag: bool,
    pub motion_vectors_over_pic_boundaries_flag: bool,
    pub restricted_ref_pic_lists_flag: bool,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
}

impl Vps {
    /// Creates parameters that match `sps`.
    #[must_use]
    pub fn new(sps: &Sps) -> Self {
        Self {
            vps_video_parameter_set_id: sps.sps_video_parameter_set_id,
            vps_base_layer_internal_flag: true,
            vps_base_layer_available_flag: true,
            vps_max_sub_layers_minus1: sps.sps_max_sub_layers_minus1,
            vps_temporal_id_nesting_flag: sps.sps_temporal_id_nesting_flag,
            profile_tier_level: sps.profile_tier_level.clone(),
            sub_layer_ordering: sps.sub_layer_ordering.clone(),
            ..Self::default()
        }
    }

    /// Appends the parameter set to an Annex-B byte stream.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        NalType::VPS.write_header(&mut writer, 0)?;
        vps_syntax(&mut writer, &mut self.clone())?;
        writer.trailing_bits();
        write_nal(&writer.into_bytes(), out);
        Ok(())
    }

    /// Parses the parameter set after the NAL unit header.
    pub(super) fn parse(reader: &mut BitReader<'_>) -> Result<Self> {
        let mut vps = Self::default();
        vps_syntax(reader, &mut vps)?;
        Ok(vps)
    }
}

impl Sps {
    /// Creates parameters for an 8-bit 4:2:0 BT.709 stream without B-frames.
    ///
    /// `width` and `height` must be even. The coded size is rounded up to multiples of
    /// `alignment`, whose width and height must be powers of two and at least 8, the smallest
    /// coding block size.
    /// `max_num_ref_frames` is the number of previous pictures that have to be kept.
    ///
    /// Coding tools are off and block sizes range from 8x8 to 64x64. Encoders that work
    /// differently have to change the fields.
    pub fn new(
        general_level_idc: u8,
        width: u32,
        height: u32,
        alignment: (u32, u32),
        max_num_ref_frames: u8,
    ) -> Result<Self> {
        check_even_dimensions(width, height)?;
        let align = |size: u32, alignment: u32| {
            let is_valid = alignment.is_power_of_two() && (8..=MAX_DIMENSION).contains(&alignment);
            let aligned = is_valid.then(|| size.next_multiple_of(alignment));
            aligned.filter(|&size| size <= MAX_DIMENSION)
        };
        let coded_size = [align(width, alignment.0), align(height, alignment.1)];
        let [Some(coded_width), Some(coded_height)] = coded_size else {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "size can't be rounded up to the alignment",
            });
        };
        let window = Window {
            right: ((coded_width - width) / 2) as u16,
            bottom: ((coded_height - height) / 2) as u16,
            ..Window::default()
        };
        Ok(Self {
            sps_temporal_id_nesting_flag: true,
            profile_tier_level: ProfileTierLevel {
                general: Profile::MAIN,
                general_level_idc,
                sub_layers: Vec::new(),
            },
            chroma_format_idc: 1,
            pic_width_in_luma_samples: coded_width as u16,
            pic_height_in_luma_samples: coded_height as u16,
            conformance_window: (window != Window::default()).then_some(window),
            log2_max_pic_order_cnt_lsb_minus4: 4,
            sub_layer_ordering: SubLayerOrdering {
                sub_layer_ordering_info_present_flag: true,
                entries: vec![SubLayerOrderingEntry {
                    max_dec_pic_buffering_minus1: max_num_ref_frames,
                    max_num_reorder_pics: 0,
                    max_latency_increase_plus1: 0,
                }],
            },
            log2_diff_max_min_luma_coding_block_size: 3,
            log2_diff_max_min_luma_transform_block_size: 3,
            max_transform_hierarchy_depth_inter: 3,
            max_transform_hierarchy_depth_intra: 3,
            vui: Some(Vui {
                video_signal_type: Some(VideoSignalType::BT709_LIMITED),
                ..Vui::default()
            }),
            ..Self::default()
        })
    }

    /// Returns the width and height of the decoded picture in pixels, before cropping.
    #[must_use]
    pub fn coded_size(&self) -> (u32, u32) {
        (
            self.pic_width_in_luma_samples.into(),
            self.pic_height_in_luma_samples.into(),
        )
    }

    /// Returns the rows and columns to remove from the decoded picture, in pixels.
    #[must_use]
    pub fn crop_in_pixels(&self) -> CropRect {
        let window = self.conformance_window.unwrap_or_default();
        let unit_x = if matches!(self.chroma_format_idc, 1 | 2) {
            2
        } else {
            1
        };
        let unit_y = if self.chroma_format_idc == 1 { 2 } else { 1 };
        CropRect {
            left: u32::from(window.left) * unit_x,
            right: u32::from(window.right) * unit_x,
            top: u32::from(window.top) * unit_y,
            bottom: u32::from(window.bottom) * unit_y,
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

    /// Returns `CtbLog2SizeY`.
    fn ctb_log2_size(&self) -> u32 {
        u32::from(
            self.log2_min_luma_coding_block_size_minus3
                + 3
                + self.log2_diff_max_min_luma_coding_block_size,
        )
    }

    /// Returns the width and height of the picture in coding tree blocks.
    pub(crate) fn size_in_ctbs(&self) -> (u32, u32) {
        let (width, height) = self.coded_size();
        let ctb_size = 1 << self.ctb_log2_size();
        (width.div_ceil(ctb_size), height.div_ceil(ctb_size))
    }

    /// Returns `MaxPicOrderCntLsb`.
    pub(crate) fn max_poc_lsb(&self) -> i32 {
        1 << (self.log2_max_pic_order_cnt_lsb_minus4 + 4)
    }

    /// Appends the parameter set to an Annex-B byte stream.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        NalType::SPS.write_header(&mut writer, 0)?;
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
        if width == 0
            || height == 0
            || crop.left + crop.right >= width
            || crop.top + crop.bottom >= height
        {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "SPS dimensions are zero or cropped to nothing",
            });
        }
        Ok(sps)
    }
}

impl Profile {
    /// Main profile for progressive video, which is also compatible with Main 10.
    pub const MAIN: Self = Self {
        profile_space: 0,
        tier_flag: false,
        profile_idc: 1,
        profile_compatibility_flags: 0x6000_0000,
        // Progressive, not interlaced, not packed, and frames only.
        constraint_flags: 0b1011 << 44,
    };
}

/// Picture parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: bool,
    pub output_flag_present_flag: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: bool,
    pub cabac_init_present_flag: bool,
    /// `num_ref_idx_l0_default_active_minus1` and `num_ref_idx_l1_default_active_minus1`.
    pub num_ref_idx_default_active_minus1: [u8; 2],
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: bool,
    pub transform_skip_enabled_flag: bool,
    /// `diff_cu_qp_delta_depth`, present if `cu_qp_delta_enabled_flag` is set.
    pub diff_cu_qp_delta_depth: Option<u8>,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_flag: bool,
    pub transquant_bypass_enabled_flag: bool,
    pub entropy_coding_sync_enabled_flag: bool,
    /// Present if `tiles_enabled_flag` is set.
    pub tiles: Option<Tiles>,
    pub pps_loop_filter_across_slices_enabled_flag: bool,
    /// Present if `deblocking_filter_control_present_flag` is set.
    pub deblocking_filter_control: Option<DeblockingFilterControl>,
    /// Present if `pps_scaling_list_data_present_flag` is set.
    pub scaling_list_data: Option<ScalingListData>,
    pub lists_modification_present_flag: bool,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: bool,
    /// Present if `pps_range_extension_flag` is set.
    pub range_extension: Option<PpsRangeExtension>,
}

/// Division of pictures into independently coded rectangles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tiles {
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    /// Sizes of all tiles except the last, or `None` if `uniform_spacing_flag` is set.
    pub explicit_sizes: Option<TileSizes>,
    pub loop_filter_across_tiles_enabled_flag: bool,
}

/// Tile sizes in coding tree blocks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TileSizes {
    pub column_width_minus1: Vec<u16>,
    pub row_height_minus1: Vec<u16>,
}

/// Deblocking filter parameters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeblockingFilterControl {
    pub deblocking_filter_override_enabled_flag: bool,
    pub pps_deblocking_filter_disabled_flag: bool,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
}

/// Tools for formats other than 4:2:0 with 8 or 10 bits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PpsRangeExtension {
    pub log2_max_transform_skip_block_size_minus2: u8,
    pub cross_component_prediction_enabled_flag: bool,
    /// Present if `chroma_qp_offset_list_enabled_flag` is set.
    pub chroma_qp_offset_list: Option<ChromaQpOffsetList>,
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
}

/// Chroma quantizer offsets that coding units can choose from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChromaQpOffsetList {
    pub diff_cu_chroma_qp_offset_depth: u8,
    /// Pairs of `cb_qp_offset_list` and `cr_qp_offset_list` entries.
    pub offsets: Vec<[i8; 2]>,
}

impl Pps {
    /// Appends the parameter set to an Annex-B byte stream.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut writer = BitWriter::new();
        NalType::PPS.write_header(&mut writer, 0)?;
        pps_syntax(&mut writer, &mut self.clone())?;
        writer.trailing_bits();
        write_nal(&writer.into_bytes(), out);
        Ok(())
    }

    /// Parses the parameter set after the NAL unit header.
    pub(super) fn parse(reader: &mut BitReader<'_>) -> Result<Self> {
        let mut pps = Self::default();
        pps_syntax(reader, &mut pps)?;
        Ok(pps)
    }
}

fn vps_syntax<S: Syntax>(s: &mut S, vps: &mut Vps) -> Result<()> {
    s.u(
        "vps_video_parameter_set_id",
        4,
        &mut vps.vps_video_parameter_set_id,
    )?;
    s.flag(
        "vps_base_layer_internal_flag",
        &mut vps.vps_base_layer_internal_flag,
    )?;
    s.flag(
        "vps_base_layer_available_flag",
        &mut vps.vps_base_layer_available_flag,
    )?;
    s.u("vps_max_layers_minus1", 6, &mut vps.vps_max_layers_minus1)?;
    s.u(
        "vps_max_sub_layers_minus1",
        3,
        &mut vps.vps_max_sub_layers_minus1,
    )?;
    check(
        "vps_max_sub_layers_minus1",
        vps.vps_max_sub_layers_minus1.into(),
        0..=6,
    )?;
    s.flag(
        "vps_temporal_id_nesting_flag",
        &mut vps.vps_temporal_id_nesting_flag,
    )?;
    s.fixed("vps_reserved_0xffff_16bits", 16, 0xffff)?;
    let max_sub_layers_minus1 = vps.vps_max_sub_layers_minus1;
    profile_tier_level(s, &mut vps.profile_tier_level, max_sub_layers_minus1)?;
    sub_layer_ordering(
        s,
        [
            "vps_sub_layer_ordering_info_present_flag",
            "vps_max_dec_pic_buffering_minus1",
            "vps_max_num_reorder_pics",
            "vps_max_latency_increase_plus1",
        ],
        &mut vps.sub_layer_ordering,
        max_sub_layers_minus1,
    )?;
    s.u("vps_max_layer_id", 6, &mut vps.vps_max_layer_id)?;
    let mut count = vps.layer_id_included.len() as u32;
    s.ue("vps_num_layer_sets_minus1", &mut count, 1023)?;
    vps.layer_id_included.resize(count as usize, 0);
    for set in &mut vps.layer_id_included {
        for layer in 0..=vps.vps_max_layer_id {
            let mask = 1 << (63 - layer);
            let mut included = *set & mask != 0;
            s.flag("layer_id_included_flag", &mut included)?;
            *set = if included { *set | mask } else { *set & !mask };
        }
    }
    if let Some(timing) = s.option("vps_timing_info_present_flag", &mut vps.timing_info)? {
        timing_info(
            s,
            [
                "vps_num_units_in_tick",
                "vps_time_scale",
                "vps_poc_proportional_to_timing_flag",
                "vps_num_ticks_poc_diff_one_minus1",
            ],
            timing,
        )?;
        let mut count = vps.hrds.len() as u32;
        s.ue("vps_num_hrd_parameters", &mut count, 1024)?;
        for i in 0..count as usize {
            let mut entry = vps.hrds.get(i).cloned().unwrap_or_default();
            s.ue("hrd_layer_set_idx", &mut entry.hrd_layer_set_idx, 1023)?;
            if i == 0 {
                entry.cprms_present_flag = true;
            } else {
                s.flag("cprms_present_flag", &mut entry.cprms_present_flag)?;
                if !entry.cprms_present_flag {
                    entry.hrd.common = vps.hrds[i - 1].hrd.common;
                }
            }
            let is_common_coded = entry.cprms_present_flag;
            hrd_syntax(s, &mut entry.hrd, is_common_coded, max_sub_layers_minus1)?;
            if i == vps.hrds.len() {
                vps.hrds.push(entry);
            }
        }
    }
    // Extensions describe additional layers, which are not decoded.
    s.reserved("vps_extension_flag", 1)
}

fn profile_tier_level<S: Syntax>(
    s: &mut S,
    ptl: &mut ProfileTierLevel,
    max_sub_layers_minus1: u8,
) -> Result<()> {
    profile_syntax(
        s,
        [
            "general_profile_space",
            "general_tier_flag",
            "general_profile_idc",
            "general_profile_compatibility_flag",
            "general_constraint_flags",
        ],
        &mut ptl.general,
    )?;
    s.u("general_level_idc", 8, &mut ptl.general_level_idc)?;
    ptl.sub_layers
        .resize(max_sub_layers_minus1.into(), SubLayerProfile::default());
    for layer in &mut ptl.sub_layers {
        let mut has_profile = layer.profile.is_some();
        let mut has_level = layer.level_idc.is_some();
        s.flag("sub_layer_profile_present_flag", &mut has_profile)?;
        s.flag("sub_layer_level_present_flag", &mut has_level)?;
        layer.profile = has_profile.then(|| layer.profile.unwrap_or_default());
        layer.level_idc = has_level.then(|| layer.level_idc.unwrap_or_default());
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            s.reserved("reserved_zero_2bits", 2)?;
        }
    }
    for layer in &mut ptl.sub_layers {
        if let Some(profile) = &mut layer.profile {
            profile_syntax(
                s,
                [
                    "sub_layer_profile_space",
                    "sub_layer_tier_flag",
                    "sub_layer_profile_idc",
                    "sub_layer_profile_compatibility_flag",
                    "sub_layer_constraint_flags",
                ],
                profile,
            )?;
        }
        if let Some(level) = &mut layer.level_idc {
            s.u("sub_layer_level_idc", 8, level)?;
        }
    }
    Ok(())
}

fn profile_syntax<S: Syntax>(s: &mut S, names: [&'static str; 5], p: &mut Profile) -> Result<()> {
    s.u(names[0], 2, &mut p.profile_space)?;
    s.flag(names[1], &mut p.tier_flag)?;
    s.u(names[2], 5, &mut p.profile_idc)?;
    s.u(names[3], 32, &mut p.profile_compatibility_flags)?;
    let high = s.bits(names[4], 24, (p.constraint_flags >> 24) as i64)?;
    let low = s.bits(names[4], 24, (p.constraint_flags & 0xff_ffff) as i64)?;
    p.constraint_flags = (high << 24 | low) as u64;
    Ok(())
}

fn sub_layer_ordering<S: Syntax>(
    s: &mut S,
    names: [&'static str; 4],
    ordering: &mut SubLayerOrdering,
    max_sub_layers_minus1: u8,
) -> Result<()> {
    s.flag(names[0], &mut ordering.sub_layer_ordering_info_present_flag)?;
    let count = if ordering.sub_layer_ordering_info_present_flag {
        usize::from(max_sub_layers_minus1) + 1
    } else {
        1
    };
    ordering
        .entries
        .resize(count, SubLayerOrderingEntry::default());
    for entry in &mut ordering.entries {
        s.ue(
            names[1],
            &mut entry.max_dec_pic_buffering_minus1,
            MAX_DPB_SIZE - 1,
        )?;
        let max = entry.max_dec_pic_buffering_minus1.into();
        s.ue(names[2], &mut entry.max_num_reorder_pics, max)?;
        s.ue(
            names[3],
            &mut entry.max_latency_increase_plus1,
            u32::MAX - 1,
        )?;
    }
    Ok(())
}

fn timing_info<S: Syntax>(s: &mut S, names: [&'static str; 4], t: &mut TimingInfo) -> Result<()> {
    s.u(names[0], 32, &mut t.num_units_in_tick)?;
    s.u(names[1], 32, &mut t.time_scale)?;
    if let Some(ticks) = s.option(names[2], &mut t.num_ticks_poc_diff_one_minus1)? {
        s.ue(names[3], ticks, u32::MAX - 1)?;
    }
    Ok(())
}

fn hrd_syntax<S: Syntax>(
    s: &mut S,
    hrd: &mut Hrd,
    is_common_coded: bool,
    max_sub_layers_minus1: u8,
) -> Result<()> {
    let common = &mut hrd.common;
    if is_common_coded {
        s.flag(
            "nal_hrd_parameters_present_flag",
            &mut common.nal_hrd_parameters_present_flag,
        )?;
        s.flag(
            "vcl_hrd_parameters_present_flag",
            &mut common.vcl_hrd_parameters_present_flag,
        )?;
        if common.nal_hrd_parameters_present_flag || common.vcl_hrd_parameters_present_flag {
            if let Some(sub_pic) =
                s.option("sub_pic_hrd_params_present_flag", &mut common.sub_pic)?
            {
                s.u("tick_divisor_minus2", 8, &mut sub_pic.tick_divisor_minus2)?;
                s.u(
                    "du_cpb_removal_delay_increment_length_minus1",
                    5,
                    &mut sub_pic.du_cpb_removal_delay_increment_length_minus1,
                )?;
                s.flag(
                    "sub_pic_cpb_params_in_pic_timing_sei_flag",
                    &mut sub_pic.sub_pic_cpb_params_in_pic_timing_sei_flag,
                )?;
                s.u(
                    "dpb_output_delay_du_length_minus1",
                    5,
                    &mut sub_pic.dpb_output_delay_du_length_minus1,
                )?;
            }
            s.u("bit_rate_scale", 4, &mut common.bit_rate_scale)?;
            s.u("cpb_size_scale", 4, &mut common.cpb_size_scale)?;
            if let Some(sub_pic) = &mut common.sub_pic {
                s.u("cpb_size_du_scale", 4, &mut sub_pic.cpb_size_du_scale)?;
            }
            s.u(
                "initial_cpb_removal_delay_length_minus1",
                5,
                &mut common.initial_cpb_removal_delay_length_minus1,
            )?;
            s.u(
                "au_cpb_removal_delay_length_minus1",
                5,
                &mut common.au_cpb_removal_delay_length_minus1,
            )?;
            s.u(
                "dpb_output_delay_length_minus1",
                5,
                &mut common.dpb_output_delay_length_minus1,
            )?;
        }
    }
    hrd.sub_layers.resize(
        usize::from(max_sub_layers_minus1) + 1,
        HrdSubLayer::default(),
    );
    for layer in &mut hrd.sub_layers {
        s.flag(
            "fixed_pic_rate_general_flag",
            &mut layer.fixed_pic_rate_general_flag,
        )?;
        if layer.fixed_pic_rate_general_flag {
            layer.fixed_pic_rate_within_cvs_flag = true;
        } else {
            s.flag(
                "fixed_pic_rate_within_cvs_flag",
                &mut layer.fixed_pic_rate_within_cvs_flag,
            )?;
        }
        if layer.fixed_pic_rate_within_cvs_flag {
            s.ue(
                "elemental_duration_in_tc_minus1",
                &mut layer.elemental_duration_in_tc_minus1,
                2047,
            )?;
        } else {
            s.flag("low_delay_hrd_flag", &mut layer.low_delay_hrd_flag)?;
        }
        if !layer.low_delay_hrd_flag {
            s.ue("cpb_cnt_minus1", &mut layer.cpb_cnt_minus1, 31)?;
        }
        for (present, cpbs) in [
            (common.nal_hrd_parameters_present_flag, &mut layer.nal_cpbs),
            (common.vcl_hrd_parameters_present_flag, &mut layer.vcl_cpbs),
        ] {
            if !present {
                continue;
            }
            cpbs.resize(usize::from(layer.cpb_cnt_minus1) + 1, CpbEntry::default());
            for cpb in cpbs {
                let max = u32::MAX - 1;
                s.ue("bit_rate_value_minus1", &mut cpb.bit_rate_value_minus1, max)?;
                s.ue("cpb_size_value_minus1", &mut cpb.cpb_size_value_minus1, max)?;
                if common.sub_pic.is_some() {
                    s.ue(
                        "cpb_size_du_value_minus1",
                        &mut cpb.cpb_size_du_value_minus1,
                        max,
                    )?;
                    s.ue(
                        "bit_rate_du_value_minus1",
                        &mut cpb.bit_rate_du_value_minus1,
                        max,
                    )?;
                }
                s.flag("cbr_flag", &mut cpb.cbr_flag)?;
            }
        }
    }
    Ok(())
}

fn window_syntax<S: Syntax>(s: &mut S, names: [&'static str; 4], w: &mut Window) -> Result<()> {
    s.ue(names[0], &mut w.left, MAX_DIMENSION)?;
    s.ue(names[1], &mut w.right, MAX_DIMENSION)?;
    s.ue(names[2], &mut w.top, MAX_DIMENSION)?;
    s.ue(names[3], &mut w.bottom, MAX_DIMENSION)
}

fn sps_syntax<S: Syntax>(s: &mut S, sps: &mut Sps) -> Result<()> {
    s.u(
        "sps_video_parameter_set_id",
        4,
        &mut sps.sps_video_parameter_set_id,
    )?;
    s.u(
        "sps_max_sub_layers_minus1",
        3,
        &mut sps.sps_max_sub_layers_minus1,
    )?;
    check(
        "sps_max_sub_layers_minus1",
        sps.sps_max_sub_layers_minus1.into(),
        0..=6,
    )?;
    s.flag(
        "sps_temporal_id_nesting_flag",
        &mut sps.sps_temporal_id_nesting_flag,
    )?;
    let max_sub_layers_minus1 = sps.sps_max_sub_layers_minus1;
    profile_tier_level(s, &mut sps.profile_tier_level, max_sub_layers_minus1)?;
    s.ue(
        "sps_seq_parameter_set_id",
        &mut sps.sps_seq_parameter_set_id,
        MAX_SPS_ID,
    )?;
    s.ue("chroma_format_idc", &mut sps.chroma_format_idc, 3)?;
    if sps.chroma_format_idc == 3 {
        s.flag(
            "separate_colour_plane_flag",
            &mut sps.separate_colour_plane_flag,
        )?;
    }
    s.ue(
        "pic_width_in_luma_samples",
        &mut sps.pic_width_in_luma_samples,
        MAX_DIMENSION,
    )?;
    s.ue(
        "pic_height_in_luma_samples",
        &mut sps.pic_height_in_luma_samples,
        MAX_DIMENSION,
    )?;
    if let Some(window) = s.option("conformance_window_flag", &mut sps.conformance_window)? {
        window_syntax(
            s,
            [
                "conf_win_left_offset",
                "conf_win_right_offset",
                "conf_win_top_offset",
                "conf_win_bottom_offset",
            ],
            window,
        )?;
    }
    s.ue("bit_depth_luma_minus8", &mut sps.bit_depth_luma_minus8, 8)?;
    s.ue(
        "bit_depth_chroma_minus8",
        &mut sps.bit_depth_chroma_minus8,
        8,
    )?;
    s.ue(
        "log2_max_pic_order_cnt_lsb_minus4",
        &mut sps.log2_max_pic_order_cnt_lsb_minus4,
        12,
    )?;
    sub_layer_ordering(
        s,
        [
            "sps_sub_layer_ordering_info_present_flag",
            "sps_max_dec_pic_buffering_minus1",
            "sps_max_num_reorder_pics",
            "sps_max_latency_increase_plus1",
        ],
        &mut sps.sub_layer_ordering,
        max_sub_layers_minus1,
    )?;
    block_sizes(s, sps)?;
    s.flag(
        "scaling_list_enabled_flag",
        &mut sps.scaling_list_enabled_flag,
    )?;
    if sps.scaling_list_enabled_flag
        && let Some(data) = s.option(
            "sps_scaling_list_data_present_flag",
            &mut sps.scaling_list_data,
        )?
    {
        scaling_list_data(s, data)?;
    }
    s.flag("amp_enabled_flag", &mut sps.amp_enabled_flag)?;
    s.flag(
        "sample_adaptive_offset_enabled_flag",
        &mut sps.sample_adaptive_offset_enabled_flag,
    )?;
    let ctb_log2 = sps.ctb_log2_size();
    if let Some(pcm) = s.option("pcm_enabled_flag", &mut sps.pcm)? {
        s.u(
            "pcm_sample_bit_depth_luma_minus1",
            4,
            &mut pcm.pcm_sample_bit_depth_luma_minus1,
        )?;
        s.u(
            "pcm_sample_bit_depth_chroma_minus1",
            4,
            &mut pcm.pcm_sample_bit_depth_chroma_minus1,
        )?;
        s.ue(
            "log2_min_pcm_luma_coding_block_size_minus3",
            &mut pcm.log2_min_pcm_luma_coding_block_size_minus3,
            2,
        )?;
        s.ue(
            "log2_diff_max_min_pcm_luma_coding_block_size",
            &mut pcm.log2_diff_max_min_pcm_luma_coding_block_size,
            2,
        )?;
        let min_log2 = pcm.log2_min_pcm_luma_coding_block_size_minus3 + 3;
        let max_log2 = min_log2 + pcm.log2_diff_max_min_pcm_luma_coding_block_size;
        let min_coding_log2 = sps.log2_min_luma_coding_block_size_minus3 + 3;
        let max_coding_log2 = ctb_log2.min(5);
        check(
            "Log2MinIpcmCbSizeY",
            min_log2.into(),
            min_coding_log2.min(5).into()..=max_coding_log2.into(),
        )?;
        check(
            "Log2MaxIpcmCbSizeY",
            max_log2.into(),
            3..=max_coding_log2.into(),
        )?;
        s.flag(
            "pcm_loop_filter_disabled_flag",
            &mut pcm.pcm_loop_filter_disabled_flag,
        )?;
    }
    let mut count = sps.short_term_ref_pic_sets.len() as u32;
    s.ue("num_short_term_ref_pic_sets", &mut count, 64)?;
    for i in 0..count as usize {
        let sets = &mut sps.short_term_ref_pic_sets;
        let mut set = sets.get(i).cloned().unwrap_or_default();
        short_term_ref_pic_set(s, &mut set, &sets[..i], false)?;
        if i == sets.len() {
            sets.push(set);
        }
    }
    s.flag(
        "long_term_ref_pics_present_flag",
        &mut sps.long_term_ref_pics_present_flag,
    )?;
    if sps.long_term_ref_pics_present_flag {
        let mut count = sps.long_term_ref_pics.len() as u32;
        s.ue("num_long_term_ref_pics_sps", &mut count, 32)?;
        sps.long_term_ref_pics
            .resize(count as usize, LongTermRefPic::default());
        let lsb_bits = u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
        for reference in &mut sps.long_term_ref_pics {
            s.u(
                "lt_ref_pic_poc_lsb_sps",
                lsb_bits,
                &mut reference.lt_ref_pic_poc_lsb_sps,
            )?;
            s.flag(
                "used_by_curr_pic_lt_sps_flag",
                &mut reference.used_by_curr_pic_lt_sps_flag,
            )?;
        }
    }
    s.flag(
        "sps_temporal_mvp_enabled_flag",
        &mut sps.sps_temporal_mvp_enabled_flag,
    )?;
    s.flag(
        "strong_intra_smoothing_enabled_flag",
        &mut sps.strong_intra_smoothing_enabled_flag,
    )?;
    if let Some(vui) = s.option("vui_parameters_present_flag", &mut sps.vui)? {
        vui_syntax(s, vui, max_sub_layers_minus1)?;
    }
    if extension_flags(
        s,
        [
            "sps_extension_present_flag",
            "sps_range_extension_flag",
            "sps_multilayer_extension_flag",
            "sps_3d_extension_flag",
            "sps_scc_extension_flag",
            "sps_extension_4bits",
        ],
        sps.range_extension.is_some(),
    )? {
        let e = sps.range_extension.get_or_insert_default();
        for (name, flag) in [
            (
                "transform_skip_rotation_enabled_flag",
                &mut e.transform_skip_rotation_enabled_flag,
            ),
            (
                "transform_skip_context_enabled_flag",
                &mut e.transform_skip_context_enabled_flag,
            ),
            (
                "implicit_rdpcm_enabled_flag",
                &mut e.implicit_rdpcm_enabled_flag,
            ),
            (
                "explicit_rdpcm_enabled_flag",
                &mut e.explicit_rdpcm_enabled_flag,
            ),
            (
                "extended_precision_processing_flag",
                &mut e.extended_precision_processing_flag,
            ),
            (
                "intra_smoothing_disabled_flag",
                &mut e.intra_smoothing_disabled_flag,
            ),
            (
                "high_precision_offsets_enabled_flag",
                &mut e.high_precision_offsets_enabled_flag,
            ),
            (
                "persistent_rice_adaptation_enabled_flag",
                &mut e.persistent_rice_adaptation_enabled_flag,
            ),
            (
                "cabac_bypass_alignment_enabled_flag",
                &mut e.cabac_bypass_alignment_enabled_flag,
            ),
        ] {
            s.flag(name, flag)?;
        }
    }
    Ok(())
}

fn block_sizes<S: Syntax>(s: &mut S, sps: &mut Sps) -> Result<()> {
    s.ue(
        "log2_min_luma_coding_block_size_minus3",
        &mut sps.log2_min_luma_coding_block_size_minus3,
        3,
    )?;
    s.ue(
        "log2_diff_max_min_luma_coding_block_size",
        &mut sps.log2_diff_max_min_luma_coding_block_size,
        3,
    )?;
    check("CtbLog2SizeY", sps.ctb_log2_size().into(), 4..=6)?;
    let min_size = 1 << (sps.log2_min_luma_coding_block_size_minus3 + 3);
    let (width, height) = sps.coded_size();
    if !width.is_multiple_of(min_size) || !height.is_multiple_of(min_size) {
        return Err(Error::InvalidDimensions {
            width,
            height,
            reason: "coded size is not a multiple of the smallest coding block",
        });
    }
    s.ue(
        "log2_min_luma_transform_block_size_minus2",
        &mut sps.log2_min_luma_transform_block_size_minus2,
        3,
    )?;
    s.ue(
        "log2_diff_max_min_luma_transform_block_size",
        &mut sps.log2_diff_max_min_luma_transform_block_size,
        3,
    )?;
    let ctb_log2 = sps.ctb_log2_size();
    let min_log2 = sps.log2_min_luma_transform_block_size_minus2 + 2;
    let max_log2 = min_log2 + sps.log2_diff_max_min_luma_transform_block_size;
    let min_coding_log2 = sps.log2_min_luma_coding_block_size_minus3 + 3;
    check(
        "MinTbLog2SizeY",
        min_log2.into(),
        2..=i64::from(min_coding_log2) - 1,
    )?;
    check(
        "MaxTbLog2SizeY",
        max_log2.into(),
        2..=ctb_log2.min(5).into(),
    )?;
    let max_depth = ctb_log2 - u32::from(min_log2);
    s.ue(
        "max_transform_hierarchy_depth_inter",
        &mut sps.max_transform_hierarchy_depth_inter,
        max_depth,
    )?;
    s.ue(
        "max_transform_hierarchy_depth_intra",
        &mut sps.max_transform_hierarchy_depth_intra,
        max_depth,
    )
}

/// Codes the flags that tell which extensions a parameter set has. Returns whether it has a range
/// extension, which is the only supported one.
fn extension_flags<S: Syntax>(
    s: &mut S,
    names: [&'static str; 6],
    mut has_range_extension: bool,
) -> Result<bool> {
    let mut is_present = has_range_extension;
    s.flag(names[0], &mut is_present)?;
    if !is_present {
        return Ok(false);
    }
    s.flag(names[1], &mut has_range_extension)?;
    for name in &names[2..5] {
        if s.bits(name, 1, 0)? != 0 {
            return Err(Error::Unsupported(
                "HEVC layer and screen content extensions",
            ));
        }
    }
    s.reserved(names[5], 4)?;
    Ok(has_range_extension)
}

fn vui_syntax<S: Syntax>(s: &mut S, vui: &mut Vui, max_sub_layers_minus1: u8) -> Result<()> {
    vui_common(
        s,
        &mut vui.aspect_ratio_idc,
        (&mut vui.sar_width, &mut vui.sar_height),
        &mut vui.overscan_appropriate,
        &mut vui.video_signal_type,
        &mut vui.chroma_loc_info,
    )?;
    s.flag(
        "neutral_chroma_indication_flag",
        &mut vui.neutral_chroma_indication_flag,
    )?;
    s.flag("field_seq_flag", &mut vui.field_seq_flag)?;
    s.flag(
        "frame_field_info_present_flag",
        &mut vui.frame_field_info_present_flag,
    )?;
    if let Some(window) = s.option(
        "default_display_window_flag",
        &mut vui.default_display_window,
    )? {
        window_syntax(
            s,
            [
                "def_disp_win_left_offset",
                "def_disp_win_right_offset",
                "def_disp_win_top_offset",
                "def_disp_win_bottom_offset",
            ],
            window,
        )?;
    }
    if let Some(timing) = s.option("vui_timing_info_present_flag", &mut vui.timing_info)? {
        timing_info(
            s,
            [
                "vui_num_units_in_tick",
                "vui_time_scale",
                "vui_poc_proportional_to_timing_flag",
                "vui_num_ticks_poc_diff_one_minus1",
            ],
            timing,
        )?;
        if let Some(hrd) = s.option("vui_hrd_parameters_present_flag", &mut vui.hrd)? {
            hrd_syntax(s, hrd, true, max_sub_layers_minus1)?;
        }
    }
    if let Some(r) = s.option("bitstream_restriction_flag", &mut vui.bitstream_restriction)? {
        s.flag(
            "tiles_fixed_structure_flag",
            &mut r.tiles_fixed_structure_flag,
        )?;
        s.flag(
            "motion_vectors_over_pic_boundaries_flag",
            &mut r.motion_vectors_over_pic_boundaries_flag,
        )?;
        s.flag(
            "restricted_ref_pic_lists_flag",
            &mut r.restricted_ref_pic_lists_flag,
        )?;
        s.ue(
            "min_spatial_segmentation_idc",
            &mut r.min_spatial_segmentation_idc,
            4095,
        )?;
        s.ue(
            "max_bytes_per_pic_denom",
            &mut r.max_bytes_per_pic_denom,
            16,
        )?;
        s.ue(
            "max_bits_per_min_cu_denom",
            &mut r.max_bits_per_min_cu_denom,
            16,
        )?;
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
    }
    Ok(())
}

fn pps_syntax<S: Syntax>(s: &mut S, pps: &mut Pps) -> Result<()> {
    s.ue(
        "pps_pic_parameter_set_id",
        &mut pps.pps_pic_parameter_set_id,
        MAX_PPS_ID,
    )?;
    s.ue(
        "pps_seq_parameter_set_id",
        &mut pps.pps_seq_parameter_set_id,
        MAX_SPS_ID,
    )?;
    s.flag(
        "dependent_slice_segments_enabled_flag",
        &mut pps.dependent_slice_segments_enabled_flag,
    )?;
    s.flag(
        "output_flag_present_flag",
        &mut pps.output_flag_present_flag,
    )?;
    s.u(
        "num_extra_slice_header_bits",
        3,
        &mut pps.num_extra_slice_header_bits,
    )?;
    s.flag(
        "sign_data_hiding_enabled_flag",
        &mut pps.sign_data_hiding_enabled_flag,
    )?;
    s.flag("cabac_init_present_flag", &mut pps.cabac_init_present_flag)?;
    let [l0, l1] = &mut pps.num_ref_idx_default_active_minus1;
    s.ue("num_ref_idx_l0_default_active_minus1", l0, 14)?;
    s.ue("num_ref_idx_l1_default_active_minus1", l1, 14)?;
    // The lower limit is for a bit depth of 16.
    s.se("init_qp_minus26", &mut pps.init_qp_minus26, -74..=25)?;
    s.flag(
        "constrained_intra_pred_flag",
        &mut pps.constrained_intra_pred_flag,
    )?;
    s.flag(
        "transform_skip_enabled_flag",
        &mut pps.transform_skip_enabled_flag,
    )?;
    if let Some(depth) = s.option("cu_qp_delta_enabled_flag", &mut pps.diff_cu_qp_delta_depth)? {
        s.ue("diff_cu_qp_delta_depth", depth, 3)?;
    }
    s.se("pps_cb_qp_offset", &mut pps.pps_cb_qp_offset, -12..=12)?;
    s.se("pps_cr_qp_offset", &mut pps.pps_cr_qp_offset, -12..=12)?;
    s.flag(
        "pps_slice_chroma_qp_offsets_present_flag",
        &mut pps.pps_slice_chroma_qp_offsets_present_flag,
    )?;
    s.flag("weighted_pred_flag", &mut pps.weighted_pred_flag)?;
    s.flag("weighted_bipred_flag", &mut pps.weighted_bipred_flag)?;
    s.flag(
        "transquant_bypass_enabled_flag",
        &mut pps.transquant_bypass_enabled_flag,
    )?;
    let mut has_tiles = pps.tiles.is_some();
    s.flag("tiles_enabled_flag", &mut has_tiles)?;
    s.flag(
        "entropy_coding_sync_enabled_flag",
        &mut pps.entropy_coding_sync_enabled_flag,
    )?;
    if has_tiles {
        tiles_syntax(s, pps.tiles.get_or_insert_default())?;
    }
    s.flag(
        "pps_loop_filter_across_slices_enabled_flag",
        &mut pps.pps_loop_filter_across_slices_enabled_flag,
    )?;
    if let Some(control) = s.option(
        "deblocking_filter_control_present_flag",
        &mut pps.deblocking_filter_control,
    )? {
        s.flag(
            "deblocking_filter_override_enabled_flag",
            &mut control.deblocking_filter_override_enabled_flag,
        )?;
        s.flag(
            "pps_deblocking_filter_disabled_flag",
            &mut control.pps_deblocking_filter_disabled_flag,
        )?;
        if !control.pps_deblocking_filter_disabled_flag {
            s.se(
                "pps_beta_offset_div2",
                &mut control.pps_beta_offset_div2,
                -6..=6,
            )?;
            s.se(
                "pps_tc_offset_div2",
                &mut control.pps_tc_offset_div2,
                -6..=6,
            )?;
        }
    }
    if let Some(data) = s.option(
        "pps_scaling_list_data_present_flag",
        &mut pps.scaling_list_data,
    )? {
        scaling_list_data(s, data)?;
    }
    s.flag(
        "lists_modification_present_flag",
        &mut pps.lists_modification_present_flag,
    )?;
    s.ue(
        "log2_parallel_merge_level_minus2",
        &mut pps.log2_parallel_merge_level_minus2,
        4,
    )?;
    s.flag(
        "slice_segment_header_extension_present_flag",
        &mut pps.slice_segment_header_extension_present_flag,
    )?;
    if extension_flags(
        s,
        [
            "pps_extension_present_flag",
            "pps_range_extension_flag",
            "pps_multilayer_extension_flag",
            "pps_3d_extension_flag",
            "pps_scc_extension_flag",
            "pps_extension_4bits",
        ],
        pps.range_extension.is_some(),
    )? {
        let has_transform_skip = pps.transform_skip_enabled_flag;
        let extension = pps.range_extension.get_or_insert_default();
        pps_range_extension(s, extension, has_transform_skip)?;
    }
    Ok(())
}

fn tiles_syntax<S: Syntax>(s: &mut S, tiles: &mut Tiles) -> Result<()> {
    s.ue(
        "num_tile_columns_minus1",
        &mut tiles.num_tile_columns_minus1,
        19,
    )?;
    s.ue("num_tile_rows_minus1", &mut tiles.num_tile_rows_minus1, 21)?;
    let mut is_uniform = tiles.explicit_sizes.is_none();
    s.flag("uniform_spacing_flag", &mut is_uniform)?;
    if is_uniform {
        tiles.explicit_sizes = None;
    } else {
        let sizes = tiles.explicit_sizes.get_or_insert_default();
        sizes
            .column_width_minus1
            .resize(tiles.num_tile_columns_minus1.into(), 0);
        sizes
            .row_height_minus1
            .resize(tiles.num_tile_rows_minus1.into(), 0);
        for width in &mut sizes.column_width_minus1 {
            s.ue("column_width_minus1", width, MAX_DIMENSION / 16)?;
        }
        for height in &mut sizes.row_height_minus1 {
            s.ue("row_height_minus1", height, MAX_DIMENSION / 16)?;
        }
    }
    s.flag(
        "loop_filter_across_tiles_enabled_flag",
        &mut tiles.loop_filter_across_tiles_enabled_flag,
    )
}

fn pps_range_extension<S: Syntax>(
    s: &mut S,
    extension: &mut PpsRangeExtension,
    has_transform_skip: bool,
) -> Result<()> {
    if has_transform_skip {
        s.ue(
            "log2_max_transform_skip_block_size_minus2",
            &mut extension.log2_max_transform_skip_block_size_minus2,
            3,
        )?;
    }
    s.flag(
        "cross_component_prediction_enabled_flag",
        &mut extension.cross_component_prediction_enabled_flag,
    )?;
    if let Some(list) = s.option(
        "chroma_qp_offset_list_enabled_flag",
        &mut extension.chroma_qp_offset_list,
    )? {
        s.ue(
            "diff_cu_chroma_qp_offset_depth",
            &mut list.diff_cu_chroma_qp_offset_depth,
            3,
        )?;
        let mut count_minus1 = list.offsets.len().saturating_sub(1) as u32;
        s.ue("chroma_qp_offset_list_len_minus1", &mut count_minus1, 5)?;
        list.offsets.resize(count_minus1 as usize + 1, [0; 2]);
        for [cb, cr] in &mut list.offsets {
            s.se("cb_qp_offset_list", cb, -12..=12)?;
            s.se("cr_qp_offset_list", cr, -12..=12)?;
        }
    }
    s.ue(
        "log2_sao_offset_scale_luma",
        &mut extension.log2_sao_offset_scale_luma,
        6,
    )?;
    s.ue(
        "log2_sao_offset_scale_chroma",
        &mut extension.log2_sao_offset_scale_chroma,
        6,
    )
}

/// Sets the sizes of tile columns or rows, which split `total` coding tree blocks. All sizes except
/// the last are in `explicit`, or the tiles have about the same size.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn fill_tile_sizes(
    target: &mut [u16],
    explicit: Option<&[u16]>,
    count_minus1: u8,
    total: u32,
) {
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

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod tests {
    use super::*;

    #[test]
    fn tile_sizes_add_up() {
        let mut sizes = [0; 19];
        fill_tile_sizes(&mut sizes, None, 3, 30);
        assert_eq!(sizes[..5], [6, 7, 6, 7, 0]);
        fill_tile_sizes(&mut sizes, Some(&[0, 9]), 2, 30);
        assert_eq!(sizes[..3], [0, 9, 18]);
    }
}

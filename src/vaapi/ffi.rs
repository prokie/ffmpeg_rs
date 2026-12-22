//! libva types and functions.
//!
//! These are written by hand from the headers of VA-API 1.23, so builds don't need them. Only the
//! parts that this crate uses are here. The libraries are loaded at runtime, because VA-API is
//! optional on Linux systems.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::OnceLock;

use crate::error::{Error, Result};

pub type VADisplay = *mut c_void;
pub type VAStatus = c_int;
pub type VAProfile = c_int;
pub type VAEntrypoint = c_int;
pub type VAConfigID = c_uint;
pub type VAContextID = c_uint;
pub type VASurfaceID = c_uint;
pub type VABufferID = c_uint;
pub type VABufferType = c_uint;
pub type VAImageID = c_uint;

pub const VA_STATUS_SUCCESS: VAStatus = 0;
pub const VA_INVALID_ID: c_uint = 0xffff_ffff;
pub const VA_PROGRESSIVE: c_int = 1;

pub const VAProfileNone: VAProfile = -1;
pub const VAProfileH264Main: VAProfile = 6;
pub const VAProfileH264High: VAProfile = 7;
pub const VAProfileH264ConstrainedBaseline: VAProfile = 13;
pub const VAProfileHEVCMain: VAProfile = 17;
pub const VAProfileAV1Profile0: VAProfile = 32;

pub const VAEntrypointVLD: VAEntrypoint = 1;
pub const VAEntrypointEncSlice: VAEntrypoint = 6;
pub const VAEntrypointEncSliceLP: VAEntrypoint = 8;
pub const VAEntrypointVideoProc: VAEntrypoint = 10;

pub const VAConfigAttribRTFormat: c_uint = 0;
pub const VAConfigAttribRateControl: c_uint = 5;
pub const VAConfigAttribEncPackedHeaders: c_uint = 10;
pub const VAConfigAttribMaxPictureWidth: c_uint = 18;
pub const VAConfigAttribMaxPictureHeight: c_uint = 19;
pub const VAConfigAttribPredictionDirection: c_uint = 39;
pub const VAConfigAttribEncHEVCFeatures: c_uint = 50;
pub const VAConfigAttribEncHEVCBlockSizes: c_uint = 51;
pub const VAConfigAttribEncAV1: c_uint = 52;
pub const VAConfigAttribEncAV1Ext2: c_uint = 54;
pub const VA_ATTRIB_NOT_SUPPORTED: u32 = 0x8000_0000;

pub const VA_RT_FORMAT_YUV420: u32 = 1;
pub const VA_RT_FORMAT_RGB32: u32 = 0x0002_0000;

pub const VA_PREDICTION_DIRECTION_BI_NOT_EMPTY: u32 = 4;

pub const VA_RC_CBR: u32 = 2;
pub const VA_RC_VBR: u32 = 4;

pub const VA_ENC_PACKED_HEADER_SEQUENCE: u32 = 1;
pub const VA_ENC_PACKED_HEADER_PICTURE: u32 = 2;
pub const VA_ENC_PACKED_HEADER_SLICE: u32 = 4;

pub const VAPictureParameterBufferType: VABufferType = 0;
pub const VAIQMatrixBufferType: VABufferType = 1;
pub const VASliceParameterBufferType: VABufferType = 4;
pub const VASliceDataBufferType: VABufferType = 5;
pub const VAEncCodedBufferType: VABufferType = 21;
pub const VAEncSequenceParameterBufferType: VABufferType = 22;
pub const VAEncPictureParameterBufferType: VABufferType = 23;
pub const VAEncSliceParameterBufferType: VABufferType = 24;
pub const VAEncPackedHeaderParameterBufferType: VABufferType = 25;
pub const VAEncPackedHeaderDataBufferType: VABufferType = 26;
pub const VAEncMiscParameterBufferType: VABufferType = 27;
pub const VAProcPipelineParameterBufferType: VABufferType = 41;

pub const VAEncMiscParameterTypeFrameRate: c_uint = 0;
pub const VAEncMiscParameterTypeRateControl: c_uint = 1;
pub const VAEncMiscParameterTypeHRD: c_uint = 5;

pub const VA_SLICE_DATA_FLAG_ALL: u32 = 0;

/// The coded buffer was too small.
pub const VA_CODED_BUF_STATUS_SLICE_OVERFLOW_MASK: u32 = 0x200;
pub const VA_CODED_BUF_STATUS_BAD_BITSTREAM: u32 = 0x8000;

pub const VASurfaceAttribPixelFormat: c_uint = 1;
pub const VASurfaceAttribMinWidth: c_uint = 2;
pub const VASurfaceAttribMinHeight: c_uint = 4;
pub const VASurfaceAttribMemoryType: c_uint = 6;
pub const VASurfaceAttribExternalBufferDescriptor: c_uint = 7;
pub const VASurfaceAttribAlignmentSize: c_uint = 10;
pub const VA_SURFACE_ATTRIB_GETTABLE: u32 = 1;
pub const VA_SURFACE_ATTRIB_SETTABLE: u32 = 2;
pub const VAGenericValueTypeInteger: c_uint = 1;
pub const VAGenericValueTypePointer: c_uint = 3;
pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;

pub const VA_EXPORT_SURFACE_READ_ONLY: u32 = 1;
pub const VA_EXPORT_SURFACE_COMPOSED_LAYERS: u32 = 8;

pub const VAProcColorStandardExplicit: c_uint = 13;
pub const VA_CHROMA_SITING_VERTICAL_CENTER: u8 = 2;
pub const VA_CHROMA_SITING_HORIZONTAL_CENTER: u8 = 8;
pub const VA_SOURCE_RANGE_REDUCED: u8 = 1;
pub const VA_SOURCE_RANGE_FULL: u8 = 2;

/// Implements `Default` as all zeros, which is how libva expects unused and reserved fields.
macro_rules! zeroed_default {
    ($($name:ident),* $(,)?) => {$(
        impl Default for $name {
            fn default() -> Self {
                // SAFETY: the type consists of integers and nullable pointers, for which all
                // zeros are valid.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

/// Defines a set of C bit fields, which are packed into an integer from the lowest bit up.
///
/// Most of them are only written or only read, and not all fields are of interest.
macro_rules! bit_fields {
    ($(#[$doc:meta])* $name:ident: $int:ty { $($field:ident: $width:literal),* $(,)? }) => {
        $(#[$doc])*
        #[allow(dead_code)]
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name {
            $(pub $field: u32),*
        }

        impl $name {
            /// Returns the value of the C union that contains these bit fields.
            #[allow(dead_code)]
            pub fn pack(self) -> $int {
                let mut value: $int = 0;
                let mut shift = 0;
                $(
                    debug_assert!(
                        self.$field < 1 << $width,
                        concat!(stringify!($field), " does not fit")
                    );
                    value |= (self.$field as $int) << shift;
                    shift += $width;
                )*
                let _ = shift;
                value
            }

            /// Extracts the bit fields from the value of the C union.
            #[allow(dead_code)]
            pub fn unpack(value: $int) -> Self {
                let mut rest = u32::from(value);
                Self {
                    $($field: {
                        let field = rest & ((1 << $width) - 1);
                        rest >>= $width;
                        let _ = rest;
                        field
                    }),*
                }
            }
        }
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAConfigAttrib {
    pub type_: c_uint,
    pub value: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union VAGenericValueUnion {
    pub i: i32,
    pub p: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAGenericValue {
    pub type_: c_uint,
    pub value: VAGenericValueUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASurfaceAttrib {
    pub type_: c_uint,
    pub flags: u32,
    pub value: VAGenericValue,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAImageFormat {
    pub fourcc: u32,
    pub byte_order: u32,
    pub bits_per_pixel: u32,
    pub depth: u32,
    pub red_mask: u32,
    pub green_mask: u32,
    pub blue_mask: u32,
    pub alpha_mask: u32,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAImage {
    pub image_id: VAImageID,
    pub format: VAImageFormat,
    pub buf: VABufferID,
    pub width: u16,
    pub height: u16,
    pub data_size: u32,
    pub num_planes: u32,
    pub pitches: [u32; 3],
    pub offsets: [u32; 3],
    pub num_palette_entries: i32,
    pub entry_bytes: i32,
    pub component_order: [i8; 4],
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VADRMObject {
    pub fd: c_int,
    pub size: u32,
    pub drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VADRMLayer {
    pub drm_format: u32,
    pub num_planes: u32,
    pub object_index: [u32; 4],
    pub offset: [u32; 4],
    pub pitch: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VADRMPRIMESurfaceDescriptor {
    pub fourcc: u32,
    pub width: u32,
    pub height: u32,
    pub num_objects: u32,
    pub objects: [VADRMObject; 4],
    pub num_layers: u32,
    pub layers: [VADRMLayer; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VACodedBufferSegment {
    pub size: u32,
    pub bit_offset: u32,
    pub status: u32,
    pub reserved: u32,
    pub buf: *mut c_void,
    pub next: *mut c_void,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureH264 {
    pub picture_id: VASurfaceID,
    pub frame_idx: u32,
    pub flags: u32,
    pub TopFieldOrderCnt: i32,
    pub BottomFieldOrderCnt: i32,
    pub va_reserved: [u32; 4],
}

pub const VA_PICTURE_H264_INVALID: u32 = 1;
pub const VA_PICTURE_H264_SHORT_TERM_REFERENCE: u32 = 8;
pub const VA_PICTURE_H264_LONG_TERM_REFERENCE: u32 = 0x10;

impl VAPictureH264 {
    pub const INVALID: Self = Self {
        picture_id: VA_INVALID_ID,
        frame_idx: 0,
        flags: VA_PICTURE_H264_INVALID,
        TopFieldOrderCnt: 0,
        BottomFieldOrderCnt: 0,
        va_reserved: [0; 4],
    };
}

bit_fields! {
    H264SeqFields: u32 {
        chroma_format_idc: 2,
        residual_colour_transform_flag: 1,
        gaps_in_frame_num_value_allowed_flag: 1,
        frame_mbs_only_flag: 1,
        mb_adaptive_frame_field_flag: 1,
        direct_8x8_inference_flag: 1,
        MinLumaBiPredSize8x8: 1,
        log2_max_frame_num_minus4: 4,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        delta_pic_order_always_zero_flag: 1,
    }
}

bit_fields! {
    H264PicFields: u32 {
        entropy_coding_mode_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_idc: 2,
        transform_8x8_mode_flag: 1,
        field_pic_flag: 1,
        constrained_intra_pred_flag: 1,
        pic_order_present_flag: 1,
        deblocking_filter_control_present_flag: 1,
        redundant_pic_cnt_present_flag: 1,
        reference_pic_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAPictureParameterBufferH264 {
    pub CurrPic: VAPictureH264,
    pub ReferenceFrames: [VAPictureH264; 16],
    pub picture_width_in_mbs_minus1: u16,
    pub picture_height_in_mbs_minus1: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub num_ref_frames: u8,
    /// See [`H264SeqFields`].
    pub seq_fields: u32,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub slice_group_change_rate_minus1: u16,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    /// See [`H264PicFields`].
    pub pic_fields: u32,
    pub frame_num: u16,
    pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAIQMatrixBufferH264 {
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 2],
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VASliceParameterBufferH264 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub slice_data_bit_offset: u16,
    pub first_mb_in_slice: u16,
    pub slice_type: u8,
    pub direct_spatial_mv_pred_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub RefPicList0: [VAPictureH264; 32],
    pub RefPicList1: [VAPictureH264; 32],
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub l0: H264Weights,
    pub l1: H264Weights,
    pub va_reserved: [u32; 4],
}

/// Fields with the suffix `_l0` or `_l1` of [`VASliceParameterBufferH264`] and
/// [`VAEncSliceParameterBufferH264`].
#[repr(C)]
#[derive(Debug, Clone)]
pub struct H264Weights {
    pub luma_weight_flag: u8,
    pub luma_weight: [i16; 32],
    pub luma_offset: [i16; 32],
    pub chroma_weight_flag: u8,
    pub chroma_weight: [[i16; 2]; 32],
    pub chroma_offset: [[i16; 2]; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureHEVC {
    pub picture_id: VASurfaceID,
    pub pic_order_cnt: i32,
    pub flags: u32,
    pub va_reserved: [u32; 4],
}

pub const VA_PICTURE_HEVC_INVALID: u32 = 1;
pub const VA_PICTURE_HEVC_LONG_TERM_REFERENCE: u32 = 8;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE: u32 = 0x10;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_AFTER: u32 = 0x20;
pub const VA_PICTURE_HEVC_RPS_LT_CURR: u32 = 0x40;

impl VAPictureHEVC {
    pub const INVALID: Self = Self {
        picture_id: VA_INVALID_ID,
        pic_order_cnt: 0,
        flags: VA_PICTURE_HEVC_INVALID,
        va_reserved: [0; 4],
    };
}

bit_fields! {
    HevcPicFields: u32 {
        chroma_format_idc: 2,
        separate_colour_plane_flag: 1,
        pcm_enabled_flag: 1,
        scaling_list_enabled_flag: 1,
        transform_skip_enabled_flag: 1,
        amp_enabled_flag: 1,
        strong_intra_smoothing_enabled_flag: 1,
        sign_data_hiding_enabled_flag: 1,
        constrained_intra_pred_flag: 1,
        cu_qp_delta_enabled_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_flag: 1,
        transquant_bypass_enabled_flag: 1,
        tiles_enabled_flag: 1,
        entropy_coding_sync_enabled_flag: 1,
        pps_loop_filter_across_slices_enabled_flag: 1,
        loop_filter_across_tiles_enabled_flag: 1,
        pcm_loop_filter_disabled_flag: 1,
        NoPicReorderingFlag: 1,
        NoBiPredFlag: 1,
    }
}

bit_fields! {
    HevcSliceParsingFields: u32 {
        lists_modification_present_flag: 1,
        long_term_ref_pics_present_flag: 1,
        sps_temporal_mvp_enabled_flag: 1,
        cabac_init_present_flag: 1,
        output_flag_present_flag: 1,
        dependent_slice_segments_enabled_flag: 1,
        pps_slice_chroma_qp_offsets_present_flag: 1,
        sample_adaptive_offset_enabled_flag: 1,
        deblocking_filter_override_enabled_flag: 1,
        pps_disable_deblocking_filter_flag: 1,
        slice_segment_header_extension_present_flag: 1,
        RapPicFlag: 1,
        IdrPicFlag: 1,
        IntraPicFlag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAPictureParameterBufferHEVC {
    pub CurrPic: VAPictureHEVC,
    pub ReferenceFrames: [VAPictureHEVC; 15],
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    /// See [`HevcPicFields`].
    pub pic_fields: u32,
    pub sps_max_dec_pic_buffering_minus1: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub init_qp_minus26: i8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub log2_parallel_merge_level_minus2: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    /// See [`HevcSliceParsingFields`].
    pub slice_parsing_fields: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub num_long_term_ref_pic_sps: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub num_extra_slice_header_bits: u8,
    pub st_rps_bits: u32,
    pub va_reserved: [u32; 8],
}

bit_fields! {
    HevcLongSliceFlags: u32 {
        LastSliceOfPic: 1,
        dependent_slice_segment_flag: 1,
        slice_type: 2,
        color_plane_id: 2,
        slice_sao_luma_flag: 1,
        slice_sao_chroma_flag: 1,
        mvd_l1_zero_flag: 1,
        cabac_init_flag: 1,
        slice_temporal_mvp_enabled_flag: 1,
        slice_deblocking_filter_disabled_flag: 1,
        collocated_from_l0_flag: 1,
        slice_loop_filter_across_slices_enabled_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VASliceParameterBufferHEVC {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub slice_data_byte_offset: u32,
    pub slice_segment_address: u32,
    pub RefPicList: [[u8; 15]; 2],
    /// See [`HevcLongSliceFlags`].
    pub LongSliceFlags: u32,
    pub collocated_ref_idx: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub l0: HevcWeights,
    pub l1: HevcWeights,
    pub five_minus_max_num_merge_cand: u8,
    pub num_entry_point_offsets: u16,
    pub entry_offset_to_subset_array: u16,
    pub slice_data_num_emu_prevn_bytes: u16,
    pub va_reserved: [u32; 2],
}

/// Fields with the suffix `_l0` or `_l1` of [`VASliceParameterBufferHEVC`] and
/// [`VAEncSliceParameterBufferHEVC`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HevcWeights {
    pub delta_luma_weight: [i8; 15],
    pub luma_offset: [i8; 15],
    pub delta_chroma_weight: [[i8; 2]; 15],
    pub ChromaOffset: [[i8; 2]; 15],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAIQMatrixBufferHEVC {
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 6],
    pub ScalingList16x16: [[u8; 64]; 6],
    pub ScalingList32x32: [[u8; 64]; 2],
    pub ScalingListDC16x16: [u8; 6],
    pub ScalingListDC32x32: [u8; 2],
    pub va_reserved: [u32; 4],
}

bit_fields! {
    Av1SegmentInfoFields: u32 {
        enabled: 1,
        update_map: 1,
        temporal_update: 1,
        update_data: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VASegmentationStructAV1 {
    /// See [`Av1SegmentInfoFields`].
    pub segment_info_fields: u32,
    pub feature_data: [[i16; 8]; 8],
    pub feature_mask: [u8; 8],
    pub va_reserved: [u32; 4],
}

bit_fields! {
    Av1FilmGrainInfoFields: u32 {
        apply_grain: 1,
        chroma_scaling_from_luma: 1,
        grain_scaling_minus_8: 2,
        ar_coeff_lag: 2,
        ar_coeff_shift_minus_6: 2,
        grain_scale_shift: 2,
        overlap_flag: 1,
        clip_to_restricted_range: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAFilmGrainStructAV1 {
    /// See [`Av1FilmGrainInfoFields`].
    pub film_grain_info_fields: u32,
    pub grain_seed: u16,
    pub num_y_points: u8,
    pub point_y_value: [u8; 14],
    pub point_y_scaling: [u8; 14],
    pub num_cb_points: u8,
    pub point_cb_value: [u8; 10],
    pub point_cb_scaling: [u8; 10],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; 10],
    pub point_cr_scaling: [u8; 10],
    pub ar_coeffs_y: [i8; 24],
    pub ar_coeffs_cb: [i8; 25],
    pub ar_coeffs_cr: [i8; 25],
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub va_reserved: [u32; 4],
}

/// `VAWarpedMotionParamsAV1` and `VAEncWarpedMotionParamsAV1`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAWarpedMotionParamsAV1 {
    pub wmtype: c_uint,
    pub wmmat: [i32; 8],
    pub invalid: u8,
    pub va_reserved: [u32; 4],
}

bit_fields! {
    Av1SeqInfoFields: u32 {
        still_picture: 1,
        use_128x128_superblock: 1,
        enable_filter_intra: 1,
        enable_intra_edge_filter: 1,
        enable_interintra_compound: 1,
        enable_masked_compound: 1,
        enable_dual_filter: 1,
        enable_order_hint: 1,
        enable_jnt_comp: 1,
        enable_cdef: 1,
        mono_chrome: 1,
        color_range: 1,
        subsampling_x: 1,
        subsampling_y: 1,
        chroma_sample_position: 1,
        film_grain_params_present: 1,
    }
}

bit_fields! {
    Av1PicInfoFields: u32 {
        frame_type: 2,
        show_frame: 1,
        showable_frame: 1,
        error_resilient_mode: 1,
        disable_cdf_update: 1,
        allow_screen_content_tools: 1,
        force_integer_mv: 1,
        allow_intrabc: 1,
        use_superres: 1,
        allow_high_precision_mv: 1,
        is_motion_mode_switchable: 1,
        use_ref_frame_mvs: 1,
        disable_frame_end_update_cdf: 1,
        uniform_tile_spacing_flag: 1,
        allow_warped_motion: 1,
        large_scale_tile: 1,
    }
}

bit_fields! {
    /// Shared by the decoder and the encoder.
    Av1LoopFilterFields: u8 {
        sharpness_level: 3,
        mode_ref_delta_enabled: 1,
        mode_ref_delta_update: 1,
    }
}

bit_fields! {
    /// Shared by the decoder and the encoder.
    Av1QmatrixFields: u16 {
        using_qmatrix: 1,
        qm_y: 4,
        qm_u: 4,
        qm_v: 4,
    }
}

bit_fields! {
    Av1ModeControlFields: u32 {
        delta_q_present_flag: 1,
        log2_delta_q_res: 2,
        delta_lf_present_flag: 1,
        log2_delta_lf_res: 2,
        delta_lf_multi: 1,
        tx_mode: 2,
        reference_select: 1,
        reduced_tx_set_used: 1,
        skip_mode_present: 1,
    }
}

bit_fields! {
    /// Shared by the decoder and the encoder.
    Av1LoopRestorationFields: u16 {
        yframe_restoration_type: 2,
        cbframe_restoration_type: 2,
        crframe_restoration_type: 2,
        lr_unit_shift: 2,
        lr_uv_shift: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VADecPictureParameterBufferAV1 {
    pub profile: u8,
    pub order_hint_bits_minus_1: u8,
    pub bit_depth_idx: u8,
    pub matrix_coefficients: u8,
    /// See [`Av1SeqInfoFields`].
    pub seq_info_fields: u32,
    pub current_frame: VASurfaceID,
    pub current_display_picture: VASurfaceID,
    pub anchor_frames_num: u8,
    pub anchor_frames_list: *mut VASurfaceID,
    pub frame_width_minus1: u16,
    pub frame_height_minus1: u16,
    pub output_frame_width_in_tiles_minus_1: u16,
    pub output_frame_height_in_tiles_minus_1: u16,
    pub ref_frame_map: [VASurfaceID; 8],
    pub ref_frame_idx: [u8; 7],
    pub primary_ref_frame: u8,
    pub order_hint: u8,
    pub seg_info: VASegmentationStructAV1,
    pub film_grain_info: VAFilmGrainStructAV1,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub width_in_sbs_minus_1: [u16; 63],
    pub height_in_sbs_minus_1: [u16; 63],
    pub tile_count_minus_1: u16,
    pub context_update_tile_id: u16,
    /// See [`Av1PicInfoFields`].
    pub pic_info_fields: u32,
    pub superres_scale_denominator: u8,
    pub interp_filter: u8,
    pub filter_level: [u8; 2],
    pub filter_level_u: u8,
    pub filter_level_v: u8,
    /// See [`Av1LoopFilterFields`].
    pub loop_filter_info_fields: u8,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub base_qindex: u8,
    pub y_dc_delta_q: i8,
    pub u_dc_delta_q: i8,
    pub u_ac_delta_q: i8,
    pub v_dc_delta_q: i8,
    pub v_ac_delta_q: i8,
    /// See [`Av1QmatrixFields`].
    pub qmatrix_fields: u16,
    /// See [`Av1ModeControlFields`].
    pub mode_control_fields: u32,
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_strengths: [u8; 8],
    pub cdef_uv_strengths: [u8; 8],
    /// See [`Av1LoopRestorationFields`].
    pub loop_restoration_fields: u16,
    pub wm: [VAWarpedMotionParamsAV1; 7],
    pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VASliceParameterBufferAV1 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub tile_row: u16,
    pub tile_column: u16,
    pub tg_start: u16,
    pub tg_end: u16,
    pub anchor_frame_idx: u8,
    pub tile_idx_in_tile_list: u16,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncPackedHeaderParameterBuffer {
    pub type_: u32,
    pub bit_length: u32,
    pub has_emulation_bytes: u8,
    pub va_reserved: [u32; 4],
}

pub const VAEncPackedHeaderSequence: u32 = 1;
pub const VAEncPackedHeaderPicture: u32 = 2;
pub const VAEncPackedHeaderSlice: u32 = 3;

/// `VAEncMiscParameterBuffer` followed by its data.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncMiscParameterBuffer<T> {
    pub type_: c_uint,
    pub data: T,
}

bit_fields! {
    RateControlFlags: u32 {
        reset: 1,
        disable_frame_skip: 1,
        disable_bit_stuffing: 1,
        mb_rate_control: 4,
        temporal_id: 8,
        cfs_I_frames: 1,
        enable_parallel_brc: 1,
        enable_dynamic_scaling: 1,
        frame_tolerance_mode: 2,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncMiscParameterRateControl {
    pub bits_per_second: u32,
    pub target_percentage: u32,
    pub window_size: u32,
    pub initial_qp: u32,
    pub min_qp: u32,
    pub basic_unit_size: u32,
    /// See [`RateControlFlags`].
    pub rc_flags: u32,
    pub ICQ_quality_factor: u32,
    pub max_qp: u32,
    pub quality_factor: u32,
    pub target_frame_size: u32,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncMiscParameterFrameRate {
    pub framerate: u32,
    pub framerate_flags: u32,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncMiscParameterHRD {
    pub initial_buffer_fullness: u32,
    pub buffer_size: u32,
    pub va_reserved: [u32; 4],
}

bit_fields! {
    H264EncSeqFields: u32 {
        chroma_format_idc: 2,
        frame_mbs_only_flag: 1,
        mb_adaptive_frame_field_flag: 1,
        seq_scaling_matrix_present_flag: 1,
        direct_8x8_inference_flag: 1,
        log2_max_frame_num_minus4: 4,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        delta_pic_order_always_zero_flag: 1,
    }
}

bit_fields! {
    H264EncVuiFields: u32 {
        aspect_ratio_info_present_flag: 1,
        timing_info_present_flag: 1,
        bitstream_restriction_flag: 1,
        log2_max_mv_length_horizontal: 5,
        log2_max_mv_length_vertical: 5,
        fixed_frame_rate_flag: 1,
        low_delay_hrd_flag: 1,
        motion_vectors_over_pic_boundaries_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSequenceParameterBufferH264 {
    pub seq_parameter_set_id: u8,
    pub level_idc: u8,
    pub intra_period: u32,
    pub intra_idr_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    pub max_num_ref_frames: u32,
    pub picture_width_in_mbs: u16,
    pub picture_height_in_mbs: u16,
    /// See [`H264EncSeqFields`].
    pub seq_fields: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: [i32; 256],
    pub frame_cropping_flag: u8,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
    pub vui_parameters_present_flag: u8,
    /// See [`H264EncVuiFields`].
    pub vui_fields: u32,
    pub aspect_ratio_idc: u8,
    pub sar_width: u32,
    pub sar_height: u32,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub va_reserved: [u32; 4],
}

bit_fields! {
    H264EncPicFields: u32 {
        idr_pic_flag: 1,
        reference_pic_flag: 2,
        entropy_coding_mode_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_idc: 2,
        constrained_intra_pred_flag: 1,
        transform_8x8_mode_flag: 1,
        deblocking_filter_control_present_flag: 1,
        redundant_pic_cnt_present_flag: 1,
        pic_order_present_flag: 1,
        pic_scaling_matrix_present_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncPictureParameterBufferH264 {
    pub CurrPic: VAPictureH264,
    pub ReferenceFrames: [VAPictureH264; 16],
    pub coded_buf: VABufferID,
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub last_picture: u8,
    pub frame_num: u16,
    pub pic_init_qp: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    /// See [`H264EncPicFields`].
    pub pic_fields: u32,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSliceParameterBufferH264 {
    pub macroblock_address: u32,
    pub num_macroblocks: u32,
    pub macroblock_info: VABufferID,
    pub slice_type: u8,
    pub pic_parameter_set_id: u8,
    pub idr_pic_id: u16,
    pub pic_order_cnt_lsb: u16,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub direct_spatial_mv_pred_flag: u8,
    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub RefPicList0: [VAPictureH264; 32],
    pub RefPicList1: [VAPictureH264; 32],
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub l0: H264Weights,
    pub l1: H264Weights,
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub va_reserved: [u32; 4],
}

bit_fields! {
    /// `VAConfigAttribValEncHEVCFeatures`. Each value is 0 if the feature is unsupported, 1 if it
    /// is optional, and 2 if it is required.
    HevcEncFeatures: u32 {
        separate_colour_planes: 2,
        scaling_lists: 2,
        amp: 2,
        sao: 2,
        pcm: 2,
        temporal_mvp: 2,
        strong_intra_smoothing: 2,
        dependent_slices: 2,
        sign_data_hiding: 2,
        constrained_intra_pred: 2,
        transform_skip: 2,
        cu_qp_delta: 2,
        weighted_prediction: 2,
        transquant_bypass: 2,
        deblocking_filter_disable: 2,
    }
}

bit_fields! {
    /// `VAConfigAttribValEncHEVCBlockSizes`.
    HevcEncBlockSizes: u32 {
        log2_max_coding_tree_block_size_minus3: 2,
        log2_min_coding_tree_block_size_minus3: 2,
        log2_min_luma_coding_block_size_minus3: 2,
        log2_max_luma_transform_block_size_minus2: 2,
        log2_min_luma_transform_block_size_minus2: 2,
        max_max_transform_hierarchy_depth_inter: 2,
        min_max_transform_hierarchy_depth_inter: 2,
        max_max_transform_hierarchy_depth_intra: 2,
        min_max_transform_hierarchy_depth_intra: 2,
        log2_max_pcm_coding_block_size_minus3: 2,
        log2_min_pcm_coding_block_size_minus3: 2,
    }
}

bit_fields! {
    HevcEncSeqFields: u32 {
        chroma_format_idc: 2,
        separate_colour_plane_flag: 1,
        bit_depth_luma_minus8: 3,
        bit_depth_chroma_minus8: 3,
        scaling_list_enabled_flag: 1,
        strong_intra_smoothing_enabled_flag: 1,
        amp_enabled_flag: 1,
        sample_adaptive_offset_enabled_flag: 1,
        pcm_enabled_flag: 1,
        pcm_loop_filter_disabled_flag: 1,
        sps_temporal_mvp_enabled_flag: 1,
        low_delay_seq: 1,
        hierachical_flag: 1,
    }
}

bit_fields! {
    HevcEncVuiFields: u32 {
        aspect_ratio_info_present_flag: 1,
        neutral_chroma_indication_flag: 1,
        field_seq_flag: 1,
        vui_timing_info_present_flag: 1,
        bitstream_restriction_flag: 1,
        tiles_fixed_structure_flag: 1,
        motion_vectors_over_pic_boundaries_flag: 1,
        restricted_ref_pic_lists_flag: 1,
        log2_max_mv_length_horizontal: 5,
        log2_max_mv_length_vertical: 5,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSequenceParameterBufferHEVC {
    pub general_profile_idc: u8,
    pub general_level_idc: u8,
    pub general_tier_flag: u8,
    pub intra_period: u32,
    pub intra_idr_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    /// See [`HevcEncSeqFields`].
    pub seq_fields: u32,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub pcm_sample_bit_depth_luma_minus1: u32,
    pub pcm_sample_bit_depth_chroma_minus1: u32,
    pub log2_min_pcm_luma_coding_block_size_minus3: u32,
    pub log2_max_pcm_luma_coding_block_size_minus3: u32,
    pub vui_parameters_present_flag: u8,
    /// See [`HevcEncVuiFields`].
    pub vui_fields: u32,
    pub aspect_ratio_idc: u8,
    pub sar_width: u32,
    pub sar_height: u32,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub scc_fields: u32,
    pub va_reserved: [u32; 7],
}

bit_fields! {
    HevcEncPicFields: u32 {
        idr_pic_flag: 1,
        coding_type: 3,
        reference_pic_flag: 1,
        dependent_slice_segments_enabled_flag: 1,
        sign_data_hiding_enabled_flag: 1,
        constrained_intra_pred_flag: 1,
        transform_skip_enabled_flag: 1,
        cu_qp_delta_enabled_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_flag: 1,
        transquant_bypass_enabled_flag: 1,
        tiles_enabled_flag: 1,
        entropy_coding_sync_enabled_flag: 1,
        loop_filter_across_tiles_enabled_flag: 1,
        pps_loop_filter_across_slices_enabled_flag: 1,
        scaling_list_data_present_flag: 1,
        screen_content_flag: 1,
        enable_gpu_weighted_prediction: 1,
        no_output_of_prior_pics_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncPictureParameterBufferHEVC {
    pub decoded_curr_pic: VAPictureHEVC,
    pub reference_frames: [VAPictureHEVC; 15],
    pub coded_buf: VABufferID,
    pub collocated_ref_pic_index: u8,
    pub last_picture: u8,
    pub pic_init_qp: u8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u8; 19],
    pub row_height_minus1: [u8; 21],
    pub log2_parallel_merge_level_minus2: u8,
    pub ctu_max_bitsize_allowed: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub slice_pic_parameter_set_id: u8,
    pub nal_unit_type: u8,
    /// See [`HevcEncPicFields`].
    pub pic_fields: u32,
    pub hierarchical_level_plus1: u8,
    pub va_byte_reserved: u8,
    pub scc_fields: u16,
    pub va_reserved: [u32; 15],
}

bit_fields! {
    HevcEncSliceFields: u32 {
        last_slice_of_pic_flag: 1,
        dependent_slice_segment_flag: 1,
        colour_plane_id: 2,
        slice_temporal_mvp_enabled_flag: 1,
        slice_sao_luma_flag: 1,
        slice_sao_chroma_flag: 1,
        num_ref_idx_active_override_flag: 1,
        mvd_l1_zero_flag: 1,
        cabac_init_flag: 1,
        slice_deblocking_filter_disabled_flag: 2,
        slice_loop_filter_across_slices_enabled_flag: 1,
        collocated_from_l0_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSliceParameterBufferHEVC {
    pub slice_segment_address: u32,
    pub num_ctu_in_slice: u32,
    pub slice_type: u8,
    pub slice_pic_parameter_set_id: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub ref_pic_list0: [VAPictureHEVC; 15],
    pub ref_pic_list1: [VAPictureHEVC; 15],
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub l0: HevcWeights,
    pub l1: HevcWeights,
    pub max_num_merge_cand: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    /// See [`HevcEncSliceFields`].
    pub slice_fields: u32,
    pub pred_weight_table_bit_offset: u32,
    pub pred_weight_table_bit_length: u32,
    pub va_reserved: [u32; 6],
}

bit_fields! {
    /// `VAConfigAttribValEncAV1Ext2`.
    Av1EncFeaturesExt2: u32 {
        tile_size_bytes_minus1: 2,
        obu_size_bytes_minus1: 2,
        tx_mode_support: 3,
        max_tile_num_minus1: 13,
    }
}

bit_fields! {
    Av1EncSeqFields: u32 {
        still_picture: 1,
        use_128x128_superblock: 1,
        enable_filter_intra: 1,
        enable_intra_edge_filter: 1,
        enable_interintra_compound: 1,
        enable_masked_compound: 1,
        enable_warped_motion: 1,
        enable_dual_filter: 1,
        enable_order_hint: 1,
        enable_jnt_comp: 1,
        enable_ref_frame_mvs: 1,
        enable_superres: 1,
        enable_cdef: 1,
        enable_restoration: 1,
        bit_depth_minus8: 3,
        subsampling_x: 1,
        subsampling_y: 1,
        mono_chrome: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSequenceParameterBufferAV1 {
    pub seq_profile: u8,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub hierarchical_flag: u8,
    pub intra_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    /// See [`Av1EncSeqFields`].
    pub seq_fields: u32,
    pub order_hint_bits_minus_1: u8,
    pub va_reserved: [u32; 16],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncSegParamAV1 {
    pub seg_flags: u8,
    pub segment_number: u8,
    pub feature_data: [[i16; 8]; 8],
    pub feature_mask: [u8; 8],
    pub va_reserved: [u32; 4],
}

bit_fields! {
    Av1EncPictureFlags: u32 {
        frame_type: 2,
        error_resilient_mode: 1,
        disable_cdf_update: 1,
        use_superres: 1,
        allow_high_precision_mv: 1,
        use_ref_frame_mvs: 1,
        disable_frame_end_update_cdf: 1,
        reduced_tx_set: 1,
        enable_frame_obu: 1,
        long_term_reference: 1,
        disable_frame_recon: 1,
        allow_intrabc: 1,
        palette_mode_enable: 1,
        allow_screen_content_tools: 1,
        force_integer_mv: 1,
    }
}

bit_fields! {
    Av1EncModeControlFlags: u32 {
        delta_q_present: 1,
        delta_q_res: 2,
        delta_lf_present: 1,
        delta_lf_res: 2,
        delta_lf_multi: 1,
        tx_mode: 2,
        reference_mode: 2,
        skip_mode_present: 1,
    }
}

bit_fields! {
    Av1TileGroupObuHeader: u8 {
        obu_extension_flag: 1,
        obu_has_size_field: 1,
        temporal_id: 3,
        spatial_id: 2,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncPictureParameterBufferAV1 {
    pub frame_width_minus_1: u16,
    pub frame_height_minus_1: u16,
    pub reconstructed_frame: VASurfaceID,
    pub coded_buf: VABufferID,
    pub reference_frames: [VASurfaceID; 8],
    pub ref_frame_idx: [u8; 7],
    pub hierarchical_level_plus1: u8,
    pub primary_ref_frame: u8,
    pub order_hint: u8,
    pub refresh_frame_flags: u8,
    pub reserved8bits1: u8,
    /// Up to seven 3-bit entries, which are references to search in this order. They are numbered
    /// like in the specification, where 1 is `LAST_FRAME`.
    pub ref_frame_ctrl_l0: u32,
    pub ref_frame_ctrl_l1: u32,
    /// See [`Av1EncPictureFlags`].
    pub picture_flags: u32,
    pub seg_id_block_size: u8,
    pub num_tile_groups_minus1: u8,
    pub temporal_id: u8,
    pub filter_level: [u8; 2],
    pub filter_level_u: u8,
    pub filter_level_v: u8,
    /// See [`Av1LoopFilterFields`].
    pub loop_filter_flags: u8,
    pub superres_scale_denominator: u8,
    pub interpolation_filter: u8,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub base_qindex: u8,
    pub y_dc_delta_q: i8,
    pub u_dc_delta_q: i8,
    pub u_ac_delta_q: i8,
    pub v_dc_delta_q: i8,
    pub v_ac_delta_q: i8,
    pub min_base_qindex: u8,
    pub max_base_qindex: u8,
    /// See [`Av1QmatrixFields`].
    pub qmatrix_flags: u16,
    pub reserved16bits1: u16,
    /// See [`Av1EncModeControlFlags`].
    pub mode_control_flags: u32,
    pub segments: VAEncSegParamAV1,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub reserved16bits2: u16,
    pub width_in_sbs_minus_1: [u16; 63],
    pub height_in_sbs_minus_1: [u16; 63],
    pub context_update_tile_id: u16,
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_strengths: [u8; 8],
    pub cdef_uv_strengths: [u8; 8],
    /// See [`Av1LoopRestorationFields`].
    pub loop_restoration_flags: u16,
    pub wm: [VAWarpedMotionParamsAV1; 7],
    pub bit_offset_qindex: u32,
    pub bit_offset_segmentation: u32,
    pub bit_offset_loopfilter_params: u32,
    pub bit_offset_cdef_params: u32,
    pub size_in_bits_cdef_params: u32,
    pub byte_offset_frame_hdr_obu_size: u32,
    pub size_in_bits_frame_hdr_obu: u32,
    /// See [`Av1TileGroupObuHeader`].
    pub tile_group_obu_hdr_info: u8,
    pub number_skip_frames: u8,
    pub reserved16bits3: u16,
    pub skip_frames_reduced_size: i32,
    pub va_reserved: [u32; 16],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAEncTileGroupBufferAV1 {
    pub tg_start: u8,
    pub tg_end: u8,
    pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VARectangle {
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAProcColorProperties {
    pub chroma_sample_location: u8,
    pub color_range: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VAProcPipelineParameterBuffer {
    pub surface: VASurfaceID,
    pub surface_region: *const VARectangle,
    pub surface_color_standard: c_uint,
    pub output_region: *const VARectangle,
    pub output_background_color: u32,
    pub output_color_standard: c_uint,
    pub pipeline_flags: u32,
    pub filter_flags: u32,
    pub filters: *mut VABufferID,
    pub num_filters: u32,
    pub forward_references: *mut VASurfaceID,
    pub num_forward_references: u32,
    pub backward_references: *mut VASurfaceID,
    pub num_backward_references: u32,
    pub rotation_state: u32,
    pub blend_state: *const c_void,
    pub mirror_state: u32,
    pub additional_outputs: *mut VASurfaceID,
    pub num_additional_outputs: u32,
    pub input_surface_flag: u32,
    pub output_surface_flag: u32,
    pub input_color_properties: VAProcColorProperties,
    pub output_color_properties: VAProcColorProperties,
    pub processing_mode: c_uint,
    pub output_hdr_metadata: *mut c_void,
    #[cfg(target_pointer_width = "64")]
    pub va_reserved: [u32; 16],
    #[cfg(not(target_pointer_width = "64"))]
    pub va_reserved: [u32; 19],
}

zeroed_default!(
    VAImageFormat,
    VAImage,
    VADRMPRIMESurfaceDescriptor,
    VAPictureParameterBufferH264,
    VASliceParameterBufferH264,
    VAPictureParameterBufferHEVC,
    VASliceParameterBufferHEVC,
    VASegmentationStructAV1,
    VAFilmGrainStructAV1,
    VAWarpedMotionParamsAV1,
    VADecPictureParameterBufferAV1,
    VASliceParameterBufferAV1,
    VAEncPackedHeaderParameterBuffer,
    VAEncMiscParameterRateControl,
    VAEncMiscParameterFrameRate,
    VAEncMiscParameterHRD,
    VAEncSequenceParameterBufferH264,
    VAEncPictureParameterBufferH264,
    VAEncSliceParameterBufferH264,
    VAEncSequenceParameterBufferHEVC,
    VAEncPictureParameterBufferHEVC,
    VAEncSliceParameterBufferHEVC,
    VAEncSequenceParameterBufferAV1,
    VAEncPictureParameterBufferAV1,
    VAEncTileGroupBufferAV1,
    VAProcColorProperties,
    VAProcPipelineParameterBuffer,
);

/// A type that is the content of a parameter buffer.
///
/// # Safety
///
/// `TYPE` must be the type of buffers that contain `Self`, and all pointers in `Self` must be
/// null.
pub unsafe trait Parameters {
    const TYPE: VABufferType;
}

macro_rules! parameters {
    ($($buffer_type:ident: $($name:ident$(<$arg:ident>)?),*;)*) => {$($(
        // SAFETY: va.h documents this type for these buffers, and this crate never sets pointers.
        unsafe impl Parameters for $name$(<$arg>)? {
            const TYPE: VABufferType = $buffer_type;
        }
    )*)*};
}

parameters! {
    VAPictureParameterBufferType:
        VAPictureParameterBufferH264, VAPictureParameterBufferHEVC, VADecPictureParameterBufferAV1;
    VAIQMatrixBufferType: VAIQMatrixBufferH264, VAIQMatrixBufferHEVC;
    VASliceParameterBufferType:
        VASliceParameterBufferH264, VASliceParameterBufferHEVC, VASliceParameterBufferAV1;
    VAEncSequenceParameterBufferType:
        VAEncSequenceParameterBufferH264, VAEncSequenceParameterBufferHEVC,
        VAEncSequenceParameterBufferAV1;
    VAEncPictureParameterBufferType:
        VAEncPictureParameterBufferH264, VAEncPictureParameterBufferHEVC,
        VAEncPictureParameterBufferAV1;
    VAEncSliceParameterBufferType:
        VAEncSliceParameterBufferH264, VAEncSliceParameterBufferHEVC, VAEncTileGroupBufferAV1;
    VAEncPackedHeaderParameterBufferType: VAEncPackedHeaderParameterBuffer;
    VAEncMiscParameterBufferType:
        VAEncMiscParameterBuffer<VAEncMiscParameterRateControl>,
        VAEncMiscParameterBuffer<VAEncMiscParameterFrameRate>,
        VAEncMiscParameterBuffer<VAEncMiscParameterHRD>;
}

/// Function that libva calls with its log messages.
pub type VAMessageCallback = Option<unsafe extern "C" fn(*mut c_void, *const c_char)>;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Resolve all symbols when loading a library (`RTLD_NOW`).
const RTLD_NOW: c_int = 2;

/// Defines a table of library functions and how to load it.
macro_rules! functions {
    ($($name:ident: ($($arg:ty),* $(,)?) $(-> $ret:ty)?;)*) => {
        /// Functions of libva and libva-drm.
        pub struct Library {
            $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?),*
        }

        impl Library {
            /// Looks up all functions in `handles`.
            ///
            /// # Safety
            ///
            /// `handles` must be handles of libva and libva-drm.
            unsafe fn find_functions(handles: [*mut c_void; 2]) -> Option<Self> {
                Some(Self {$(
                    $name: {
                        let name = concat!(stringify!($name), "\0");
                        let symbol = handles.iter().find_map(|&handle| {
                            // SAFETY: the handle is valid, and the name ends with a zero byte.
                            let symbol = unsafe { dlsym(handle, name.as_ptr().cast()) };
                            (!symbol.is_null()).then_some(symbol)
                        })?;
                        // SAFETY: this is the address of the function with this name, which has
                        // the declared signature in all versions of libva 2.
                        unsafe {
                            std::mem::transmute::<
                                *mut c_void,
                                unsafe extern "C" fn($($arg),*) $(-> $ret)?,
                            >(symbol)
                        }
                    }
                ),*})
            }
        }
    };
}

functions! {
    vaGetDisplayDRM: (c_int) -> VADisplay;
    vaSetErrorCallback: (VADisplay, VAMessageCallback, *mut c_void) -> VAMessageCallback;
    vaSetInfoCallback: (VADisplay, VAMessageCallback, *mut c_void) -> VAMessageCallback;
    vaInitialize: (VADisplay, *mut c_int, *mut c_int) -> VAStatus;
    vaTerminate: (VADisplay) -> VAStatus;
    vaErrorStr: (VAStatus) -> *const c_char;
    vaQueryVendorString: (VADisplay) -> *const c_char;
    vaMaxNumEntrypoints: (VADisplay) -> c_int;
    vaQueryConfigEntrypoints: (VADisplay, VAProfile, *mut VAEntrypoint, *mut c_int) -> VAStatus;
    vaGetConfigAttributes: (VADisplay, VAProfile, VAEntrypoint, *mut VAConfigAttrib, c_int) -> VAStatus;
    vaCreateConfig: (VADisplay, VAProfile, VAEntrypoint, *mut VAConfigAttrib, c_int, *mut VAConfigID) -> VAStatus;
    vaDestroyConfig: (VADisplay, VAConfigID) -> VAStatus;
    vaQuerySurfaceAttributes: (VADisplay, VAConfigID, *mut VASurfaceAttrib, *mut c_uint) -> VAStatus;
    vaCreateSurfaces: (VADisplay, c_uint, c_uint, c_uint, *mut VASurfaceID, c_uint, *mut VASurfaceAttrib, c_uint) -> VAStatus;
    vaDestroySurfaces: (VADisplay, *mut VASurfaceID, c_int) -> VAStatus;
    vaCreateContext: (VADisplay, VAConfigID, c_int, c_int, c_int, *mut VASurfaceID, c_int, *mut VAContextID) -> VAStatus;
    vaDestroyContext: (VADisplay, VAContextID) -> VAStatus;
    vaCreateBuffer: (VADisplay, VAContextID, VABufferType, c_uint, c_uint, *mut c_void, *mut VABufferID) -> VAStatus;
    vaDestroyBuffer: (VADisplay, VABufferID) -> VAStatus;
    vaMapBuffer: (VADisplay, VABufferID, *mut *mut c_void) -> VAStatus;
    vaUnmapBuffer: (VADisplay, VABufferID) -> VAStatus;
    vaBeginPicture: (VADisplay, VAContextID, VASurfaceID) -> VAStatus;
    vaRenderPicture: (VADisplay, VAContextID, *mut VABufferID, c_int) -> VAStatus;
    vaEndPicture: (VADisplay, VAContextID) -> VAStatus;
    vaSyncSurface: (VADisplay, VASurfaceID) -> VAStatus;
    vaExportSurfaceHandle: (VADisplay, VASurfaceID, u32, u32, *mut c_void) -> VAStatus;
    vaCreateImage: (VADisplay, *mut VAImageFormat, c_int, c_int, *mut VAImage) -> VAStatus;
    vaDestroyImage: (VADisplay, VAImageID) -> VAStatus;
    vaGetImage: (VADisplay, VASurfaceID, c_int, c_int, c_uint, c_uint, VAImageID) -> VAStatus;
    vaPutImage: (VADisplay, VASurfaceID, VAImageID, c_int, c_int, c_uint, c_uint, c_int, c_int, c_uint, c_uint) -> VAStatus;
}

impl Library {
    /// Loads the libraries on first use. They are never unloaded.
    pub fn get() -> Result<&'static Self> {
        static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
        LIBRARY
            .get_or_init(|| {
                let open = |name: &CStr| {
                    // SAFETY: loading libva has no requirements, and the name is a C string.
                    unsafe { dlopen(name.as_ptr(), RTLD_NOW) }
                };
                let handles = [open(c"libva.so.2"), open(c"libva-drm.so.2")];
                if handles.contains(&ptr::null_mut()) {
                    return None;
                }
                // SAFETY: both handles are valid.
                unsafe { Self::find_functions(handles) }
            })
            .as_ref()
            .ok_or(Error::NotAvailable("libva 2 is not installed"))
    }

    /// Returns an error if `status` says that `function` failed.
    pub fn check(&self, function: &'static str, status: VAStatus) -> Result<()> {
        if status == VA_STATUS_SUCCESS {
            return Ok(());
        }
        // SAFETY: libva returns a C string that is never freed, for unknown codes too.
        let message = unsafe { CStr::from_ptr((self.vaErrorStr)(status)) };
        Err(Error::Driver {
            function,
            message: message.to_str().unwrap_or("unknown error"),
        })
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    /// The expected sizes are those of the C types in the headers of VA-API 1.23.
    #[test]
    fn types_have_the_same_size_as_in_c() {
        macro_rules! assert_sizes {
            ($($name:ty: $size:literal),* $(,)?) => {$(
                assert_eq!(size_of::<$name>(), $size, stringify!($name));
            )*};
        }
        assert_sizes!(
            VAConfigAttrib: 8,
            VAGenericValue: 16,
            VASurfaceAttrib: 24,
            VAImageFormat: 48,
            VAImage: 120,
            VADRMPRIMESurfaceDescriptor: 312,
            VACodedBufferSegment: 48,
            VAPictureH264: 36,
            VAPictureParameterBufferH264: 672,
            VAIQMatrixBufferH264: 240,
            VASliceParameterBufferH264: 3128,
            VAPictureHEVC: 28,
            VAPictureParameterBufferHEVC: 604,
            VASliceParameterBufferHEVC: 264,
            VAIQMatrixBufferHEVC: 1016,
            VASegmentationStructAV1: 156,
            VAFilmGrainStructAV1: 176,
            VAWarpedMotionParamsAV1: 56,
            VADecPictureParameterBufferAV1: 1160,
            VASliceParameterBufferAV1: 40,
            VAEncPackedHeaderParameterBuffer: 28,
            VAEncMiscParameterRateControl: 60,
            VAEncMiscParameterFrameRate: 24,
            VAEncMiscParameterHRD: 24,
            VAEncSequenceParameterBufferH264: 1132,
            VAEncPictureParameterBufferH264: 648,
            VAEncSliceParameterBufferH264: 3140,
            VAEncSequenceParameterBufferHEVC: 116,
            VAEncPictureParameterBufferHEVC: 576,
            VAEncSliceParameterBufferHEVC: 1076,
            VAEncSequenceParameterBufferAV1: 88,
            VAEncSegParamAV1: 156,
            VAEncPictureParameterBufferAV1: 1032,
            VAEncTileGroupBufferAV1: 20,
            VARectangle: 8,
            VAProcColorProperties: 8,
            VAProcPipelineParameterBuffer: 224,
        );
    }
}

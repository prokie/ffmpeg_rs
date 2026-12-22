//! Parts of the frame header.

use super::frame::FrameHeader;
use super::sequence::{ColorConfig, SequenceHeader};
use crate::bitstream::syntax::{Syntax, ceil_log2, check};
use crate::error::{Error, Result};

/// Number of segments of a frame (`MAX_SEGMENTS`).
pub const MAX_SEGMENTS: usize = 8;

/// Arrangement of the independently coded tiles of a frame. The default is as few tiles as possible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileInfo {
    pub uniform_tile_spacing_flag: bool,
    /// `TileColsLog2`. When writing uniform tiles, it is raised to the smallest possible value.
    pub tile_cols_log2: u8,
    /// `TileRowsLog2`. When writing uniform tiles, it is raised to the smallest possible value.
    pub tile_rows_log2: u8,
    /// Width of each tile column in superblocks. Uniform tiles don't need it for writing.
    pub widths_in_sbs: Vec<u16>,
    /// Height of each tile row in superblocks. Uniform tiles don't need it for writing.
    pub heights_in_sbs: Vec<u16>,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus_1: u8,
}

impl Default for TileInfo {
    fn default() -> Self {
        Self {
            uniform_tile_spacing_flag: true,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            widths_in_sbs: Vec::new(),
            heights_in_sbs: Vec::new(),
            context_update_tile_id: 0,
            tile_size_bytes_minus_1: 0,
        }
    }
}

impl TileInfo {
    /// Returns the number of tiles (`NumTiles`).
    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.widths_in_sbs.len() * self.heights_in_sbs.len()
    }
}

/// Codes the numbers of tiles in one direction as steps from `min` to at most `max`.
fn tile_count_log2<S: Syntax>(
    s: &mut S,
    name: &'static str,
    value: &mut u8,
    min: u32,
    max: u32,
) -> Result<()> {
    let target = u32::from(*value);
    check(name, target.into(), 0..=max.into())?;
    let mut log2 = min;
    while log2 < max {
        let mut increment = target > log2;
        s.flag(name, &mut increment)?;
        if !increment {
            break;
        }
        log2 += 1;
    }
    *value = log2 as u8;
    Ok(())
}

/// Splits `size` superblocks into `1 << log2` tiles of the same size. The last ones are smaller, or
/// missing if nothing is left.
fn uniform_sizes(size: u32, log2: u8) -> Vec<u16> {
    let tile = size.div_ceil(1 << log2);
    (0..size)
        .step_by(tile as usize)
        .map(|start| tile.min(size - start) as u16)
        .collect()
}

/// Codes tile sizes that are at most `max` and add up to `total`.
fn explicit_sizes<S: Syntax>(
    s: &mut S,
    name: &'static str,
    sizes: &mut Vec<u16>,
    total: u32,
    max: u32,
) -> Result<()> {
    let mut rest = total;
    let mut count = 0;
    while rest > 0 {
        let size = sizes.get(count).copied().unwrap_or_default();
        let size_minus_1 = s.non_symmetric(name, rest.min(max), u32::from(size).wrapping_sub(1))?;
        rest -= size_minus_1 + 1;
        // At most 256 superblocks, because frames have at most `MAX_DIMENSION` pixels.
        let size = size_minus_1 as u16 + 1;
        if count < sizes.len() {
            sizes[count] = size;
        } else {
            sizes.push(size);
        }
        count += 1;
    }
    sizes.truncate(count);
    // `MAX_TILE_COLS` and `MAX_TILE_ROWS`.
    check(name, count as i64, 1..=64)
}

pub(super) fn tile_info<S: Syntax>(
    s: &mut S,
    tiles: &mut TileInfo,
    (width, height): (u32, u32),
    use_128x128_superblock: bool,
) -> Result<()> {
    const MAX_TILE_WIDTH: u32 = 4096;
    const MAX_TILE_AREA: u32 = 4096 * 2304;
    let sb_log2 = if use_128x128_superblock { 7 } else { 6 };
    let sb_size = 1 << sb_log2;
    let (sb_cols, sb_rows) = (width.div_ceil(sb_size), height.div_ceil(sb_size));
    let max_width = MAX_TILE_WIDTH >> sb_log2;
    let max_area = MAX_TILE_AREA >> (2 * sb_log2);
    let min_cols_log2 = ceil_log2(sb_cols.div_ceil(max_width));
    let min_log2 = min_cols_log2.max(ceil_log2((sb_cols * sb_rows).div_ceil(max_area)));

    s.flag(
        "uniform_tile_spacing_flag",
        &mut tiles.uniform_tile_spacing_flag,
    )?;
    if tiles.uniform_tile_spacing_flag {
        tile_count_log2(
            s,
            "increment_tile_cols_log2",
            &mut tiles.tile_cols_log2,
            min_cols_log2,
            ceil_log2(sb_cols.min(64)),
        )?;
        tile_count_log2(
            s,
            "increment_tile_rows_log2",
            &mut tiles.tile_rows_log2,
            min_log2.saturating_sub(tiles.tile_cols_log2.into()),
            ceil_log2(sb_rows.min(64)),
        )?;
        tiles.widths_in_sbs = uniform_sizes(sb_cols, tiles.tile_cols_log2);
        tiles.heights_in_sbs = uniform_sizes(sb_rows, tiles.tile_rows_log2);
    } else {
        let widths = &mut tiles.widths_in_sbs;
        explicit_sizes(s, "width_in_sbs_minus_1", widths, sb_cols, max_width)?;
        let widest = widths.iter().copied().max().unwrap_or(1);
        let max_area = if min_log2 > 0 {
            (sb_rows * sb_cols) >> (min_log2 + 1)
        } else {
            sb_rows * sb_cols
        };
        let max_height = (max_area / u32::from(widest)).max(1);
        let heights = &mut tiles.heights_in_sbs;
        explicit_sizes(s, "height_in_sbs_minus_1", heights, sb_rows, max_height)?;
        tiles.tile_cols_log2 = ceil_log2(tiles.widths_in_sbs.len() as u32) as u8;
        tiles.tile_rows_log2 = ceil_log2(tiles.heights_in_sbs.len() as u32) as u8;
    }
    let tile_bits = u32::from(tiles.tile_cols_log2 + tiles.tile_rows_log2);
    if tile_bits > 0 {
        let id = &mut tiles.context_update_tile_id;
        s.u("context_update_tile_id", tile_bits, id)?;
        let id = i64::from(*id);
        check(
            "context_update_tile_id",
            id,
            0..=tiles.tile_count() as i64 - 1,
        )?;
        s.u(
            "tile_size_bytes_minus_1",
            2,
            &mut tiles.tile_size_bytes_minus_1,
        )?;
    } else {
        tiles.context_update_tile_id = 0;
        tiles.tile_size_bytes_minus_1 = 0;
    }
    Ok(())
}

/// Quantizer settings. Matrix levels only have a meaning if `using_qmatrix` is set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuantizationParams {
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub diff_uv_delta: bool,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
}

fn delta_q<S: Syntax>(s: &mut S, value: &mut i8) -> Result<()> {
    let mut is_coded = *value != 0;
    s.flag("delta_coded", &mut is_coded)?;
    if is_coded {
        s.i("delta_q", 7, value)
    } else {
        *value = 0;
        Ok(())
    }
}

pub(super) fn quantization_params<S: Syntax>(
    s: &mut S,
    q: &mut QuantizationParams,
    color: &ColorConfig,
) -> Result<()> {
    s.u("base_q_idx", 8, &mut q.base_q_idx)?;
    delta_q(s, &mut q.delta_q_y_dc)?;
    if color.mono_chrome {
        q.diff_uv_delta = false;
        (q.delta_q_u_dc, q.delta_q_u_ac) = (0, 0);
    } else {
        if color.separate_uv_delta_q {
            s.flag("diff_uv_delta", &mut q.diff_uv_delta)?;
        } else {
            q.diff_uv_delta = false;
        }
        delta_q(s, &mut q.delta_q_u_dc)?;
        delta_q(s, &mut q.delta_q_u_ac)?;
    }
    if q.diff_uv_delta {
        delta_q(s, &mut q.delta_q_v_dc)?;
        delta_q(s, &mut q.delta_q_v_ac)?;
    } else {
        (q.delta_q_v_dc, q.delta_q_v_ac) = (q.delta_q_u_dc, q.delta_q_u_ac);
    }
    s.flag("using_qmatrix", &mut q.using_qmatrix)?;
    if q.using_qmatrix {
        s.u("qm_y", 4, &mut q.qm_y)?;
        s.u("qm_u", 4, &mut q.qm_u)?;
        if color.separate_uv_delta_q {
            s.u("qm_v", 4, &mut q.qm_v)?;
        } else {
            q.qm_v = q.qm_u;
        }
    }
    Ok(())
}

/// Settings that differ between the segments of a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SegmentationParams {
    pub segmentation_enabled: bool,
    pub segmentation_update_map: bool,
    pub segmentation_temporal_update: bool,
    /// Whether the features are transmitted instead of copied from the primary reference frame.
    pub segmentation_update_data: bool,
    /// `FeatureData` of each segment for the features that are enabled: quantizer, vertical and
    /// horizontal luma, U, and V loop filter, reference frame, skip, and global motion.
    pub features: [[Option<i16>; 8]; MAX_SEGMENTS],
}

/// Codes the segmentation. `previous` contains the features of the primary reference frame, or is
/// `None` without such a frame.
pub(super) fn segmentation_params<S: Syntax>(
    s: &mut S,
    segmentation: &mut SegmentationParams,
    previous: Option<&SegmentationParams>,
) -> Result<()> {
    /// Number of bits without sign, largest value, and whether the feature is signed.
    const FEATURES: [(u32, i16, bool); 8] = [
        (8, 255, true),
        (6, 63, true),
        (6, 63, true),
        (6, 63, true),
        (6, 63, true),
        (3, 7, false),
        (0, 0, false),
        (0, 0, false),
    ];
    s.flag(
        "segmentation_enabled",
        &mut segmentation.segmentation_enabled,
    )?;
    if !segmentation.segmentation_enabled {
        *segmentation = SegmentationParams::default();
        return Ok(());
    }
    if let Some(previous) = previous {
        s.flag(
            "segmentation_update_map",
            &mut segmentation.segmentation_update_map,
        )?;
        if segmentation.segmentation_update_map {
            s.flag(
                "segmentation_temporal_update",
                &mut segmentation.segmentation_temporal_update,
            )?;
        } else {
            segmentation.segmentation_temporal_update = false;
        }
        s.flag(
            "segmentation_update_data",
            &mut segmentation.segmentation_update_data,
        )?;
        if !segmentation.segmentation_update_data {
            segmentation.features = previous.features;
            return Ok(());
        }
    } else {
        segmentation.segmentation_update_map = true;
        segmentation.segmentation_temporal_update = false;
        segmentation.segmentation_update_data = true;
    }
    for segment in &mut segmentation.features {
        for (feature, (bits, max, is_signed)) in segment.iter_mut().zip(FEATURES) {
            if let Some(value) = s.option("feature_enabled", feature)? {
                if is_signed {
                    s.i("feature_value", bits + 1, value)?;
                    *value = (*value).clamp(-max, max);
                } else {
                    s.u("feature_value", bits, value)?;
                }
            }
        }
    }
    Ok(())
}

/// Block-level changes of the quantizer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeltaQParams {
    pub delta_q_res: u8,
    /// Present if `delta_lf_present` is set.
    pub delta_lf: Option<DeltaLfParams>,
}

/// Block-level changes of the loop filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeltaLfParams {
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
}

/// Codes `delta_q_params` and `delta_lf_params`.
pub(super) fn delta_q_lf_params<S: Syntax>(
    s: &mut S,
    delta_q: &mut Option<DeltaQParams>,
    base_q_idx: u8,
    allow_intrabc: bool,
) -> Result<()> {
    if base_q_idx == 0 {
        *delta_q = None;
        return Ok(());
    }
    let Some(delta_q) = s.option("delta_q_present", delta_q)? else {
        return Ok(());
    };
    s.u("delta_q_res", 2, &mut delta_q.delta_q_res)?;
    if allow_intrabc {
        delta_q.delta_lf = None;
    } else if let Some(delta_lf) = s.option("delta_lf_present", &mut delta_q.delta_lf)? {
        s.u("delta_lf_res", 2, &mut delta_lf.delta_lf_res)?;
        s.flag("delta_lf_multi", &mut delta_lf.delta_lf_multi)?;
    }
    Ok(())
}

/// Deblocking filter settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFilterParams {
    /// Strengths for vertical and horizontal luma edges, U, and V.
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_delta_update: bool,
    /// Bit `i` is set if entry `i` of `loop_filter_ref_deltas` is transmitted. The other entries
    /// have the value of the primary reference frame or the default.
    pub update_ref_delta: u8,
    /// Strength differences for intra blocks and each of the seven references.
    pub loop_filter_ref_deltas: [i8; 8],
    /// Bit `i` is set if entry `i` of `loop_filter_mode_deltas` is transmitted.
    pub update_mode_delta: u8,
    /// Strength differences for blocks with zero motion and other motion.
    pub loop_filter_mode_deltas: [i8; 2],
}

impl Default for LoopFilterParams {
    /// Returns a disabled filter with the default strength differences.
    fn default() -> Self {
        Self {
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_delta_update: false,
            update_ref_delta: 0,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            update_mode_delta: 0,
            loop_filter_mode_deltas: [0; 2],
        }
    }
}

/// Codes the loop filter of a frame that uses it. `previous` contains the strength differences to
/// start from.
pub(super) fn loop_filter_params<S: Syntax>(
    s: &mut S,
    filter: &mut LoopFilterParams,
    previous: &LoopFilterParams,
    color: &ColorConfig,
) -> Result<()> {
    fn deltas<S: Syntax>(
        s: &mut S,
        [update_name, name]: [&'static str; 2],
        update: &mut u8,
        values: &mut [i8],
        previous: &[i8],
    ) -> Result<()> {
        for (i, (value, previous)) in values.iter_mut().zip(previous).enumerate() {
            let mut is_coded = *update >> i & 1 != 0;
            s.flag(update_name, &mut is_coded)?;
            *update = *update & !(1 << i) | u8::from(is_coded) << i;
            if is_coded {
                s.i(name, 7, value)?;
            } else {
                *value = *previous;
            }
        }
        Ok(())
    }

    s.u("loop_filter_level", 6, &mut filter.loop_filter_level[0])?;
    s.u("loop_filter_level", 6, &mut filter.loop_filter_level[1])?;
    if !color.mono_chrome && filter.loop_filter_level[..2] != [0, 0] {
        s.u("loop_filter_level", 6, &mut filter.loop_filter_level[2])?;
        s.u("loop_filter_level", 6, &mut filter.loop_filter_level[3])?;
    } else {
        filter.loop_filter_level[2..].fill(0);
    }
    s.u(
        "loop_filter_sharpness",
        3,
        &mut filter.loop_filter_sharpness,
    )?;
    s.flag(
        "loop_filter_delta_enabled",
        &mut filter.loop_filter_delta_enabled,
    )?;
    if filter.loop_filter_delta_enabled {
        s.flag(
            "loop_filter_delta_update",
            &mut filter.loop_filter_delta_update,
        )?;
    } else {
        filter.loop_filter_delta_update = false;
    }
    if filter.loop_filter_delta_update {
        deltas(
            s,
            ["update_ref_delta", "loop_filter_ref_deltas"],
            &mut filter.update_ref_delta,
            &mut filter.loop_filter_ref_deltas,
            &previous.loop_filter_ref_deltas,
        )?;
        deltas(
            s,
            ["update_mode_delta", "loop_filter_mode_deltas"],
            &mut filter.update_mode_delta,
            &mut filter.loop_filter_mode_deltas,
            &previous.loop_filter_mode_deltas,
        )
    } else {
        (filter.update_ref_delta, filter.update_mode_delta) = (0, 0);
        filter.loop_filter_ref_deltas = previous.loop_filter_ref_deltas;
        filter.loop_filter_mode_deltas = previous.loop_filter_mode_deltas;
        Ok(())
    }
}

/// Constrained directional enhancement filter settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CdefParams {
    pub cdef_damping_minus_3: u8,
    /// Base-2 logarithm of the number of entries that blocks can choose from.
    pub cdef_bits: u8,
    /// The first `1 << cdef_bits` entries are used.
    pub strengths: [CdefStrength; 8],
}

/// Filter strengths as transmitted. A secondary strength of 3 stands for 4.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CdefStrength {
    pub cdef_y_pri_strength: u8,
    pub cdef_y_sec_strength: u8,
    pub cdef_uv_pri_strength: u8,
    pub cdef_uv_sec_strength: u8,
}

/// Codes the CDEF settings of a frame that uses it.
pub(super) fn cdef_params<S: Syntax>(
    s: &mut S,
    cdef: &mut CdefParams,
    color: &ColorConfig,
) -> Result<()> {
    s.u("cdef_damping_minus_3", 2, &mut cdef.cdef_damping_minus_3)?;
    s.u("cdef_bits", 2, &mut cdef.cdef_bits)?;
    let (used, unused) = cdef.strengths.split_at_mut(1 << cdef.cdef_bits);
    unused.fill(CdefStrength::default());
    for strength in used {
        s.u("cdef_y_pri_strength", 4, &mut strength.cdef_y_pri_strength)?;
        s.u("cdef_y_sec_strength", 2, &mut strength.cdef_y_sec_strength)?;
        if color.mono_chrome {
            (strength.cdef_uv_pri_strength, strength.cdef_uv_sec_strength) = (0, 0);
        } else {
            s.u(
                "cdef_uv_pri_strength",
                4,
                &mut strength.cdef_uv_pri_strength,
            )?;
            s.u(
                "cdef_uv_sec_strength",
                2,
                &mut strength.cdef_uv_sec_strength,
            )?;
        }
    }
    Ok(())
}

/// Loop restoration filter settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopRestorationParams {
    /// Filter of each plane as transmitted: 0 for none, 1 for switchable, 2 for Wiener, and 3 for
    /// self-guided.
    pub lr_type: [u8; 3],
    /// Units have a size of `64 << lr_unit_shift` luma samples.
    pub lr_unit_shift: u8,
    pub lr_uv_shift: bool,
}

/// Codes the loop restoration settings of a frame that uses it.
pub(super) fn lr_params<S: Syntax>(
    s: &mut S,
    restoration: &mut LoopRestorationParams,
    sequence: &SequenceHeader,
) -> Result<()> {
    let color = &sequence.color_config;
    let planes = if color.mono_chrome { 1 } else { 3 };
    let (coded, missing) = restoration.lr_type.split_at_mut(planes);
    missing.fill(0);
    for lr_type in coded {
        s.u("lr_type", 2, lr_type)?;
    }
    if restoration.lr_type == [0; 3] {
        *restoration = LoopRestorationParams::default();
        return Ok(());
    }
    let shift = &mut restoration.lr_unit_shift;
    if sequence.use_128x128_superblock {
        let mut is_larger = *shift > 1;
        s.flag("lr_unit_shift", &mut is_larger)?;
        *shift = 1 + u8::from(is_larger);
    } else {
        let mut is_shifted = *shift > 0;
        s.flag("lr_unit_shift", &mut is_shifted)?;
        let mut is_larger = *shift > 1;
        if is_shifted {
            s.flag("lr_unit_extra_shift", &mut is_larger)?;
        }
        *shift = u8::from(is_shifted) + u8::from(is_shifted && is_larger);
    }
    let uses_chroma = restoration.lr_type[1..] != [0, 0];
    if color.subsampling_x && color.subsampling_y && uses_chroma {
        s.flag("lr_uv_shift", &mut restoration.lr_uv_shift)
    } else {
        restoration.lr_uv_shift = false;
        Ok(())
    }
}

/// Kind of motion that a [`GlobalMotion`] describes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GlobalMotionType {
    /// No motion.
    #[default]
    Identity,
    /// Same motion for all blocks.
    Translation,
    /// Rotation, zoom, and translation.
    RotZoom,
    /// Any affine transform.
    Affine,
}

/// Motion of a whole frame relative to a reference frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalMotion {
    /// `GmType`.
    pub kind: GlobalMotionType,
    /// `gm_params`, with 16 fractional bits.
    pub params: [i32; 6],
}

impl Default for GlobalMotion {
    /// Returns no motion.
    fn default() -> Self {
        Self {
            kind: GlobalMotionType::Identity,
            params: [0, 0, 1 << 16, 0, 0, 1 << 16],
        }
    }
}

impl GlobalMotion {
    /// Returns whether blocks can be warped by this motion (`warpValid`, section 7.11.3.6).
    /// Otherwise they are moved without changing their shape.
    #[must_use]
    pub fn is_warp_valid(&self) -> bool {
        /// Divides by `1 << shift` and rounds to the nearest integer, away from zero.
        fn round(value: i64, shift: u32) -> i64 {
            let rounded = (value.abs() + (1 << shift >> 1)) >> shift;
            rounded * value.signum()
        }
        let [_, _, a, b, c, d] = self.params.map(i64::from);
        if a <= 0 {
            return false;
        }
        // Approximate division by `a` (section 7.11.3.7).
        let log2 = a.ilog2();
        let rest = a - (1 << log2);
        let index = if log2 > 8 {
            round(rest, log2 - 8)
        } else {
            rest << (8 - log2)
        };
        let divisor = 256 + index;
        let factor = ((1 << 22) + divisor / 2) / divisor; // `Div_Lut`
        let divide = |value: i64| {
            let product = i128::from(value) * i128::from(factor);
            let shift = log2 + 14;
            let rounded = (product.abs() + (1 << shift >> 1)) >> shift;
            rounded * product.signum()
        };

        let one = 1 << 16;
        let shear = |value: i128| {
            let value = value.clamp(-32_768, 32_767) as i64;
            (round(value, 6) << 6).abs()
        };
        let alpha = shear((a - one).into());
        let beta = shear(b.into());
        let gamma = shear(divide(c << 16));
        let delta = shear(i128::from(d) - divide(b * c) - i128::from(one));
        4 * alpha + 7 * beta < one && 4 * gamma + 4 * delta < one
    }
}

/// Codes the global motion of an inter frame relative to that of its primary reference frame.
pub(super) fn global_motion_params<S: Syntax>(
    s: &mut S,
    motions: &mut [GlobalMotion; 7],
    previous: &[GlobalMotion; 7],
    allow_high_precision_mv: bool,
) -> Result<()> {
    use GlobalMotionType::{Affine, Identity, RotZoom, Translation};
    for (motion, previous) in motions.iter_mut().zip(previous) {
        let mut is_global = motion.kind != Identity;
        s.flag("is_global", &mut is_global)?;
        if !is_global {
            *motion = GlobalMotion::default();
            continue;
        }
        let mut is_rot_zoom = motion.kind == RotZoom;
        s.flag("is_rot_zoom", &mut is_rot_zoom)?;
        motion.kind = if is_rot_zoom {
            RotZoom
        } else {
            let mut is_translation = motion.kind == Translation;
            s.flag("is_translation", &mut is_translation)?;
            if is_translation { Translation } else { Affine }
        };
        let kind = motion.kind;
        let params = &mut motion.params;
        let mut code = |i: usize, params: &mut [i32; 6]| {
            let (abs_bits, precision) = match (i, kind) {
                (2.., _) => (12, 15),
                (_, Translation) if allow_high_precision_mv => (9, 3),
                (_, Translation) => (8, 2),
                _ => (12, 6),
            };
            global_param(
                s,
                &mut params[i],
                previous.params[i],
                abs_bits,
                precision,
                i % 3 == 2,
            )
        };
        if kind == Translation {
            params[2..].copy_from_slice(&GlobalMotion::default().params[2..]);
        } else {
            code(2, params)?;
            code(3, params)?;
            if kind == Affine {
                code(4, params)?;
                code(5, params)?;
            } else {
                (params[4], params[5]) = (-params[3], params[2]);
            }
        }
        code(0, params)?;
        code(1, params)?;
    }
    Ok(())
}

/// Codes `value`, of which only `precision` fractional bits are transmitted. Values on the
/// diagonal of the transform are relative to one.
fn global_param<S: Syntax>(
    s: &mut S,
    value: &mut i32,
    previous: i32,
    abs_bits: u32,
    precision: u32,
    is_diagonal: bool,
) -> Result<()> {
    let shift = 16 - precision;
    let one = i32::from(is_diagonal) << precision;
    let max = 1 << abs_bits;
    // All codes are shifted to start at zero.
    let reference = (previous >> shift) - one + max;
    let code = (*value >> shift) - one + max;
    *value = (subexp_with_ref(s, 2 * max + 1, reference, code)? - max + one) << shift;
    Ok(())
}

/// Codes a value below `count` with fewer bits if it is close to `reference`
/// (`decode_unsigned_subexp_with_ref`).
fn subexp_with_ref<S: Syntax>(s: &mut S, count: i32, reference: i32, value: i32) -> Result<i32> {
    check("gm_params", value.into(), 0..=i64::from(count) - 1)?;
    // Mirrored if the reference is in the upper half.
    let is_mirrored = 2 * reference > count;
    let mirror = |x: i32| if is_mirrored { count - 1 - x } else { x };
    let (reference, value) = (mirror(reference), mirror(value));
    // Distances from the reference in the order 0, -1, 1, -2, 2 and so on, as long as both
    // directions are possible.
    let code = if value > 2 * reference {
        value
    } else if value >= reference {
        2 * (value - reference)
    } else {
        2 * (reference - value) - 1
    };
    let code = subexp(s, count as u32, code.into())? as i32;
    Ok(mirror(if code > 2 * reference {
        code
    } else if code % 2 != 0 {
        reference - (code + 1) / 2
    } else {
        reference + code / 2
    }))
}

/// Codes a value below `count` with fewer bits if it is small (`decode_subexp`).
fn subexp<S: Syntax>(s: &mut S, count: u32, value: i64) -> Result<u32> {
    let mut start = 0;
    let mut bits = 3;
    loop {
        let len = 1 << bits;
        let offset = value - i64::from(start);
        if count <= start + 3 * len {
            // Readers ignore the value, which can be out of range then.
            let offset = u32::try_from(offset).unwrap_or_default();
            return Ok(start + s.non_symmetric("subexp_final_bits", count - start, offset)?);
        }
        let mut has_more = offset >= i64::from(len);
        s.flag("subexp_more_bits", &mut has_more)?;
        if !has_more {
            return Ok(start + s.bits("subexp_bits", bits, offset)? as u32);
        }
        // The second range has the same length as the first.
        bits += u32::from(start > 0);
        start += len;
    }
}

/// Synthetic noise that is added to the output, but not to reference frames.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilmGrainParams {
    pub grain_seed: u16,
    /// Slot of the reference frame that everything except the seed is copied from, if
    /// `update_grain` is not set.
    pub film_grain_params_ref_idx: Option<u8>,
    /// Value and scaling of up to 14 points.
    pub points_y: Vec<[u8; 2]>,
    pub chroma_scaling_from_luma: bool,
    /// Value and scaling of up to 10 points.
    pub points_cb: Vec<[u8; 2]>,
    /// Value and scaling of up to 10 points.
    pub points_cr: Vec<[u8; 2]>,
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y_plus_128: Vec<u8>,
    pub ar_coeffs_cb_plus_128: Vec<u8>,
    pub ar_coeffs_cr_plus_128: Vec<u8>,
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

fn scaling_points<S: Syntax>(
    s: &mut S,
    [count_name, value_name, scaling_name]: [&'static str; 3],
    points: &mut Vec<[u8; 2]>,
    max: i64,
) -> Result<()> {
    let mut count = points.len() as i64;
    s.u(count_name, 4, &mut count)?;
    check(count_name, count, 0..=max)?;
    points.resize(count as usize, [0; 2]);
    let mut min = 0;
    for [value, scaling] in points {
        s.u(value_name, 8, value)?;
        check(value_name, (*value).into(), min..=255)?;
        min = i64::from(*value) + 1;
        s.u(scaling_name, 8, scaling)?;
    }
    Ok(())
}

/// Codes the film grain of a frame that can be shown.
///
/// `find_previous` returns the parameters of the reference frame in a slot. There is no film grain
/// if they are copied from a frame without it.
pub(super) fn film_grain_params<S: Syntax>(
    s: &mut S,
    params: &mut Option<FilmGrainParams>,
    color: &ColorConfig,
    is_inter_frame: bool,
    find_previous: impl Fn(u8) -> Result<Option<FilmGrainParams>>,
) -> Result<()> {
    let Some(grain) = s.option("apply_grain", params)? else {
        return Ok(());
    };
    s.u("grain_seed", 16, &mut grain.grain_seed)?;
    if is_inter_frame {
        let mut is_updated = grain.film_grain_params_ref_idx.is_none();
        s.flag("update_grain", &mut is_updated)?;
        if !is_updated {
            let mut index = grain.film_grain_params_ref_idx.unwrap_or_default();
            s.u("film_grain_params_ref_idx", 3, &mut index)?;
            let grain_seed = grain.grain_seed;
            *params = find_previous(index)?.map(|previous| FilmGrainParams {
                grain_seed,
                film_grain_params_ref_idx: Some(index),
                ..previous
            });
            return Ok(());
        }
    }
    grain.film_grain_params_ref_idx = None;
    scaling_points(
        s,
        ["num_y_points", "point_y_value", "point_y_scaling"],
        &mut grain.points_y,
        14,
    )?;
    if color.mono_chrome {
        grain.chroma_scaling_from_luma = false;
    } else {
        s.flag(
            "chroma_scaling_from_luma",
            &mut grain.chroma_scaling_from_luma,
        )?;
    }
    let is_420 = color.subsampling_x && color.subsampling_y;
    if color.mono_chrome || grain.chroma_scaling_from_luma || (is_420 && grain.points_y.is_empty())
    {
        grain.points_cb.clear();
        grain.points_cr.clear();
    } else {
        scaling_points(
            s,
            ["num_cb_points", "point_cb_value", "point_cb_scaling"],
            &mut grain.points_cb,
            10,
        )?;
        scaling_points(
            s,
            ["num_cr_points", "point_cr_value", "point_cr_scaling"],
            &mut grain.points_cr,
            10,
        )?;
        if is_420 && grain.points_cb.is_empty() != grain.points_cr.is_empty() {
            // Noise is added to both chroma planes or to none.
            return Err(Error::InvalidSyntax {
                element: "num_cr_points",
                value: grain.points_cr.len() as i64,
            });
        }
    }
    s.u("grain_scaling_minus_8", 2, &mut grain.grain_scaling_minus_8)?;
    s.u("ar_coeff_lag", 2, &mut grain.ar_coeff_lag)?;
    let lag = usize::from(grain.ar_coeff_lag);
    let luma_count = 2 * lag * (lag + 1);
    let has_luma = !grain.points_y.is_empty();
    let chroma_count = luma_count + usize::from(has_luma);
    let has_cb = grain.chroma_scaling_from_luma || !grain.points_cb.is_empty();
    let has_cr = grain.chroma_scaling_from_luma || !grain.points_cr.is_empty();
    for (name, coefficients, count, is_coded) in [
        (
            "ar_coeffs_y_plus_128",
            &mut grain.ar_coeffs_y_plus_128,
            luma_count,
            has_luma,
        ),
        (
            "ar_coeffs_cb_plus_128",
            &mut grain.ar_coeffs_cb_plus_128,
            chroma_count,
            has_cb,
        ),
        (
            "ar_coeffs_cr_plus_128",
            &mut grain.ar_coeffs_cr_plus_128,
            chroma_count,
            has_cr,
        ),
    ] {
        coefficients.resize(if is_coded { count } else { 0 }, 128);
        for coefficient in coefficients {
            s.u(name, 8, coefficient)?;
        }
    }
    s.u(
        "ar_coeff_shift_minus_6",
        2,
        &mut grain.ar_coeff_shift_minus_6,
    )?;
    s.u("grain_scale_shift", 2, &mut grain.grain_scale_shift)?;
    if grain.points_cb.is_empty() {
        (grain.cb_mult, grain.cb_luma_mult, grain.cb_offset) = (0, 0, 0);
    } else {
        s.u("cb_mult", 8, &mut grain.cb_mult)?;
        s.u("cb_luma_mult", 8, &mut grain.cb_luma_mult)?;
        s.u("cb_offset", 9, &mut grain.cb_offset)?;
    }
    if grain.points_cr.is_empty() {
        (grain.cr_mult, grain.cr_luma_mult, grain.cr_offset) = (0, 0, 0);
    } else {
        s.u("cr_mult", 8, &mut grain.cr_mult)?;
        s.u("cr_luma_mult", 8, &mut grain.cr_luma_mult)?;
        s.u("cr_offset", 9, &mut grain.cr_offset)?;
    }
    s.flag("overlap_flag", &mut grain.overlap_flag)?;
    s.flag(
        "clip_to_restricted_range",
        &mut grain.clip_to_restricted_range,
    )
}

impl FrameHeader {
    /// Returns whether all blocks are coded without loss (`CodedLossless`).
    #[must_use]
    pub fn coded_lossless(&self) -> bool {
        let q = &self.quantization_params;
        let deltas = [
            q.delta_q_y_dc,
            q.delta_q_u_dc,
            q.delta_q_u_ac,
            q.delta_q_v_dc,
            q.delta_q_v_ac,
        ];
        let base = i16::from(q.base_q_idx);
        let is_lossless = |segment: &[Option<i16>; 8]| base + segment[0].unwrap_or(0) <= 0;
        deltas == [0; 5] && self.segmentation_params.features.iter().all(is_lossless)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::syntax::{BitReader, BitWriter};

    #[test]
    fn strong_warps_are_invalid() {
        let is_valid = |a, b, c, d| {
            let motion = GlobalMotion {
                kind: GlobalMotionType::Affine,
                params: [0, 0, a, b, c, d],
            };
            motion.is_warp_valid()
        };
        const ONE: i32 = 1 << 16;
        assert!(is_valid(ONE, 0, 0, ONE));
        // The limit is a zoom by a quarter, or a seventh of a pixel per row.
        assert!(is_valid(ONE + ONE / 4 - 64, 0, 0, ONE));
        assert!(!is_valid(ONE + ONE / 4, 0, 0, ONE));
        assert!(is_valid(ONE, ONE / 7 - 64, 0, ONE));
        assert!(!is_valid(ONE, ONE / 7 + 64, 0, ONE));
        assert!(!is_valid(ONE, 0, ONE / 4, ONE));
        assert!(!is_valid(ONE, 0, 0, ONE - ONE / 4));
        assert!(!is_valid(0, 0, 0, ONE));
        assert!(!is_valid(i32::MIN, i32::MIN, i32::MIN, i32::MIN));
        assert!(!is_valid(1, i32::MAX, i32::MAX, i32::MAX));
    }

    #[test]
    fn values_near_a_reference_round_trip() {
        const COUNT: i32 = 2 * 256 + 1;
        for reference in [0, 1, 7, 255, 256, 257, 300, COUNT - 1] {
            let mut writer = BitWriter::new();
            for value in 0..COUNT {
                assert_eq!(
                    subexp_with_ref(&mut writer, COUNT, reference, value),
                    Ok(value)
                );
            }
            let bytes = writer.into_bytes();
            let mut reader = BitReader::new(&bytes);
            for value in 0..COUNT {
                assert_eq!(subexp_with_ref(&mut reader, COUNT, reference, 0), Ok(value));
            }
        }
        assert!(subexp_with_ref(&mut BitWriter::new(), COUNT, 5, COUNT).is_err());
        assert!(subexp_with_ref(&mut BitWriter::new(), COUNT, 5, -1).is_err());
    }

    #[test]
    fn uniform_tiles_cover_the_frame() {
        assert_eq!(uniform_sizes(30, 2), [8, 8, 8, 6]);
        assert_eq!(uniform_sizes(17, 0), [17]);
        // Fewer tiles than requested.
        assert_eq!(uniform_sizes(9, 3), [2, 2, 2, 2, 1]);
    }
}

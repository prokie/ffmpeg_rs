//! HEVC slice segment headers (section 7.3.6).

use std::sync::Arc;

use crate::bitstream::SliceKind;
use crate::bitstream::nal::PackedSliceHeader;
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, ceil_log2, check};
use crate::error::{Error, Result};

use super::params::{MAX_PPS_ID, Pps, Sps};
use super::rps::{ShortTermRefPicSet, short_term_ref_pic_set};
use super::{NalType, Parser};

/// Slice segment header.
///
/// The fields after `slice_segment_address` and before `entry_point_offset_minus1` are not
/// transmitted for dependent slice segments. The parser copies them from the slice segment that
/// they depend on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SliceHeader {
    /// From the NAL unit header.
    pub nal_type: NalType,
    /// From the NAL unit header. Temporal sub-layer of the picture.
    pub temporal_id: u8,
    pub first_slice_segment_in_pic_flag: bool,
    /// Only for IRAP pictures.
    pub no_output_of_prior_pics_flag: bool,
    pub slice_pic_parameter_set_id: u8,
    pub dependent_slice_segment_flag: bool,
    /// First coding tree block of the slice segment.
    pub slice_segment_address: u32,
    /// See [`SliceHeader::kind`].
    pub slice_type: u8,
    pub pic_output_flag: bool,
    pub colour_plane_id: u8,
    pub slice_pic_order_cnt_lsb: u16,
    /// Index in [`Sps::short_term_ref_pic_sets`] if `short_term_ref_pic_set_sps_flag` is set.
    pub short_term_ref_pic_set_idx: Option<u8>,
    /// Short-term reference pictures. Ignored when writing if `short_term_ref_pic_set_idx` is
    /// present.
    pub short_term_ref_pic_set: ShortTermRefPicSet,
    /// Long-term reference pictures. Those with an index in the SPS come first.
    pub long_term_ref_pics: Vec<SliceLongTermRef>,
    pub slice_temporal_mvp_enabled_flag: bool,
    pub slice_sao_luma_flag: bool,
    pub slice_sao_chroma_flag: bool,
    pub num_ref_idx_active_override_flag: bool,
    /// `num_ref_idx_l0_active_minus1` and `num_ref_idx_l1_active_minus1`.
    pub num_ref_idx_active_minus1: [u8; 2],
    /// `list_entry_l0` and `list_entry_l1`, present if `ref_pic_list_modification_flag_l0` or
    /// `ref_pic_list_modification_flag_l1` is set.
    pub list_entry: [Option<Vec<u8>>; 2],
    pub mvd_l1_zero_flag: bool,
    pub cabac_init_flag: bool,
    pub collocated_from_l0_flag: bool,
    pub collocated_ref_idx: u8,
    pub pred_weight_table: Option<PredWeightTable>,
    pub five_minus_max_num_merge_cand: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub cu_chroma_qp_offset_enabled_flag: bool,
    pub deblocking_filter_override_flag: bool,
    pub slice_deblocking_filter_disabled_flag: bool,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub slice_loop_filter_across_slices_enabled_flag: bool,
    pub offset_len_minus1: u8,
    /// Sizes of the independently decodable parts of the slice data, except the last.
    pub entry_point_offset_minus1: Vec<u32>,
    pub slice_segment_header_extension: Vec<u8>,
}

/// Long-term reference picture of a slice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SliceLongTermRef {
    /// Index in [`Sps::long_term_ref_pics`], for the first `num_long_term_sps` entries.
    pub lt_idx_sps: Option<u8>,
    /// Low bits of the picture order count.
    pub poc_lsb_lt: u16,
    /// Whether this picture is predicted from it, instead of only later ones.
    pub used_by_curr_pic_lt_flag: bool,
    /// Present if `delta_poc_msb_present_flag` is set. Relative to the entry before.
    pub delta_poc_msb_cycle_lt: Option<u32>,
}

/// Explicit weighted prediction parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    /// Weights for each entry of reference picture lists 0 and 1.
    pub weights: [Vec<PredWeight>; 2],
}

/// Weights for one reference picture. Absent weights are 1 and absent offsets are 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PredWeight {
    /// Present if the `luma_weight` flag is set.
    pub luma: Option<LumaWeight>,
    /// Cb and Cr weights. Present if the `chroma_weight` flag is set.
    pub chroma: Option<[ChromaWeight; 2]>,
}

/// Factor and offset for luma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LumaWeight {
    pub delta_luma_weight: i8,
    pub luma_offset: i16,
}

/// Factor and offset for chroma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChromaWeight {
    pub delta_chroma_weight: i8,
    pub delta_chroma_offset: i32,
}

impl SliceHeader {
    /// Returns the prediction type.
    #[must_use]
    pub fn kind(&self) -> SliceKind {
        match self.slice_type {
            0 => SliceKind::B,
            1 => SliceKind::P,
            _ => SliceKind::I,
        }
    }

    /// Returns the number of entries of reference picture lists 0 and 1.
    #[must_use]
    pub fn num_ref_idx_active(&self) -> [usize; 2] {
        let [l0, l1] = self.num_ref_idx_active_minus1.map(|n| usize::from(n) + 1);
        match self.kind() {
            SliceKind::P => [l0, 0],
            SliceKind::B => [l0, l1],
            SliceKind::I => [0, 0],
        }
    }

    /// Returns `NumPicTotalCurr`, the number of pictures that this one is predicted from.
    pub(super) fn num_current_refs(&self) -> usize {
        let short_term = self.short_term_ref_pic_set.iter();
        let long_term = self.long_term_ref_pics.iter();
        short_term.filter(|r| r.used_by_curr_pic).count()
            + long_term.filter(|r| r.used_by_curr_pic_lt_flag).count()
    }

    /// Writes the header of a slice segment that uses `sps` and `pps`. It ends at a byte boundary.
    pub fn write(&self, sps: &Sps, pps: &Pps) -> Result<PackedSliceHeader> {
        let mut writer = BitWriter::new();
        self.nal_type.write_header(&mut writer, self.temporal_id)?;
        let mut header = self.clone();
        slice_start(&mut writer, &mut header)?;
        slice_address(&mut writer, &mut header, sps, pps)?;
        slice_rest(&mut writer, &mut header, sps, pps)?;
        writer.trailing_bits();
        Ok(PackedSliceHeader::new(writer))
    }

    /// Parses the header after the NAL unit header, up to the slice data.
    ///
    /// Returns it with the parameter sets from `parser` that it refers to, and the size of the
    /// short-term reference picture set in bits.
    pub(super) fn parse(
        reader: &mut BitReader<'_>,
        nal_type: NalType,
        temporal_id: u8,
        parser: &Parser,
    ) -> Result<(Self, Arc<Sps>, Arc<Pps>, usize)> {
        let mut header = Self {
            nal_type,
            temporal_id,
            ..Self::default()
        };
        slice_start(reader, &mut header)?;
        let pps = parser.find_pps(header.slice_pic_parameter_set_id)?;
        let sps = parser.find_sps(pps.pps_seq_parameter_set_id)?;
        slice_address(reader, &mut header, sps, pps)?;
        if header.dependent_slice_segment_flag {
            let previous = parser.previous_slice.as_ref();
            header = Self {
                first_slice_segment_in_pic_flag: header.first_slice_segment_in_pic_flag,
                no_output_of_prior_pics_flag: header.no_output_of_prior_pics_flag,
                slice_pic_parameter_set_id: header.slice_pic_parameter_set_id,
                dependent_slice_segment_flag: true,
                slice_segment_address: header.slice_segment_address,
                entry_point_offset_minus1: Vec::new(),
                slice_segment_header_extension: Vec::new(),
                ..previous.ok_or(Error::MissingReference)?.clone()
            };
        }
        let short_term_bits = slice_rest(reader, &mut header, sps, pps)?;
        reader.fixed("alignment_bit_equal_to_one", 1, 1)?;
        let padding = reader.position().wrapping_neg() % 8;
        reader.reserved("alignment_bit_equal_to_zero", padding as u32)?;
        Ok((header, Arc::clone(sps), Arc::clone(pps), short_term_bits))
    }
}

/// Codes the elements that don't depend on parameter sets.
fn slice_start<S: Syntax>(s: &mut S, h: &mut SliceHeader) -> Result<()> {
    s.flag(
        "first_slice_segment_in_pic_flag",
        &mut h.first_slice_segment_in_pic_flag,
    )?;
    if h.nal_type.is_irap() {
        s.flag(
            "no_output_of_prior_pics_flag",
            &mut h.no_output_of_prior_pics_flag,
        )?;
    }
    s.ue(
        "slice_pic_parameter_set_id",
        &mut h.slice_pic_parameter_set_id,
        MAX_PPS_ID,
    )
}

fn slice_address<S: Syntax>(s: &mut S, h: &mut SliceHeader, sps: &Sps, pps: &Pps) -> Result<()> {
    if h.first_slice_segment_in_pic_flag {
        h.slice_segment_address = 0;
        h.dependent_slice_segment_flag = false;
        return Ok(());
    }
    if pps.dependent_slice_segments_enabled_flag {
        s.flag(
            "dependent_slice_segment_flag",
            &mut h.dependent_slice_segment_flag,
        )?;
    }
    let (width, height) = sps.size_in_ctbs();
    let count = width * height;
    s.u(
        "slice_segment_address",
        ceil_log2(count),
        &mut h.slice_segment_address,
    )?;
    check(
        "slice_segment_address",
        h.slice_segment_address.into(),
        1..=i64::from(count) - 1,
    )
}

/// Codes everything after the address. Returns the size of the short-term reference picture set in
/// bits.
fn slice_rest<S: Syntax>(s: &mut S, h: &mut SliceHeader, sps: &Sps, pps: &Pps) -> Result<usize> {
    let mut short_term_bits = 0;
    if !h.dependent_slice_segment_flag {
        for _ in 0..pps.num_extra_slice_header_bits {
            s.reserved("slice_reserved_flag", 1)?;
        }
        s.ue("slice_type", &mut h.slice_type, 2)?;
        h.pic_output_flag |= !pps.output_flag_present_flag;
        if pps.output_flag_present_flag {
            s.flag("pic_output_flag", &mut h.pic_output_flag)?;
        }
        if sps.separate_colour_plane_flag {
            s.u("colour_plane_id", 2, &mut h.colour_plane_id)?;
        }
        if !h.nal_type.is_idr() {
            short_term_bits = reference_picture_sets(s, h, sps)?;
        }
        if sps.sample_adaptive_offset_enabled_flag {
            s.flag("slice_sao_luma_flag", &mut h.slice_sao_luma_flag)?;
            if sps.chroma_array_type() != 0 {
                s.flag("slice_sao_chroma_flag", &mut h.slice_sao_chroma_flag)?;
            }
        }
        if h.kind() != SliceKind::I {
            inter_prediction(s, h, sps, pps)?;
        }
        quantization_and_filters(s, h, pps)?;
    }
    if pps.tiles.is_some() || pps.entropy_coding_sync_enabled_flag {
        let mut count = h.entry_point_offset_minus1.len() as u32;
        s.ue(
            "num_entry_point_offsets",
            &mut count,
            max_entry_points(sps, pps),
        )?;
        if count > 0 {
            s.ue("offset_len_minus1", &mut h.offset_len_minus1, 31)?;
            let bits = u32::from(h.offset_len_minus1) + 1;
            h.entry_point_offset_minus1.resize(count as usize, 0);
            for offset in &mut h.entry_point_offset_minus1 {
                s.u("entry_point_offset_minus1", bits, offset)?;
            }
        }
    }
    if pps.slice_segment_header_extension_present_flag {
        let mut len = h.slice_segment_header_extension.len() as u32;
        s.ue("slice_segment_header_extension_length", &mut len, 256)?;
        h.slice_segment_header_extension.resize(len as usize, 0);
        for byte in &mut h.slice_segment_header_extension {
            s.u("slice_segment_header_extension_data_byte", 8, byte)?;
        }
    }
    Ok(short_term_bits)
}

/// Returns the highest valid `num_entry_point_offsets`.
fn max_entry_points(sps: &Sps, pps: &Pps) -> u32 {
    let (_, ctb_rows) = sps.size_in_ctbs();
    let (columns, rows) = pps.tiles.as_ref().map_or((1, 1), |tiles| {
        (
            u32::from(tiles.num_tile_columns_minus1) + 1,
            u32::from(tiles.num_tile_rows_minus1) + 1,
        )
    });
    let rows = if pps.entropy_coding_sync_enabled_flag {
        ctb_rows
    } else {
        rows
    };
    columns * rows - 1
}

/// Codes the picture order count and the reference pictures. Returns the size of the short-term
/// reference picture set in bits.
fn reference_picture_sets<S: Syntax>(s: &mut S, h: &mut SliceHeader, sps: &Sps) -> Result<usize> {
    let lsb_bits = u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
    s.u(
        "slice_pic_order_cnt_lsb",
        lsb_bits,
        &mut h.slice_pic_order_cnt_lsb,
    )?;
    let sets = &sps.short_term_ref_pic_sets;
    let mut short_term_bits = 0;
    if s.option(
        "short_term_ref_pic_set_sps_flag",
        &mut h.short_term_ref_pic_set_idx,
    )?
    .is_none()
    {
        let start = s.position();
        short_term_ref_pic_set(s, &mut h.short_term_ref_pic_set, sets, true)?;
        short_term_bits = s.position() - start;
    } else if let Some(idx) = &mut h.short_term_ref_pic_set_idx {
        if sets.len() > 1 {
            let bits = ceil_log2(sets.len() as u32);
            s.u("short_term_ref_pic_set_idx", bits, idx)?;
        }
        let set = sets.get(usize::from(*idx)).ok_or(Error::InvalidSyntax {
            element: "short_term_ref_pic_set_idx",
            value: (*idx).into(),
        })?;
        h.short_term_ref_pic_set = set.clone();
    }
    if sps.long_term_ref_pics_present_flag {
        long_term_ref_pics(s, &mut h.long_term_ref_pics, sps, lsb_bits)?;
    }
    if sps.sps_temporal_mvp_enabled_flag {
        s.flag(
            "slice_temporal_mvp_enabled_flag",
            &mut h.slice_temporal_mvp_enabled_flag,
        )?;
    }
    Ok(short_term_bits)
}

fn long_term_ref_pics<S: Syntax>(
    s: &mut S,
    references: &mut Vec<SliceLongTermRef>,
    sps: &Sps,
    lsb_bits: u32,
) -> Result<()> {
    let sps_count = sps.long_term_ref_pics.len() as u32;
    let mut num_sps = references.iter().filter(|r| r.lt_idx_sps.is_some()).count() as u32;
    let mut num_pics = references.len() as u32 - num_sps;
    if sps_count > 0 {
        s.ue("num_long_term_sps", &mut num_sps, sps_count.min(16))?;
    }
    s.ue("num_long_term_pics", &mut num_pics, 16)?;
    references.resize((num_sps + num_pics) as usize, SliceLongTermRef::default());
    for (i, reference) in references.iter_mut().enumerate() {
        if i < num_sps as usize {
            let idx = reference.lt_idx_sps.get_or_insert_default();
            if sps_count > 1 {
                s.u("lt_idx_sps", ceil_log2(sps_count), idx)?;
            }
            let entry = sps.long_term_ref_pics.get(usize::from(*idx));
            let entry = entry.ok_or(Error::InvalidSyntax {
                element: "lt_idx_sps",
                value: (*idx).into(),
            })?;
            reference.poc_lsb_lt = entry.lt_ref_pic_poc_lsb_sps;
            reference.used_by_curr_pic_lt_flag = entry.used_by_curr_pic_lt_sps_flag;
        } else {
            s.u("poc_lsb_lt", lsb_bits, &mut reference.poc_lsb_lt)?;
            s.flag(
                "used_by_curr_pic_lt_flag",
                &mut reference.used_by_curr_pic_lt_flag,
            )?;
        }
        if let Some(cycle) = s.option(
            "delta_poc_msb_present_flag",
            &mut reference.delta_poc_msb_cycle_lt,
        )? {
            s.ue("delta_poc_msb_cycle_lt", cycle, 1 << 28)?;
        }
    }
    Ok(())
}

/// Codes the reference picture lists and prediction parameters of P and B slices.
fn inter_prediction<S: Syntax>(s: &mut S, h: &mut SliceHeader, sps: &Sps, pps: &Pps) -> Result<()> {
    let is_b = h.kind() == SliceKind::B;
    s.flag(
        "num_ref_idx_active_override_flag",
        &mut h.num_ref_idx_active_override_flag,
    )?;
    if h.num_ref_idx_active_override_flag {
        let [l0, l1] = &mut h.num_ref_idx_active_minus1;
        s.ue("num_ref_idx_l0_active_minus1", l0, 14)?;
        if is_b {
            s.ue("num_ref_idx_l1_active_minus1", l1, 14)?;
        }
    } else {
        h.num_ref_idx_active_minus1 = pps.num_ref_idx_default_active_minus1;
    }

    let counts = h.num_ref_idx_active();
    let num_current_refs = h.num_current_refs() as u32;
    if pps.lists_modification_present_flag && num_current_refs > 1 {
        let names = [
            ("ref_pic_list_modification_flag_l0", "list_entry_l0"),
            ("ref_pic_list_modification_flag_l1", "list_entry_l1"),
        ];
        for ((entries, count), (flag, name)) in h.list_entry.iter_mut().zip(counts).zip(names) {
            if count == 0 {
                continue;
            }
            if let Some(entries) = s.option(flag, entries)? {
                entries.resize(count, 0);
                for entry in entries {
                    s.u(name, ceil_log2(num_current_refs), entry)?;
                    check(name, (*entry).into(), 0..=i64::from(num_current_refs) - 1)?;
                }
            }
        }
    }
    if is_b {
        s.flag("mvd_l1_zero_flag", &mut h.mvd_l1_zero_flag)?;
    }
    if pps.cabac_init_present_flag {
        s.flag("cabac_init_flag", &mut h.cabac_init_flag)?;
    }
    if h.slice_temporal_mvp_enabled_flag {
        if is_b {
            s.flag("collocated_from_l0_flag", &mut h.collocated_from_l0_flag)?;
        } else {
            h.collocated_from_l0_flag = true;
        }
        let list = usize::from(!h.collocated_from_l0_flag);
        let max = h.num_ref_idx_active_minus1[list];
        if max > 0 {
            s.ue("collocated_ref_idx", &mut h.collocated_ref_idx, max.into())?;
        }
    }
    if (pps.weighted_pred_flag && !is_b) || (pps.weighted_bipred_flag && is_b) {
        let table = h.pred_weight_table.get_or_insert_default();
        pred_weight_table(s, table, counts, sps)?;
    }
    s.ue(
        "five_minus_max_num_merge_cand",
        &mut h.five_minus_max_num_merge_cand,
        4,
    )
}

fn pred_weight_table<S: Syntax>(
    s: &mut S,
    table: &mut PredWeightTable,
    counts: [usize; 2],
    sps: &Sps,
) -> Result<()> {
    let has_chroma = sps.chroma_array_type() != 0;
    s.ue(
        "luma_log2_weight_denom",
        &mut table.luma_log2_weight_denom,
        7,
    )?;
    if has_chroma {
        s.se(
            "delta_chroma_log2_weight_denom",
            &mut table.delta_chroma_log2_weight_denom,
            -7..=7,
        )?;
        let denom = i64::from(table.luma_log2_weight_denom)
            + i64::from(table.delta_chroma_log2_weight_denom);
        check("ChromaLog2WeightDenom", denom, 0..=7)?;
    }
    let is_high_precision = sps
        .range_extension
        .is_some_and(|e| e.high_precision_offsets_enabled_flag);
    let half_range = |bit_depth_minus8: u8| {
        if is_high_precision {
            1 << (bit_depth_minus8 + 7)
        } else {
            1 << 7
        }
    };
    let luma_range: i32 = half_range(sps.bit_depth_luma_minus8);
    let chroma_range: i32 = 4 * half_range(sps.bit_depth_chroma_minus8);
    let names = [
        [
            "luma_weight_l0_flag",
            "chroma_weight_l0_flag",
            "delta_luma_weight_l0",
            "luma_offset_l0",
            "delta_chroma_weight_l0",
            "delta_chroma_offset_l0",
        ],
        [
            "luma_weight_l1_flag",
            "chroma_weight_l1_flag",
            "delta_luma_weight_l1",
            "luma_offset_l1",
            "delta_chroma_weight_l1",
            "delta_chroma_offset_l1",
        ],
    ];
    for ((list, count), names) in table.weights.iter_mut().zip(counts).zip(names) {
        list.resize(count, PredWeight::default());
        for entry in &mut *list {
            s.option(names[0], &mut entry.luma)?;
        }
        if has_chroma {
            for entry in &mut *list {
                s.option(names[1], &mut entry.chroma)?;
            }
        }
        for entry in list {
            if let Some(luma) = &mut entry.luma {
                s.se(names[2], &mut luma.delta_luma_weight, -128..=127)?;
                let range = -luma_range..=luma_range - 1;
                s.se(names[3], &mut luma.luma_offset, range)?;
            }
            for plane in entry.chroma.iter_mut().flatten() {
                s.se(names[4], &mut plane.delta_chroma_weight, -128..=127)?;
                let range = -chroma_range..=chroma_range - 1;
                s.se(names[5], &mut plane.delta_chroma_offset, range)?;
            }
        }
    }
    Ok(())
}

fn quantization_and_filters<S: Syntax>(s: &mut S, h: &mut SliceHeader, pps: &Pps) -> Result<()> {
    s.se("slice_qp_delta", &mut h.slice_qp_delta, -99..=99)?;
    if pps.pps_slice_chroma_qp_offsets_present_flag {
        s.se("slice_cb_qp_offset", &mut h.slice_cb_qp_offset, -12..=12)?;
        s.se("slice_cr_qp_offset", &mut h.slice_cr_qp_offset, -12..=12)?;
    }
    let has_offset_list = pps
        .range_extension
        .as_ref()
        .is_some_and(|e| e.chroma_qp_offset_list.is_some());
    if has_offset_list {
        s.flag(
            "cu_chroma_qp_offset_enabled_flag",
            &mut h.cu_chroma_qp_offset_enabled_flag,
        )?;
    }
    let deblocking = pps.deblocking_filter_control.unwrap_or_default();
    if deblocking.deblocking_filter_override_enabled_flag {
        s.flag(
            "deblocking_filter_override_flag",
            &mut h.deblocking_filter_override_flag,
        )?;
    }
    if h.deblocking_filter_override_flag {
        s.flag(
            "slice_deblocking_filter_disabled_flag",
            &mut h.slice_deblocking_filter_disabled_flag,
        )?;
        if !h.slice_deblocking_filter_disabled_flag {
            s.se(
                "slice_beta_offset_div2",
                &mut h.slice_beta_offset_div2,
                -6..=6,
            )?;
            s.se("slice_tc_offset_div2", &mut h.slice_tc_offset_div2, -6..=6)?;
        }
    } else {
        h.slice_deblocking_filter_disabled_flag = deblocking.pps_deblocking_filter_disabled_flag;
        h.slice_beta_offset_div2 = deblocking.pps_beta_offset_div2;
        h.slice_tc_offset_div2 = deblocking.pps_tc_offset_div2;
    }
    let is_filtered = h.slice_sao_luma_flag
        || h.slice_sao_chroma_flag
        || !h.slice_deblocking_filter_disabled_flag;
    if pps.pps_loop_filter_across_slices_enabled_flag && is_filtered {
        s.flag(
            "slice_loop_filter_across_slices_enabled_flag",
            &mut h.slice_loop_filter_across_slices_enabled_flag,
        )?;
    } else {
        h.slice_loop_filter_across_slices_enabled_flag =
            pps.pps_loop_filter_across_slices_enabled_flag;
    }
    Ok(())
}

//! H.264 slice headers (section 7.3.3).

use std::sync::Arc;

use crate::bitstream::SliceKind;
use crate::bitstream::nal::PackedSliceHeader;
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, check};
use crate::error::{Error, Result};

use super::params::{Pps, Sps};
use super::{NalType, Parser};

/// Most entries that a reference picture list can have.
const MAX_REFS: usize = 32;

/// Most reference list modifications or memory management operations in a valid header.
const MAX_OPERATIONS: usize = 2 * MAX_REFS + 2;

/// Slice header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SliceHeader {
    /// From the NAL unit header. Zero if the picture is not used for reference.
    pub nal_ref_idc: u8,
    /// From the NAL unit header. Whether this is an IDR picture (`IdrPicFlag`).
    pub idr_pic_flag: bool,
    pub first_mb_in_slice: u32,
    /// See [`SliceHeader::kind`]. Values from 5 mean that all slices of the picture have the same
    /// type.
    pub slice_type: u8,
    pub pic_parameter_set_id: u8,
    pub colour_plane_id: u8,
    pub frame_num: u16,
    pub field_pic_flag: bool,
    pub bottom_field_flag: bool,
    pub idr_pic_id: u16,
    pub pic_order_cnt_lsb: u16,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u8,
    pub direct_spatial_mv_pred_flag: bool,
    pub num_ref_idx_active_override_flag: bool,
    /// `num_ref_idx_l0_active_minus1` and `num_ref_idx_l1_active_minus1`.
    pub num_ref_idx_active_minus1: [u8; 2],
    /// Changes to the initial reference picture lists 0 and 1.
    pub ref_pic_list_modification: [Vec<RefPicListModification>; 2],
    pub pred_weight_table: Option<PredWeightTable>,
    /// Only for IDR pictures.
    pub no_output_of_prior_pics_flag: bool,
    /// Only for IDR pictures.
    pub long_term_reference_flag: bool,
    /// Present if `adaptive_ref_pic_marking_mode_flag` is set. Otherwise the oldest short-term
    /// reference makes room for this picture.
    pub memory_management: Option<Vec<MemoryManagement>>,
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
}

/// Moves one picture to the next position of a reference picture list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefPicListModification {
    /// How the picture is identified (0 to 2).
    pub modification_of_pic_nums_idc: u8,
    /// `abs_diff_pic_num_minus1` (0 and 1) or `long_term_pic_num` (2).
    pub value: u32,
}

/// One operation on the reference pictures. Fields that `memory_management_control_operation`
/// does not use are zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryManagement {
    /// 1 to 6.
    pub memory_management_control_operation: u8,
    /// For operations 1 and 3.
    pub difference_of_pic_nums_minus1: u32,
    /// For operation 2.
    pub long_term_pic_num: u32,
    /// For operations 3 and 6.
    pub long_term_frame_idx: u8,
    /// For operation 4.
    pub max_long_term_frame_idx_plus1: u8,
}

/// Explicit weighted prediction parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    /// Weights for each entry of reference picture lists 0 and 1.
    pub weights: [Vec<PredWeight>; 2],
}

/// Weights for one reference picture. Absent weights are 1 and absent offsets are 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PredWeight {
    /// Present if the `luma_weight` flag is set.
    pub luma: Option<WeightAndOffset>,
    /// Cb and Cr weights. Present if the `chroma_weight` flag is set.
    pub chroma: Option<[WeightAndOffset; 2]>,
}

/// Factor and offset for the samples of a reference picture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightAndOffset {
    pub weight: i8,
    pub offset: i8,
}

impl SliceHeader {
    /// Returns the prediction type.
    #[must_use]
    pub fn kind(&self) -> SliceKind {
        match self.slice_type % 5 {
            0 => SliceKind::P,
            1 => SliceKind::B,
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

    /// Returns whether this slice belongs to another picture than `previous`, the slice before it
    /// (section 7.4.1.2.4).
    #[must_use]
    pub fn starts_new_picture(&self, previous: &Self) -> bool {
        self.frame_num != previous.frame_num
            || self.pic_parameter_set_id != previous.pic_parameter_set_id
            || self.field_pic_flag != previous.field_pic_flag
            || self.bottom_field_flag != previous.bottom_field_flag
            || (self.nal_ref_idc == 0) != (previous.nal_ref_idc == 0)
            || self.idr_pic_flag != previous.idr_pic_flag
            || self.idr_pic_id != previous.idr_pic_id
            || self.pic_order_cnt_lsb != previous.pic_order_cnt_lsb
            || self.delta_pic_order_cnt_bottom != previous.delta_pic_order_cnt_bottom
            || self.delta_pic_order_cnt != previous.delta_pic_order_cnt
    }

    /// Writes the header of a slice that uses `sps` and `pps`.
    pub fn write(&self, sps: &Sps, pps: &Pps) -> Result<PackedSliceHeader> {
        let mut writer = BitWriter::new();
        let nal_type = if self.idr_pic_flag {
            NalType::IDR_SLICE
        } else {
            NalType::SLICE
        };
        writer.fixed("forbidden_zero_bit", 1, 0)?;
        writer.u("nal_ref_idc", 2, &mut { self.nal_ref_idc })?;
        writer.u("nal_unit_type", 5, &mut { nal_type.0 })?;
        let mut header = self.clone();
        slice_start(&mut writer, &mut header)?;
        slice_rest(&mut writer, &mut header, sps, pps)?;
        Ok(PackedSliceHeader::new(writer))
    }

    /// Parses the header after the NAL unit header. Returns it with the parameter sets from
    /// `parser` that it refers to.
    pub(super) fn parse(
        reader: &mut BitReader<'_>,
        nal_ref_idc: u8,
        idr_pic_flag: bool,
        parser: &Parser,
    ) -> Result<(Self, Arc<Sps>, Arc<Pps>)> {
        let mut header = Self {
            nal_ref_idc,
            idr_pic_flag,
            ..Self::default()
        };
        slice_start(reader, &mut header)?;
        let pps = parser.find_pps(header.pic_parameter_set_id)?;
        let sps = parser.find_sps(pps.seq_parameter_set_id)?;
        slice_rest(reader, &mut header, sps, pps)?;
        Ok((header, Arc::clone(sps), Arc::clone(pps)))
    }
}

/// Codes the elements that don't depend on parameter sets.
fn slice_start<S: Syntax>(s: &mut S, h: &mut SliceHeader) -> Result<()> {
    s.ue("first_mb_in_slice", &mut h.first_mb_in_slice, 1 << 20)?;
    s.ue("slice_type", &mut h.slice_type, 9)?;
    if h.slice_type % 5 > 2 {
        return Err(Error::Unsupported("H.264 SP and SI slices"));
    }
    s.ue("pic_parameter_set_id", &mut h.pic_parameter_set_id, 255)
}

fn slice_rest<S: Syntax>(s: &mut S, h: &mut SliceHeader, sps: &Sps, pps: &Pps) -> Result<()> {
    if sps.separate_colour_plane_flag {
        s.u("colour_plane_id", 2, &mut h.colour_plane_id)?;
    }
    s.u(
        "frame_num",
        u32::from(sps.log2_max_frame_num_minus4) + 4,
        &mut h.frame_num,
    )?;
    if !sps.frame_mbs_only_flag {
        s.flag("field_pic_flag", &mut h.field_pic_flag)?;
        if h.field_pic_flag {
            s.flag("bottom_field_flag", &mut h.bottom_field_flag)?;
        }
    }
    if h.idr_pic_flag {
        s.ue("idr_pic_id", &mut h.idr_pic_id, 65_535)?;
    }
    // Set if the bottom field of a frame has its own picture order count.
    let has_bottom_delta = pps.bottom_field_pic_order_in_frame_present_flag && !h.field_pic_flag;
    let delta_range = -i32::MAX..=i32::MAX;
    if sps.pic_order_cnt_type == 0 {
        s.u(
            "pic_order_cnt_lsb",
            u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
            &mut h.pic_order_cnt_lsb,
        )?;
        if has_bottom_delta {
            s.se(
                "delta_pic_order_cnt_bottom",
                &mut h.delta_pic_order_cnt_bottom,
                delta_range,
            )?;
        }
    } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero_flag {
        let [first, second] = &mut h.delta_pic_order_cnt;
        s.se("delta_pic_order_cnt", first, delta_range.clone())?;
        if has_bottom_delta {
            s.se("delta_pic_order_cnt", second, delta_range)?;
        }
    }
    if pps.redundant_pic_cnt_present_flag {
        s.ue("redundant_pic_cnt", &mut h.redundant_pic_cnt, 127)?;
    }
    if h.kind() == SliceKind::B {
        s.flag(
            "direct_spatial_mv_pred_flag",
            &mut h.direct_spatial_mv_pred_flag,
        )?;
    }
    if h.kind() != SliceKind::I {
        ref_picture_syntax(s, h, sps, pps)?;
    }
    if h.nal_ref_idc != 0 {
        dec_ref_pic_marking(s, h)?;
    }
    if pps.entropy_coding_mode_flag && h.kind() != SliceKind::I {
        s.ue("cabac_init_idc", &mut h.cabac_init_idc, 2)?;
    }
    s.se("slice_qp_delta", &mut h.slice_qp_delta, -87..=87)?;
    if pps.deblocking_filter_control_present_flag {
        s.ue(
            "disable_deblocking_filter_idc",
            &mut h.disable_deblocking_filter_idc,
            2,
        )?;
        if h.disable_deblocking_filter_idc != 1 {
            s.se(
                "slice_alpha_c0_offset_div2",
                &mut h.slice_alpha_c0_offset_div2,
                -6..=6,
            )?;
            s.se(
                "slice_beta_offset_div2",
                &mut h.slice_beta_offset_div2,
                -6..=6,
            )?;
        }
    }
    Ok(())
}

/// Codes the reference picture lists and prediction weights of P and B slices.
fn ref_picture_syntax<S: Syntax>(
    s: &mut S,
    h: &mut SliceHeader,
    sps: &Sps,
    pps: &Pps,
) -> Result<()> {
    let is_b = h.kind() == SliceKind::B;
    let list_count = if is_b { 2 } else { 1 };
    s.flag(
        "num_ref_idx_active_override_flag",
        &mut h.num_ref_idx_active_override_flag,
    )?;
    if h.num_ref_idx_active_override_flag {
        let max = if h.field_pic_flag { 31 } else { 15 };
        let [l0, l1] = &mut h.num_ref_idx_active_minus1;
        s.ue("num_ref_idx_l0_active_minus1", l0, max)?;
        if is_b {
            s.ue("num_ref_idx_l1_active_minus1", l1, max)?;
        }
    } else {
        h.num_ref_idx_active_minus1 = pps.num_ref_idx_default_active_minus1;
    }

    let flags = [
        "ref_pic_list_modification_flag_l0",
        "ref_pic_list_modification_flag_l1",
    ];
    for (list, flag) in h.ref_pic_list_modification[..list_count]
        .iter_mut()
        .zip(flags)
    {
        let mut present = !list.is_empty();
        s.flag(flag, &mut present)?;
        if !present {
            continue;
        }
        for i in 0.. {
            let mut entry = list.get(i).copied();
            let mut idc = entry.map_or(3, |e| e.modification_of_pic_nums_idc);
            s.ue("modification_of_pic_nums_idc", &mut idc, 3)?;
            if idc == 3 {
                break;
            }
            let entry = entry.get_or_insert_default();
            entry.modification_of_pic_nums_idc = idc;
            let name = if idc == 2 {
                "long_term_pic_num"
            } else {
                "abs_diff_pic_num_minus1"
            };
            s.ue(name, &mut entry.value, 1 << 17)?;
            store(list, i, *entry)?;
        }
    }

    let is_weighted = if is_b {
        pps.weighted_bipred_idc == 1
    } else {
        pps.weighted_pred_flag
    };
    if is_weighted {
        let counts = h.num_ref_idx_active();
        let table = h.pred_weight_table.get_or_insert_default();
        pred_weight_table(s, table, counts, sps.chroma_array_type() != 0)?;
    }
    Ok(())
}

/// Stores the entry at index `i` of a list that ends with a special value.
fn store<T>(list: &mut Vec<T>, i: usize, entry: T) -> Result<()> {
    if let Some(slot) = list.get_mut(i) {
        *slot = entry;
    } else {
        check(
            "number of list entries",
            i as i64,
            0..=MAX_OPERATIONS as i64,
        )?;
        list.push(entry);
    }
    Ok(())
}

fn pred_weight_table<S: Syntax>(
    s: &mut S,
    table: &mut PredWeightTable,
    counts: [usize; 2],
    has_chroma: bool,
) -> Result<()> {
    s.ue(
        "luma_log2_weight_denom",
        &mut table.luma_log2_weight_denom,
        7,
    )?;
    if has_chroma {
        s.ue(
            "chroma_log2_weight_denom",
            &mut table.chroma_log2_weight_denom,
            7,
        )?;
    }
    let names = [
        [
            "luma_weight_l0_flag",
            "luma_weight_l0",
            "luma_offset_l0",
            "chroma_weight_l0_flag",
            "chroma_weight_l0",
            "chroma_offset_l0",
        ],
        [
            "luma_weight_l1_flag",
            "luma_weight_l1",
            "luma_offset_l1",
            "chroma_weight_l1_flag",
            "chroma_weight_l1",
            "chroma_offset_l1",
        ],
    ];
    for ((list, count), names) in table.weights.iter_mut().zip(counts).zip(names) {
        list.resize(count, PredWeight::default());
        for entry in list {
            if let Some(luma) = s.option(names[0], &mut entry.luma)? {
                s.se(names[1], &mut luma.weight, -128..=127)?;
                s.se(names[2], &mut luma.offset, -128..=127)?;
            }
            if has_chroma && let Some(chroma) = s.option(names[3], &mut entry.chroma)? {
                for plane in chroma {
                    s.se(names[4], &mut plane.weight, -128..=127)?;
                    s.se(names[5], &mut plane.offset, -128..=127)?;
                }
            }
        }
    }
    Ok(())
}

fn dec_ref_pic_marking<S: Syntax>(s: &mut S, h: &mut SliceHeader) -> Result<()> {
    if h.idr_pic_flag {
        s.flag(
            "no_output_of_prior_pics_flag",
            &mut h.no_output_of_prior_pics_flag,
        )?;
        return s.flag("long_term_reference_flag", &mut h.long_term_reference_flag);
    }
    let Some(operations) = s.option(
        "adaptive_ref_pic_marking_mode_flag",
        &mut h.memory_management,
    )?
    else {
        return Ok(());
    };
    for i in 0.. {
        let mut entry = operations.get(i).copied().unwrap_or_default();
        s.ue(
            "memory_management_control_operation",
            &mut entry.memory_management_control_operation,
            6,
        )?;
        let operation = entry.memory_management_control_operation;
        if operation == 0 {
            break;
        }
        if matches!(operation, 1 | 3) {
            s.ue(
                "difference_of_pic_nums_minus1",
                &mut entry.difference_of_pic_nums_minus1,
                1 << 17,
            )?;
        }
        if operation == 2 {
            s.ue("long_term_pic_num", &mut entry.long_term_pic_num, 32)?;
        }
        if matches!(operation, 3 | 6) {
            s.ue("long_term_frame_idx", &mut entry.long_term_frame_idx, 15)?;
        }
        if operation == 4 {
            s.ue(
                "max_long_term_frame_idx_plus1",
                &mut entry.max_long_term_frame_idx_plus1,
                16,
            )?;
        }
        store(operations, i, entry)?;
    }
    Ok(())
}

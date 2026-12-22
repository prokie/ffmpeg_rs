//! HEVC quantizer scaling lists (section 7.3.4).

use crate::bitstream::syntax::{Syntax, check};
use crate::error::Result;

use super::params::{Pps, Sps};

/// Quantizer scaling lists of a parameter set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScalingListData {
    /// Lists by `sizeId` (4x4 to 32x32) and `matrixId` (intra Y, Cb, Cr, then inter Y, Cb, Cr).
    /// Chroma lists for 32x32 blocks are not transmitted.
    pub lists: [[ScalingList; 6]; 4],
}

/// One quantizer scaling list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalingList {
    /// Copy of the list this many transmitted lists before it, or the default list if zero.
    Predicted(u8),
    /// Transmitted values.
    Custom {
        /// Value for the lowest frequency of 16x16 and 32x32 blocks.
        dc: u8,
        /// Up to 64 values in up-right diagonal order.
        coefficients: Vec<u8>,
    },
}

impl Default for ScalingList {
    fn default() -> Self {
        Self::Predicted(0)
    }
}

/// Quantizer scaling lists after resolving all predictions, in up-right diagonal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedScalingLists {
    /// Intra Y, Cb, Cr, then inter Y, Cb, Cr.
    pub lists_4x4: [[u8; 16]; 6],
    pub lists_8x8: [[u8; 64]; 6],
    pub lists_16x16: [[u8; 64]; 6],
    /// Intra Y, then inter Y.
    pub lists_32x32: [[u8; 64]; 2],
    /// Values for the lowest frequency of 16x16 blocks.
    pub dc_16x16: [u8; 6],
    /// Values for the lowest frequency of 32x32 blocks.
    pub dc_32x32: [u8; 2],
}

/// Default list for intra blocks of 8x8 and larger (table 7-6).
const DEFAULT_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20,
    21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31,
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];

/// Default list for inter blocks of 8x8 and larger (table 7-6).
const DEFAULT_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20,
    20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28,
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

impl ResolvedScalingLists {
    /// Returns the scaling lists that apply to pictures that use `sps` and `pps`, or `None` if
    /// scaling lists are disabled.
    #[must_use]
    pub fn new(sps: &Sps, pps: &Pps) -> Option<Self> {
        if !sps.scaling_list_enabled_flag {
            return None;
        }
        let default = ScalingListData::default();
        let data = pps.scaling_list_data.as_ref();
        let data = data.or(sps.scaling_list_data.as_ref()).unwrap_or(&default);

        let mut lists = [[[16u8; 64]; 6]; 4];
        let mut dc = [[16u8; 6]; 4];
        for size in 0..4 {
            let step = matrix_step(size);
            for matrix in (0..6).step_by(step) {
                match &data.lists[size][matrix] {
                    ScalingList::Predicted(0) if size == 0 => {}
                    ScalingList::Predicted(0) => {
                        lists[size][matrix] = if matrix < 3 {
                            DEFAULT_INTRA
                        } else {
                            DEFAULT_INTER
                        };
                    }
                    ScalingList::Predicted(delta) => {
                        let source = matrix.saturating_sub(usize::from(*delta) * step);
                        lists[size][matrix] = lists[size][source];
                        dc[size][matrix] = dc[size][source];
                    }
                    ScalingList::Custom {
                        dc: value,
                        coefficients,
                    } => {
                        for (to, from) in lists[size][matrix].iter_mut().zip(coefficients) {
                            *to = *from;
                        }
                        dc[size][matrix] = *value;
                    }
                }
            }
        }
        Some(Self {
            lists_4x4: lists[0].map(|list| std::array::from_fn(|i| list[i])),
            lists_8x8: lists[1],
            lists_16x16: lists[2],
            lists_32x32: [lists[3][0], lists[3][3]],
            dc_16x16: dc[2],
            dc_32x32: [dc[3][0], dc[3][3]],
        })
    }
}

/// Returns the distance between transmitted values of `matrixId` for a `sizeId`.
fn matrix_step(size: usize) -> usize {
    if size == 3 { 3 } else { 1 }
}

pub(super) fn scaling_list_data<S: Syntax>(s: &mut S, data: &mut ScalingListData) -> Result<()> {
    for (size, lists) in data.lists.iter_mut().enumerate() {
        let step = matrix_step(size);
        for (matrix, list) in lists.iter_mut().enumerate().step_by(step) {
            let mut is_custom = matches!(list, ScalingList::Custom { .. });
            s.flag("scaling_list_pred_mode_flag", &mut is_custom)?;
            if !is_custom {
                let mut delta = match list {
                    ScalingList::Predicted(delta) => *delta,
                    ScalingList::Custom { .. } => 0,
                };
                let max = (matrix / step) as u32;
                s.ue("scaling_list_pred_matrix_id_delta", &mut delta, max)?;
                *list = ScalingList::Predicted(delta);
                continue;
            }
            let (mut dc, mut coefficients) = match std::mem::take(list) {
                ScalingList::Custom { dc, coefficients } => (dc, coefficients),
                ScalingList::Predicted(_) => (16, Vec::new()),
            };
            coefficients.resize(if size == 0 { 16 } else { 64 }, 16);
            let mut previous = 8;
            if size > 1 {
                let mut dc_minus8 = i16::from(dc) - 8;
                s.se("scaling_list_dc_coef_minus8", &mut dc_minus8, -7..=247)?;
                dc = (dc_minus8 + 8) as u8;
                previous = dc;
            }
            for coefficient in &mut coefficients {
                let mut delta = coefficient.wrapping_sub(previous) as i8;
                s.se("scaling_list_delta_coef", &mut delta, -128..=127)?;
                *coefficient = previous.wrapping_add(delta as u8);
                check("ScalingList", (*coefficient).into(), 1..=255)?;
                previous = *coefficient;
            }
            *list = ScalingList::Custom { dc, coefficients };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reorders an 8x8 list from up-right diagonal to raster order.
    fn raster(list: &[u8; 64]) -> [u8; 64] {
        let mut out = [0; 64];
        let mut values = list.iter();
        for diagonal in 0..15usize {
            for x in diagonal.saturating_sub(7)..=diagonal.min(7) {
                out[(diagonal - x) * 8 + x] = *values.next().unwrap();
            }
        }
        out
    }

    #[test]
    fn default_lists_are_symmetric() {
        for list in [DEFAULT_INTRA, DEFAULT_INTER].map(|list| raster(&list)) {
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!(list[y * 8 + x], list[x * 8 + y]);
                    assert!(x == 0 || list[y * 8 + x] >= list[y * 8 + x - 1]);
                }
            }
        }
        let first_row = |list| raster(list)[..8].to_vec();
        assert_eq!(first_row(&DEFAULT_INTRA), [16, 16, 16, 16, 17, 18, 21, 24]);
        assert_eq!(first_row(&DEFAULT_INTER), [16, 16, 16, 16, 17, 18, 20, 24]);
    }

    #[test]
    fn predictions_are_resolved() {
        let mut sps = Sps::default();
        let mut pps = Pps::default();
        assert_eq!(ResolvedScalingLists::new(&sps, &pps), None);
        sps.scaling_list_enabled_flag = true;
        let default = ResolvedScalingLists::new(&sps, &pps).unwrap();
        assert_eq!(default.lists_4x4, [[16; 16]; 6]);
        assert_eq!(default.lists_32x32, [DEFAULT_INTRA, DEFAULT_INTER]);
        assert_eq!(default.dc_16x16, [16; 6]);

        let mut data = ScalingListData::default();
        data.lists[2][1] = ScalingList::Custom {
            dc: 9,
            coefficients: vec![7; 64],
        };
        data.lists[2][4] = ScalingList::Predicted(3);
        data.lists[3][0] = ScalingList::Custom {
            dc: 5,
            coefficients: vec![6; 64],
        };
        data.lists[3][3] = ScalingList::Predicted(1);
        pps.scaling_list_data = Some(data);
        let lists = ResolvedScalingLists::new(&sps, &pps).unwrap();
        assert_eq!(lists.lists_16x16[1], [7; 64]);
        assert_eq!(lists.lists_16x16[4], [7; 64]);
        assert_eq!(lists.lists_16x16[5], DEFAULT_INTER);
        assert_eq!(lists.dc_16x16, [16, 9, 16, 16, 9, 16]);
        assert_eq!(lists.lists_32x32, [[6; 64]; 2]);
        assert_eq!(lists.dc_32x32, [5, 5]);
    }
}

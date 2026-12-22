//! HEVC short-term reference picture sets (section 7.3.7).

use crate::bitstream::syntax::{Syntax, check};
use crate::error::{Error, Result};

use super::params::MAX_DPB_SIZE;

/// Short-term references that a picture and the pictures after it need. All other short-term
/// references are removed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShortTermRefPicSet {
    /// References before the current picture in output order, nearest first.
    pub negative: Vec<ShortTermRef>,
    /// References after the current picture in output order, nearest first.
    pub positive: Vec<ShortTermRef>,
    /// How the set is derived from another one. If present, `negative` and `positive` are not
    /// transmitted, and are ignored when writing.
    pub prediction: Option<RefPicSetPrediction>,
}

/// One picture in a [`ShortTermRefPicSet`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShortTermRef {
    /// Picture order count relative to the current picture.
    pub delta_poc: i32,
    /// Whether the current picture is predicted from it, instead of only later ones.
    pub used_by_curr_pic: bool,
}

/// Derivation of a [`ShortTermRefPicSet`] from an earlier one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefPicSetPrediction {
    /// Only for sets in slice headers.
    pub delta_idx_minus1: u8,
    pub delta_rps_sign: bool,
    pub abs_delta_rps_minus1: u16,
    /// `used_by_curr_pic_flag` and `use_delta_flag` for each entry of the other set, and for the
    /// picture that the other set belongs to.
    pub flags: Vec<(bool, bool)>,
}

impl ShortTermRefPicSet {
    /// Returns all references, starting with the negative ones.
    pub fn iter(&self) -> impl Iterator<Item = &ShortTermRef> {
        self.negative.iter().chain(&self.positive)
    }

    fn len(&self) -> usize {
        self.negative.len() + self.positive.len()
    }

    /// Shifts the set `reference` by `delta_rps` and selects entries of it (equations 7-61 and
    /// 7-62). `flags` are those of [`RefPicSetPrediction`].
    fn predict(reference: &Self, delta_rps: i32, flags: &[(bool, bool)]) -> [Vec<ShortTermRef>; 2] {
        let count = reference.negative.len();
        // Entries of the other set and the picture it belongs to, in output order.
        let own = std::iter::once((0, reference.len()));
        let negative = reference.negative.iter().enumerate().rev();
        let positive = reference.positive.iter().enumerate();
        let shifted: Vec<_> = negative
            .map(|(i, r)| (r.delta_poc, i))
            .chain(own)
            .chain(positive.map(|(i, r)| (r.delta_poc, count + i)))
            .filter(|&(_, i)| flags[i].1)
            .map(|(delta_poc, i)| ShortTermRef {
                delta_poc: delta_poc + delta_rps,
                used_by_curr_pic: flags[i].0,
            })
            .collect();
        [
            shifted
                .iter()
                .rev()
                .filter(|r| r.delta_poc < 0)
                .copied()
                .collect(),
            shifted
                .iter()
                .filter(|r| r.delta_poc > 0)
                .copied()
                .collect(),
        ]
    }
}

/// Codes a set. `previous` are the sets of the SPS that precede it, which are all of them if it is
/// in a slice header.
pub(super) fn short_term_ref_pic_set<S: Syntax>(
    s: &mut S,
    set: &mut ShortTermRefPicSet,
    previous: &[ShortTermRefPicSet],
    is_in_slice: bool,
) -> Result<()> {
    if !previous.is_empty()
        && let Some(prediction) =
            s.option("inter_ref_pic_set_prediction_flag", &mut set.prediction)?
    {
        if is_in_slice {
            let max = previous.len() as u32 - 1;
            s.ue("delta_idx_minus1", &mut prediction.delta_idx_minus1, max)?;
        }
        let distance = usize::from(prediction.delta_idx_minus1) + 1;
        let reference = previous.len().checked_sub(distance).map(|i| &previous[i]);
        let reference = reference.ok_or(Error::InvalidSyntax {
            element: "delta_idx_minus1",
            value: prediction.delta_idx_minus1.into(),
        })?;
        s.flag("delta_rps_sign", &mut prediction.delta_rps_sign)?;
        s.ue(
            "abs_delta_rps_minus1",
            &mut prediction.abs_delta_rps_minus1,
            (1 << 15) - 1,
        )?;
        prediction.flags.resize(reference.len() + 1, (false, true));
        for (used_by_curr_pic, use_delta) in &mut prediction.flags {
            s.flag("used_by_curr_pic_flag", used_by_curr_pic)?;
            if *used_by_curr_pic {
                *use_delta = true;
            } else {
                s.flag("use_delta_flag", use_delta)?;
            }
        }
        let abs_delta = i32::from(prediction.abs_delta_rps_minus1) + 1;
        let delta_rps = if prediction.delta_rps_sign {
            -abs_delta
        } else {
            abs_delta
        };
        [set.negative, set.positive] =
            ShortTermRefPicSet::predict(reference, delta_rps, &prediction.flags);
        return check(
            "NumDeltaPocs",
            set.len() as i64,
            0..=i64::from(MAX_DPB_SIZE) - 1,
        );
    }

    let mut num_negative = set.negative.len() as u32;
    let mut num_positive = set.positive.len() as u32;
    s.ue("num_negative_pics", &mut num_negative, MAX_DPB_SIZE - 1)?;
    s.ue(
        "num_positive_pics",
        &mut num_positive,
        MAX_DPB_SIZE - 1 - num_negative,
    )?;
    for (list, count, sign, delta_name, used_name) in [
        (
            &mut set.negative,
            num_negative,
            -1,
            "delta_poc_s0_minus1",
            "used_by_curr_pic_s0_flag",
        ),
        (
            &mut set.positive,
            num_positive,
            1,
            "delta_poc_s1_minus1",
            "used_by_curr_pic_s1_flag",
        ),
    ] {
        list.resize(count as usize, ShortTermRef::default());
        let mut previous = 0;
        for entry in list {
            // Negative if the set is not in order, which is an error when writing.
            let mut delta_minus1 = (entry.delta_poc - previous) * sign - 1;
            s.ue(delta_name, &mut delta_minus1, (1 << 15) - 1)?;
            s.flag(used_name, &mut entry.used_by_curr_pic)?;
            entry.delta_poc = previous + (delta_minus1 + 1) * sign;
            previous = entry.delta_poc;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::syntax::{BitReader, BitWriter};

    fn set(negative: &[(i32, bool)], positive: &[(i32, bool)]) -> ShortTermRefPicSet {
        let convert = |list: &[(i32, bool)]| {
            list.iter()
                .map(|&(delta_poc, used_by_curr_pic)| ShortTermRef {
                    delta_poc,
                    used_by_curr_pic,
                })
                .collect()
        };
        ShortTermRefPicSet {
            negative: convert(negative),
            positive: convert(positive),
            prediction: None,
        }
    }

    #[test]
    fn explicit_and_predicted_sets_round_trip() {
        let first = set(&[(-1, true), (-3, false)], &[(2, true), (5, true)]);
        // The set of the next picture, which can also use the current one.
        let predicted = ShortTermRefPicSet {
            prediction: Some(RefPicSetPrediction {
                delta_idx_minus1: 0,
                delta_rps_sign: true,
                abs_delta_rps_minus1: 0,
                flags: vec![
                    (true, true),
                    (false, false),
                    (true, true),
                    (false, true),
                    (true, true),
                ],
            }),
            ..set(&[(-1, true), (-2, true)], &[(1, true), (4, false)])
        };
        let mut writer = BitWriter::new();
        short_term_ref_pic_set(&mut writer, &mut first.clone(), &[], false).unwrap();
        let previous = [first.clone()];
        short_term_ref_pic_set(&mut writer, &mut predicted.clone(), &previous, false).unwrap();
        short_term_ref_pic_set(&mut writer, &mut predicted.clone(), &previous, true).unwrap();
        let bytes = writer.into_bytes();

        let mut reader = BitReader::new(&bytes);
        let mut read = |previous: &[_], is_in_slice| {
            let mut set = ShortTermRefPicSet::default();
            short_term_ref_pic_set(&mut reader, &mut set, previous, is_in_slice).unwrap();
            set
        };
        assert_eq!(read(&[], false), first);
        assert_eq!(read(&previous, false), predicted);
        assert_eq!(read(&previous, true), predicted);
    }

    #[test]
    fn unordered_sets_are_rejected() {
        for mut invalid in [
            set(&[(-3, true), (-1, true)], &[]),
            set(&[(1, true)], &[]),
            set(&[], &[(-1, true)]),
            set(&[(-1, true); 2], &[]),
        ] {
            let result = short_term_ref_pic_set(&mut BitWriter::new(), &mut invalid, &[], false);
            assert!(result.is_err());
        }
    }
}

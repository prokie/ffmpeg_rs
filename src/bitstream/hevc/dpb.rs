//! HEVC decoded picture buffer (sections 8.3.1, 8.3.2, 8.3.4, and C.5.2).

use std::sync::Arc;

use crate::bitstream::SliceKind;
use crate::error::{Error, Result};

use super::Slice;
use super::params::{Sps, SubLayerOrderingEntry};

/// What the current picture uses a reference picture for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceUse {
    /// `RefPicSetStCurrBefore`: short-term reference before the current picture in output order.
    ShortTermBefore,
    /// `RefPicSetStCurrAfter`: short-term reference after the current picture in output order.
    ShortTermAfter,
    /// `RefPicSetLtCurr`: long-term reference.
    LongTerm,
    /// Not used by the current picture, but possibly by later ones.
    Later,
}

/// A picture that other pictures can be predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reference<'a, T> {
    /// The decoded picture.
    pub picture: &'a T,
    /// Picture order count of the picture.
    pub poc: i32,
    /// Whether it is marked as long-term reference.
    pub is_long_term: bool,
    /// What the current picture uses it for.
    pub usage: ReferenceUse,
}

#[derive(Debug, Clone)]
struct Frame<T> {
    picture: T,
    poc: i32,
    reference: Option<FrameReference>,
    needs_output: bool,
    /// `PicLatencyCount`: number of later pictures in decoding order that were output earlier.
    latency: u32,
}

#[derive(Debug, Clone, Copy)]
struct FrameReference {
    is_long_term: bool,
    usage: ReferenceUse,
}

/// The picture between [`Dpb::begin_picture`] and [`Dpb::end_picture`].
#[derive(Debug, Clone)]
struct Current {
    poc: i32,
    needs_output: bool,
    /// Indices of the frames in `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter`, and
    /// `RefPicSetLtCurr`.
    references: [Vec<usize>; 3],
}

/// Decoded picture buffer.
///
/// For every picture, call [`begin_picture`](Self::begin_picture) with its first slice segment,
/// look up the references of each slice with [`ref_pic_lists`](Self::ref_pic_lists), and store the
/// decoded picture with [`end_picture`](Self::end_picture). Pictures are cloned when they are
/// output, so `T` should be a cheap handle such as an [`Arc`](std::sync::Arc).
///
/// After an error, pictures are rejected with [`Error::MissingReference`] until the next random
/// access point.
#[derive(Debug, Clone)]
pub struct Dpb<T> {
    frames: Vec<Frame<T>>,
    low_delay: bool,
    /// SPS of the last picture that started a sequence, which applies until the next one.
    sps: Option<Arc<Sps>>,
    limits: SubLayerOrderingEntry,
    current: Option<Current>,
    /// Whether the references of the next picture are complete.
    synchronized: bool,
    /// Whether pictures that refer to pictures before the last random access point are missing
    /// their references (`NoRaslOutputFlag`).
    skip_rasl: bool,
    /// Picture order count that later ones are relative to.
    anchor_poc: i32,
}

impl<T: Clone> Dpb<T> {
    /// Creates an empty buffer.
    ///
    /// With `low_delay`, every picture is output as soon as it is decoded. This avoids delays for
    /// streams that have no B-frames but don't say so. Otherwise, pictures wait until no earlier
    /// picture can follow.
    #[must_use]
    pub fn new(low_delay: bool) -> Self {
        Self {
            frames: Vec::new(),
            low_delay,
            sps: None,
            limits: SubLayerOrderingEntry::default(),
            current: None,
            synchronized: false,
            skip_rasl: false,
            anchor_poc: 0,
        }
    }

    /// Starts the picture whose first slice segment is `slice`, and returns its picture order
    /// count.
    ///
    /// Returns `None` if the picture has to be skipped, because it refers to pictures before the
    /// random access point where decoding started. Pictures that have to be output before this one
    /// are appended to `output`.
    pub fn begin_picture(&mut self, slice: &Slice, output: &mut Vec<T>) -> Result<Option<i32>> {
        self.current = None;
        // Set again when the picture is complete.
        let was_synchronized = std::mem::replace(&mut self.synchronized, false);
        let (header, sps) = (&slice.header, &*slice.sps);
        let nal_type = header.nal_type;
        let has_references = was_synchronized && self.sps.as_ref() == Some(&slice.sps);
        if !has_references && !nal_type.is_irap() {
            return Err(Error::MissingReference);
        }
        // Whether nothing before this picture is needed. That is always the case for IDR and BLA
        // pictures, and for CRA pictures if decoding starts there.
        let starts_sequence =
            nal_type.is_irap() && (nal_type != super::NalType::CRA || !has_references);
        if nal_type.is_irap() {
            self.skip_rasl = starts_sequence;
        }
        if nal_type.is_rasl() && self.skip_rasl {
            self.synchronized = true;
            return Ok(None);
        }

        let poc = self.pic_order_cnt(slice, starts_sequence);
        if nal_type.is_poc_anchor() && header.temporal_id == 0 {
            self.anchor_poc = poc;
        }
        let mut references = Default::default();
        if starts_sequence {
            if header.no_output_of_prior_pics_flag && was_synchronized {
                self.frames.clear();
            }
            while self.output_next(output) {}
            self.frames.clear();
            self.sps = Some(Arc::clone(&slice.sps));
            self.limits = sps.sub_layer_ordering.highest();
            if self.low_delay {
                self.limits.max_num_reorder_pics = 0;
            }
        } else {
            self.mark_references(slice, poc);
            self.remove_unused();
            let capacity = usize::from(self.limits.max_dec_pic_buffering_minus1) + 1;
            while self.must_output() || self.frames.len() >= capacity {
                if !self.output_next(output) {
                    break;
                }
            }
            references = self.current_references(slice, poc)?;
        }
        self.current = Some(Current {
            poc,
            needs_output: header.pic_output_flag,
            references,
        });
        Ok(Some(poc))
    }

    /// Returns all pictures that the current picture or later ones can refer to.
    pub fn references(&self) -> impl Iterator<Item = Reference<'_, T>> {
        self.frames.iter().filter_map(Self::as_reference)
    }

    /// Returns the references of the current picture as the sets `RefPicSetStCurrBefore`,
    /// `RefPicSetStCurrAfter`, and `RefPicSetLtCurr`.
    pub fn reference_sets(&self) -> [Vec<Reference<'_, T>>; 3] {
        let sets = self.current.as_ref().map(|current| &current.references);
        std::array::from_fn(|i| {
            let frames = sets.into_iter().flat_map(|sets| &sets[i]);
            frames
                .filter_map(|&frame| Self::as_reference(&self.frames[frame]))
                .collect()
        })
    }

    /// Returns reference picture lists 0 and 1 of a slice of the current picture.
    pub fn ref_pic_lists(&self, slice: &Slice) -> Result<[Vec<Reference<'_, T>>; 2]> {
        let current = self.current.as_ref().ok_or(Error::MissingReference)?;
        let header = &slice.header;
        let mut lists = [Vec::new(), Vec::new()];
        if header.kind() == SliceKind::I {
            return Ok(lists);
        }
        let [before, after, long_term] = &current.references;
        let counts = header.num_ref_idx_active();
        let orders = [[before, after, long_term], [after, before, long_term]];
        for (i, order) in orders.into_iter().enumerate() {
            let candidates = order.map(Vec::as_slice).concat();
            if candidates.is_empty() {
                return Err(Error::MissingReference);
            }
            for position in 0..counts[i] {
                // The candidates repeat if there are fewer than list entries.
                let entry = header.list_entry[i]
                    .as_ref()
                    .and_then(|entries| entries.get(position))
                    .map_or(position, |&entry| entry.into());
                let frame = &self.frames[candidates[entry % candidates.len()]];
                lists[i].extend(Self::as_reference(frame));
            }
        }
        Ok(lists)
    }

    /// Stores the decoded current picture, and appends the pictures that are ready to `output`.
    pub fn end_picture(&mut self, picture: T, output: &mut Vec<T>) -> Result<()> {
        let current = self.current.take().ok_or(Error::MissingReference)?;
        if current.needs_output {
            for frame in self.frames.iter_mut().filter(|f| f.poc > current.poc) {
                frame.latency += 1;
            }
        }
        self.frames.push(Frame {
            picture,
            poc: current.poc,
            reference: Some(FrameReference {
                is_long_term: false,
                usage: ReferenceUse::Later,
            }),
            needs_output: current.needs_output,
            latency: 0,
        });
        while self.must_output() && self.output_next(output) {}
        self.synchronized = true;
        Ok(())
    }

    /// Appends all pictures that were not output yet to `output`, and empties the buffer.
    ///
    /// Call this at the end of the stream. The next picture has to be a random access point.
    pub fn flush(&mut self, output: &mut Vec<T>) {
        while self.output_next(output) {}
        self.frames.clear();
        self.current = None;
        self.synchronized = false;
    }

    fn as_reference(frame: &Frame<T>) -> Option<Reference<'_, T>> {
        let reference = frame.reference?;
        Some(Reference {
            picture: &frame.picture,
            poc: frame.poc,
            is_long_term: reference.is_long_term,
            usage: reference.usage,
        })
    }

    /// Computes the picture order count (section 8.3.1).
    fn pic_order_cnt(&self, slice: &Slice, starts_sequence: bool) -> i32 {
        let lsb = i32::from(slice.header.slice_pic_order_cnt_lsb);
        if starts_sequence {
            return lsb;
        }
        let max_lsb = slice.sps.max_poc_lsb();
        let anchor_lsb = self.anchor_poc & (max_lsb - 1);
        let anchor_msb = self.anchor_poc - anchor_lsb;
        let msb = if lsb < anchor_lsb && anchor_lsb - lsb >= max_lsb / 2 {
            anchor_msb.wrapping_add(max_lsb)
        } else if lsb > anchor_lsb && lsb - anchor_lsb > max_lsb / 2 {
            anchor_msb.wrapping_sub(max_lsb)
        } else {
            anchor_msb
        };
        msb.wrapping_add(lsb)
    }

    /// Updates which pictures are references, and for what (section 8.3.2).
    fn mark_references(&mut self, slice: &Slice, poc: i32) {
        let sets = &slice.header.short_term_ref_pic_set;
        let short_term: Vec<_> = [
            (&sets.negative, ReferenceUse::ShortTermBefore),
            (&sets.positive, ReferenceUse::ShortTermAfter),
        ]
        .into_iter()
        .flat_map(|(list, usage)| list.iter().map(move |r| (r, usage)))
        .collect();
        let long_term = long_term_pocs(slice, poc);
        for frame in &mut self.frames {
            let Some(previous) = frame.reference.take() else {
                continue;
            };
            let long = long_term.iter().find(|r| (frame.poc & r.mask) == r.poc);
            if let Some(reference) = long {
                frame.reference = Some(FrameReference {
                    is_long_term: true,
                    usage: if reference.is_used {
                        ReferenceUse::LongTerm
                    } else {
                        ReferenceUse::Later
                    },
                });
            } else if !previous.is_long_term {
                let short = short_term
                    .iter()
                    .find(|(r, _)| poc.wrapping_add(r.delta_poc) == frame.poc);
                frame.reference = short.map(|&(reference, usage)| FrameReference {
                    is_long_term: false,
                    usage: if reference.used_by_curr_pic {
                        usage
                    } else {
                        ReferenceUse::Later
                    },
                });
            }
        }
    }

    /// Returns the indices of the frames that the current picture is predicted from, in the order
    /// of the header.
    fn current_references(&self, slice: &Slice, poc: i32) -> Result<[Vec<usize>; 3]> {
        let header = &slice.header;
        let find = |usage, poc: i32, mask: i32| {
            self.frames.iter().position(|frame| {
                frame.reference.is_some_and(|r| r.usage == usage) && (frame.poc & mask) == poc
            })
        };
        let short_term = |list: &[super::ShortTermRef], usage| {
            list.iter()
                .filter(|r| r.used_by_curr_pic)
                .map(|r| find(usage, poc.wrapping_add(r.delta_poc), !0))
                .collect::<Option<Vec<_>>>()
        };
        let sets = &header.short_term_ref_pic_set;
        let long_term = long_term_pocs(slice, poc);
        let references = [
            short_term(&sets.negative, ReferenceUse::ShortTermBefore),
            short_term(&sets.positive, ReferenceUse::ShortTermAfter),
            long_term
                .iter()
                .filter(|r| r.is_used)
                .map(|r| find(ReferenceUse::LongTerm, r.poc, r.mask))
                .collect(),
        ];
        // CRA pictures list the references of the pictures after them, but don't use them.
        if header.nal_type.is_irap() {
            return Ok(references.map(Option::unwrap_or_default));
        }
        match references {
            [Some(before), Some(after), Some(long_term)] => Ok([before, after, long_term]),
            _ => Err(Error::MissingReference),
        }
    }

    fn waiting(&self) -> impl Iterator<Item = &Frame<T>> {
        self.frames.iter().filter(|f| f.needs_output)
    }

    /// Returns whether pictures have waited for as long as the SPS allows.
    fn must_output(&self) -> bool {
        let max_reorder = usize::from(self.limits.max_num_reorder_pics);
        // `SpsMaxLatencyPictures`, if limited.
        let max_latency = self
            .limits
            .max_latency_increase_plus1
            .checked_sub(1)
            .map(|increase| increase.saturating_add(max_reorder as u32));
        self.waiting().count() > max_reorder
            || max_latency.is_some_and(|max| self.waiting().any(|f| f.latency >= max))
    }

    /// Outputs the first waiting picture in output order. Returns whether there was one.
    fn output_next(&mut self, output: &mut Vec<T>) -> bool {
        let next = self
            .frames
            .iter_mut()
            .filter(|f| f.needs_output)
            .min_by_key(|f| f.poc);
        let Some(frame) = next else {
            return false;
        };
        frame.needs_output = false;
        output.push(frame.picture.clone());
        self.remove_unused();
        true
    }

    fn remove_unused(&mut self) {
        self.frames
            .retain(|f| f.needs_output || f.reference.is_some());
    }
}

/// Picture order count of a long-term reference, or its low bits.
struct LongTermPoc {
    poc: i32,
    /// Bits of the picture order count that are known.
    mask: i32,
    is_used: bool,
}

/// Returns the long-term references of a slice of the picture with order count `poc`.
fn long_term_pocs(slice: &Slice, poc: i32) -> Vec<LongTermPoc> {
    let max_lsb = slice.sps.max_poc_lsb();
    let mut cycle = 0i32;
    let mut previous_is_sps = true;
    let mut pocs = Vec::new();
    for (i, reference) in slice.header.long_term_ref_pics.iter().enumerate() {
        // Cycles are relative to the previous entry of the same kind.
        let is_sps = reference.lt_idx_sps.is_some();
        if i == 0 || is_sps != previous_is_sps {
            cycle = 0;
        }
        previous_is_sps = is_sps;
        let lsb = i32::from(reference.poc_lsb_lt);
        let delta = reference.delta_poc_msb_cycle_lt;
        cycle = cycle.wrapping_add(delta.unwrap_or(0) as i32);
        pocs.push(LongTermPoc {
            poc: if delta.is_some() {
                let msb = poc.wrapping_sub(poc & (max_lsb - 1));
                msb.wrapping_sub(cycle.wrapping_mul(max_lsb))
                    .wrapping_add(lsb)
            } else {
                lsb
            },
            mask: if delta.is_some() { !0 } else { max_lsb - 1 },
            is_used: reference.used_by_curr_pic_lt_flag,
        });
    }
    pocs
}

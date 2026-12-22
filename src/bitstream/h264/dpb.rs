//! H.264 decoded picture buffer (sections 8.2.1, 8.2.4, 8.2.5, and C.4) for progressive video.

use std::sync::Arc;

use crate::bitstream::SliceKind;
use crate::error::{Error, Result};

use super::Slice;
use super::params::Sps;
use super::slice::{MemoryManagement, RefPicListModification, SliceHeader};

/// Output position of a picture relative to the last IDR picture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PicOrderCnt {
    /// `TopFieldOrderCnt`.
    pub top: i32,
    /// `BottomFieldOrderCnt`.
    pub bottom: i32,
}

impl PicOrderCnt {
    /// Returns the picture order count of the whole frame.
    #[must_use]
    pub fn frame(self) -> i32 {
        self.top.min(self.bottom)
    }
}

/// How a reference picture is identified by later pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceKind {
    /// By its `frame_num`, until enough newer references replace it.
    ShortTerm,
    /// By this `LongTermFrameIdx`, until it is replaced explicitly.
    LongTerm(u8),
}

/// A picture that other pictures can be predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reference<'a, T> {
    /// The decoded picture.
    pub picture: &'a T,
    /// `frame_num` of the picture.
    pub frame_num: u16,
    /// Picture order count of the picture.
    pub poc: PicOrderCnt,
    /// Whether this is a short-term or long-term reference.
    pub kind: ReferenceKind,
}

#[derive(Debug, Clone)]
struct Frame<T> {
    /// `None` for a frame that was inferred from a gap in `frame_num`.
    picture: Option<T>,
    frame_num: u16,
    poc: PicOrderCnt,
    reference: Option<ReferenceKind>,
    needs_output: bool,
}

impl<T> Frame<T> {
    fn long_term_idx(&self) -> Option<u8> {
        match self.reference {
            Some(ReferenceKind::LongTerm(idx)) => Some(idx),
            _ => None,
        }
    }

    /// Returns `PicNum` relative to the current picture's `frame_num` for short-term references.
    fn pic_num(&self, sps: &Sps, current_frame_num: u16) -> Option<i32> {
        (self.reference == Some(ReferenceKind::ShortTerm)).then(|| {
            let wrap = if self.frame_num > current_frame_num {
                sps.max_frame_num() as i32
            } else {
                0
            };
            i32::from(self.frame_num) - wrap
        })
    }
}

/// The picture between [`Dpb::begin_picture`] and [`Dpb::end_picture`].
#[derive(Debug, Clone)]
struct Current {
    poc: PicOrderCnt,
    slice: Slice,
}

/// Decoded picture buffer.
///
/// For every picture, call [`begin_picture`](Self::begin_picture) with its first slice, look up
/// the references of each slice with [`ref_pic_lists`](Self::ref_pic_lists), and store the decoded
/// picture with [`end_picture`](Self::end_picture). Pictures are cloned when they are output, so
/// `T` should be a cheap handle such as an [`Arc`](std::sync::Arc).
///
/// After an error, pictures are rejected with [`Error::MissingReference`] until the next IDR
/// picture.
#[derive(Debug, Clone)]
pub struct Dpb<T> {
    frames: Vec<Frame<T>>,
    low_delay: bool,
    /// SPS of the last IDR picture, which applies until the next one.
    sps: Option<Arc<Sps>>,
    /// Size limits from the active SPS.
    capacity: usize,
    max_reorder: usize,
    current: Option<Current>,
    /// Whether the references of the next picture are complete.
    synchronized: bool,
    /// `PicOrderCntMsb` and `pic_order_cnt_lsb` of the previous reference picture.
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    /// `frame_num` and `FrameNumOffset` of the previous picture.
    prev_frame_num: u16,
    prev_frame_num_offset: i32,
    /// `frame_num` of the previous reference picture.
    prev_ref_frame_num: u16,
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
            capacity: 1,
            max_reorder: 0,
            current: None,
            synchronized: false,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            prev_ref_frame_num: 0,
        }
    }

    /// Starts the picture whose first slice is `slice`, and returns its picture order count.
    ///
    /// Pictures that have to be output before this one are appended to `output`.
    pub fn begin_picture(&mut self, slice: &Slice, output: &mut Vec<T>) -> Result<PicOrderCnt> {
        self.current = None;
        // Set again when the picture is complete.
        let was_synchronized = std::mem::replace(&mut self.synchronized, false);
        let (header, sps) = (&slice.header, &*slice.sps);
        if header.field_pic_flag || sps.mb_adaptive_frame_field_flag {
            return Err(Error::Unsupported("interlaced H.264"));
        }
        if header.idr_pic_flag {
            if header.no_output_of_prior_pics_flag {
                self.frames.clear();
            }
            self.flush(output);
            self.sps = Some(Arc::clone(&slice.sps));
            self.capacity = sps.max_dec_frame_buffering();
            self.max_reorder = if self.low_delay {
                0
            } else {
                sps.max_num_reorder_frames()
            };
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.prev_ref_frame_num = header.frame_num;
        } else if !was_synchronized || self.sps.as_ref() != Some(&slice.sps) {
            return Err(Error::MissingReference);
        } else {
            self.fill_frame_num_gap(header, sps, output)?;
        }
        let poc = self.pic_order_cnt(header, sps);
        self.current = Some(Current {
            poc,
            slice: slice.clone(),
        });
        Ok(poc)
    }

    /// Returns all pictures that are marked as reference, which includes pictures that only later
    /// pictures refer to.
    pub fn references(&self) -> impl Iterator<Item = Reference<'_, T>> {
        self.frames.iter().filter_map(Self::as_reference)
    }

    /// Returns whether a reference was inferred from a gap in `frame_num`. Such references are
    /// missing in [`references`](Self::references), but take up space in reference picture lists.
    #[must_use]
    pub fn has_inferred_references(&self) -> bool {
        let mut frames = self.frames.iter();
        frames.any(|frame| frame.picture.is_none() && frame.reference.is_some())
    }

    /// Returns reference picture lists 0 and 1 of a slice of the current picture.
    ///
    /// Entries are `None` if the list is longer than the number of available references. Valid
    /// slices don't use such entries.
    pub fn ref_pic_lists(&self, slice: &Slice) -> Result<[Vec<Option<Reference<'_, T>>>; 2]> {
        let current = self.current.as_ref().ok_or(Error::MissingReference)?;
        let (header, sps) = (&slice.header, &*current.slice.sps);
        let initial = match header.kind() {
            SliceKind::I => return Ok([Vec::new(), Vec::new()]),
            SliceKind::P => [self.initial_p_list(sps, header.frame_num), vec![]],
            SliceKind::B => self.initial_b_lists(current.poc.frame()),
        };
        let mut lists = [Vec::new(), Vec::new()];
        for (i, list) in initial.into_iter().enumerate() {
            let list = self.modify_list(
                sps,
                header.frame_num,
                list,
                header.num_ref_idx_active()[i],
                &header.ref_pic_list_modification[i],
            )?;
            lists[i] = list
                .into_iter()
                .map(|entry| entry.and_then(|index| Self::as_reference(&self.frames[index])))
                .collect();
        }
        Ok(lists)
    }

    /// Stores the decoded current picture, updates which pictures are references, and appends the
    /// pictures that are ready to `output`.
    pub fn end_picture(&mut self, picture: T, output: &mut Vec<T>) -> Result<()> {
        let Current { mut poc, slice } = self.current.take().ok_or(Error::MissingReference)?;
        let (header, sps) = (&slice.header, &*slice.sps);
        let mut frame_num = header.frame_num;
        let mut reference = (header.nal_ref_idc != 0).then_some(ReferenceKind::ShortTerm);
        let mut poc_msb = poc.top.wrapping_sub(header.pic_order_cnt_lsb.into());
        let mut poc_lsb = header.pic_order_cnt_lsb.into();
        if header.idr_pic_flag && header.long_term_reference_flag {
            reference = Some(ReferenceKind::LongTerm(0));
        }
        for operation in header.memory_management.iter().flatten() {
            if let Some(idx) = self.manage_memory(sps, frame_num, operation)? {
                reference = Some(ReferenceKind::LongTerm(idx));
            }
            if operation.memory_management_control_operation == 5 {
                // Later pictures are numbered as if this was an IDR picture.
                self.output_all(output);
                let base = poc.frame();
                poc.top = poc.top.wrapping_sub(base);
                poc.bottom = poc.bottom.wrapping_sub(base);
                (poc_msb, poc_lsb) = (0, poc.top);
                frame_num = 0;
                self.prev_frame_num_offset = 0;
            }
        }
        self.prev_frame_num = frame_num;
        if reference.is_some() {
            self.prev_ref_frame_num = frame_num;
            (self.prev_poc_msb, self.prev_poc_lsb) = (poc_msb, poc_lsb);
        }
        let frame = Frame {
            picture: Some(picture),
            frame_num,
            poc,
            reference,
            needs_output: true,
        };
        self.push(frame, sps, output);
        self.synchronized = true;
        Ok(())
    }

    /// Appends all pictures that were not output yet to `output`, and empties the buffer.
    ///
    /// Call this at the end of the stream. The next picture has to be an IDR picture.
    pub fn flush(&mut self, output: &mut Vec<T>) {
        self.output_all(output);
        self.frames.clear();
        self.current = None;
        self.synchronized = false;
    }

    fn as_reference(frame: &Frame<T>) -> Option<Reference<'_, T>> {
        Some(Reference {
            picture: frame.picture.as_ref()?,
            frame_num: frame.frame_num,
            poc: frame.poc,
            kind: frame.reference?,
        })
    }

    /// Computes the picture order count (section 8.2.1).
    fn pic_order_cnt(&mut self, header: &SliceHeader, sps: &Sps) -> PicOrderCnt {
        if sps.pic_order_cnt_type == 0 {
            let max_lsb = 1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            let lsb = i32::from(header.pic_order_cnt_lsb);
            let msb = if lsb < self.prev_poc_lsb && self.prev_poc_lsb - lsb >= max_lsb / 2 {
                self.prev_poc_msb.wrapping_add(max_lsb)
            } else if lsb > self.prev_poc_lsb && lsb - self.prev_poc_lsb > max_lsb / 2 {
                self.prev_poc_msb.wrapping_sub(max_lsb)
            } else {
                self.prev_poc_msb
            };
            let top = msb.wrapping_add(lsb);
            return PicOrderCnt {
                top,
                bottom: top.wrapping_add(header.delta_pic_order_cnt_bottom),
            };
        }

        let frame_num = i32::from(header.frame_num);
        let mut offset = self.prev_frame_num_offset;
        if self.prev_frame_num > header.frame_num {
            offset = offset.wrapping_add(sps.max_frame_num() as i32);
        }
        self.prev_frame_num_offset = offset;
        let is_reference = header.nal_ref_idc != 0;
        if sps.pic_order_cnt_type == 2 {
            let poc = offset
                .wrapping_add(frame_num)
                .wrapping_mul(2)
                .wrapping_sub(i32::from(!is_reference));
            return PicOrderCnt {
                top: poc,
                bottom: poc,
            };
        }

        let cycle = &sps.offset_for_ref_frame;
        let mut abs_frame_num = if cycle.is_empty() {
            0
        } else {
            offset.wrapping_add(frame_num)
        };
        if !is_reference && abs_frame_num > 0 {
            abs_frame_num -= 1;
        }
        let mut expected = 0i32;
        if abs_frame_num > 0 {
            let cycle_len = cycle.len() as i32;
            let sum = |offsets: &[i32]| offsets.iter().fold(0i32, |a, &b| a.wrapping_add(b));
            let full_cycles = (abs_frame_num - 1) / cycle_len;
            let position = (abs_frame_num - 1) % cycle_len;
            expected = full_cycles
                .wrapping_mul(sum(cycle))
                .wrapping_add(sum(&cycle[..=position as usize]));
        }
        if !is_reference {
            expected = expected.wrapping_add(sps.offset_for_non_ref_pic);
        }
        let [delta_top, delta_bottom] = header.delta_pic_order_cnt;
        let top = expected.wrapping_add(delta_top);
        PicOrderCnt {
            top,
            bottom: top
                .wrapping_add(sps.offset_for_top_to_bottom_field)
                .wrapping_add(delta_bottom),
        }
    }

    /// Infers the frames that are missing before the current one (section 8.2.5.2), if the stream
    /// left them out on purpose.
    fn fill_frame_num_gap(
        &mut self,
        header: &SliceHeader,
        sps: &Sps,
        output: &mut Vec<T>,
    ) -> Result<()> {
        let max = sps.max_frame_num();
        let previous = u32::from(self.prev_ref_frame_num);
        let current = u32::from(header.frame_num);
        if current == previous {
            return Ok(());
        }
        let missing = (current + max - previous - 1) % max;
        if missing > 0 && !sps.gaps_in_frame_num_value_allowed_flag {
            return Err(Error::MissingReference);
        }
        // Earlier frames would be pushed out by later ones again.
        for distance in (1..=missing.min(sps.max_num_ref_frames.into())).rev() {
            let inferred = SliceHeader {
                nal_ref_idc: 1,
                frame_num: ((current + max - distance) % max) as u16,
                ..SliceHeader::default()
            };
            let poc = if sps.pic_order_cnt_type == 0 {
                PicOrderCnt::default()
            } else {
                self.pic_order_cnt(&inferred, sps)
            };
            let frame = Frame {
                picture: None,
                frame_num: inferred.frame_num,
                poc,
                reference: Some(ReferenceKind::ShortTerm),
                needs_output: false,
            };
            self.push(frame, sps, output);
            self.prev_frame_num = inferred.frame_num;
            self.prev_ref_frame_num = inferred.frame_num;
        }
        Ok(())
    }

    /// Removes the oldest short-term references until there is space for another reference
    /// (section 8.2.5.3).
    fn slide_window(&mut self, sps: &Sps) {
        let max = usize::from(sps.max_num_ref_frames).max(1);
        while self.frames.iter().filter(|f| f.reference.is_some()).count() >= max {
            // References are stored in decoding order.
            let oldest = self
                .frames
                .iter_mut()
                .find(|f| f.reference == Some(ReferenceKind::ShortTerm));
            match oldest {
                Some(frame) => frame.reference = None,
                None => break,
            }
        }
    }

    /// Executes a memory management operation (section 8.2.5.4). Returns the long-term index of the
    /// current picture if the operation assigns one.
    fn manage_memory(
        &mut self,
        sps: &Sps,
        frame_num: u16,
        operation: &MemoryManagement,
    ) -> Result<Option<u8>> {
        let long_term_idx = operation.long_term_frame_idx;
        let short_term = |frame: &Frame<T>| {
            let difference = operation.difference_of_pic_nums_minus1 as i32 + 1;
            frame.pic_num(sps, frame_num) == Some(i32::from(frame_num) - difference)
        };
        match operation.memory_management_control_operation {
            1 => {
                // Some encoders also remove references that are already gone, which is harmless.
                if let Some(frame) = self.frames.iter_mut().find(|f| short_term(f)) {
                    frame.reference = None;
                }
            }
            2 => {
                let idx = operation.long_term_pic_num;
                self.forget_long_term(|i| u32::from(i) == idx);
            }
            3 => {
                let position = self.frames.iter().position(short_term);
                let position = position.ok_or(Error::MissingReference)?;
                self.forget_long_term(|i| i == long_term_idx);
                self.frames[position].reference = Some(ReferenceKind::LongTerm(long_term_idx));
            }
            4 => {
                let limit = operation.max_long_term_frame_idx_plus1;
                self.forget_long_term(|i| i >= limit);
            }
            5 => {
                for frame in &mut self.frames {
                    frame.reference = None;
                }
            }
            _ => {
                self.forget_long_term(|i| i == long_term_idx);
                return Ok(Some(long_term_idx));
            }
        }
        Ok(None)
    }

    fn forget_long_term(&mut self, matches: impl Fn(u8) -> bool) {
        for frame in &mut self.frames {
            if frame.long_term_idx().is_some_and(&matches) {
                frame.reference = None;
            }
        }
    }

    /// Returns the indices of all frames for which `key` returns a value, sorted by it.
    fn sorted_by_key(&self, key: impl Fn(&Frame<T>) -> Option<i64>) -> Vec<usize> {
        let mut keyed: Vec<(i64, usize)> = self
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, frame)| Some((key(frame)?, i)))
            .collect();
        keyed.sort_unstable();
        keyed.into_iter().map(|(_, i)| i).collect()
    }

    fn long_term_by_index(&self) -> Vec<usize> {
        self.sorted_by_key(|f| f.long_term_idx().map(i64::from))
    }

    /// Newest short-term references first, then long-term references (section 8.2.4.2.1).
    fn initial_p_list(&self, sps: &Sps, frame_num: u16) -> Vec<usize> {
        let mut list = self.sorted_by_key(|f| Some(-i64::from(f.pic_num(sps, frame_num)?)));
        list.extend(self.long_term_by_index());
        list
    }

    /// References in order of their distance before (list 0) or after (list 1) the current picture,
    /// then those on the other side, and then long-term references (section 8.2.4.2.3).
    fn initial_b_lists(&self, current_poc: i32) -> [Vec<usize>; 2] {
        let distance = |frame: &Frame<T>| {
            let is_available =
                frame.reference == Some(ReferenceKind::ShortTerm) && frame.picture.is_some();
            is_available.then(|| i64::from(frame.poc.frame()) - i64::from(current_poc))
        };
        let before = self.sorted_by_key(|f| distance(f).filter(|&d| d < 0).map(|d| -d));
        let after = self.sorted_by_key(|f| distance(f).filter(|&d| d >= 0));
        let long_term = self.long_term_by_index();
        let list0 = [&before[..], &after, &long_term].concat();
        let mut list1 = [&after[..], &before, &long_term].concat();
        if list1.len() > 1 && list0 == list1 {
            list1.swap(0, 1);
        }
        [list0, list1]
    }

    /// Applies the modifications from the slice header (section 8.2.4.3).
    fn modify_list(
        &self,
        sps: &Sps,
        frame_num: u16,
        initial: Vec<usize>,
        len: usize,
        modifications: &[RefPicListModification],
    ) -> Result<Vec<Option<usize>>> {
        let mut list: Vec<Option<usize>> = initial.into_iter().map(Some).collect();
        list.resize(len, None);
        let max_pic_num = sps.max_frame_num() as i32;
        let mut predicted = i32::from(frame_num);
        for (position, modification) in modifications.iter().enumerate().take(len) {
            let found = if modification.modification_of_pic_nums_idc == 2 {
                self.frames
                    .iter()
                    .position(|f| f.long_term_idx().map(u32::from) == Some(modification.value))
            } else {
                let difference = modification.value as i32 + 1;
                predicted = if modification.modification_of_pic_nums_idc == 0 {
                    predicted - difference
                } else {
                    predicted + difference
                }
                .rem_euclid(max_pic_num);
                let pic_num = if predicted > i32::from(frame_num) {
                    predicted - max_pic_num
                } else {
                    predicted
                };
                self.frames
                    .iter()
                    .position(|f| f.pic_num(sps, frame_num) == Some(pic_num))
            };
            let found = found.ok_or(Error::MissingReference)?;
            list.insert(position, Some(found));
            // Remove the entry from its old position, or else the last one.
            let old = (position + 1..len).find(|&i| list[i] == Some(found));
            list.remove(old.unwrap_or(len));
        }
        Ok(list)
    }

    fn waiting(&self) -> impl Iterator<Item = &Frame<T>> {
        self.frames.iter().filter(|f| f.needs_output)
    }

    /// Stores a frame and outputs the pictures that don't have to or can't wait any longer.
    fn push(&mut self, frame: Frame<T>, sps: &Sps, output: &mut Vec<T>) {
        if frame.reference.is_some() {
            // Has no effect if memory management operations already made room.
            self.slide_window(sps);
        }
        self.frames.push(frame);
        self.remove_unused();
        while self.waiting().count() > self.max_reorder || self.frames.len() > self.capacity {
            if !self.output_next(output) {
                break;
            }
        }
    }

    fn output_all(&mut self, output: &mut Vec<T>) {
        while self.output_next(output) {}
    }

    /// Outputs the first waiting picture in output order. Returns whether there was one.
    fn output_next(&mut self, output: &mut Vec<T>) -> bool {
        let next = self
            .frames
            .iter_mut()
            .filter(|f| f.needs_output)
            .min_by_key(|f| f.poc.frame());
        let Some(frame) = next else {
            return false;
        };
        frame.needs_output = false;
        output.extend(frame.picture.clone());
        self.remove_unused();
        true
    }

    fn remove_unused(&mut self) {
        self.frames
            .retain(|f| f.needs_output || f.reference.is_some());
    }
}

//! Reference frames.

use super::{FrameHeader, NUM_REF_FRAMES, REFS_PER_FRAME};
use crate::error::{Error, Result};

/// Decoded picture buffer, which consists of eight slots.
///
/// For every frame, call [`begin_picture`](Self::begin_picture) with its header, look up its
/// [`references`](Self::references), and store the decoded picture with
/// [`end_picture`](Self::end_picture). Pictures are cloned for every slot that they are stored in,
/// so `T` should be a cheap handle such as an [`Arc`](std::sync::Arc).
///
/// Frames are output in decoding order, because AV1 transmits hidden frames and requests to show
/// them later instead of reordering the output.
#[derive(Debug, Clone)]
pub struct Dpb<T> {
    slots: [Option<T>; NUM_REF_FRAMES],
    current: Option<Current>,
}

/// The frame between [`Dpb::begin_picture`] and [`Dpb::end_picture`].
#[derive(Debug, Clone, Copy)]
struct Current {
    refresh_frame_flags: u8,
    show_frame: bool,
}

impl<T> Default for Dpb<T> {
    fn default() -> Self {
        Self {
            slots: Default::default(),
            current: None,
        }
    }
}

impl<T: Clone> Dpb<T> {
    /// Creates an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a frame. Returns whether it has to be decoded.
    ///
    /// If the header only requests to show an existing frame, that frame is appended to `output`,
    /// and there is nothing to decode. If the last frame was started but not stored, for example
    /// because decoding failed, frames that refer to it are rejected with
    /// [`Error::MissingReference`].
    pub fn begin_picture(&mut self, header: &FrameHeader, output: &mut Vec<T>) -> Result<bool> {
        self.abandon_picture();
        if let Some(existing) = header.show_existing_frame {
            let picture = self.slot(existing.frame_to_show_map_idx)?.clone();
            self.refresh(header.refresh_frame_flags, Some(&picture));
            output.push(picture);
            return Ok(false);
        }
        self.current = Some(Current {
            refresh_frame_flags: header.refresh_frame_flags,
            show_frame: header.show_frame,
        });
        if !header.frame_type.is_intra()
            && let Err(error) = self.references(header)
        {
            self.abandon_picture();
            return Err(error);
        }
        Ok(true)
    }

    /// Returns the reference pictures of an inter frame, in the order of `ref_frame_idx`.
    pub fn references(&self, header: &FrameHeader) -> Result<[&T; REFS_PER_FRAME]> {
        let mut references = [self.slot(header.ref_frame_idx[0])?; REFS_PER_FRAME];
        for (reference, &index) in references.iter_mut().zip(&header.ref_frame_idx) {
            *reference = self.slot(index)?;
        }
        Ok(references)
    }

    /// Returns all slots. Later frames can refer to any of them.
    #[must_use]
    pub fn slots(&self) -> &[Option<T>; NUM_REF_FRAMES] {
        &self.slots
    }

    /// Returns the picture in slot `index`.
    pub(super) fn slot(&self, index: u8) -> Result<&T> {
        let slot = self.slots.get(usize::from(index));
        slot.and_then(Option::as_ref).ok_or(Error::MissingReference)
    }

    /// Stores the current frame, and appends it to `output` if it is shown.
    pub fn end_picture(&mut self, picture: T, output: &mut Vec<T>) -> Result<()> {
        let current = self.current.take().ok_or(Error::MissingReference)?;
        self.refresh(current.refresh_frame_flags, Some(&picture));
        if current.show_frame {
            output.push(picture);
        }
        Ok(())
    }

    /// Empties the slots that the current frame was supposed to replace.
    pub(super) fn abandon_picture(&mut self) {
        if let Some(current) = self.current.take() {
            self.refresh(current.refresh_frame_flags, None);
        }
    }

    /// Replaces the slots whose bits are set in `flags`.
    pub(super) fn refresh(&mut self, flags: u8, picture: Option<&T>) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if flags >> i & 1 != 0 {
                *slot = picture.cloned();
            }
        }
    }
}

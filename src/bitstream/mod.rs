//! Header parsing, header writing, and reference picture management for H.264, HEVC, and AV1.
//!
//! This is everything around the actual pixel coding, which is left to hardware: hardware decoders
//! have to be given the parsed headers and reference pictures of every frame, and most hardware
//! encoders only produce the data that follows the headers.
//!
//! Each codec module has the same parts:
//! - A `Parser` that keeps the state shared between headers and parses one unit at a time.
//! - A struct per header, whose fields have the names used in the codec specification. Fields
//!   that are absent from the bitstream have the value the specification infers. Everything
//!   except slice data can be written back with `write`.
//! - A `Dpb` that stores decoded pictures of any type, tells which of them a picture refers to,
//!   and returns them in output order.
//!
//! Parsers accept untrusted input. Malformed headers and dimensions above
//! [`MAX_DIMENSION`] are errors.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::frame::MAX_DIMENSION;

pub mod av1;
pub mod h264;
pub mod hevc;
pub mod levels;
pub mod nal;
mod syntax;
mod vui;

pub use nal::{NalUnits, PackedSliceHeader, SliceDataPosition, nal_units};
pub use vui::{ChromaLocInfo, ColourDescription, CropRect, VideoSignalType};

/// Prediction type of a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceKind {
    /// Predicted from up to one reference picture per block.
    P,
    /// Predicted from up to two reference pictures per block.
    B,
    /// Not predicted from other pictures.
    I,
}

/// Checks the size of a 4:2:0 stream to write headers for.
pub(crate) fn check_even_dimensions(width: u32, height: u32) -> Result<()> {
    let reason = if width == 0 || height == 0 {
        "dimensions must be non-zero"
    } else if width > MAX_DIMENSION || height > MAX_DIMENSION {
        "dimension exceeds MAX_DIMENSION"
    } else if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        "4:2:0 streams must have even dimensions"
    } else {
        return Ok(());
    };
    Err(Error::InvalidDimensions {
        width,
        height,
        reason,
    })
}

/// Stores a parameter set at index `id` of `table`.
fn store<T>(table: &mut Vec<Option<Arc<T>>>, id: u8, value: &Arc<T>) {
    let id = usize::from(id);
    if table.len() <= id {
        table.resize(id + 1, None);
    }
    table[id] = Some(Arc::clone(value));
}

/// Returns the parameter set at index `id` of `table`.
fn find<'a, T>(kind: &'static str, table: &'a [Option<Arc<T>>], id: u8) -> Result<&'a Arc<T>> {
    table
        .get(usize::from(id))
        .and_then(Option::as_ref)
        .ok_or(Error::MissingParameterSet { kind, id })
}

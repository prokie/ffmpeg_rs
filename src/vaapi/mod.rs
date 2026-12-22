//! Hardware encoding and decoding on Linux with VA-API, which AMD and Intel GPUs support.
//!
//! [`Display`] is the entry point: it opens a GPU, and tells what the GPU can do.
//!
//! libva is loaded at runtime, so programs also start on systems without it.

mod converter;
mod decoder;
mod display;
mod dma_buf;
mod encoder;
mod ffi;
mod surface;

pub use crate::common::{Capability, DecoderConfig, EncoderConfig, StageTimes};
pub use crate::dma_buf::{DmaBuf, DmaBufPlane};
pub use decoder::{DecodedSurface, Decoder};
pub use display::Display;
pub use encoder::Encoder;
pub use surface::SurfaceFrame;

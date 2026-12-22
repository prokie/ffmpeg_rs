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

pub use decoder::{DecodedSurface, Decoder, DecoderConfig};
pub use display::{Capability, Display};
pub use dma_buf::{DmaBuf, DmaBufPlane};
pub use encoder::{Encoder, EncoderConfig, StageTimes};
pub use surface::SurfaceFrame;

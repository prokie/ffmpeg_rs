//! Hardware encoding and decoding on Linux with Vulkan Video, for NVIDIA GPUs, whose driver has no
//! VA-API support.
//!
//! [`Device`] is the entry point: it opens a GPU, and tells what the GPU can do. H.264 and HEVC are
//! supported.
//!
//! The Vulkan loader is opened at runtime, so programs also start on systems without it.

mod commands;
mod converter;
mod decoder;
mod device;
mod dma_buf;
mod encoder;
mod ffi;
mod h264;
mod hevc;
mod image;
mod memory;
mod profile;
mod session;

pub use crate::common::{Capability, DecoderConfig, EncoderConfig, StageTimes};
pub use crate::dma_buf::{DmaBuf, DmaBufPlane};
pub use decoder::{DecodedImage, Decoder};
pub use device::Device;
pub use encoder::Encoder;
pub use image::ImageFrame;

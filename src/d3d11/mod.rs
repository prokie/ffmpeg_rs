//! Hardware encoding and decoding on Windows with Direct3D 11, which GPUs of all vendors support.
//!
//! [`Device`] is the entry point: it opens a GPU, and tells what the GPU can do.
//!
//! Decoders use the video decoding functions of Direct3D 11 (D3D11VA) with the parsers of
//! [`bitstream`](crate::bitstream). Encoders are the Media Foundation transforms that GPU drivers
//! install. The DLLs are loaded at runtime, so programs also start on editions of Windows without
//! Media Foundation.

mod converter;
mod decoder;
mod device;
mod encoder;
mod ffi;
mod shared;
mod texture;

pub use crate::hardware::{Capability, DecoderConfig, EncoderConfig, StageTimes};
pub use decoder::{DecodedTexture, Decoder};
pub use device::Device;
pub use encoder::Encoder;
pub use shared::SharedTexture;
pub use texture::TextureFrame;

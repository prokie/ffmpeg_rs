//! Pure-Rust video processing library with limited-range BT.709 color conversion and scaling,
//! H.264, HEVC, and AV1 header processing, and hardware encoding and decoding on Linux and Windows.
//!
//! The features `software-h264` and `software-av1` add encoders and decoders for the CPU.

pub mod bitstream;
pub mod codec;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod common;
#[cfg(target_os = "windows")]
pub mod d3d11;
#[cfg(target_os = "linux")]
mod dma_buf;
pub mod error;
pub mod frame;
#[cfg(target_os = "linux")]
mod linux;
pub mod scaler;
#[cfg(all(
    any(feature = "software-av1", feature = "software-h264"),
    any(target_os = "linux", target_os = "windows")
))]
pub mod software;
#[cfg(target_os = "linux")]
pub mod vaapi;
#[cfg(target_os = "linux")]
pub mod vulkan;

#[cfg(all(
    feature = "ffmpeg-oracle",
    any(target_os = "linux", target_os = "windows")
))]
#[doc(hidden)]
pub mod ffmpeg_oracle;

pub use codec::{Codec, DecodedFrame, EncodedPacket, VideoDecoder, VideoEncoder};
pub use error::{Error, Result};
pub use frame::{
    ColorRange, ColorSpace, CpuFrame, CpuFrameMut, CpuFrameRef, FrameDesc, MAX_DIMENSION,
    PixelFormat, PlaneLayout,
};
pub use scaler::{CpuScaler, ScaleFilter, ScalerConfig, VideoScaler};

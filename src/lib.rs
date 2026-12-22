//! Pure-Rust video processing library with limited-range BT.709 color conversion and scaling,
//! H.264, HEVC, and AV1 header processing, and hardware encoding and decoding on Linux and Windows.

pub mod bitstream;
pub mod codec;
#[cfg(target_os = "windows")]
pub mod d3d11;
pub mod error;
pub mod frame;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod hardware;
pub mod scaler;
#[cfg(target_os = "linux")]
pub mod vaapi;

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

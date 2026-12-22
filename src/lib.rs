//! Pure-Rust video processing library with limited-range BT.709 color conversion and scaling,
//! H.264, HEVC, and AV1 header processing, and hardware encoding and decoding on Linux.

pub mod bitstream;
pub mod codec;
pub mod error;
pub mod frame;
pub mod scaler;
#[cfg(target_os = "linux")]
pub mod vaapi;

#[cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]
#[doc(hidden)]
pub mod ffmpeg_oracle;

pub use codec::{Codec, DecodedFrame, EncodedPacket, VideoDecoder, VideoEncoder};
pub use error::{Error, Result};
pub use frame::{
    ColorRange, ColorSpace, CpuFrame, CpuFrameMut, CpuFrameRef, FrameDesc, MAX_DIMENSION,
    PixelFormat, PlaneLayout,
};
pub use scaler::{CpuScaler, ScaleFilter, ScalerConfig, VideoScaler};

//! Pure-Rust video processing library with limited-range BT.709 color conversion and scaling.

pub mod error;
pub mod frame;
pub mod scaler;

#[cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]
#[doc(hidden)]
pub mod ffmpeg_oracle;

pub use error::{Error, Result};
pub use frame::{
    ColorRange, ColorSpace, CpuFrame, CpuFrameMut, CpuFrameRef, FrameDesc, MAX_DIMENSION,
    PixelFormat, PlaneLayout,
};
pub use scaler::{CpuScaler, ScaleFilter, ScalerConfig, VideoScaler};

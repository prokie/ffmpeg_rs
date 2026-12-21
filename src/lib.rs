//! Pure-Rust video processing library (in progress).

#[cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]
#[doc(hidden)]
pub mod ffmpeg_oracle;

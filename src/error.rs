//! Error types for video frame validation and color conversion/scaling.

use std::fmt;

use crate::frame::PixelFormat;

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by frame construction and video scaling operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Frame dimensions are zero, exceed library limits, or violate format alignment.
    InvalidDimensions {
        /// Requested frame width in pixels.
        width: u32,
        /// Requested frame height in pixels.
        height: u32,
        /// Human-readable reason for rejection.
        reason: &'static str,
    },
    /// Supplied plane slice count does not match the pixel format.
    InvalidPlaneCount {
        /// Target pixel format.
        format: PixelFormat,
        /// Expected number of planes for `format`.
        expected: usize,
        /// Actual number of planes supplied.
        actual: usize,
    },
    /// A plane stride is smaller than the minimum row width in bytes.
    InvalidStride {
        /// Zero-based plane index.
        plane: usize,
        /// Supplied stride in bytes.
        stride: usize,
        /// Minimum required stride in bytes.
        min_stride: usize,
    },
    /// A plane buffer is too small for its dimensions and stride.
    BufferTooSmall {
        /// Zero-based plane index.
        plane: usize,
        /// Supplied buffer length in bytes.
        len: usize,
        /// Minimum required buffer length in bytes.
        required: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions {
                width,
                height,
                reason,
            } => write!(f, "invalid frame dimensions {width}x{height}: {reason}"),
            Self::InvalidPlaneCount {
                format,
                expected,
                actual,
            } => write!(
                f,
                "invalid plane count for {format:?}: expected {expected}, got {actual}"
            ),
            Self::InvalidStride {
                plane,
                stride,
                min_stride,
            } => write!(
                f,
                "invalid stride for plane {plane}: stride {stride} < minimum {min_stride}"
            ),
            Self::BufferTooSmall {
                plane,
                len,
                required,
            } => write!(
                f,
                "buffer too small for plane {plane}: length {len} < required {required}"
            ),
        }
    }
}

impl std::error::Error for Error {}

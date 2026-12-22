//! Error types for frame validation, color conversion/scaling, bitstream parsing/writing, and
//! encoding/decoding.

use std::fmt;

use crate::frame::PixelFormat;

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by this library.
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
    /// A bitstream ended in the middle of a header.
    Truncated {
        /// Name of the syntax element that could not be read.
        element: &'static str,
    },
    /// A syntax element has a value that its codec specification does not allow.
    InvalidSyntax {
        /// Name of the syntax element, as in the codec specification.
        element: &'static str,
        /// The offending value.
        value: i64,
    },
    /// A bitstream uses a codec feature that this library does not implement.
    Unsupported(&'static str),
    /// A header refers to a parameter set that has not been received.
    MissingParameterSet {
        /// Kind of parameter set, e.g. `"SPS"`.
        kind: &'static str,
        /// Identifier of the missing parameter set.
        id: u8,
    },
    /// A picture refers to a picture that is not in the decoded picture buffer, because decoding
    /// did not start at a keyframe or because packets were lost. Decoding can resume at the next
    /// keyframe.
    MissingReference,
    /// A setting of an encoder has a value that makes no sense or that nothing supports.
    InvalidSetting(&'static str),
    /// This system has no hardware, driver, or library for the requested operation.
    NotAvailable(&'static str),
    /// A hardware driver or codec library reported an error.
    Driver {
        /// Name of the function that failed.
        function: &'static str,
        /// Error message of the driver or library.
        message: &'static str,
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
            Self::Truncated { element } => {
                write!(f, "bitstream ended while reading {element}")
            }
            Self::InvalidSyntax { element, value } => {
                write!(f, "invalid bitstream value for {element}: {value}")
            }
            Self::Unsupported(feature) => write!(f, "unsupported bitstream feature: {feature}"),
            Self::MissingParameterSet { kind, id } => write!(f, "missing {kind} with id {id}"),
            Self::MissingReference => write!(f, "missing reference picture"),
            Self::InvalidSetting(problem) => write!(f, "invalid setting: {problem}"),
            Self::NotAvailable(what) => write!(f, "not available: {what}"),
            Self::Driver { function, message } => write!(f, "{function} failed: {message}"),
        }
    }
}

impl std::error::Error for Error {}

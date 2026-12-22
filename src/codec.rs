//! Codec identifiers and the packet and frame types that encoders and decoders exchange.

use crate::frame::CpuFrame;

/// Video codecs supported by this library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264 / AVC, as an Annex-B byte stream.
    H264,
    /// H.265 / HEVC, as an Annex-B byte stream.
    Hevc,
    /// AV1, as a sequence of OBUs with size fields (the "low-overhead" format).
    Av1,
}

/// One encoded access unit (H.264, HEVC) or temporal unit (AV1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPacket {
    /// Bitstream bytes in the format documented on [`Codec`].
    pub data: Vec<u8>,
    /// Presentation timestamp in microseconds.
    pub pts_us: u64,
    /// Whether decoding can start at this packet.
    pub is_keyframe: bool,
}

/// A decoded picture in CPU memory, cropped to its display size.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Pixels of the picture.
    pub frame: CpuFrame,
    /// Presentation timestamp in microseconds, taken from the packet that contained the picture.
    pub pts_us: u64,
}

//! Interfaces of encoders and decoders, and the types they exchange.

use crate::error::Result;
use crate::frame::{CpuFrame, CpuFrameRef};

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

/// Compresses frames without delay: every frame results in one packet.
pub trait VideoEncoder: Send {
    /// Returns the codec of the packets.
    fn codec(&self) -> Codec;

    /// Makes the next frame a keyframe, for example because a receiver lost a packet.
    fn request_keyframe(&mut self);

    /// Changes the bitrate from the next frame on.
    fn set_bitrate(&mut self, bits_per_second: u32) -> Result<()>;

    /// Changes the size of the video from the next frame on, which will be a keyframe.
    fn set_dimensions(&mut self, width: u32, height: u32) -> Result<()>;

    /// Encodes one frame. Its format and size are converted to those of the video if necessary.
    fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket>;
}

/// Decompresses packets.
pub trait VideoDecoder: Send {
    /// Returns the codec of the packets.
    fn codec(&self) -> Codec;

    /// Decodes one packet, and returns the pictures that are ready, in output order.
    ///
    /// After an error, packets are rejected with [`Error::MissingReference`] until the next
    /// keyframe, so the sender should be asked for one. Most AV1 streams contain nothing that shows
    /// if a packet is missing, so [`flush`](Self::flush) has to be called after a loss.
    ///
    /// [`Error::MissingReference`]: crate::Error::MissingReference
    fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>>;

    /// Returns the pictures that were not output yet. The next packet has to be a keyframe.
    fn flush(&mut self) -> Result<Vec<DecodedFrame>>;
}

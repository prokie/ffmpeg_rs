//! Encoding and decoding on the CPU, for systems whose GPU doesn't support a codec.
//!
//! - H.264 encoding and decoding with OpenH264 (feature `software-h264`, needs a C++ compiler).
//! - AV1 decoding with `rav1d` (feature `software-av1`).
//!
//! Both contain a lot of assembly code. `software-av1` needs [NASM](https://nasm.us) in `PATH` to
//! build for x86, and OpenH264 is about 3 times slower without it.

#[cfg(feature = "software-av1")]
mod av1;
#[cfg(feature = "software-h264")]
mod h264;

pub use crate::common::{Capability, DecoderConfig, EncoderConfig, StageTimes};
#[cfg(feature = "software-h264")]
pub use h264::Encoder;

use crate::codec::{Codec, DecodedFrame, VideoDecoder};
use crate::error::{Error, Result};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};
use crate::scaler::{CpuScaler, VideoScaler};

/// Returns the codecs that [`Decoder`] supports. Which ones depends on the enabled features.
#[must_use]
pub fn decoders() -> Vec<Capability> {
    vec![
        #[cfg(feature = "software-h264")]
        h264::DECODER,
        #[cfg(feature = "software-av1")]
        av1::DECODER,
    ]
}

/// Returns the codecs that this module can encode. Which ones depends on the enabled features.
#[must_use]
pub fn encoders() -> Vec<Capability> {
    vec![
        #[cfg(feature = "software-h264")]
        h264::ENCODER,
    ]
}

/// A software decoder for 8-bit 4:2:0 video.
///
/// The size of the video is taken from the stream and can change at every keyframe. Pictures are
/// output as NV12. H.264 streams with B-frames are not supported.
pub struct Decoder {
    codec: Codec,
    decoder: Box<dyn CodecDecoder>,
    /// Pictures that were not returned yet because of an error.
    output: Vec<DecodedFrame>,
}

/// The part of a decoder that depends on the codec.
trait CodecDecoder: Send {
    /// Decodes one packet, and appends the pictures that are ready to `output`.
    fn decode(&mut self, packet: &[u8], pts_us: u64, output: &mut Vec<DecodedFrame>) -> Result<()>;

    /// Appends the pictures that were not output yet, and waits for the next keyframe.
    fn flush(&mut self, output: &mut Vec<DecodedFrame>);
}

impl Decoder {
    /// Creates a decoder.
    pub fn new(config: DecoderConfig) -> Result<Self> {
        let decoder: Box<dyn CodecDecoder> = match config.codec {
            #[cfg(feature = "software-h264")]
            Codec::H264 => Box::new(h264::Decoder::new(config.low_delay)),
            // The output order of AV1 is always explicit.
            #[cfg(feature = "software-av1")]
            Codec::Av1 => Box::new(av1::Decoder::new()?),
            _ => {
                return Err(Error::NotAvailable(
                    "there is no software decoder for this codec",
                ));
            }
        };
        Ok(Self {
            codec: config.codec,
            decoder,
            output: Vec::new(),
        })
    }
}

impl VideoDecoder for Decoder {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>> {
        let result = self.decoder.decode(data, pts_us, &mut self.output);
        if result.is_err() {
            // Later pictures refer to the one that is missing now.
            self.decoder.flush(&mut self.output);
        }
        result.map(|()| std::mem::take(&mut self.output))
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>> {
        self.decoder.flush(&mut self.output);
        Ok(std::mem::take(&mut self.output))
    }
}

/// A YUV420P picture in the memory of a decoder library.
struct Picture {
    size: (u32, u32),
    planes: [*const u8; 3],
    /// Bytes from one row to the next, for luma and for both chroma planes.
    strides: [usize; 2],
}

impl Picture {
    /// Copies the picture and converts it to NV12.
    ///
    /// # Safety
    ///
    /// All rows of the planes must be readable, and must not change until this returns.
    unsafe fn to_nv12(&self, scaler: &mut CpuScaler) -> Result<CpuFrame> {
        let (width, height) = self.size;
        let (layouts, _) = PixelFormat::Yuv420p.plane_layouts(width, height)?;
        let mut planes = [&[][..]; 3];
        let strides = [self.strides[0], self.strides[1], self.strides[1]];
        for (p, plane) in planes.iter_mut().enumerate() {
            let len = layouts[p].required_bytes(p, strides[p])?;
            // SAFETY: the caller guarantees that all rows are readable, and `len` ends with the
            // last one.
            *plane = unsafe { std::slice::from_raw_parts(self.planes[p], len) };
        }
        let source = CpuFrameRef::new(width, height, PixelFormat::Yuv420p, &planes, &strides)?;
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12)?;
        scaler.scale(&source, &mut frame.as_mut())?;
        Ok(frame)
    }
}

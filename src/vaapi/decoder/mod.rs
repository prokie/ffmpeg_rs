//! Hardware decoders.

use std::sync::Arc;

use super::display::{Buffer, Config, Context, Display};
use super::ffi::*;
use super::surface::{PooledSurface, SurfaceFrame, SurfacePool};
use crate::codec::{Codec, DecodedFrame, VideoDecoder};
use crate::error::{Error, Result};

mod av1;
mod h264;
mod hevc;

/// Settings of a [`Decoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderConfig {
    /// The codec of the packets.
    pub codec: Codec,
    /// Output every picture as soon as it is decoded. This avoids delays for streams that have no
    /// B-frames but don't say so. Streams with B-frames are output in the wrong order.
    pub low_delay: bool,
}

/// A decoded picture in GPU memory.
#[derive(Debug, Clone)]
pub struct DecodedSurface {
    /// The picture.
    pub frame: SurfaceFrame,
    /// Presentation timestamp in microseconds, taken from the packet that contained the picture.
    pub pts_us: u64,
}

/// A hardware decoder for 8-bit 4:2:0 video.
///
/// The size of the video is taken from the stream and can change at every keyframe. Pictures are
/// output as NV12.
pub struct Decoder {
    codec: Codec,
    decoder: Box<dyn CodecDecoder>,
    /// Pictures that were not returned yet because of an error.
    output: Vec<DecodedSurface>,
}

/// The part of a decoder that depends on the codec.
trait CodecDecoder: Send {
    /// Decodes one packet, and appends the pictures that are ready to `output`.
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedSurface>,
    ) -> Result<()>;

    /// Appends the pictures that were not output yet, and waits for the next keyframe.
    fn flush(&mut self, output: &mut Vec<DecodedSurface>);
}

impl Decoder {
    /// Creates a decoder. Hardware resources are allocated when the first packet arrives.
    pub fn new(display: &Display, config: DecoderConfig) -> Result<Self> {
        let capabilities = display.decoders();
        if !capabilities.iter().any(|c| c.codec == config.codec) {
            return Err(Error::NotAvailable("the GPU cannot decode this codec"));
        }
        let display = display.clone();
        Ok(Self {
            codec: config.codec,
            decoder: match config.codec {
                Codec::H264 => Box::new(h264::Decoder::new(display, config.low_delay)),
                Codec::Hevc => Box::new(hevc::Decoder::new(display, config.low_delay)),
                // The output order of AV1 is always explicit.
                Codec::Av1 => Box::new(av1::Decoder::new(display)),
            },
            output: Vec::new(),
        })
    }

    /// Like [`VideoDecoder::decode`], but leaves the pictures in GPU memory and does not wait for
    /// the GPU to finish them.
    pub fn decode_to_surfaces(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedSurface>> {
        let result = self.decoder.decode(data, pts_us, &mut self.output);
        if result.is_err() {
            // Later pictures refer to the one that is missing now.
            self.decoder.flush(&mut self.output);
        }
        result.map(|()| std::mem::take(&mut self.output))
    }

    /// Like [`VideoDecoder::flush`], but leaves the pictures in GPU memory.
    pub fn flush_to_surfaces(&mut self) -> Vec<DecodedSurface> {
        self.decoder.flush(&mut self.output);
        std::mem::take(&mut self.output)
    }
}

impl VideoDecoder for Decoder {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.decode_to_surfaces(data, pts_us)?)
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.flush_to_surfaces())
    }
}

fn copy_to_cpu(surfaces: Vec<DecodedSurface>) -> Result<Vec<DecodedFrame>> {
    let copy = |surface: DecodedSurface| {
        Ok(DecodedFrame {
            frame: surface.frame.to_cpu()?,
            pts_us: surface.pts_us,
        })
    };
    surfaces.into_iter().map(copy).collect()
}

/// A hardware decoder for pictures of one size.
struct Session {
    context: Context,
    surfaces: SurfacePool,
}

impl Session {
    /// Creates a decoder for the first of `profiles` that the hardware supports.
    fn new(display: &Display, profiles: &[VAProfile], (width, height): (u32, u32)) -> Result<Self> {
        let profile = profiles
            .iter()
            .copied()
            .find(|&profile| display.entrypoints(profile).contains(&VAEntrypointVLD))
            .ok_or(Error::NotAvailable("the GPU cannot decode this profile"))?;
        let (max_width, max_height) = display.max_size(profile, VAEntrypointVLD);
        if width > max_width || height > max_height {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "larger than the GPU can decode",
            });
        }
        let format = (VAConfigAttribRTFormat, VA_RT_FORMAT_YUV420);
        let config = Config::new(display, profile, VAEntrypointVLD, &[format])?;
        Ok(Self {
            context: Context::new(config, width, height)?,
            surfaces: SurfacePool::new(display, width, height),
        })
    }

    /// Returns the decoder in `session`, which is replaced if `size` has changed.
    fn prepare<'a>(
        session: &'a mut Option<Self>,
        display: &Display,
        profiles: &[VAProfile],
        size: (u32, u32),
    ) -> Result<&'a Self> {
        session.take_if(|session| session.surfaces.size() != size);
        match session {
            Some(session) => Ok(session),
            none => Ok(none.insert(Self::new(display, profiles, size)?)),
        }
    }
}

/// The parameters and data of a picture, which are submitted together.
struct Job {
    target: Arc<PooledSurface>,
    buffers: Vec<Buffer>,
}

impl Job {
    /// Adds slices, which are parts of `data`.
    fn add_slices<T: Parameters>(
        &mut self,
        context: &Context,
        parameters: &[T],
        data: &[u8],
    ) -> Result<()> {
        self.buffers.push(context.parameter_list(parameters)?);
        self.buffers
            .push(context.bitstream(VASliceDataBufferType, data)?);
        Ok(())
    }
}

/// Reorders a square block of values from a diagonal scan to rows.
///
/// `goes_up` returns whether the scan of a diagonal ends in the top right.
fn raster_order<const N: usize>(list: &[u8], goes_up: impl Fn(usize) -> bool) -> [u8; N] {
    let size = N.isqrt();
    let mut out = [0; N];
    let mut values = list.iter();
    for diagonal in 0..2 * size - 1 {
        let (first, last) = (diagonal.saturating_sub(size - 1), diagonal.min(size - 1));
        for (i, &value) in (first..=last).zip(&mut values) {
            let x = if goes_up(diagonal) {
                i
            } else {
                first + last - i
            };
            out[(diagonal - x) * size + x] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_are_reordered() {
        let scan: [u8; 16] = std::array::from_fn(|i| i as u8);
        // Table 6-2 of the H.264 specification, and section 6.5.3 of the HEVC specification.
        let zigzag = [0, 1, 5, 6, 2, 4, 7, 12, 3, 8, 11, 13, 9, 10, 14, 15];
        let up_right = [0, 2, 5, 9, 1, 4, 8, 12, 3, 7, 11, 14, 6, 10, 13, 15];
        assert_eq!(raster_order(&scan, |diagonal| diagonal % 2 == 0), zigzag);
        assert_eq!(raster_order(&scan, |_| true), up_right);
    }
}

//! Hardware decoders.

use std::ptr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::device::{Device, decoder_profile};
use super::ffi::*;
use super::texture::{PooledTexture, TextureFrame, TexturePool};
use crate::codec::{Codec, DecodedFrame, VideoDecoder};
use crate::error::{Error, Result};
use crate::hardware::DecoderConfig;

mod av1;
mod h264;
mod hevc;
mod pool;

use pool::PooledDecoder;

/// A decoded picture in GPU memory.
#[derive(Debug, Clone)]
pub struct DecodedTexture {
    /// The picture.
    pub frame: TextureFrame,
    /// Presentation timestamp in microseconds, taken from the packet that contained the picture.
    pub pts_us: u64,
}

/// A hardware decoder for 8-bit 4:2:0 video.
///
/// The size of the video is taken from the stream and can change at every keyframe. Pictures are
/// output as NV12.
///
/// AMD's driver (tested with 32.0.32031) can lose pictures without an error while decoders for
/// different codecs exist at the same time in a process, and one of them is for AV1. Drop the old
/// decoder before creating one for another codec. Several decoders for the same codec, encoders for
/// all codecs, and other processes are no problem.
///
/// The same happens after releasing an AV1 decoder, so on AMD GPUs the hardware resources of AV1
/// decoders (about 50 MB for 1920x1080) are kept until the process ends. They are used again for
/// videos of the same size on the same [`Device`], so use one device for all videos. These unused
/// decoders don't affect decoders for other codecs.
pub struct Decoder {
    codec: Codec,
    decoder: Box<dyn CodecDecoder>,
    /// Pictures that were not returned yet because of an error.
    output: Vec<DecodedTexture>,
}

/// The part of a decoder that depends on the codec.
trait CodecDecoder: Send {
    /// Decodes one packet, and appends the pictures that are ready to `output`.
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedTexture>,
    ) -> Result<()>;

    /// Appends the pictures that were not output yet, and waits for the next keyframe.
    fn flush(&mut self, output: &mut Vec<DecodedTexture>);
}

impl Decoder {
    /// Creates a decoder. Hardware resources are allocated when the first packet arrives.
    pub fn new(device: &Device, config: DecoderConfig) -> Result<Self> {
        let capabilities = device.decoders();
        if !capabilities.iter().any(|c| c.codec == config.codec) {
            return Err(Error::NotAvailable("the GPU cannot decode this codec"));
        }
        let device = device.clone();
        Ok(Self {
            codec: config.codec,
            decoder: match config.codec {
                Codec::H264 => Box::new(h264::Decoder::new(device, config.low_delay)),
                Codec::Hevc => Box::new(hevc::Decoder::new(device, config.low_delay)),
                // The output order of AV1 is always explicit.
                Codec::Av1 => Box::new(av1::Decoder::new(device)),
            },
            output: Vec::new(),
        })
    }

    /// Like [`VideoDecoder::decode`], but leaves the pictures in GPU memory and does not wait for
    /// the GPU to finish them.
    ///
    /// The decoder has a few more pictures than the video needs. It returns
    /// [`Error::NotAvailable`] if too many of them are kept.
    pub fn decode_to_textures(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedTexture>> {
        let result = self.decoder.decode(data, pts_us, &mut self.output);
        if result.is_err() {
            // Later pictures refer to the one that is missing now.
            self.decoder.flush(&mut self.output);
        }
        result.map(|()| std::mem::take(&mut self.output))
    }

    /// Like [`VideoDecoder::flush`], but leaves the pictures in GPU memory.
    pub fn flush_to_textures(&mut self) -> Vec<DecodedTexture> {
        self.decoder.flush(&mut self.output);
        std::mem::take(&mut self.output)
    }
}

impl VideoDecoder for Decoder {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.decode_to_textures(data, pts_us)?)
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.flush_to_textures())
    }
}

fn copy_to_cpu(textures: Vec<DecodedTexture>) -> Result<Vec<DecodedFrame>> {
    let copy = |texture: DecodedTexture| {
        Ok(DecodedFrame {
            frame: texture.frame.to_cpu()?,
            pts_us: texture.pts_us,
        })
    };
    textures.into_iter().map(copy).collect()
}

/// How many pictures a decoder has in addition to those that the video needs: the current one,
/// and some that the application keeps for a while.
const ADDITIONAL_TEXTURES: usize = 1 + 4;

/// How long the GPU may take until it accepts another picture.
const TIMEOUT: Duration = Duration::from_secs(2);

/// A hardware decoder for pictures of one size.
struct Session {
    device: Device,
    decoder: PooledDecoder,
    textures: TexturePool,
    /// Size of the pictures in the bitstream.
    size: (u32, u32),
    /// How many pictures the video needs.
    dpb_size: usize,
    /// Identifies pictures in error reports of the driver, which must not be zero.
    feedback_number: u32,
}

impl Session {
    fn new(device: &Device, codec: Codec, size: (u32, u32), dpb_size: usize) -> Result<Self> {
        let (width, height) = size;
        let profile = decoder_profile(codec);
        // Drivers report an error or no configuration for sizes that they don't support.
        let configs = device.decoder_configs(profile, size).unwrap_or_default();
        if configs.is_empty() {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "not supported by the hardware decoder",
            });
        }
        // The driver parses the slice headers itself. This has another number for H.264, where 1
        // means that it wants all values from the headers.
        let raw_bitstream = if codec == Codec::H264 { 2 } else { 1 };
        let config = configs
            .iter()
            .find(|config| {
                config.ConfigBitstreamRaw == raw_bitstream
                    && config.guidConfigBitstreamEncryption == DXVA_NoEncrypt
            })
            .ok_or(Error::NotAvailable(
                "the GPU driver has no suitable decoder interface",
            ))?;
        // Drivers of all vendors accept these alignments, which are those of FFmpeg.
        let alignment = if codec == Codec::H264 { 16 } else { 128 };
        let texture_size = (
            width.next_multiple_of(alignment),
            height.next_multiple_of(alignment),
        );
        let count = (dpb_size + ADDITIONAL_TEXTURES) as u32;
        let textures = TexturePool::new(device, profile, texture_size, count)?;
        let desc = D3D11_VIDEO_DECODER_DESC {
            Guid: profile,
            SampleWidth: width,
            SampleHeight: height,
            OutputFormat: DXGI_FORMAT_NV12,
        };
        let decoder = PooledDecoder::new(device, &desc, config)?;
        Ok(Self {
            device: device.clone(),
            decoder,
            textures,
            size,
            dpb_size,
            feedback_number: 0,
        })
    }

    /// Returns the decoder in `session`, which is replaced if the size of the video has changed.
    ///
    /// `dpb_size` is the number of pictures that can be waiting for output or be references.
    fn prepare<'a>(
        session: &'a mut Option<Self>,
        device: &Device,
        codec: Codec,
        size: (u32, u32),
        dpb_size: usize,
    ) -> Result<&'a mut Self> {
        session.take_if(|session| session.size != size || session.dpb_size < dpb_size);
        match session {
            Some(session) => Ok(session),
            none => Ok(none.insert(Self::new(device, codec, size, dpb_size)?)),
        }
    }

    /// Returns a number for the next picture.
    fn next_feedback_number(&mut self) -> u32 {
        self.feedback_number = self.feedback_number.checked_add(1).unwrap_or(1);
        self.feedback_number
    }

    /// Returns the index of a reference picture for the driver.
    fn index_of(&self, frame: &TextureFrame) -> Result<DXVA_PicEntry> {
        let texture = frame.texture();
        if self.textures.contains(texture) {
            Ok(texture.index() as DXVA_PicEntry)
        } else {
            // The stream changed without a keyframe.
            Err(Error::MissingReference)
        }
    }

    /// Submits a picture to the GPU.
    fn decode(&self, target: &PooledTexture, buffers: &[Buffer<'_>]) -> Result<()> {
        let context = &self.device.0.video_context;
        let decoder = self.decoder.as_raw();
        let start = Instant::now();
        // Other threads must not use the context while buffers are mapped.
        let _lock = loop {
            let lock = self.device.lock();
            // SAFETY: the decoder and the view belong to this device, and have the same profile.
            let result = unsafe {
                com!(
                    context,
                    DecoderBeginFrame(decoder, target.view().as_raw(), 0, ptr::null())
                )
            };
            let is_busy = matches!(result, E_PENDING | DXGI_ERROR_WAS_STILL_DRAWING);
            if is_busy && start.elapsed() < TIMEOUT {
                drop(lock);
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            check("DecoderBeginFrame", result)?;
            break lock;
        };
        let submitted = self.submit(buffers);
        // SAFETY: `DecoderBeginFrame` succeeded. The frame has to be ended even after errors.
        let ended = unsafe { com!(context, DecoderEndFrame(decoder)) };
        submitted?;
        check("DecoderEndFrame", ended)
    }

    /// Submits the parameters and data of the current picture.
    fn submit(&self, buffers: &[Buffer<'_>]) -> Result<()> {
        let context = &self.device.0.video_context;
        let mut descs = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            self.fill_buffer(buffer)?;
            descs.push(D3D11_VIDEO_DECODER_BUFFER_DESC {
                BufferType: buffer.buffer_type,
                DataSize: buffer.data.len() as u32,
                NumMBsInBuffer: buffer.macroblocks,
                ..Default::default()
            });
        }
        // SAFETY: the pointer and count belong together, and the descriptions match the data that
        // was written to the buffers.
        check("SubmitDecoderBuffers", unsafe {
            com!(
                context,
                SubmitDecoderBuffers(self.decoder.as_raw(), descs.len() as u32, descs.as_ptr())
            )
        })
    }

    fn fill_buffer(&self, buffer: &Buffer<'_>) -> Result<()> {
        let context = &self.device.0.video_context;
        let decoder = self.decoder.as_raw();
        let (mut size, mut memory) = (0, ptr::null_mut());
        // SAFETY: the location and size of the buffer are written to local variables. They are
        // valid until the buffer is released.
        unsafe {
            let result = com!(
                context,
                GetDecoderBuffer(decoder, buffer.buffer_type, &mut size, &mut memory)
            );
            check("GetDecoderBuffer", result)?;
            let fits = !memory.is_null() && buffer.data.len() <= size as usize;
            if fits {
                ptr::copy_nonoverlapping(
                    buffer.data.as_ptr(),
                    memory.cast::<u8>(),
                    buffer.data.len(),
                );
            }
            let result = com!(context, ReleaseDecoderBuffer(decoder, buffer.buffer_type));
            check("ReleaseDecoderBuffer", result)?;
            if fits {
                Ok(())
            } else {
                Err(Error::Unsupported(
                    "pictures with more data than the GPU accepts",
                ))
            }
        }
    }
}

/// The content of a buffer that is passed to the driver.
struct Buffer<'a> {
    buffer_type: u32,
    data: &'a [u8],
    /// The number of macroblocks that the data belongs to. Only used for H.264 slices.
    macroblocks: u32,
}

impl<'a> Buffer<'a> {
    fn parameters<T: Parameters>(parameters: &'a [T]) -> Self {
        Self {
            buffer_type: T::TYPE,
            data: bytes_of(parameters),
            macroblocks: 0,
        }
    }

    fn bitstream(data: &'a [u8]) -> Self {
        Self {
            buffer_type: D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
            data,
            macroblocks: 0,
        }
    }
}

/// The NAL units of the slices of a picture.
#[derive(Default)]
struct Slices {
    data: Vec<u8>,
    locations: Vec<DXVA_Slice_Short>,
}

/// Drivers want the size of the bitstream to be a multiple of this.
const BITSTREAM_ALIGNMENT: usize = 128;

impl Slices {
    fn add(&mut self, nal: &[u8]) {
        let start = self.data.len();
        self.data.extend([0, 0, 1]);
        self.data.extend(nal);
        self.locations.push(DXVA_Slice_Short {
            BSNALunitDataLocation: start as u32,
            SliceBytesInBuffer: (self.data.len() - start) as u32,
            wBadSliceChopping: 0,
        });
    }

    /// Returns the locations and data of the slices as buffers for the driver.
    fn finish(&mut self, macroblocks: u32) -> [Buffer<'_>; 2] {
        let len = self.data.len();
        self.data
            .resize(len.next_multiple_of(BITSTREAM_ALIGNMENT), 0);
        if let Some(last) = self.locations.last_mut() {
            last.SliceBytesInBuffer += (self.data.len() - len) as u32;
        }
        [
            Buffer {
                macroblocks,
                ..Buffer::parameters(&self.locations)
            },
            Buffer {
                macroblocks,
                ..Buffer::bitstream(&self.data)
            },
        ]
    }
}

/// The picture that slices are collected for.
struct Job {
    target: Arc<PooledTexture>,
    slices: Slices,
}

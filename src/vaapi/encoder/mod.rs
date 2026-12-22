//! Hardware encoders.

use std::time::{Duration, Instant};

use super::converter::Converter;
use super::display::{Buffer, Config, Context, Display, profiles};
use super::dma_buf::DmaBuf;
use super::ffi::*;
use super::surface::{Image, NV12, Surface};
use crate::bitstream::check_even_dimensions;
use crate::codec::{Codec, EncodedPacket, VideoEncoder};
use crate::error::{Error, Result};
use crate::frame::{CpuFrameMut, CpuFrameRef, PixelFormat};
use crate::scaler::{CpuScaler, ScalerConfig, VideoScaler};

mod av1;
mod h264;
mod hevc;

/// Picture order counts have 32 bits, so there has to be a keyframe at some point. This takes three
/// days at 60 frames per second.
const MAX_KEYFRAME_INTERVAL: u32 = 1 << 24;

/// How much of the video receivers have to buffer because pictures have different sizes, in
/// milliseconds. Larger values allow larger pictures, which take longer to transmit. AMD's encoders
/// miss the bitrate by up to 50 % for values between 150 and 500.
const BUFFER_DURATION: u32 = 100;

/// Settings of an [`Encoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// The codec of the packets.
    pub codec: Codec,
    /// Width of the video in pixels. It must be even.
    pub width: u32,
    /// Height of the video in pixels. It must be even.
    pub height: u32,
    /// Expected number of frames per second. The encoder uses it to distribute the bitrate.
    pub frame_rate: u32,
    /// Number of bits per second.
    pub bitrate: u32,
    /// Maximum number of frames from one keyframe to the next, or `None` to encode keyframes only
    /// when they are needed. Keyframes are much larger than other frames.
    pub keyframe_interval: Option<u32>,
}

impl EncoderConfig {
    /// Returns the number of bits that receivers have to buffer.
    fn buffer_size(&self) -> u32 {
        self.bitrate.div_ceil(1000 / BUFFER_DURATION)
    }

    /// Returns a value for drivers, some of which only support 16 bits.
    fn keyframe_interval_hint(&self) -> u32 {
        self.keyframe_interval.map_or(0xffff, |n| n.min(0xffff))
    }
}

/// How long the steps of encoding one frame took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageTimes {
    /// Color conversion and scaling.
    pub convert: Duration,
    /// Copying the frame to the GPU.
    pub upload: Duration,
    /// Encoding, including all work that the GPU had not finished before.
    pub encode: Duration,
}

/// A hardware encoder for 8-bit 4:2:0 BT.709 video at a constant bitrate.
///
/// Every frame only refers to the previous one, and is encoded before the next one is accepted.
pub struct Encoder {
    display: Display,
    config: EncoderConfig,
    scaler: CpuScaler,
    /// Not present after an error.
    session: Option<Session>,
    /// Number of frames since the last keyframe, or `None` if a keyframe is needed.
    position: Option<u32>,
    times: StageTimes,
}

impl Encoder {
    /// Creates an encoder and allocates its hardware resources.
    pub fn new(display: &Display, config: EncoderConfig) -> Result<Self> {
        Ok(Self {
            display: display.clone(),
            config,
            scaler: CpuScaler::new(ScalerConfig::default()),
            session: Some(Session::new(display, &config)?),
            position: None,
            times: StageTimes::default(),
        })
    }

    /// Returns the current settings.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Returns how long the steps of encoding the last frame took.
    #[must_use]
    pub fn last_stage_times(&self) -> StageTimes {
        self.times
    }

    /// Encodes a picture that is already in GPU memory.
    ///
    /// It is not copied if its format is NV12 and its visible part has the size of the video and
    /// starts at the top left corner. Otherwise, the GPU converts it. RGB pictures must have full
    /// range, and NV12 pictures limited-range BT.709 colors.
    pub fn encode_dma_buf(&mut self, picture: &DmaBuf, pts_us: u64) -> Result<EncodedPacket> {
        let surface = Surface::import(&self.display, picture)?;
        let size = (self.config.width, self.config.height);
        self.encode_with(pts_us, |session, _, times| {
            let (width, height) = surface.size();
            let coded_size = session.source.size();
            let is_suitable = surface.format() == NV12
                && picture.visible_size() == size
                && (picture.crop.left, picture.crop.top) == (0, 0)
                && width >= coded_size.0
                && height >= coded_size.1;
            if !is_suitable {
                let start = Instant::now();
                session.prepare_converter()?;
                if let Some(converter) = &session.converter {
                    converter.convert(&surface, picture.crop, &session.source, size)?;
                }
                times.convert = start.elapsed();
            }
            Ok(Some(Import {
                surface,
                is_suitable,
            }))
        })
    }

    /// Provides a picture with `prepare` and encodes it.
    fn encode_with(
        &mut self,
        pts_us: u64,
        prepare: impl FnOnce(&mut Session, &mut CpuScaler, &mut StageTimes) -> Result<Option<Import>>,
    ) -> Result<EncodedPacket> {
        let session = match &mut self.session {
            Some(session) => session,
            none => none.insert(Session::new(&self.display, &self.config)?),
        };
        let interval = self.config.keyframe_interval.unwrap_or(u32::MAX);
        let index = self
            .position
            .map(|position| position + 1)
            .filter(|&index| index < interval.min(MAX_KEYFRAME_INTERVAL))
            .unwrap_or(0);

        self.times = StageTimes::default();
        let result = prepare(session, &mut self.scaler, &mut self.times).and_then(|import| {
            let start = Instant::now();
            let direct = import.as_ref().filter(|import| import.is_suitable);
            let source = direct.map(|import| &import.surface);
            let data = session.encode(&self.config, index, source)?;
            self.times.encode = start.elapsed();
            Ok(data)
        });
        self.position = result.is_ok().then_some(index);
        if result.is_err() {
            // The state of the driver is unknown now.
            self.session = None;
        }
        Ok(EncodedPacket {
            data: result?,
            pts_us,
            is_keyframe: index == 0,
        })
    }
}

impl VideoEncoder for Encoder {
    fn codec(&self) -> Codec {
        self.config.codec
    }

    fn request_keyframe(&mut self) {
        self.position = None;
    }

    fn set_bitrate(&mut self, bits_per_second: u32) -> Result<()> {
        if bits_per_second == 0 {
            return Err(Error::InvalidSetting("the bitrate is zero"));
        }
        self.config.bitrate = bits_per_second;
        Ok(())
    }

    fn set_dimensions(&mut self, width: u32, height: u32) -> Result<()> {
        if (width, height) == (self.config.width, self.config.height) {
            return Ok(());
        }
        let config = EncoderConfig {
            width,
            height,
            ..self.config
        };
        self.session = Some(Session::new(&self.display, &config)?);
        self.config = config;
        self.position = None;
        Ok(())
    }

    fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket> {
        let size = (self.config.width, self.config.height);
        self.encode_with(pts_us, |session, scaler, times| {
            let start = Instant::now();
            session
                .image
                .with_planes(|planes| convert(scaler, frame, size, planes))??;
            let converted = Instant::now();
            session.image.upload(&session.source)?;
            times.convert = converted - start;
            times.upload = converted.elapsed();
            Ok(None)
        })
    }
}

/// A picture that the caller provided. It must exist until the GPU has finished.
struct Import {
    surface: Surface,
    /// Whether the picture can be encoded without converting it.
    is_suitable: bool,
}

/// Converts `frame` to NV12 with the given size. The planes can be larger, in which case the pixels
/// at the edges are repeated.
fn convert(
    scaler: &mut CpuScaler,
    frame: &CpuFrameRef<'_>,
    (width, height): (u32, u32),
    planes: [(&mut [u8], usize); 2],
) -> Result<()> {
    let [(y, y_stride), (uv, uv_stride)] = planes;
    let mut target = CpuFrameMut::from_nv12(width, height, y, y_stride, uv, uv_stride)?;
    scaler.scale(frame, &mut target)?;

    let (layouts, _) = PixelFormat::Nv12.plane_layouts(width, height)?;
    for (i, (plane, stride)) in [(y, y_stride), (uv, uv_stride)].into_iter().enumerate() {
        let (width, height) = (layouts[i].width_bytes, layouts[i].height);
        let sample_size = i + 1;
        for row in plane.chunks_exact_mut(stride).take(height) {
            let (visible, padding) = row.split_at_mut(width);
            for sample in padding.chunks_exact_mut(sample_size) {
                sample.copy_from_slice(&visible[width - sample_size..]);
            }
        }
        let (visible, padding) = plane.split_at_mut(height * stride);
        for row in padding.chunks_exact_mut(stride) {
            row.copy_from_slice(&visible[(height - 1) * stride..]);
        }
    }
    Ok(())
}

/// A hardware encoder for pictures of one size.
struct Session {
    context: Context,
    codec: Box<dyn CodecEncoder>,
    /// The kinds of headers that the driver wants to be given, instead of writing them itself.
    packed_headers: u32,
    /// The bitrate that the driver knows.
    bitrate: u32,
    /// The picture to encode.
    source: Surface,
    /// Used to upload the picture.
    image: Image,
    /// Used for pictures in GPU memory.
    converter: Option<Converter>,
    /// The previous picture as decoders see it, and space for the current one.
    reconstructed: [Surface; 2],
    coded: Buffer,
}

/// Where a session gets information about the encoder.
struct Hardware<'a> {
    display: &'a Display,
    profile: VAProfile,
    entrypoint: VAEntrypoint,
    /// The size of coded pictures has to be a multiple of this.
    alignment: (u32, u32),
}

impl Hardware<'_> {
    fn attribute(&self, attribute: std::ffi::c_uint) -> Option<u32> {
        self.display
            .attribute(self.profile, self.entrypoint, attribute)
    }
}

/// The part of an encoder that depends on the codec.
trait CodecEncoder: Send {
    /// Returns the size of the pictures in the bitstream, before they are cropped for display.
    fn coded_size(&self) -> (u32, u32);

    /// Adds the parameters of a sequence, which starts with the next picture.
    fn add_sequence(&mut self, job: &mut Job<'_>, config: &EncoderConfig) -> Result<()>;

    /// Adds the parameters of a picture, and its headers if the driver wants them.
    fn add_picture(&mut self, job: &mut Job<'_>, picture: &Picture) -> Result<()>;

    /// Completes the bitstream that the driver wrote.
    fn finish(&mut self, packet: Vec<u8>) -> Result<Vec<u8>> {
        Ok(packet)
    }
}

/// A picture to encode.
struct Picture {
    /// Number of pictures since the last keyframe.
    index: u32,
    /// Receives the bitstream.
    coded: VABufferID,
    /// Receives the picture as decoders see it.
    reconstructed: VASurfaceID,
    /// The previous picture, unless this is a keyframe.
    reference: Option<VASurfaceID>,
}

/// The buffers of a picture, which are submitted together.
struct Job<'a> {
    context: &'a Context,
    packed_headers: u32,
    buffers: Vec<Buffer>,
}

impl Job<'_> {
    fn add(&mut self, parameters: &impl Parameters) -> Result<()> {
        self.buffers.push(self.context.parameters(parameters)?);
        Ok(())
    }

    /// Adds a header with emulation prevention, unless the driver writes this kind of header.
    fn add_header(&mut self, type_: u32, data: &[u8], bit_length: usize) -> Result<()> {
        // The flags have the same order as the types, which start at 1.
        if self.packed_headers & (1 << (type_ - 1)) == 0 {
            return Ok(());
        }
        self.add(&VAEncPackedHeaderParameterBuffer {
            type_,
            bit_length: bit_length as u32,
            has_emulation_bytes: 1,
            ..Default::default()
        })?;
        let data = self
            .context
            .bitstream(VAEncPackedHeaderDataBufferType, data)?;
        self.buffers.push(data);
        Ok(())
    }

    /// Adds the target bitrate and the limits for the sizes of pictures.
    fn add_rate_control(&mut self, config: &EncoderConfig) -> Result<()> {
        let flags = RateControlFlags {
            disable_frame_skip: 1,
            disable_bit_stuffing: 1,
            ..Default::default()
        };
        self.add(&VAEncMiscParameterBuffer {
            type_: VAEncMiscParameterTypeRateControl,
            data: VAEncMiscParameterRateControl {
                bits_per_second: config.bitrate,
                target_percentage: 100,
                window_size: BUFFER_DURATION,
                rc_flags: flags.pack(),
                ..Default::default()
            },
        })?;
        self.add(&VAEncMiscParameterBuffer {
            type_: VAEncMiscParameterTypeHRD,
            data: VAEncMiscParameterHRD {
                initial_buffer_fullness: config.buffer_size() / 4 * 3,
                buffer_size: config.buffer_size(),
                ..Default::default()
            },
        })?;
        self.add(&VAEncMiscParameterBuffer {
            type_: VAEncMiscParameterTypeFrameRate,
            data: VAEncMiscParameterFrameRate {
                framerate: config.frame_rate,
                ..Default::default()
            },
        })
    }
}

impl Session {
    fn new(display: &Display, config: &EncoderConfig) -> Result<Self> {
        check_even_dimensions(config.width, config.height)?;
        if config.bitrate == 0 {
            return Err(Error::InvalidSetting("the bitrate is zero"));
        }
        // Drivers use the upper 16 bits for a denominator.
        if config.frame_rate == 0 || config.frame_rate > 0xffff {
            return Err(Error::InvalidSetting("the frame rate is not supported"));
        }
        if config.keyframe_interval == Some(0) {
            return Err(Error::InvalidSetting("the keyframe interval is zero"));
        }

        let not_available = Error::NotAvailable("the GPU cannot encode this codec");
        let (profile, entrypoint) = profiles(config.codec)
            .iter()
            .find_map(|&profile| Some((profile, display.encode_entrypoint(profile)?)))
            .ok_or(not_available)?;
        let attribute = |attribute| display.attribute(profile, entrypoint, attribute);
        let rate_controls = attribute(VAConfigAttribRateControl).unwrap_or(0);
        let rate_control = [VA_RC_CBR, VA_RC_VBR]
            .into_iter()
            .find(|mode| rate_controls & mode != 0)
            .ok_or(Error::NotAvailable("the GPU does not control the bitrate"))?;
        let packed_headers = attribute(VAConfigAttribEncPackedHeaders).unwrap_or(0)
            & (VA_ENC_PACKED_HEADER_SEQUENCE
                | VA_ENC_PACKED_HEADER_PICTURE
                | VA_ENC_PACKED_HEADER_SLICE);
        let mut attributes = vec![
            (VAConfigAttribRTFormat, VA_RT_FORMAT_YUV420),
            (VAConfigAttribRateControl, rate_control),
        ];
        if packed_headers != 0 {
            attributes.push((VAConfigAttribEncPackedHeaders, packed_headers));
        }
        let va_config = Config::new(display, profile, entrypoint, &attributes)?;

        // The attribute contains the logarithms of the width and height.
        let alignment = va_config
            .surface_attribute(VASurfaceAttribAlignmentSize)
            .unwrap_or(0);
        let hardware = Hardware {
            display,
            profile,
            entrypoint,
            alignment: (1 << (alignment & 0xf), 1 << (alignment >> 4 & 0xf)),
        };
        let codec: Box<dyn CodecEncoder> = match config.codec {
            Codec::H264 => Box::new(h264::Encoder::new(&hardware, config)?),
            Codec::Hevc => Box::new(hevc::Encoder::new(&hardware, config)?),
            Codec::Av1 => Box::new(av1::Encoder::new(&hardware, config)?),
        };
        let (width, height) = codec.coded_size();
        let (max_width, max_height) = display.max_size(profile, entrypoint);
        let min = |attribute| va_config.surface_attribute(attribute).unwrap_or(0);
        let invalid_size = |reason| Error::InvalidDimensions {
            width: config.width,
            height: config.height,
            reason,
        };
        if width > max_width || height > max_height {
            return Err(invalid_size("larger than the GPU can encode"));
        }
        if width < min(VASurfaceAttribMinWidth) || height < min(VASurfaceAttribMinHeight) {
            return Err(invalid_size("smaller than the GPU can encode"));
        }

        let context = Context::new(va_config, width, height)?;
        Ok(Self {
            codec,
            packed_headers,
            bitrate: config.bitrate,
            source: Surface::new(display, width, height)?,
            image: Image::new(display, width, height)?,
            converter: None,
            reconstructed: [
                Surface::new(display, width, height)?,
                Surface::new(display, width, height)?,
            ],
            // Twice as large as a picture without compression, because encoders don't check in time
            // if there is enough space.
            coded: context.coded_buffer((width * height * 3) as usize + 0x10000)?,
            context,
        })
    }

    /// Creates the converter if there is none yet.
    fn prepare_converter(&mut self) -> Result<()> {
        if self.converter.is_none() {
            // Converted pictures can be smaller than the coded size, and not all drivers fill the
            // rest.
            self.image.with_planes(|[(y, _), (uv, _)]| {
                y.fill(16);
                uv.fill(128);
            })?;
            self.image.upload(&self.source)?;
            let size = self.source.size();
            self.converter = Some(Converter::new(self.context.display(), size)?);
        }
        Ok(())
    }

    /// Encodes `source`, or the picture in `self.source`, as a keyframe if `index` is 0.
    fn encode(
        &mut self,
        config: &EncoderConfig,
        index: u32,
        source: Option<&Surface>,
    ) -> Result<Vec<u8>> {
        let source = source.unwrap_or(&self.source);
        let mut job = Job {
            context: &self.context,
            packed_headers: self.packed_headers,
            buffers: Vec::new(),
        };
        let is_keyframe = index == 0;
        if is_keyframe {
            self.codec.add_sequence(&mut job, config)?;
        }
        if is_keyframe || self.bitrate != config.bitrate {
            job.add_rate_control(config)?;
            self.bitrate = config.bitrate;
        }
        let [reference, target] = &self.reconstructed;
        let picture = Picture {
            index,
            coded: self.coded.id(),
            reconstructed: target.id(),
            reference: (!is_keyframe).then_some(reference.id()),
        };
        self.codec.add_picture(&mut job, &picture)?;
        self.context.render(source, &job.buffers)?;

        let mut packet = Vec::new();
        self.coded.read_coded(source, &mut packet)?;
        if packet.is_empty() {
            return Err(Error::Driver {
                function: "vaMapBuffer",
                message: "no encoded data",
            });
        }
        self.reconstructed.swap(0, 1);
        self.codec.finish(packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::CpuFrame;

    #[test]
    fn edges_are_repeated() {
        let mut frame = CpuFrame::new(4, 2, PixelFormat::Nv12).unwrap();
        for (x, sample) in frame.plane_mut(0).iter_mut().enumerate() {
            *sample = x as u8;
        }
        let stride = frame.stride(1);
        frame.plane_mut(1)[..stride][..4].copy_from_slice(&[50, 60, 70, 80]);
        let (mut y, mut uv) = (vec![0; 8 * 4], vec![0; 8 * 2]);
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        let planes = [(&mut *y, 8), (&mut *uv, 8)];
        convert(&mut scaler, &frame.as_ref(), (4, 2), planes).unwrap();

        let row = |y: usize| -> Vec<u8> {
            let start = (y * frame.stride(0)) as u8;
            let last = start + 3;
            vec![start, start + 1, start + 2, last, last, last, last, last]
        };
        assert_eq!(y, [row(0), row(1), row(1), row(1)].concat());
        assert_eq!(uv, [[50, 60, 70, 80, 70, 80, 70, 80]; 2].concat());
    }
}

//! Hardware encoders.

use std::time::Instant;

use super::converter::Converter;
use super::device::{CODECS, Device, PROBED_SIZES};
use super::ffi::*;
use super::shared::SharedTexture;
use super::texture::{Staging, Texture};
use crate::bitstream::nal_units;
use crate::codec::{Codec, EncodedPacket, VideoEncoder};
use crate::error::{Error, Result};
use crate::frame::CpuFrameRef;
use crate::hardware::{Capability, EncoderConfig, StageTimes, convert};
use crate::scaler::{CpuScaler, ScalerConfig};
use av1::RenderSize;
use transform::{Packet, Transform};

mod av1;
mod transform;

/// A hardware encoder for 8-bit 4:2:0 BT.709 video at a constant bitrate.
///
/// Every frame only refers to the previous one, and is encoded before the next one is accepted.
pub struct Encoder {
    device: Device,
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
    pub fn new(device: &Device, config: EncoderConfig) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            config,
            scaler: CpuScaler::new(ScalerConfig::default()),
            session: Some(Session::new(device, &config)?),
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
    /// The GPU converts it if its format is not NV12 or if its visible part does not have the size
    /// of the video. RGB pictures must have full range, and NV12 pictures limited-range BT.709
    /// colors. The picture is not used anymore when this returns.
    pub fn encode_texture(
        &mut self,
        picture: &SharedTexture,
        pts_us: u64,
    ) -> Result<EncodedPacket> {
        picture.check_usable(&self.device)?;
        let size = (self.config.width, self.config.height);
        self.encode_with(pts_us, |session, _, times| {
            let start = Instant::now();
            let (texture, crop) = (picture.texture(), picture.crop);
            if texture.desc().Format == DXGI_FORMAT_NV12
                && picture.visible_size() == size
                && crop.left % 2 == 0
                && crop.top % 2 == 0
            {
                let target = (&session.source, 0, (0, 0));
                texture.copy_region(picture.index(), (crop.left, crop.top), size, target);
                session.source.repeat_edges(size);
                times.upload = start.elapsed();
            } else {
                session.converter(texture.size(), size)?.convert(picture)?;
                times.convert = start.elapsed();
            }
            Ok(())
        })
    }

    /// Provides a picture with `prepare` and encodes it.
    fn encode_with(
        &mut self,
        pts_us: u64,
        prepare: impl FnOnce(&mut Session, &mut CpuScaler, &mut StageTimes) -> Result<()>,
    ) -> Result<EncodedPacket> {
        let session = match &mut self.session {
            Some(session) => session,
            none => none.insert(Session::new(&self.device, &self.config)?),
        };
        let index = self.config.next_index(self.position);

        self.times = StageTimes::default();
        let result = prepare(session, &mut self.scaler, &mut self.times).and_then(|()| {
            let start = Instant::now();
            let packet = session.encode(&self.config, index == 0)?;
            self.times.encode = start.elapsed();
            Ok(packet)
        });
        match result {
            Ok(Packet { data, is_keyframe }) => {
                // Encoders may insert additional keyframes.
                self.position = Some(if is_keyframe { 0 } else { index });
                Ok(EncodedPacket {
                    data,
                    pts_us,
                    is_keyframe,
                })
            }
            Err(error) => {
                // The state of the encoder is unknown now.
                self.session = None;
                self.position = None;
                Err(error)
            }
        }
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
        self.session = Some(Session::new(&self.device, &config)?);
        self.config = config;
        self.position = None;
        Ok(())
    }

    fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket> {
        let size = (self.config.width, self.config.height);
        self.encode_with(pts_us, |session, scaler, times| {
            let start = Instant::now();
            session
                .staging
                .write(|planes| convert(scaler, frame, size, planes))??;
            let converted = Instant::now();
            session.source.copy_from(session.staging.texture(), 0);
            times.convert = converted - start;
            times.upload = converted.elapsed();
            Ok(())
        })
    }
}

/// A hardware encoder for pictures of one size.
struct Session {
    transform: Transform,
    /// The bitrate that the encoder knows.
    bitrate: u32,
    /// The picture to encode.
    source: Texture,
    /// Used to upload the picture.
    staging: Staging,
    /// Converts pictures that are already in GPU memory. Created when it is needed.
    converter: Option<Converter>,
    /// Completes the headers of AV1 streams.
    render_size: Option<RenderSize>,
}

/// AMD's AV1 encoders only support multiples of this size, except for 1920x1080.
const AV1_ALIGNMENT: (u32, u32) = (64, 16);

impl Session {
    fn new(device: &Device, config: &EncoderConfig) -> Result<Self> {
        config.check()?;
        let size = (config.width, config.height);
        let start = |(width, height)| {
            let config = EncoderConfig {
                width,
                height,
                ..*config
            };
            Transform::new(device, &config).map(|transform| (transform, (width, height)))
        };
        let padded_size = (
            size.0.next_multiple_of(AV1_ALIGNMENT.0),
            size.1.next_multiple_of(AV1_ALIGNMENT.1),
        );
        let (transform, coded_size) = match start(size) {
            // AMD's encoder accepts the types for all sizes, and then fails to start without giving
            // a reason.
            Err(Error::InvalidDimensions { .. } | Error::Driver { .. })
                if config.codec == Codec::Av1 && padded_size != size =>
            {
                // The message must not contain the other size.
                start(padded_size).map_err(|error| match error {
                    Error::InvalidDimensions { reason, .. } => Error::InvalidDimensions {
                        width: size.0,
                        height: size.1,
                        reason,
                    },
                    error => error,
                })
            }
            result => result,
        }?;
        // The video processor writes to the texture, and encoders read it.
        let bind_flags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        Ok(Self {
            transform,
            bitrate: config.bitrate,
            source: Texture::nv12(device, coded_size, bind_flags)?,
            staging: Staging::new(device, coded_size)?,
            converter: None,
            render_size: (config.codec == Codec::Av1).then(|| RenderSize::new(size)),
        })
    }

    /// Returns the converter for pictures of the given size, whose results have `size`.
    fn converter(&mut self, source_size: (u32, u32), size: (u32, u32)) -> Result<&Converter> {
        self.converter
            .take_if(|converter| converter.source_size() != source_size);
        match &mut self.converter {
            Some(converter) => Ok(converter),
            none => {
                let device = self.source.device();
                Ok(none.insert(Converter::new(device, source_size, &self.source, size)?))
            }
        }
    }

    /// Encodes the picture in `source`.
    fn encode(&mut self, config: &EncoderConfig, is_keyframe: bool) -> Result<Packet> {
        if self.bitrate != config.bitrate {
            self.transform.set_bitrate(config)?;
            self.bitrate = config.bitrate;
        }
        if is_keyframe {
            self.transform.request_keyframe()?;
        }
        let packet = self.transform.encode(&self.source, config.frame_rate)?;
        if packet.data.is_empty() || is_keyframe && !packet.is_keyframe {
            return Err(Error::Driver {
                function: "ProcessOutput",
                message: "not the requested kind of frame",
            });
        }
        let data = match &mut self.render_size {
            Some(render_size) => render_size.apply(&packet.data)?,
            None => {
                let data = without_filler(config.codec, packet.data);
                if packet.is_keyframe && !has_parameter_sets(config.codec, &data) {
                    let mut headers = self.transform.sequence_header()?;
                    headers.extend(data);
                    headers
                } else {
                    data
                }
            }
        };
        Ok(Packet { data, ..packet })
    }
}

/// Returns the type of an H.264 or HEVC NAL unit.
fn nal_type(codec: Codec, nal: &[u8]) -> u8 {
    if codec == Codec::H264 {
        nal[0] & 0x1f
    } else {
        nal[0] >> 1 & 0x3f
    }
}

/// Returns whether decoding can start at this H.264 or HEVC keyframe. Encoders may only store the
/// parameter sets in the first one.
fn has_parameter_sets(codec: Codec, packet: &[u8]) -> bool {
    let sps = if codec == Codec::H264 { 7 } else { 33 };
    nal_units(packet).any(|nal| nal_type(codec, nal) == sps)
}

/// Removes the NAL units that encoders add to H.264 and HEVC streams to reach the target bitrate.
/// Decoders ignore them.
fn without_filler(codec: Codec, packet: Vec<u8>) -> Vec<u8> {
    let filler = if codec == Codec::H264 { 12 } else { 38 };
    let is_filler = |nal: &&[u8]| nal_type(codec, nal) == filler;
    if !nal_units(&packet).any(|nal| is_filler(&nal)) {
        return packet;
    }
    let mut out = Vec::with_capacity(packet.len());
    for nal in nal_units(&packet).filter(|nal| !is_filler(nal)) {
        out.extend([0, 0, 0, 1]);
        out.extend(nal);
    }
    out
}

/// Returns the codecs that the device can encode.
pub(super) fn probe(device: &Device) -> Vec<Capability> {
    let capability = |codec| {
        let transform = Transform::open(device, codec).ok()?;
        let is_supported = |&(width, height): &(u32, u32)| {
            let config = EncoderConfig {
                codec,
                width,
                height,
                frame_rate: 30,
                bitrate: 10_000_000,
                keyframe_interval: None,
            };
            transform.set_types(&config).is_ok()
        };
        let (max_width, max_height) = PROBED_SIZES.into_iter().find(is_supported)?;
        Some(Capability {
            codec,
            max_width,
            max_height,
        })
    };
    CODECS.into_iter().filter_map(capability).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_is_removed() {
        let packet = |units: &[&[u8]]| -> Vec<u8> {
            let units = units.iter().map(|unit| [&[0, 0, 0, 1], *unit].concat());
            units.collect::<Vec<_>>().concat()
        };
        for (codec, slice, filler) in [
            (Codec::H264, [0x41, 1, 2], [12, 0xff, 0x80]),
            (Codec::Hevc, [2, 1, 2], [38 << 1, 1, 0xff]),
        ] {
            let expected = packet(&[&slice, &slice]);
            assert_eq!(without_filler(codec, expected.clone()), expected);
            let padded = packet(&[&slice, &filler, &slice, &filler]);
            assert_eq!(without_filler(codec, padded), expected);
        }
    }

    #[test]
    fn missing_parameter_sets_are_noticed() {
        for (codec, sps, slice) in [
            (Codec::H264, [0x67, 1], [0x65, 1]),
            (Codec::Hevc, [33 << 1, 1], [19 << 1, 1]),
        ] {
            let slice = [&[0, 0, 0, 1], &slice[..]].concat();
            assert!(!has_parameter_sets(codec, &slice));
            let packet = [&[0, 0, 0, 1], &sps[..], &slice].concat();
            assert!(has_parameter_sets(codec, &packet));
        }
    }
}

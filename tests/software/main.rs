//! Compares the software fallbacks with FFmpeg, with the same tests as for the hardware.
#![cfg(all(
    feature = "ffmpeg-oracle",
    feature = "software-av1",
    feature = "software-h264",
    any(target_os = "linux", target_os = "windows")
))]

#[allow(dead_code)]
#[path = "../bitstream/common.rs"]
mod common;
#[path = "../vaapi/decode.rs"]
mod decode;
#[path = "../vaapi/encode.rs"]
mod encode;
#[path = "../vaapi/hardware.rs"]
mod hardware;
mod limits;

use common::{DEFAULTS, encode_frames, lock_file};
use ffmpeg_rs::ffmpeg_oracle::EncoderOptions;
use ffmpeg_rs::{CpuFrame, EncodedPacket, PixelFormat};
use hardware::{nv12_planes, open};
use std::fs::File;

/// The API under test, with the names and parameters that the tests for VA-API use.
mod backend {
    pub use ffmpeg_rs::software::{Capability, DecoderConfig, EncoderConfig};
    use ffmpeg_rs::{
        Codec, CpuFrameRef, DecodedFrame, EncodedPacket, Result, VideoDecoder, VideoEncoder,
        software,
    };

    /// Stands for the GPU, which the software does not need.
    pub struct Display;

    impl Display {
        pub fn open() -> Result<Self> {
            Ok(Self)
        }

        pub fn driver(&self) -> &str {
            "software"
        }

        pub fn encoders(&self) -> Vec<Capability> {
            software::encoders()
        }

        pub fn decoders(&self) -> Vec<Capability> {
            software::decoders()
        }
    }

    pub struct Encoder(software::Encoder);

    impl Encoder {
        pub fn new(_: &Display, config: EncoderConfig) -> Result<Self> {
            software::Encoder::new(config).map(Self)
        }
    }

    impl VideoEncoder for Encoder {
        fn codec(&self) -> Codec {
            self.0.codec()
        }

        fn request_keyframe(&mut self) {
            self.0.request_keyframe();
        }

        fn set_bitrate(&mut self, bits_per_second: u32) -> Result<()> {
            self.0.set_bitrate(bits_per_second)
        }

        fn set_dimensions(&mut self, width: u32, height: u32) -> Result<()> {
            self.0.set_dimensions(width, height)
        }

        fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket> {
            self.0.encode(frame, pts_us)
        }
    }

    pub struct Decoder(software::Decoder);

    impl Decoder {
        pub fn new(_: &Display, config: DecoderConfig) -> Result<Self> {
            software::Decoder::new(config).map(Self)
        }
    }

    impl VideoDecoder for Decoder {
        fn codec(&self) -> Codec {
            self.0.codec()
        }

        fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>> {
            self.0.decode(data, pts_us)
        }

        fn flush(&mut self) -> Result<Vec<DecodedFrame>> {
            self.0.flush()
        }
    }
}

/// How far encoders may exceed the target bitrate.
const MAX_BITRATE_RATIO: f64 = 1.15;

/// How much larger than those of FFmpeg streams with many keyframes may be. OpenH264 limits the
/// quantizer of keyframes, so they can be much larger than those of FFmpeg.
const MAX_SIZE_RATIO: f64 = 2.0;

/// Whether H.264 streams with B-frames can be decoded.
const HAS_H264_B_FRAMES: bool = false;

/// A size that is too small for the encoder.
const TOO_SMALL: (u32, u32) = (14, 14);

/// Maximum number of bytes for a picture that doesn't change, long after the first one.
const MAX_STATIC_SIZE: usize = 1000;

/// Limits the number of encoders that exist at the same time. This is not necessary here.
fn limit_encoders() -> Option<std::sync::MutexGuard<'static, ()>> {
    None
}

/// The software can be used by several tests at the same time.
fn lock_hardware_for_decoding() -> File {
    lock_file()
}

/// Encodes frames with a fast software encoder of FFmpeg and similar settings.
fn encode_with_ffmpeg(config: &backend::EncoderConfig, frames: &[CpuFrame]) -> Vec<EncodedPacket> {
    let bitrate = config.bitrate.to_string();
    let buffer_size = (config.bitrate / 10).to_string();
    let options = EncoderOptions {
        name: "libx264",
        width: config.width,
        height: config.height,
        format: PixelFormat::Nv12,
        private: &[
            ("preset", "ultrafast"),
            ("tune", "zerolatency"),
            ("b", &bitrate),
            ("maxrate", &bitrate),
            ("bufsize", &buffer_size),
        ],
        ..DEFAULTS
    };
    encode_frames(&options, frames).unwrap()
}

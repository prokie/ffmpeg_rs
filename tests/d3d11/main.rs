//! Compares hardware encoding and decoding with FFmpeg. Tests are skipped on machines without the
//! required hardware.
#![cfg(all(feature = "ffmpeg-oracle", target_os = "windows"))]

#[allow(dead_code)]
#[path = "../bitstream/common.rs"]
mod common;
#[path = "../vaapi/decode.rs"]
mod decode;
#[path = "../vaapi/encode.rs"]
mod encode;
#[path = "../vaapi/hardware.rs"]
mod hardware;
mod order;
mod texture;

/// AMD's driver loses pictures if decoders for different codecs exist at the same time.
use common::lock_hardware as lock_hardware_for_decoding;
use common::{DEFAULTS, encode_frames};
use ffmpeg_rs::ffmpeg_oracle::EncoderOptions;
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, PixelFormat};
use hardware::{nv12_planes, open};

/// The hardware API under test, with the names that the tests for VA-API use.
mod backend {
    pub use ffmpeg_rs::d3d11::{
        Capability, Decoder, DecoderConfig, Device as Display, Encoder, EncoderConfig,
    };
}

/// How far encoders may exceed the target bitrate. AMD's HEVC encoder is inaccurate at low bitrates,
/// regardless of its settings.
const MAX_BITRATE_RATIO: f64 = 1.25;

/// How much larger than those of FFmpeg streams with many keyframes may be.
const MAX_SIZE_RATIO: f64 = 1.15;

/// Whether H.264 streams with B-frames can be decoded.
const HAS_H264_B_FRAMES: bool = true;

/// A size that is too small for all encoders.
const TOO_SMALL: (u32, u32) = (16, 16);

/// Maximum number of bytes for a picture that doesn't change, long after the first one.
const MAX_STATIC_SIZE: usize = 1000;

/// Limits the number of encoders that exist at the same time. This is not necessary here.
fn limit_encoders() -> Option<std::sync::MutexGuard<'static, ()>> {
    None
}

/// Encodes frames with FFmpeg on the same hardware, with the same rate control as in our encoder.
fn encode_with_ffmpeg(config: &backend::EncoderConfig, frames: &[CpuFrame]) -> Vec<EncodedPacket> {
    let bitrate = config.bitrate.to_string();
    let buffer_size = (config.bitrate / 10).to_string();
    // FFmpeg doesn't pad pictures for AMD's AV1 encoder, which only supports these sizes.
    let (width, height) = match (config.codec, config.width, config.height) {
        (Codec::Av1, width, height) if (width, height) != (1920, 1080) => {
            (width.next_multiple_of(64), height.next_multiple_of(16))
        }
        (_, width, height) => (width, height),
    };
    let frames: Vec<_> = frames
        .iter()
        .map(|frame| padded(frame, width, height))
        .collect();
    let options = EncoderOptions {
        name: match config.codec {
            Codec::H264 => "h264_mf",
            Codec::Hevc => "hevc_mf",
            Codec::Av1 => "av1_mf",
        },
        width,
        height,
        format: PixelFormat::Nv12,
        private: &[
            ("hw_encoding", "1"),
            ("rate_control", "cbr"),
            ("b", &bitrate),
            ("bufsize", &buffer_size),
        ],
        ..DEFAULTS
    };
    encode_frames(&options, &frames).unwrap()
}

/// Repeats the last row and column of an NV12 frame to make it larger.
fn padded(frame: &CpuFrame, width: u32, height: u32) -> CpuFrame {
    let mut out = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
    for (p, plane) in nv12_planes(frame).iter().enumerate() {
        // A chroma sample consists of two bytes.
        let sample = p + 1;
        let row_len = frame.width() as usize;
        let last_row = plane.len() / row_len - 1;
        let stride = out.stride(p);
        for (y, row) in out.plane_mut(p).chunks_mut(stride).enumerate() {
            let source = &plane[y.min(last_row) * row_len..][..row_len];
            for (x, value) in row.iter_mut().enumerate() {
                let last = row_len - sample + x % sample;
                *value = source[if x < row_len { x } else { last }];
            }
        }
    }
    out
}

//! Compares hardware encoding and decoding with FFmpeg. Tests are skipped on machines without the
//! required hardware.
#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

#[allow(dead_code)]
#[path = "../bitstream/common.rs"]
mod common;
mod decode;
mod dma_buf;
mod encode;
mod hardware;

use common::{DEFAULTS, encode_frames};
use ffmpeg_rs::ffmpeg_oracle::EncoderOptions;
/// The hardware API under test. `tests/d3d11` runs some of these tests with another one.
use ffmpeg_rs::vaapi as backend;
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, PixelFormat};
use hardware::{nv12_planes, open};
use std::fs::File;

/// How far encoders may exceed the target bitrate.
const MAX_BITRATE_RATIO: f64 = 1.15;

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

/// Like [`common::lock_hardware`], but allows other tests to use the hardware for decoding.
fn lock_hardware_for_decoding() -> File {
    let file = common::lock_file();
    file.lock_shared().unwrap();
    file
}

/// Encodes frames with FFmpeg on the same hardware, with the same rate control as in our encoder.
fn encode_with_ffmpeg(config: &backend::EncoderConfig, frames: &[CpuFrame]) -> Vec<EncodedPacket> {
    let bitrate = config.bitrate.to_string();
    let buffer_size = (config.bitrate / 10).to_string();
    let occupancy = (config.bitrate / 40 * 3).to_string();
    let options = EncoderOptions {
        name: match config.codec {
            Codec::H264 => "h264_vaapi",
            Codec::Hevc => "hevc_vaapi",
            Codec::Av1 => "av1_vaapi",
        },
        width: config.width,
        height: config.height,
        format: PixelFormat::Nv12,
        private: &[
            ("rc_mode", "CBR"),
            ("b", &bitrate),
            ("bufsize", &buffer_size),
            ("rc_init_occupancy", &occupancy),
        ],
        ..DEFAULTS
    };
    encode_frames(&options, frames).unwrap()
}

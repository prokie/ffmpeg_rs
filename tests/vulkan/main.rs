//! Compares hardware encoding and decoding with FFmpeg. Tests are skipped on machines without the
//! required hardware.
#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

#[allow(dead_code)]
#[path = "../bitstream/common.rs"]
mod common;
#[path = "../vaapi/decode.rs"]
mod decode;
mod dma_buf;
#[path = "../vaapi/encode.rs"]
mod encode;
#[path = "../vaapi/hardware.rs"]
mod hardware;

use std::fs::File;
use std::sync::{Mutex, MutexGuard, PoisonError};

use common::{DEFAULTS, encode, encode_frames};
use ffmpeg_rs::bitstream::{h264, nal_units};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, prepare_vulkan};
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, Error, PixelFormat, VideoDecoder};
use hardware::nv12_planes;

/// The hardware API under test, with the names that the tests for VA-API use.
mod backend {
    pub use ffmpeg_rs::vulkan::{
        Capability, Decoder, DecoderConfig, Device as Display, Encoder, EncoderConfig,
    };
}

/// How far encoders may exceed the target bitrate.
const MAX_BITRATE_RATIO: f64 = 1.15;

/// How much larger than those of FFmpeg streams with many keyframes may be.
const MAX_SIZE_RATIO: f64 = 1.15;

/// Whether H.264 streams with B-frames can be decoded.
const HAS_H264_B_FRAMES: bool = true;

/// A size that is too small for all encoders.
const TOO_SMALL: (u32, u32) = (16, 16);

/// Maximum number of bytes for a picture that doesn't change, long after the first one. NVIDIA's HEVC
/// encoder keeps improving such pictures, and needs 1.7 kB when FFmpeg uses it.
const MAX_STATIC_SIZE: usize = 2000;

/// Like [`hardware::open`], but opens FFmpeg's Vulkan device first, which isn't possible later.
fn open(
    codec: Codec,
    capabilities: fn(&backend::Display) -> Vec<backend::Capability>,
) -> Option<backend::Display> {
    prepare_vulkan();
    hardware::open(codec, capabilities)
}

/// Lets only one codec of one test use encoders. NVIDIA's driver only supports 8 of them at the same
/// time in all processes.
fn limit_encoders() -> Option<MutexGuard<'static, ()>> {
    static MUTEX: Mutex<()> = Mutex::new(());
    Some(MUTEX.lock().unwrap_or_else(PoisonError::into_inner))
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
    let options = EncoderOptions {
        name: match config.codec {
            Codec::H264 => "h264_nvenc",
            Codec::Hevc => "hevc_nvenc",
            Codec::Av1 => "av1_nvenc",
        },
        width: config.width,
        height: config.height,
        format: PixelFormat::Nv12,
        private: &[
            ("preset", "p4"),
            ("tune", "ull"),
            ("rc", "cbr"),
            ("b", &bitrate),
            ("bufsize", &buffer_size),
        ],
        ..DEFAULTS
    };
    encode_frames(&options, frames).unwrap()
}

/// Drops a picture from a stream that allows gaps in `frame_num`.
#[test]
fn h264_with_missing_references_is_rejected() {
    let Some(display) = open(Codec::H264, backend::Display::decoders) else {
        return;
    };
    let options = EncoderOptions {
        name: "libx264",
        private: &[("tune", "zerolatency")],
        ..DEFAULTS
    };
    let mut packets = encode(&options, 24).unwrap();
    let mut parser = h264::Parser::new();
    for packet in &mut packets {
        let mut data = Vec::new();
        for nal in nal_units(&packet.data) {
            if let h264::Unit::Sps(sps) = parser.parse(nal).unwrap() {
                let mut sps = h264::Sps::clone(&sps);
                sps.gaps_in_frame_num_value_allowed_flag = true;
                sps.write(&mut data).unwrap();
            } else {
                data.extend([0, 0, 1]);
                data.extend(nal);
            }
        }
        packet.data = data;
    }

    let _guard = lock_hardware_for_decoding();
    let config = backend::DecoderConfig {
        codec: Codec::H264,
        low_delay: true,
    };
    let mut decoder = backend::Decoder::new(&display, config).unwrap();
    for (i, packet) in packets.iter().enumerate() {
        if i == 5 {
            continue;
        }
        let result = decoder.decode(&packet.data, packet.pts_us);
        match i {
            6 => assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}"),
            7..12 => assert!(result.is_err(), "{i}"),
            _ => assert_eq!(result.unwrap().len(), 1, "{i}"),
        }
    }
}

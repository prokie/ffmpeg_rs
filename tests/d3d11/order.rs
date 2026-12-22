//! Tests for a bug in AMD's driver: after AV1 decoders are released, other decoders can lose pictures
//! without an error. So the library keeps them, which must not disturb decoders for other codecs.
//!
//! Without this workaround, the test only fails reliably if the tests in `texture.rs` run at the
//! same time, as they do with `cargo test`. The reason is unknown.

use ffmpeg_rs::d3d11::{Decoder, DecoderConfig, Device};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder};
use ffmpeg_rs::{Codec, DecodedFrame, VideoDecoder};

use crate::common::{DEFAULTS, Stream, encode_streams, lock_hardware};
use crate::{nv12_planes, open};

/// Number of decoders for each stream that are used at the same time.
const DECODERS: usize = 4;

/// Encodes a small and a large video, and decodes them with FFmpeg.
fn streams(codec: Codec) -> Vec<(Stream, Vec<DecodedFrame>)> {
    let small = match codec {
        Codec::H264 => EncoderOptions {
            name: "libx264",
            private: &[("tune", "zerolatency")],
            ..DEFAULTS
        },
        Codec::Hevc => EncoderOptions {
            name: "libx265",
            private: &[("tune", "zerolatency"), ("x265-params", "log-level=error")],
            ..DEFAULTS
        },
        Codec::Av1 => EncoderOptions {
            name: "libsvtav1",
            private: &[("preset", "10"), ("svtav1-params", "lp=2")],
            ..DEFAULTS
        },
    };
    let large = EncoderOptions {
        width: 1920,
        height: 1080,
        ..small
    };
    let decode = |stream: Stream| {
        let mut decoder = OracleDecoder::new(codec).unwrap();
        let expected = decoder.decode_all(&stream.packets).unwrap();
        (stream, expected)
    };
    let streams = encode_streams(&[small, large], 24);
    streams.into_iter().map(decode).collect()
}

/// Decodes the streams several times in parallel. Some decoders are dropped long before others.
/// Returns how many pictures are wrong.
fn count_errors(device: &Device, codec: Codec, streams: &[(Stream, Vec<DecodedFrame>)]) -> usize {
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for (stream, expected) in streams {
            for i in 1..=DECODERS {
                threads.push(scope.spawn(move || {
                    let config = DecoderConfig {
                        codec,
                        low_delay: false,
                    };
                    let mut decoder = Decoder::new(device, config).unwrap();
                    let count = stream.packets.len() * i / DECODERS;
                    let mut frames = Vec::new();
                    for packet in &stream.packets[..count] {
                        frames.extend(decoder.decode(&packet.data, packet.pts_us).unwrap());
                    }
                    let frames = frames.iter().zip(expected);
                    frames
                        .filter(|(a, b)| nv12_planes(&a.frame) != nv12_planes(&b.frame))
                        .count()
                }));
            }
        }
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    })
}

#[test]
fn decoders_work_after_those_of_other_codecs() {
    let Some(device) = open(Codec::Av1, Device::decoders) else {
        return;
    };
    let codecs = [Codec::Av1, Codec::H264, Codec::Hevc];
    let streams = codecs.map(streams);
    let _guard = lock_hardware();
    for round in 0..2 {
        // The driver may treat devices differently.
        let other = Device::open().unwrap();
        for i in [0, 1, 0, 2, 1, 0] {
            for device in [&device, &other] {
                let errors = count_errors(device, codecs[i], &streams[i]);
                assert_eq!(errors, 0, "round {round}, {:?}", codecs[i]);
            }
        }
    }
}

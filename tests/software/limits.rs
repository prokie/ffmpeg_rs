//! Tests for what only the software fallbacks do.

use ffmpeg_rs::bitstream::{h264, nal_units};
use ffmpeg_rs::ffmpeg_oracle::EncoderOptions;
use ffmpeg_rs::software::{Decoder, DecoderConfig, Encoder, EncoderConfig, decoders, encoders};
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, Error, PixelFormat, VideoDecoder, VideoEncoder};

use crate::common::{DEFAULTS, clip, encode};
use crate::encode::{CONFIG, camera_clip, decode_all, encode_all, psnr};
use crate::{backend, encode_with_ffmpeg};

fn decoder(codec: Codec) -> Result<Decoder, Error> {
    Decoder::new(DecoderConfig {
        codec,
        low_delay: false,
    })
}

#[test]
fn other_codecs_are_rejected() {
    let codecs = |capabilities: Vec<_>| -> Vec<Codec> {
        let capabilities: Vec<ffmpeg_rs::software::Capability> = capabilities;
        capabilities.iter().map(|c| c.codec).collect()
    };
    assert_eq!(codecs(encoders()), [Codec::H264]);
    assert_eq!(codecs(decoders()), [Codec::H264, Codec::Av1]);
    assert!(matches!(decoder(Codec::Hevc), Err(Error::NotAvailable(_))));
    for codec in [Codec::Hevc, Codec::Av1] {
        let result = Encoder::new(EncoderConfig { codec, ..CONFIG });
        assert!(matches!(result, Err(Error::NotAvailable(_))));
    }
}

/// OpenH264 decodes some of these pictures wrongly without an error.
#[test]
fn h264_b_frames_are_rejected() {
    let options = EncoderOptions {
        name: "libx264",
        max_b_frames: 3,
        private: &[("x264-params", "b-adapt=0")],
        ..DEFAULTS
    };
    let packets = encode(&options, 12).unwrap();
    let mut decoder = decoder(Codec::H264).unwrap();
    let error = packets
        .iter()
        .find_map(|packet| decoder.decode(&packet.data, packet.pts_us).err());
    assert!(matches!(error, Some(Error::Unsupported(_))), "{error:?}");
}

/// OpenH264 keeps the old lists if a PPS with the same identifier replaces them.
#[test]
fn scaling_lists_can_only_change_at_keyframes() {
    let options = EncoderOptions {
        name: "libx264",
        private: &[("tune", "zerolatency")],
        ..DEFAULTS
    };
    let packets = encode(&options, 14).unwrap();
    let mut parser = h264::Parser::new();
    let mut slices =
        nal_units(&packets[0].data).filter_map(|nal| match parser.parse(nal).unwrap() {
            h264::Unit::Slice(slice) => Some(slice),
            _ => None,
        });
    let slice = slices.next().unwrap();
    let decode = |change: &dyn Fn(&mut h264::Pps)| -> Vec<Result<usize, Error>> {
        let mut pps = h264::Pps::clone(&slice.pps);
        change(&mut pps);
        let mut decoder = decoder(Codec::H264).unwrap();
        let packets = packets.iter().enumerate().map(|(i, packet)| {
            let mut data = Vec::new();
            if i == 5 {
                pps.write(&slice.sps, &mut data).unwrap();
            }
            data.extend(&packet.data);
            decoder
                .decode(&data, packet.pts_us)
                .map(|frames| frames.len())
        });
        packets.collect()
    };
    // Another default value, which the slices override.
    let results = decode(&|pps| pps.num_ref_idx_default_active_minus1[1] ^= 1);
    assert!(results.iter().all(|result| *result == Ok(1)), "{results:?}");

    let results = decode(&|pps| {
        let high = pps.high.get_or_insert_default();
        high.scaling_matrix = Some(h264::ScalingMatrix {
            lists_4x4: [const { h264::ScalingList::Default }; 6],
            ..Default::default()
        });
    });
    assert!(results[..5].iter().all(|result| *result == Ok(1)));
    assert!(
        matches!(results[5], Err(Error::Unsupported(_))),
        "{results:?}"
    );
    assert_eq!(results[6..12], vec![Err(Error::MissingReference); 6]);
    assert_eq!(results[12..], [Ok(1), Ok(1)]);
}

/// Portrait videos can be as large as landscape videos.
#[test]
fn largest_pictures_are_supported() {
    std::thread::scope(|scope| {
        for (width, height) in [(3840, 2160), (2160, 3840)] {
            scope.spawn(move || {
                let config = EncoderConfig {
                    width,
                    height,
                    bitrate: 40_000_000,
                    ..CONFIG
                };
                let mut encoder = Encoder::new(config).unwrap();
                let mut decoder = decoder(Codec::H264).unwrap();
                for (i, frame) in clip(width, height, PixelFormat::Nv12, 3).iter().enumerate() {
                    let packet = encoder.encode(&frame.as_ref(), i as u64).unwrap();
                    let frames = decoder.decode(&packet.data, packet.pts_us).unwrap();
                    assert_eq!(frames.len(), 1);
                    let size = (frames[0].frame.width(), frames[0].frame.height());
                    assert_eq!(size, (width, height));
                }
            });
        }
    });
    let result = Encoder::new(EncoderConfig {
        width: 3840,
        height: 2176,
        ..CONFIG
    });
    assert!(matches!(result, Err(Error::InvalidDimensions { .. })));
}

/// Compares the quality with a fast preset of x264 at the same bitrate, without periodic keyframes.
#[test]
fn quality_is_similar_to_x264() {
    let (width, height) = (1280, 720);
    let frames = camera_clip(width, height, 60);
    let config = EncoderConfig {
        width,
        height,
        bitrate: 4_000_000,
        keyframe_interval: None,
        ..CONFIG
    };
    let display = backend::Display;
    let mut encoder = backend::Encoder::new(&display, config).unwrap();
    let ours = encode_all(&mut encoder, &frames, 0);
    let size = |packets: &[EncodedPacket]| packets.iter().map(|p| p.data.len()).sum::<usize>();
    let config = EncoderConfig {
        bitrate: size(&ours) as u32 * 8,
        ..config
    };
    let theirs = encode_with_ffmpeg(&config, &frames);
    let sizes = [size(&ours), size(&theirs)];
    let [ours, theirs] =
        [ours, theirs].map(|packets| psnr(&frames, &decode_all(&display, Codec::H264, &packets)));
    let info = format!("PSNR {ours:.2?}, x264 {theirs:.2?}, sizes {sizes:?}");
    eprintln!("{info}");
    assert!(
        ours[0] > theirs[0] - 0.5 && ours[1] > theirs[1] - 0.5,
        "{info}"
    );
    assert!(sizes[0] as f64 <= sizes[1] as f64 * 1.15, "{info}");
}

/// By default, OpenH264 does not compress pictures enough for this.
#[test]
fn noise_does_not_exceed_the_bitrate() {
    let (width, height) = (640, 360);
    let mut encoder = Encoder::new(EncoderConfig {
        width,
        height,
        bitrate: 12_000_000,
        keyframe_interval: None,
        ..CONFIG
    })
    .unwrap();
    let mut state = 1u32;
    let mut bytes_per_second = |encoder: &mut Encoder| -> f64 {
        let sizes = (0..90).map(|i| {
            let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
            for value in frame.plane_mut(0) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = (state >> 24) as u8;
            }
            frame.plane_mut(1).fill(128);
            (i, encoder.encode(&frame.as_ref(), 0).unwrap().data.len())
        });
        // The first pictures are larger until the encoder has adapted.
        let settled: usize = sizes.filter(|(i, _)| *i >= 30).map(|(_, size)| size).sum();
        settled as f64 / 60.0 * f64::from(CONFIG.frame_rate)
    };
    for bitrate in [12_000_000, 4_000_000] {
        encoder.set_bitrate(bitrate).unwrap();
        let ratio = bytes_per_second(&mut encoder) * 8.0 / f64::from(bitrate);
        assert!(ratio > 0.6 && ratio < 1.15, "{bitrate}: {ratio}");
    }
}

/// OpenH264 only knows frame rates up to 60.
#[test]
fn bitrate_is_accurate_at_high_frame_rates() {
    let frames = camera_clip(640, 360, 48);
    let config = EncoderConfig {
        width: 640,
        height: 360,
        frame_rate: 144,
        keyframe_interval: None,
        ..CONFIG
    };
    let mut encoder = Encoder::new(config).unwrap();
    let mut encode_all = || -> usize {
        let packets = frames
            .iter()
            .map(|frame| encoder.encode(&frame.as_ref(), 0));
        packets.map(|packet| packet.unwrap().data.len()).sum()
    };
    encode_all();
    let bytes: usize = (0..3).map(|_| encode_all()).sum();
    let ratio = bytes as f64 * 8.0 / f64::from(config.bitrate);
    assert!(ratio > 0.8 && ratio < 1.15, "{ratio}");
}

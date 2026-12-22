//! Encoder tests. Encoders can make different decisions, so the results only have to be similar.

use ffmpeg_rs::ffmpeg_oracle::{OracleDecoder, capture_log, trace_headers};
use ffmpeg_rs::{
    Codec, CpuFrame, CpuScaler, DecodedFrame, EncodedPacket, Error, PixelFormat, ScalerConfig,
    VideoDecoder, VideoEncoder, VideoScaler,
};

use crate::backend::{Decoder, DecoderConfig, Display, Encoder, EncoderConfig};
use crate::common::{DEFAULTS, Random, clip, lock_hardware, time_and_size};
use crate::{
    MAX_BITRATE_RATIO, MAX_SIZE_RATIO, MAX_STATIC_SIZE, TOO_SMALL, encode_with_ffmpeg,
    limit_encoders, lock_hardware_for_decoding, nv12_planes, open,
};

const CODECS: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];

/// The same settings as those of the FFmpeg encoders.
pub const CONFIG: EncoderConfig = EncoderConfig {
    codec: Codec::H264,
    width: DEFAULTS.width,
    height: DEFAULTS.height,
    frame_rate: 60,
    bitrate: 2_000_000,
    keyframe_interval: Some(12),
};

/// Runs a test in parallel for each codec that this machine can encode.
pub fn for_each_codec(test: impl Fn(&Display, EncoderConfig) + Sync) {
    std::thread::scope(|scope| {
        for codec in CODECS {
            let test = &test;
            scope.spawn(move || {
                let _guard = limit_encoders();
                if let Some(display) = open(codec, Display::encoders) {
                    test(&display, EncoderConfig { codec, ..CONFIG });
                }
            });
        }
    });
}

/// Encodes frames, whose timestamps start at the frame number `first`.
pub fn encode_all(encoder: &mut Encoder, frames: &[CpuFrame], first: usize) -> Vec<EncodedPacket> {
    let _guard = lock_hardware();
    let packets = frames.iter().enumerate().map(|(i, frame)| {
        let pts_us = (first + i) as u64 * 1_000_000 / 60;
        let packet = encoder.encode(&frame.as_ref(), pts_us).unwrap();
        assert_eq!(packet.pts_us, pts_us);
        packet
    });
    packets.collect()
}

/// Decodes a stream with FFmpeg, which must not find any errors, and checks that every packet
/// contains one picture that is output immediately, and that the hardware decodes the same.
///
/// FFmpeg ignores the display size of AV1 streams, so its pictures are cropped here.
pub fn decode_all(display: &Display, codec: Codec, packets: &[EncodedPacket]) -> Vec<DecodedFrame> {
    let data: Vec<&[u8]> = packets.iter().map(|packet| &*packet.data).collect();
    trace_headers(codec, &data).unwrap();

    let mut oracle = OracleDecoder::new(codec).unwrap();
    let config = DecoderConfig {
        codec,
        low_delay: false,
    };
    let mut frames = Vec::new();
    let ((), log) = capture_log(|| {
        for packet in packets {
            frames.extend(oracle.decode(&packet.data, packet.pts_us).unwrap());
        }
        frames.extend(oracle.flush().unwrap());
    });
    assert!(!log.iter().any(|line| is_problem(line)), "{log:#?}");
    assert_eq!(frames.len(), packets.len());

    let _guard = lock_hardware_for_decoding();
    let mut decoder = Decoder::new(display, config).unwrap();
    for (i, (packet, expected)) in packets.iter().zip(&mut frames).enumerate() {
        let actual = decoder.decode(&packet.data, packet.pts_us).unwrap();
        assert_eq!(actual.len(), 1, "packet {i} is not output immediately");
        if codec == Codec::Av1 {
            let (width, height) = time_and_size(&actual[0]).1;
            expected.frame = cropped(&expected.frame, width, height);
        }
        assert_eq!(time_and_size(&actual[0]), time_and_size(expected));
        assert_eq!(expected.pts_us, packet.pts_us);
        assert!(
            nv12_planes(&actual[0].frame) == nv12_planes(&expected.frame),
            "{codec:?}: decoders have different results for packet {i}"
        );
    }
    frames
}

fn is_problem(line: &str) -> bool {
    let line = line.to_lowercase();
    [
        "error", "invalid", "missing", "corrupt", "illegal", "overread",
    ]
    .iter()
    .any(|word| line.contains(word))
}

/// Returns the PSNR of the luma and chroma planes of a sequence, in dB.
pub fn psnr(expected: &[CpuFrame], actual: &[DecodedFrame]) -> [f64; 2] {
    assert_eq!(expected.len(), actual.len());
    let mut errors = [0u64; 2];
    let mut counts = [0; 2];
    for (expected, actual) in expected.iter().zip(actual) {
        let planes = nv12_planes(expected)
            .into_iter()
            .zip(nv12_planes(&actual.frame));
        for (i, (expected, actual)) in planes.enumerate() {
            assert_eq!(expected.len(), actual.len());
            let samples = expected.iter().zip(&actual);
            errors[i] += samples
                .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
                .sum::<u64>();
            counts[i] += expected.len();
        }
    }
    [0, 1].map(|i| 10.0 * (255.0 * 255.0 * counts[i] as f64 / errors[i].max(1) as f64).log10())
}

/// Returns a clip like a camera records it: a moving surface with details of all sizes, and some
/// noise. The amount of data it needs depends on the quality, unlike that of [`clip`].
pub fn camera_clip(width: u32, height: u32, count: usize) -> Vec<CpuFrame> {
    const SIZE: usize = 512;
    let mut random = Random::new();
    // The sum of random grids of different sizes, with interpolation between the grid points.
    let mut surface = vec![0; SIZE * SIZE];
    for (step, amplitude) in [
        (128, 64),
        (64, 40),
        (32, 28),
        (16, 20),
        (8, 14),
        (4, 9),
        (2, 6),
    ] {
        let grid: Vec<i32> = (0..SIZE * SIZE)
            .map(|_| random.below(2 * amplitude + 1) as i32 - amplitude as i32)
            .collect();
        let point = |x: usize, y: usize| grid[y * step % SIZE * SIZE + x * step % SIZE];
        for (i, value) in surface.iter_mut().enumerate() {
            let ((x, dx), (y, dy)) = (
                (i % SIZE / step, i % SIZE % step),
                (i / SIZE / step, i / SIZE % step),
            );
            let mix = |a: i32, b: i32, position: usize| {
                (a * (step - position) as i32 + b * position as i32) / step as i32
            };
            let above = mix(point(x, y), point(x + 1, y), dx);
            let below = mix(point(x, y + 1), point(x + 1, y + 1), dx);
            *value += mix(above, below, dy);
        }
    }
    let at = |x: usize, y: usize| surface[y % SIZE * SIZE + x % SIZE];
    let frame = |index: usize| {
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
        let stride = frame.stride(0);
        for (i, sample) in frame.plane_mut(0).iter_mut().enumerate() {
            let (x, y) = (i % stride, i / stride);
            let noise = random.below((x / 64 + y / 64) % 8 + 1) as i32;
            *sample = (125 + at(x + index * 3, y + index) + noise).clamp(16, 235) as u8;
        }
        let stride = frame.stride(1);
        for (i, sample) in frame.plane_mut(1).iter_mut().enumerate() {
            let (x, y) = ((i % stride) & !1, i / stride * 2);
            let offset = i % 2 * 300;
            *sample = (128 + at(x + index * 3 + offset, y + index) / 4) as u8;
        }
        frame
    };
    (0..count).map(frame).collect()
}

/// Returns a clip of a dark editor window with colored text that is scrolled now and then.
fn text_clip(width: u32, height: u32, count: usize) -> Vec<CpuFrame> {
    const GLYPH: (usize, usize) = (8, 16);
    const COLORS: [[u8; 2]; 4] = [[128, 128], [160, 110], [100, 150], [120, 170]];
    let mut random = Random::new();
    // Each row of a glyph has one bit for every column.
    let glyphs: Vec<[u8; 12]> = (0..64)
        .map(|_| std::array::from_fn(|_| random.below(128) as u8))
        .collect();
    let columns = width as usize / GLYPH.0;
    let lines: Vec<Vec<Option<usize>>> = (0..200)
        .map(|_| {
            let (start, end) = (random.below(8) * 4, random.below(columns / 2));
            let glyph = |i| (i >= start && i < end && !random.one_in(6)).then(|| random.below(64));
            (0..columns).map(glyph).collect()
        })
        .collect();
    let frame = |index: usize| {
        let offset = index / 5 * 3 * GLYPH.1;
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
        let glyph_at = |x: usize, y: usize| {
            let line = &lines[(y + offset) / GLYPH.1 % lines.len()];
            line.get(x / GLYPH.0).copied().flatten()
        };
        let stride = frame.stride(0);
        for (i, sample) in frame.plane_mut(0).iter_mut().enumerate() {
            let (x, y) = (i % stride, i / stride);
            let row = glyph_at(x, y).and_then(|glyph| glyphs[glyph].get(y % GLYPH.1));
            let is_ink = row.is_some_and(|row| row >> (x % GLYPH.0) & 1 == 1);
            *sample = if is_ink { 200 } else { 35 };
        }
        let stride = frame.stride(1);
        for (i, sample) in frame.plane_mut(1).iter_mut().enumerate() {
            let (x, y) = ((i % stride) & !1, i / stride * 2);
            let color = glyph_at(x, y).map_or([128, 128], |glyph| COLORS[glyph % 4]);
            *sample = color[i % 2];
        }
        frame
    };
    (0..count).map(frame).collect()
}

fn size_of(packets: &[EncodedPacket]) -> usize {
    packets.iter().map(|packet| packet.data.len()).sum()
}

/// Returns the number of bits per second in packets for 60 frames per second.
fn bitrate_of(packets: &[EncodedPacket]) -> f64 {
    size_of(packets) as f64 * 8.0 * 60.0 / packets.len() as f64
}

#[test]
fn quality_is_similar_to_ffmpeg() {
    for_each_codec(|display, config| {
        std::thread::scope(|scope| {
            for (width, height) in [(1920, 1080), (1366, 768), (320, 180)] {
                let config = EncoderConfig {
                    width,
                    height,
                    ..config
                };
                scope.spawn(move || {
                    let frames = camera_clip(width, height, 26);
                    assert_similar_to_ffmpeg(display, config, &frames);
                });
            }
            let config = EncoderConfig {
                width: 2560,
                height: 1440,
                bitrate: 15_000_000,
                ..config
            };
            scope.spawn(move || {
                let frames = text_clip(2560, 1440, 26);
                assert_similar_to_ffmpeg(display, config, &frames);
            });
        });
    });
}

fn assert_similar_to_ffmpeg(display: &Display, config: EncoderConfig, frames: &[CpuFrame]) {
    let EncoderConfig {
        codec,
        width,
        height,
        ..
    } = config;
    let mut encoder = Encoder::new(display, config).unwrap();
    let packets = encode_all(&mut encoder, frames, 0);
    // The number of encoders can be limited.
    drop(encoder);
    for (i, packet) in packets.iter().enumerate() {
        assert_eq!(packet.is_keyframe, i % 12 == 0);
    }
    let decoded = decode_all(display, codec, &packets);
    assert_eq!(time_and_size(&decoded[0]).1, (width, height));
    let ours = psnr(frames, &decoded);

    let ffmpeg = encode_with_ffmpeg(&config, frames);
    let mut decoder = OracleDecoder::new(codec).unwrap();
    let mut decoded = decoder.decode_all(&ffmpeg).unwrap();
    for frame in &mut decoded {
        frame.frame = cropped(&frame.frame, width, height);
    }
    let theirs = psnr(frames, &decoded);
    let sizes = [size_of(&packets), size_of(&ffmpeg)];
    let info = format!(
        "{codec:?} {width}x{height}: PSNR {ours:.2?}, FFmpeg {theirs:.2?}, sizes {sizes:?}"
    );
    eprintln!("{info}");
    // With text, x264 can spend bits on chroma while luma is several decibels worse than ours.
    let max_chroma_loss = if ours[0] > theirs[0] + 3.0 { 3.0 } else { 1.0 };
    assert!(
        ours[0] > theirs[0] - 1.0 && ours[1] > theirs[1] - max_chroma_loss,
        "{info}"
    );
    assert!(
        sizes[0] as f64 <= sizes[1] as f64 * MAX_SIZE_RATIO,
        "{info}"
    );
}

/// Removes rows and columns from the bottom and right.
pub fn cropped(frame: &CpuFrame, width: u32, height: u32) -> CpuFrame {
    let mut out = CpuFrame::new(width, height, frame.format()).unwrap();
    let (layouts, _) = frame.format().plane_layouts(width, height).unwrap();
    for (p, layout) in layouts[..frame.plane_count()].iter().enumerate() {
        let stride = out.stride(p);
        let rows = out.plane_mut(p).chunks_mut(stride);
        for (target, row) in rows.zip(frame.plane(p).chunks(frame.stride(p))) {
            target[..layout.width_bytes].copy_from_slice(&row[..layout.width_bytes]);
        }
    }
    out
}

/// AV1 needs several tiles for pictures of this size.
#[test]
fn large_pictures_are_supported() {
    let (width, height) = (7680, 4320);
    let frames = camera_clip(width, height, 3);
    for_each_codec(|display, config| {
        let mut config = EncoderConfig {
            width,
            height,
            bitrate: 200_000_000,
            ..config
        };
        let capabilities = display.encoders();
        let capability = capabilities.iter().find(|c| c.codec == config.codec);
        let is_supported = capability.is_some_and(|c| c.max_width >= width);
        if config.codec == Codec::H264 || !is_supported {
            let result = Encoder::new(display, config);
            assert!(matches!(result, Err(Error::InvalidDimensions { .. })));
            if config.codec == Codec::H264 {
                return;
            }
            // Older GPUs only support 4K.
            (config.width, config.height) = (4096, 2160);
        }
        let frames: Vec<_> = frames
            .iter()
            .map(|frame| cropped(frame, config.width, config.height))
            .collect();
        let mut encoder = Encoder::new(display, config).unwrap();
        let packets = encode_all(&mut encoder, &frames, 0);
        let psnr = psnr(&frames, &decode_all(display, config.codec, &packets));
        assert!(psnr[0] > 30.0 && psnr[1] > 30.0, "{psnr:.2?}");
    });
}

#[test]
fn stream_changes_do_not_interrupt_decoding() {
    for_each_codec(|display, config| {
        let config = EncoderConfig {
            keyframe_interval: None,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        let mut frames = Vec::new();
        let mut packets = Vec::new();
        let mut keyframes = Vec::new();
        let mut run = |encoder: &mut Encoder, width, height, is_new: bool| {
            let clip = camera_clip(width, height, 10);
            if is_new {
                keyframes.push(packets.len());
            }
            packets.extend(encode_all(encoder, &clip, packets.len()));
            frames.extend(clip);
        };
        run(&mut encoder, 320, 180, true);
        // A receiver lost a packet.
        encoder.request_keyframe();
        run(&mut encoder, 320, 180, true);
        encoder.set_bitrate(500_000).unwrap();
        run(&mut encoder, 320, 180, false);
        encoder.set_dimensions(1366, 768).unwrap();
        run(&mut encoder, 1366, 768, true);
        encoder.set_dimensions(1366, 768).unwrap();
        encoder.set_bitrate(8_000_000).unwrap();
        run(&mut encoder, 1366, 768, false);
        // All of it at the same time.
        encoder.set_bitrate(2_000_000).unwrap();
        encoder.request_keyframe();
        encoder.set_dimensions(640, 360).unwrap();
        run(&mut encoder, 640, 360, true);

        let actual: Vec<_> = (0..packets.len())
            .filter(|&i| packets[i].is_keyframe)
            .collect();
        assert_eq!(actual, keyframes);
        let decoded = decode_all(display, config.codec, &packets);
        for start in (0..frames.len()).step_by(10) {
            let psnr = psnr(&frames[start..][..10], &decoded[start..][..10]);
            assert!(
                psnr[0] > 28.0 && psnr[1] > 28.0,
                "frame {start}: {psnr:.2?}"
            );
        }
    });
}

#[test]
fn bitrate_is_accurate() {
    let frames = camera_clip(640, 360, 30);
    for_each_codec(|display, config| {
        let config = EncoderConfig {
            width: 640,
            height: 360,
            keyframe_interval: None,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        for bitrate in [1_000_000, 4_000_000, 500_000, 2_000_000] {
            encoder.set_bitrate(bitrate).unwrap();
            // Give the encoder half a second to adapt.
            encode_all(&mut encoder, &frames, 0);
            let packets: Vec<_> = (0..4)
                .flat_map(|_| encode_all(&mut encoder, &frames, 0))
                .collect();
            let ratio = bitrate_of(&packets) / f64::from(bitrate);
            eprintln!("{:?}: {ratio:.3} times the target {bitrate}", config.codec);
            assert!(ratio > 0.8 && ratio < MAX_BITRATE_RATIO, "{ratio}");
            assert!(!packets.iter().any(|packet| packet.is_keyframe));
        }
    });
}

#[test]
fn frames_are_converted_and_scaled() {
    for_each_codec(|display, config| {
        let config = EncoderConfig {
            bitrate: 20_000_000,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        for (width, height, format) in [
            (320, 180, PixelFormat::Bgra),
            (640, 360, PixelFormat::Bgra),
            (1366, 768, PixelFormat::Rgba),
            (320, 180, PixelFormat::Yuv420p),
        ] {
            let frames = clip(width, height, format, 3);
            let expected = frames.iter().map(|frame| {
                let mut out = CpuFrame::new(320, 180, PixelFormat::Nv12).unwrap();
                scaler.scale(&frame.as_ref(), &mut out.as_mut()).unwrap();
                out
            });
            let expected: Vec<_> = expected.collect();
            encoder.request_keyframe();
            let packets = encode_all(&mut encoder, &frames, 0);
            let psnr = psnr(&expected, &decode_all(display, config.codec, &packets));
            assert!(psnr[0] > 35.0 && psnr[1] > 35.0, "{format:?}: {psnr:.2?}");
        }
    });
}

#[test]
fn static_pictures_are_small_and_not_delayed() {
    for_each_codec(|display, config| {
        let config = EncoderConfig {
            keyframe_interval: None,
            ..config
        };
        let frames = vec![clip(320, 180, PixelFormat::Nv12, 9).remove(8); 60];
        let mut encoder = Encoder::new(display, config).unwrap();
        let packets = encode_all(&mut encoder, &frames, 0);
        let decoded = decode_all(display, config.codec, &packets);
        let quality = psnr(&frames[..30], &decoded[30..]);
        assert!(quality[0] > 40.0, "{quality:.2?}");
        // Nothing is padded to reach the bitrate.
        let last = size_of(&packets[50..]) / 10;
        assert!(last < MAX_STATIC_SIZE, "{last} bytes per frame");
    });
}

#[test]
fn unusable_settings_are_rejected() {
    for_each_codec(|display, config| {
        let error = |config| Encoder::new(display, config).err();
        for config in [
            EncoderConfig {
                bitrate: 0,
                ..config
            },
            EncoderConfig {
                frame_rate: 0,
                ..config
            },
            EncoderConfig {
                keyframe_interval: Some(0),
                ..config
            },
        ] {
            assert!(
                matches!(error(config), Some(Error::InvalidSetting(_))),
                "{config:?}"
            );
        }
        let sizes = [
            (0, 180),
            (321, 180),
            (320, 181),
            TOO_SMALL,
            (16384, 8192),
            (100_000, 2),
        ];
        for (width, height) in sizes {
            let config = EncoderConfig {
                width,
                height,
                ..config
            };
            let error = error(config);
            assert!(
                matches!(error, Some(Error::InvalidDimensions { .. })),
                "{config:?}: {error:?}"
            );
        }

        // The encoder still works after a rejected change.
        let mut encoder = Encoder::new(display, config).unwrap();
        let frames = clip(320, 180, PixelFormat::Nv12, 4);
        let mut packets = encode_all(&mut encoder, &frames[..2], 0);
        assert!(encoder.set_bitrate(0).is_err());
        assert!(encoder.set_dimensions(1, 1).is_err());
        packets.extend(encode_all(&mut encoder, &frames[2..], 2));
        let decoded = decode_all(display, config.codec, &packets);
        assert!(!packets[2].is_keyframe);
        assert!(psnr(&frames, &decoded)[0] > 30.0);
    });
}

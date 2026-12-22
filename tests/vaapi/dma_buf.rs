//! Tests for pictures in GPU memory that are shared with FFmpeg.

use std::fs::File;
use std::sync::Arc;
use std::time::Duration;

use ffmpeg_rs::ffmpeg_oracle::{export_dma_buf, read_dma_buf};
use ffmpeg_rs::vaapi::{Decoder, DecoderConfig, DmaBuf, DmaBufPlane, Encoder, EncoderConfig};
use ffmpeg_rs::{
    CpuFrame, CpuScaler, EncodedPacket, Error, PixelFormat, ScalerConfig, VideoEncoder, VideoScaler,
};

use crate::common::{clip, lock_hardware};
use crate::encode::{CONFIG, camera_clip, cropped, decode_all, encode_all, for_each_codec, psnr};
use crate::nv12_planes;

/// Encodes shared pictures.
fn encode_shared(encoder: &mut Encoder, pictures: &[DmaBuf]) -> Vec<EncodedPacket> {
    let _guard = lock_hardware();
    let packets = pictures.iter().zip(0..);
    packets
        .map(|(picture, i)| encoder.encode_dma_buf(picture, i * 16_667).unwrap())
        .collect()
}

fn share(frames: &[CpuFrame]) -> Vec<DmaBuf> {
    let frames = frames.iter();
    frames
        .map(|frame| export_dma_buf(&frame.as_ref()).unwrap())
        .collect()
}

/// Decodes a video, reads the pictures with FFmpeg, and encodes them again. Nothing is copied.
#[test]
fn decoded_pictures_are_shared() {
    for_each_codec(|display, config| {
        for (width, height) in [(1920, 1080), (1366, 768), (320, 180)] {
            let config = EncoderConfig {
                width,
                height,
                bitrate: 20_000_000,
                ..config
            };
            let frames = camera_clip(width, height, 4);
            let mut encoder = Encoder::new(display, config).unwrap();
            let packets = encode_all(&mut encoder, &frames, 0);
            let config = DecoderConfig {
                codec: config.codec,
                low_delay: true,
            };
            let mut decoder = Decoder::new(display, config).unwrap();
            let mut pictures = Vec::new();
            for packet in &packets {
                let surfaces = decoder.decode_to_surfaces(&packet.data, 0).unwrap();
                assert_eq!(surfaces.len(), 1);
                let picture = surfaces[0].frame.export_dma_buf().unwrap();
                assert_eq!(picture.visible_size(), (width, height));
                let actual = cropped(&read_dma_buf(&picture).unwrap(), width, height);
                let expected = surfaces[0].frame.to_cpu().unwrap();
                assert!(nv12_planes(&actual) == nv12_planes(&expected));
                pictures.push(picture);
            }

            encoder.request_keyframe();
            let packets = encode_shared(&mut encoder, &pictures);
            assert_eq!(encoder.last_stage_times().convert, Duration::ZERO);
            let decoded = decode_all(display, config.codec, &packets);
            let psnr = psnr(&frames, &decoded);
            assert!(psnr[0] > 32.0 && psnr[1] > 32.0, "{psnr:.2?}");
        }
    });
}

/// Pictures that don't need padding result in the same packets, no matter how they get to the GPU.
#[test]
fn shared_pictures_are_encoded_like_uploaded_ones() {
    let frames = camera_clip(1280, 720, 5);
    for_each_codec(|display, config| {
        let config = EncoderConfig {
            width: 1280,
            height: 720,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        let expected = encode_all(&mut encoder, &frames, 0);
        let mut encoder = Encoder::new(display, config).unwrap();
        let actual = encode_shared(&mut encoder, &share(&frames));
        assert_eq!(encoder.last_stage_times().convert, Duration::ZERO);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(actual.data == expected.data);
        }
    });
}

#[test]
fn shared_pictures_are_converted_and_scaled() {
    for_each_codec(|display, config| {
        let (width, height) = (1366, 768);
        let config = EncoderConfig {
            width,
            height,
            bitrate: 50_000_000,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        for (source_width, source_height, format) in [
            (1366, 768, PixelFormat::Bgra),
            (1920, 1080, PixelFormat::Bgra),
            (640, 360, PixelFormat::Rgba),
            (1366, 768, PixelFormat::Nv12),
            (640, 360, PixelFormat::Nv12),
        ] {
            let frames = clip(source_width, source_height, format, 3);
            let expected = frames.iter().map(|frame| {
                let mut out = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
                scaler.scale(&frame.as_ref(), &mut out.as_mut()).unwrap();
                out
            });
            let expected: Vec<_> = expected.collect();
            encoder.request_keyframe();
            let packets = encode_shared(&mut encoder, &share(&frames));
            assert_ne!(encoder.last_stage_times().convert, Duration::ZERO);
            let psnr = psnr(&expected, &decode_all(display, config.codec, &packets));
            eprintln!(
                "PSNR {:?} {format:?} {source_width}: {psnr:.2?}",
                config.codec
            );
            assert!(psnr[0] > 35.0 && psnr[1] > 35.0, "{format:?}: {psnr:.2?}");
        }
    });
}

#[test]
fn cropped_parts_are_not_encoded() {
    for_each_codec(|display, config| {
        let frames = clip(640, 360, PixelFormat::Bgra, 3);
        let mut pictures = share(&frames);
        for picture in &mut pictures {
            (picture.crop.left, picture.crop.right) = (100, 220);
            (picture.crop.top, picture.crop.bottom) = (60, 120);
        }
        let expected = frames.iter().map(|frame| {
            let mut part = CpuFrame::new(320, 180, PixelFormat::Bgra).unwrap();
            let (stride, part_stride) = (frame.stride(0), part.stride(0));
            let rows = frame.plane(0).chunks(stride).skip(60);
            for (target, row) in part.plane_mut(0).chunks_mut(part_stride).zip(rows) {
                target[..320 * 4].copy_from_slice(&row[100 * 4..][..320 * 4]);
            }
            let mut out = CpuFrame::new(320, 180, PixelFormat::Nv12).unwrap();
            let mut scaler = CpuScaler::new(ScalerConfig::default());
            scaler.scale(&part.as_ref(), &mut out.as_mut()).unwrap();
            out
        });
        let expected: Vec<_> = expected.collect();
        let config = EncoderConfig {
            bitrate: 20_000_000,
            ..config
        };
        let mut encoder = Encoder::new(display, config).unwrap();
        let packets = encode_shared(&mut encoder, &pictures);
        let psnr = psnr(&expected, &decode_all(display, config.codec, &packets));
        assert!(psnr[0] > 35.0 && psnr[1] > 35.0, "{psnr:.2?}");
    });
}

#[test]
fn invalid_descriptions_are_rejected() {
    let Some(display) = crate::open(CONFIG.codec, |display| display.encoders()) else {
        return;
    };
    let mut encoder = Encoder::new(&display, CONFIG).unwrap();
    let valid = &share(&clip(320, 180, PixelFormat::Nv12, 1))[0];
    let mut error = |change: &dyn Fn(&mut DmaBuf)| {
        let mut picture = valid.clone();
        change(&mut picture);
        encoder.encode_dma_buf(&picture, 0).unwrap_err()
    };
    let format = error(&|picture| picture.format = 0);
    assert!(matches!(format, Error::Unsupported(_)), "{format}");
    let planes = error(&|picture| picture.planes.truncate(1));
    assert!(matches!(planes, Error::InvalidPlaneCount { .. }));
    let planes = error(&|picture| picture.planes = vec![picture.planes[0].clone(); 5]);
    assert!(matches!(planes, Error::InvalidPlaneCount { .. }));
    for size in [(0, 180), (320, 0), (100_000, 180)] {
        let size = error(&|picture| (picture.width, picture.height) = size);
        assert!(matches!(size, Error::InvalidDimensions { .. }), "{size}");
    }
    let crop = error(&|picture| (picture.crop.left, picture.crop.right) = (u32::MAX, 1));
    assert!(matches!(crop, Error::InvalidDimensions { .. }), "{crop}");
    let crop = error(&|picture| (picture.crop.top, picture.crop.bottom) = (100, 80));
    assert!(matches!(crop, Error::InvalidDimensions { .. }), "{crop}");

    let linear = |change: fn(&mut DmaBufPlane)| {
        move |picture: &mut DmaBuf| {
            picture.modifier = 0;
            change(&mut picture.planes[1]);
        }
    };
    let offset = error(&linear(|plane| plane.offset = u32::MAX));
    assert!(matches!(offset, Error::BufferTooSmall { .. }), "{offset}");
    let stride = error(&linear(|plane| plane.stride = 319));
    assert!(matches!(stride, Error::InvalidStride { .. }), "{stride}");
    let stride = error(&linear(|plane| plane.stride = u32::MAX));
    assert!(matches!(stride, Error::BufferTooSmall { .. }), "{stride}");
    let file = error(&|picture| {
        let file = File::open("/dev/null").unwrap();
        picture.planes[0].fd = Arc::new(file.into());
    });
    assert!(matches!(file, Error::BufferTooSmall { .. }), "{file}");

    // None of this affects the encoder.
    assert!(encoder.encode_dma_buf(valid, 0).unwrap().is_keyframe);
}

//! Tests for pictures in GPU memory that are shared with FFmpeg, which has its own device.

use std::os::windows::io::AsHandle;
use std::time::Duration;

use ffmpeg_rs::d3d11::{Decoder, DecoderConfig, Device, Encoder, EncoderConfig, SharedTexture};
use ffmpeg_rs::ffmpeg_oracle::{OracleDecoder, export_texture, read_texture};
use ffmpeg_rs::{
    CpuFrame, CpuScaler, EncodedPacket, Error, PixelFormat, ScalerConfig, VideoEncoder, VideoScaler,
};

use crate::common::{clip, lock_hardware};
use crate::encode::{CONFIG, camera_clip, decode_all, encode_all, for_each_codec, psnr};
use crate::{nv12_planes, padded};

/// Encodes shared pictures.
fn encode_shared(encoder: &mut Encoder, pictures: &[SharedTexture]) -> Vec<EncodedPacket> {
    let _guard = lock_hardware();
    let packets = pictures.iter().zip(0..);
    packets
        .map(|(picture, i)| encoder.encode_texture(picture, i * 16_667).unwrap())
        .collect()
}

fn share(device: &Device, frames: &[CpuFrame]) -> Vec<SharedTexture> {
    let share = |frame: &CpuFrame| {
        let handle = export_texture(&frame.as_ref()).unwrap();
        SharedTexture::open(device, handle.as_handle()).unwrap()
    };
    frames.iter().map(share).collect()
}

/// Decodes a video, reads the pictures with FFmpeg, and encodes them again.
#[test]
fn decoded_pictures_are_shared() {
    for_each_codec(|device, config| {
        for (width, height) in [(1920, 1080), (1366, 768), (320, 180)] {
            let config = EncoderConfig {
                width,
                height,
                bitrate: 20_000_000,
                ..config
            };
            let frames = camera_clip(width, height, 4);
            let mut encoder = Encoder::new(device, config).unwrap();
            let packets = encode_all(&mut encoder, &frames, 0);

            let guard = lock_hardware();
            let config = DecoderConfig {
                codec: config.codec,
                low_delay: true,
            };
            let mut decoder = Decoder::new(device, config).unwrap();
            let mut pictures = Vec::new();
            for packet in &packets {
                let textures = decoder.decode_to_textures(&packet.data, 0).unwrap();
                assert_eq!(textures.len(), 1);
                let frame = &textures[0].frame;
                let picture = SharedTexture::new(device, width, height).unwrap();
                frame.copy_to(&picture).unwrap();
                let handle = picture.export().unwrap();
                let actual = read_texture(handle.as_handle(), (width, height)).unwrap();
                let expected = frame.to_cpu().unwrap();
                assert!(nv12_planes(&actual) == nv12_planes(&expected));
                pictures.push(picture);
            }
            drop(decoder);
            drop(guard);

            encoder.request_keyframe();
            let packets = encode_shared(&mut encoder, &pictures);
            assert_eq!(encoder.last_stage_times().convert, Duration::ZERO);
            let decoded = decode_all(device, config.codec, &packets);
            let psnr = psnr(&frames, &decoded);
            assert!(psnr[0] > 32.0 && psnr[1] > 32.0, "{psnr:.2?}");
        }
    });
}

/// The decoder and the encoder can use the same device without sharing handles.
#[test]
fn decoded_pictures_are_encoded_without_a_copy() {
    for_each_codec(|device, config| {
        let config = EncoderConfig {
            bitrate: 20_000_000,
            ..config
        };
        let frames = camera_clip(320, 180, 4);
        let mut encoder = Encoder::new(device, config).unwrap();
        let packets = encode_all(&mut encoder, &frames, 0);
        let guard = lock_hardware();
        let config = DecoderConfig {
            codec: config.codec,
            low_delay: true,
        };
        let mut decoder = Decoder::new(device, config).unwrap();
        encoder.request_keyframe();
        let mut encode = |packet: &EncodedPacket| {
            let textures = decoder.decode_to_textures(&packet.data, 0).unwrap();
            let frame = &textures[0].frame;
            let (texture, index) = frame.as_raw();
            // SAFETY: the texture is valid as long as `frame`.
            let mut picture = unsafe { SharedTexture::from_raw(device, texture, index) }.unwrap();
            let coded_size = picture.visible_size();
            picture.crop.right = coded_size.0 - frame.width();
            picture.crop.bottom = coded_size.1 - frame.height();
            encoder.encode_texture(&picture, packet.pts_us).unwrap()
        };
        let packets: Vec<_> = packets.iter().map(&mut encode).collect();
        drop(decoder);
        drop(guard);
        let psnr = psnr(&frames, &decode_all(device, config.codec, &packets));
        assert!(psnr[0] > 32.0 && psnr[1] > 32.0, "{psnr:.2?}");
    });
}

/// Pictures that don't need padding result in the same packets, no matter how they get to the GPU.
#[test]
fn shared_pictures_are_encoded_like_uploaded_ones() {
    let frames = camera_clip(1280, 720, 5);
    for_each_codec(|device, config| {
        let config = EncoderConfig {
            width: 1280,
            height: 720,
            ..config
        };
        let mut encoder = Encoder::new(device, config).unwrap();
        let expected = encode_all(&mut encoder, &frames, 0);
        let mut encoder = Encoder::new(device, config).unwrap();
        let actual = encode_shared(&mut encoder, &share(device, &frames));
        assert_eq!(encoder.last_stage_times().convert, Duration::ZERO);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(actual.data == expected.data);
        }
    });
}

/// AMD's AV1 encoder needs larger pictures. FFmpeg shows the additional part, which must not contain
/// anything else than the pixels at the edges.
#[test]
fn padding_repeats_the_edges() {
    for_each_codec(|device, config| {
        for (width, height) in [(1366, 768), (320, 180)] {
            let config = EncoderConfig {
                width,
                height,
                bitrate: 20_000_000,
                ..config
            };
            let frames = camera_clip(width, height, 3);
            let mut encoder = Encoder::new(device, config).unwrap();
            // Only the texture path must overwrite this picture completely.
            let white = CpuFrame::new(width, height, PixelFormat::Bgra).map(|mut frame| {
                frame.plane_mut(0).fill(255);
                frame
            });
            encode_all(&mut encoder, &[white.unwrap()], 0);
            encoder.request_keyframe();
            let packets = encode_shared(&mut encoder, &share(device, &frames));
            assert_eq!(encoder.last_stage_times().convert, Duration::ZERO);

            let mut decoder = OracleDecoder::new(config.codec).unwrap();
            let decoded = decoder.decode_all(&packets).unwrap();
            let size = (decoded[0].frame.width(), decoded[0].frame.height());
            let expected = frames.iter().map(|frame| padded(frame, size.0, size.1));
            let psnr = psnr(&expected.collect::<Vec<_>>(), &decoded);
            eprintln!("PSNR {:?} {size:?}: {psnr:.2?}", config.codec);
            assert!(psnr[0] > 35.0 && psnr[1] > 35.0, "{size:?}: {psnr:.2?}");
        }
    });
}

#[test]
fn shared_pictures_are_converted_and_scaled() {
    for_each_codec(|device, config| {
        let (width, height) = (1366, 768);
        let config = EncoderConfig {
            width,
            height,
            bitrate: 50_000_000,
            ..config
        };
        let mut encoder = Encoder::new(device, config).unwrap();
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        for (source_width, source_height, format) in [
            (1366, 768, PixelFormat::Bgra),
            (1920, 1080, PixelFormat::Bgra),
            (640, 360, PixelFormat::Bgra),
            (640, 360, PixelFormat::Nv12),
        ] {
            // NV12 pictures of `clip` mostly consist of hard edges, where filters differ the most.
            let frames = match format {
                PixelFormat::Nv12 => camera_clip(source_width, source_height, 3),
                _ => clip(source_width, source_height, format, 3),
            };
            let expected = frames.iter().map(|frame| {
                let mut out = CpuFrame::new(width, height, PixelFormat::Nv12).unwrap();
                scaler.scale(&frame.as_ref(), &mut out.as_mut()).unwrap();
                out
            });
            let expected: Vec<_> = expected.collect();
            encoder.request_keyframe();
            let packets = encode_shared(&mut encoder, &share(device, &frames));
            assert_ne!(encoder.last_stage_times().convert, Duration::ZERO);
            let psnr = psnr(&expected, &decode_all(device, config.codec, &packets));
            eprintln!(
                "PSNR {:?} {format:?} {source_width}: {psnr:.2?}",
                config.codec
            );
            // To enlarge pictures, AMD's video processor uses a sharper filter than `CpuScaler`, and
            // shifts them by half a pixel.
            let limit = if source_width < width { 32.0 } else { 35.0 };
            assert!(psnr[0] > limit && psnr[1] > 35.0, "{format:?}: {psnr:.2?}");
        }
    });
}

#[test]
fn cropped_parts_are_not_encoded() {
    for_each_codec(|device, config| {
        for format in [PixelFormat::Bgra, PixelFormat::Nv12] {
            let frames = clip(640, 360, format, 3);
            let mut pictures = share(device, &frames);
            for picture in &mut pictures {
                (picture.crop.left, picture.crop.right) = (100, 220);
                (picture.crop.top, picture.crop.bottom) = (60, 120);
            }
            let expected = frames.iter().map(|frame| {
                let mut part = CpuFrame::new(320, 180, format).unwrap();
                // The planes of NV12 have one byte per column, and half of the UV rows are missing.
                let (bytes, planes) = match format {
                    PixelFormat::Nv12 => (1, 2),
                    _ => (4, 1),
                };
                for p in 0..planes {
                    let (stride, part_stride) = (frame.stride(p), part.stride(p));
                    let rows = frame.plane(p).chunks(stride).skip(60 >> p);
                    for (target, row) in part.plane_mut(p).chunks_mut(part_stride).zip(rows) {
                        let row = &row[100 * bytes..][..320 * bytes];
                        target[..320 * bytes].copy_from_slice(row);
                    }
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
            let mut encoder = Encoder::new(device, config).unwrap();
            let packets = encode_shared(&mut encoder, &pictures);
            let psnr = psnr(&expected, &decode_all(device, config.codec, &packets));
            assert!(psnr[0] > 35.0 && psnr[1] > 35.0, "{format:?}: {psnr:.2?}");
        }
    });
}

#[test]
fn unusable_textures_are_rejected() {
    let Some(device) = crate::open(CONFIG.codec, |device| device.encoders()) else {
        return;
    };
    let mut encoder = Encoder::new(&device, CONFIG).unwrap();
    let valid = &share(&device, &clip(320, 180, PixelFormat::Nv12, 1))[0];
    let mut error = |picture: &SharedTexture| encoder.encode_texture(picture, 0).unwrap_err();
    for (left, right, top, bottom) in [(u32::MAX, 1, 0, 0), (0, 0, 100, 80)] {
        let mut picture = valid.clone();
        (picture.crop.left, picture.crop.right) = (left, right);
        (picture.crop.top, picture.crop.bottom) = (top, bottom);
        let crop = error(&picture);
        assert!(matches!(crop, Error::InvalidDimensions { .. }), "{crop}");
    }

    let other = Device::open().unwrap();
    let foreign = SharedTexture::new(&other, 320, 180).unwrap();
    assert!(matches!(error(&foreign), Error::InvalidSetting(_)));
    // SAFETY: (for both) the texture is valid. It has one picture, and belongs to `other`.
    let result = unsafe { SharedTexture::from_raw(&device, foreign.as_raw(), 0) };
    assert!(matches!(result, Err(Error::InvalidSetting(_))));
    // SAFETY: see above.
    let result = unsafe { SharedTexture::from_raw(&other, foreign.as_raw(), 1) };
    assert!(matches!(result, Err(Error::InvalidSetting(_))));
    // SAFETY: null is rejected.
    let result = unsafe { SharedTexture::from_raw(&device, std::ptr::null_mut(), 0) };
    assert!(matches!(result, Err(Error::NotAvailable(_))));

    let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
    let result = SharedTexture::open(&device, file.as_handle());
    assert!(matches!(result, Err(Error::Driver { .. })), "{result:?}");
    assert!(SharedTexture::new(&device, 0, 180).is_err());

    // None of this affects the encoder.
    assert!(encoder.encode_texture(valid, 0).unwrap().is_keyframe);
}

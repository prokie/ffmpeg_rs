//! Tests for pictures in shared memory. GBM allocates them like for compositors, and FFmpeg writes
//! and reads them.

use std::fs::File;
use std::sync::Arc;

use ffmpeg_rs::ffmpeg_oracle::{Gbm, read_linear_dma_buf, write_dma_buf};
use ffmpeg_rs::vulkan::{Decoder, DecoderConfig, Device, DmaBuf, Encoder, EncoderConfig};
use ffmpeg_rs::{CpuFrame, EncodedPacket, Error, PixelFormat, VideoEncoder};

use crate::common::{clip, lock_hardware};
use crate::encode::{CONFIG, camera_clip, cropped, encode_all, for_each_codec};
use crate::nv12_planes;

const NV12: u32 = u32::from_le_bytes(*b"NV12");

/// Returns an allocator for pictures, or `None` if the driver can't share them.
fn gbm(device: &Device) -> Option<Gbm> {
    if device.dma_buf_modifiers(NV12).is_empty() {
        eprintln!("skipped: {} cannot share pictures", device.driver());
        return None;
    }
    Some(Gbm::open().unwrap())
}

/// Copies a frame to shared memory with FFmpeg.
fn share(device: &Device, gbm: &Gbm, frame: &CpuFrame) -> DmaBuf {
    let size = (frame.width(), frame.height());
    let modifiers = |format: &[u8; 4]| {
        let mut modifiers = device.dma_buf_modifiers(u32::from_le_bytes(*format));
        // GBM has no linear pictures.
        modifiers.retain(|&modifier| modifier != 0);
        modifiers
    };
    let picture = match frame.format() {
        PixelFormat::Nv12 => gbm.allocate_planes(size, &modifiers(b"NV12")),
        PixelFormat::Bgra => gbm.allocate(size, b"XR24", &modifiers(b"XR24")),
        PixelFormat::Rgba => gbm.allocate(size, b"AB24", &modifiers(b"AB24")),
        format => panic!("cannot share {format:?}"),
    };
    let picture = picture.unwrap();
    write_dma_buf(&picture, &frame.as_ref()).unwrap();
    picture
}

/// Encodes shared pictures.
fn encode_shared(encoder: &mut Encoder, pictures: &[DmaBuf]) -> Vec<EncodedPacket> {
    let _guard = lock_hardware();
    let packets = pictures.iter().zip(0..);
    packets
        .map(|(picture, i)| encoder.encode_dma_buf(picture, i * 16_667).unwrap())
        .collect()
}

fn assert_same_data(actual: &[EncodedPacket], expected: &[EncodedPacket], case: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.is_keyframe, expected.is_keyframe, "{case}: {i}");
        assert!(actual.data == expected.data, "{case}: {i}");
    }
}

/// Decodes a video, reads the pictures with FFmpeg, and encodes them again on the GPU.
#[test]
fn decoded_pictures_are_shared() {
    for_each_codec(|device, config| {
        if gbm(device).is_none() {
            return;
        }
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
            let decoder_config = DecoderConfig {
                codec: config.codec,
                low_delay: true,
            };
            let mut decoder = Decoder::new(device, decoder_config).unwrap();
            let (mut pictures, mut decoded) = (Vec::new(), Vec::new());
            for packet in &packets {
                let images = decoder.decode_to_images(&packet.data, 0).unwrap();
                assert_eq!(images.len(), 1);
                let picture = images[0].frame.export_dma_buf().unwrap();
                assert_eq!(picture.visible_size(), (width, height));
                pictures.push(picture);
                decoded.push(images[0].frame.to_cpu().unwrap());
            }
            // Earlier pictures are not overwritten as long as they are in use.
            for (picture, expected) in pictures.iter().zip(&decoded) {
                let actual = read_linear_dma_buf(picture).unwrap();
                let actual = cropped(&actual, width, height);
                assert!(nv12_planes(&actual) == nv12_planes(expected));
            }

            let mut encoder = Encoder::new(device, config).unwrap();
            let expected = encode_all(&mut encoder, &decoded, 0);
            let mut encoder = Encoder::new(device, config).unwrap();
            let actual = encode_shared(&mut encoder, &pictures);
            assert_same_data(&actual, &expected, &format!("{width}x{height}"));

            // The memory is reused afterwards, and not before.
            let images = decoder.decode_to_images(&packets[0].data, 0).unwrap();
            let other = images[0].frame.export_dma_buf().unwrap();
            let is_used = |picture: &DmaBuf, by: &DmaBuf| {
                Arc::ptr_eq(&picture.planes[0].fd, &by.planes[0].fd)
            };
            assert!(pictures.iter().all(|picture| !is_used(picture, &other)));
            let last = pictures.pop().unwrap();
            let clone = last.clone();
            drop(last);
            let other = images[0].frame.export_dma_buf().unwrap();
            assert!(!is_used(&clone, &other));
            let fd = Arc::clone(&clone.planes[0].fd);
            drop(clone);
            let other = images[0].frame.export_dma_buf().unwrap();
            assert!(Arc::ptr_eq(&other.planes[0].fd, &fd));
        }
    });
}

/// The packets are the same, no matter how the pictures get to the GPU.
#[test]
fn shared_pictures_are_encoded_like_uploaded_ones() {
    for_each_codec(|device, config| {
        let Some(gbm) = gbm(device) else {
            return;
        };
        for (source_size, size, format) in [
            ((1920, 1080), (1920, 1080), PixelFormat::Bgra),
            ((1366, 768), (1366, 768), PixelFormat::Nv12),
            ((640, 360), (1366, 768), PixelFormat::Rgba),
            ((1920, 1080), (1366, 768), PixelFormat::Bgra),
            ((1920, 1080), (320, 180), PixelFormat::Nv12),
            ((321, 181), (320, 180), PixelFormat::Rgba),
        ] {
            let config = EncoderConfig {
                width: size.0,
                height: size.1,
                bitrate: 20_000_000,
                ..config
            };
            let frames = clip(source_size.0, source_size.1, format, 3);
            let mut encoder = Encoder::new(device, config).unwrap();
            let expected = encode_all(&mut encoder, &frames, 0);
            let pictures = frames.iter().map(|frame| share(device, &gbm, frame));
            let pictures: Vec<_> = pictures.collect();
            let mut encoder = Encoder::new(device, config).unwrap();
            let actual = encode_shared(&mut encoder, &pictures);
            assert_same_data(&actual, &expected, &format!("{format:?} {source_size:?}"));
        }
    });
}

/// Pictures from both sources, new sizes, and requested keyframes can follow each other.
#[test]
fn sources_and_sizes_can_change() {
    for_each_codec(|device, config| {
        let Some(gbm) = gbm(device) else {
            return;
        };
        let frames = clip(640, 360, PixelFormat::Bgra, 12);
        let encode = |is_shared: fn(usize) -> bool| {
            let mut encoder = Encoder::new(device, config).unwrap();
            let packets = frames.iter().enumerate().map(|(i, frame)| {
                match i {
                    4 => encoder.set_dimensions(640, 360).unwrap(),
                    6 => encoder.request_keyframe(),
                    8 => encoder.set_dimensions(1366, 768).unwrap(),
                    10 => encoder.set_bitrate(5_000_000).unwrap(),
                    _ => {}
                }
                if is_shared(i) {
                    encode_shared(&mut encoder, &[share(device, &gbm, frame)]).remove(0)
                } else {
                    encode_all(&mut encoder, std::slice::from_ref(frame), i).remove(0)
                }
            });
            packets.collect::<Vec<_>>()
        };
        let expected = encode(|_| false);
        assert_same_data(&encode(|_| true), &expected, "shared");
        assert_same_data(&encode(|i| i % 3 == 0), &expected, "mixed");
    });
}

#[test]
fn cropped_parts_are_not_encoded() {
    for_each_codec(|device, config| {
        let Some(gbm) = gbm(device) else {
            return;
        };
        let frames = clip(640, 360, PixelFormat::Bgra, 3);
        let parts = frames.iter().map(|frame| {
            let mut part = CpuFrame::new(320, 180, PixelFormat::Bgra).unwrap();
            let (stride, part_stride) = (frame.stride(0), part.stride(0));
            let rows = frame.plane(0).chunks(stride).skip(61);
            for (target, row) in part.plane_mut(0).chunks_mut(part_stride).zip(rows) {
                target[..320 * 4].copy_from_slice(&row[101 * 4..][..320 * 4]);
            }
            part
        });
        let mut encoder = Encoder::new(device, config).unwrap();
        let expected = encode_all(&mut encoder, &parts.collect::<Vec<_>>(), 0);
        let pictures = frames.iter().map(|frame| {
            let mut picture = share(device, &gbm, frame);
            (picture.crop.left, picture.crop.right) = (101, 219);
            (picture.crop.top, picture.crop.bottom) = (61, 119);
            picture
        });
        let pictures: Vec<_> = pictures.collect();
        let mut encoder = Encoder::new(device, config).unwrap();
        assert_same_data(&encode_shared(&mut encoder, &pictures), &expected, "crop");
    });
}

#[test]
fn invalid_descriptions_are_rejected() {
    let Some(device) = crate::open(CONFIG.codec, Device::encoders) else {
        return;
    };
    let Some(gbm) = gbm(&device) else {
        return;
    };
    let _limit = crate::limit_encoders();
    let mut encoder = Encoder::new(&device, CONFIG).unwrap();
    let modifiers = device.dma_buf_modifiers(NV12);
    let tiled: Vec<_> = modifiers.into_iter().filter(|&m| m != 0).collect();
    let valid = gbm.allocate((320, 180), b"NV12", &tiled).unwrap();
    let mut error = |change: &dyn Fn(&mut DmaBuf)| {
        let mut picture = valid.clone();
        change(&mut picture);
        encoder.encode_dma_buf(&picture, 0).unwrap_err()
    };
    let format = error(&|picture| picture.format = 0);
    assert!(matches!(format, Error::Unsupported(_)), "{format}");
    // GBM chooses this layout for RGB if it isn't told what Vulkan supports.
    for modifier in [0x0300_0000_00cd_b014, 0x00ff_ffff_ffff_ffff, 1] {
        let layout = error(&|picture| picture.modifier = modifier);
        assert!(matches!(layout, Error::Unsupported(_)), "{layout}");
    }
    for count in [1, 3, 5] {
        let planes = error(&|picture| picture.planes = vec![picture.planes[0].clone(); count]);
        assert!(matches!(planes, Error::InvalidPlaneCount { .. }));
    }
    for size in [(0, 180), (320, 0), (100_000, 180)] {
        let size = error(&|picture| (picture.width, picture.height) = size);
        assert!(matches!(size, Error::InvalidDimensions { .. }), "{size}");
    }
    let crop = error(&|picture| (picture.crop.top, picture.crop.bottom) = (100, 80));
    assert!(matches!(crop, Error::InvalidDimensions { .. }), "{crop}");
    let stride = error(&|picture| picture.planes[1].stride = 256);
    assert!(matches!(stride, Error::InvalidStride { .. }), "{stride}");

    // The rows of blocks have 64 bytes.
    let stride = error(&|picture| picture.planes[0].stride += 32);
    assert!(matches!(stride, Error::Unsupported(_)), "{stride}");
    // The GPU would access memory after the end.
    let height = error(&|picture| picture.height = 4000);
    assert!(matches!(height, Error::BufferTooSmall { .. }), "{height}");
    let stride = error(&|picture| picture.planes[0].stride = 6400);
    assert!(matches!(stride, Error::BufferTooSmall { .. }), "{stride}");
    for (plane, offset) in [(0, 1 << 20), (1, 1 << 20), (1, 1 << 31)] {
        let offset = error(&|picture| picture.planes[plane].offset = offset);
        assert!(matches!(offset, Error::BufferTooSmall { .. }), "{offset}");
    }
    let file = error(&|picture| {
        let file = File::open("/dev/null").unwrap();
        picture.planes[0].fd = Arc::new(file.into());
    });
    assert!(matches!(file, Error::BufferTooSmall { .. }), "{file}");
    let file = error(&|picture| {
        let file = File::open(std::env::current_exe().unwrap()).unwrap();
        picture.planes[0].fd = Arc::new(file.into());
    });
    assert!(matches!(file, Error::NotAvailable(_)), "{file}");

    // None of this affects the encoder.
    let _guard = lock_hardware();
    assert!(encoder.encode_dma_buf(&valid, 0).unwrap().is_keyframe);
}

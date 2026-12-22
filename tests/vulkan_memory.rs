//! Checks that encoding and decoding many frames doesn't leak memory. This is a separate program,
//! because the memory usage of other tests would be counted too. Run it with
//! `cargo test --test vulkan_memory -- --ignored`.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::process::Command;

use ffmpeg_rs::vulkan::{Decoder, DecoderConfig, Device, Encoder, EncoderConfig};
use ffmpeg_rs::{CpuFrame, PixelFormat, VideoDecoder, VideoEncoder};

/// Number of frames for each codec.
const FRAMES: u64 = 10_000;

/// Returns the KiB of CPU memory that this process uses, and those of GPU memory that all processes
/// use, because NVIDIA's driver doesn't list processes that only use the video engines.
fn memory() -> [u64; 2] {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let cpu = status.lines().find(|line| line.starts_with("VmRSS:"));
    let cpu = cpu.unwrap().split_ascii_whitespace().nth(1).unwrap();
    let gpu = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output();
    let gpu = gpu.map(|output| String::from_utf8(output.stdout).unwrap());
    let mebibytes = gpu.iter().flat_map(|text| text.lines());
    let mebibytes: u64 = mebibytes.filter_map(|line| line.parse::<u64>().ok()).sum();
    [cpu.parse().unwrap(), mebibytes * 1024]
}

/// Returns the number of open files, which include shared pictures.
fn open_files() -> usize {
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

#[test]
#[ignore = "takes a minute"]
fn memory_usage_does_not_grow() {
    let Ok(device) = Device::open() else {
        return;
    };
    // The same lock as in the other tests.
    let lock = File::create(concat!(env!("CARGO_TARGET_TMPDIR"), "/hardware.lock")).unwrap();
    lock.lock().unwrap();
    let frames = [40, 200].map(|value| {
        let mut frame = CpuFrame::new(320, 180, PixelFormat::Bgra).unwrap();
        frame.plane_mut(0).fill(value);
        frame
    });
    let can_share = !device
        .dma_buf_modifiers(u32::from_le_bytes(*b"NV12"))
        .is_empty();
    if !can_share {
        eprintln!("shared pictures are not checked: no access to /dev/dri/renderD*");
    }
    for capability in device.encoders() {
        let codec = capability.codec;
        let config = EncoderConfig {
            codec,
            width: 320,
            height: 180,
            frame_rate: 60,
            bitrate: 1_000_000,
            keyframe_interval: None,
        };
        let mut encoder = Encoder::new(&device, config).unwrap();
        let config = DecoderConfig {
            codec,
            low_delay: true,
        };
        let mut decoder = Decoder::new(&device, config).unwrap();
        let mut start = None;
        for i in 0..FRAMES {
            // Changing the size replaces most hardware resources.
            if i % 250 == 0 {
                let (width, height) = [(320, 180), (640, 360)][i as usize / 250 % 2];
                encoder.set_dimensions(width, height).unwrap();
            }
            let frame = &frames[i as usize / 7 % 2];
            let packet = encoder.encode(&frame.as_ref(), i).unwrap();
            if i % 2 == 0 {
                assert_eq!(decoder.decode(&packet.data, i).unwrap().len(), 1);
            } else {
                let images = decoder.decode_to_images(&packet.data, i).unwrap();
                assert_eq!(images.len(), 1);
                if can_share {
                    let shared = images[0].frame.export_dma_buf().unwrap();
                    // This packet is not decoded, so the next one has to be a keyframe.
                    if i % 50 == 49 {
                        encoder.encode_dma_buf(&shared, i).unwrap();
                        encoder.request_keyframe();
                    }
                }
            }
            // Allocators and drivers keep some memory for later. The size is the same as at the end.
            if i == FRAMES / 5 - 1 {
                start = Some((memory(), open_files()));
            }
        }
        let ((start, start_files), end) = (start.unwrap(), memory());
        assert_eq!(open_files(), start_files, "{codec:?}");
        eprintln!("{codec:?}: {start:?} KiB, {end:?} KiB after {FRAMES} frames");
        for (start, end) in start.into_iter().zip(end) {
            assert!(end < start + 16 * 1024, "{codec:?}: {start} to {end} KiB");
        }
    }
}

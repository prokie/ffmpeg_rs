//! Checks that encoding and decoding many frames doesn't leak memory. This is a separate program,
//! because the memory usage of other tests would be counted too. Run it with
//! `cargo test --test vaapi_memory -- --ignored`.
#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::fs::File;

use ffmpeg_rs::vaapi::{Decoder, DecoderConfig, Display, Encoder, EncoderConfig};
use ffmpeg_rs::{CpuFrame, PixelFormat, VideoDecoder, VideoEncoder};

/// Number of frames for each codec.
const FRAMES: u64 = 10_000;

/// Returns the KiB of CPU memory and GPU memory that this process uses.
fn memory() -> [u64; 2] {
    let value = |line: &str| -> u64 {
        let value = line.split_ascii_whitespace().nth(1);
        value.and_then(|value| value.parse().ok()).unwrap_or(0)
    };
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let cpu = status.lines().find(|line| line.starts_with("VmRSS:"));
    // The kernel lists the memory of each GPU client, which can have several file descriptors.
    let mut clients = HashMap::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").unwrap().flatten() {
        let info = std::fs::read_to_string(entry.path()).unwrap_or_default();
        let Some(client) = info.lines().find(|line| line.starts_with("drm-client-id:")) else {
            continue;
        };
        let memory = info.lines().filter(|line| line.starts_with("drm-total-"));
        clients.insert(client.to_owned(), memory.map(value).sum::<u64>());
    }
    [value(cpu.unwrap()), clients.values().sum()]
}

#[test]
#[ignore = "takes a minute"]
fn memory_usage_does_not_grow() {
    let Ok(display) = Display::open() else {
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
    for capability in display.encoders() {
        let codec = capability.codec;
        let config = EncoderConfig {
            codec,
            width: 320,
            height: 180,
            frame_rate: 60,
            bitrate: 1_000_000,
            keyframe_interval: None,
        };
        let mut encoder = Encoder::new(&display, config).unwrap();
        let config = DecoderConfig {
            codec,
            low_delay: true,
        };
        let mut decoder = Decoder::new(&display, config).unwrap();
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
                let surfaces = decoder.decode_to_surfaces(&packet.data, i).unwrap();
                let shared = surfaces[0].frame.export_dma_buf().unwrap();
                // This packet is not decoded, so the next one has to be a keyframe.
                if i % 50 == 49 {
                    encoder.encode_dma_buf(&shared, i).unwrap();
                    encoder.request_keyframe();
                }
            }
            // Allocators and drivers keep some memory for later.
            if i == FRAMES / 5 {
                start = Some(memory());
            }
        }
        let (start, end) = (start.unwrap(), memory());
        eprintln!("{codec:?}: {start:?} KiB, {end:?} KiB after {FRAMES} frames");
        for (start, end) in start.into_iter().zip(end) {
            assert!(end < start + 16 * 1024, "{codec:?}: {start} to {end} KiB");
        }
    }
}

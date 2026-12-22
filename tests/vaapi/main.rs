//! Compares hardware encoding and decoding with FFmpeg. Tests are skipped on machines without the
//! required hardware.
#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

#[allow(dead_code)]
#[path = "../bitstream/common.rs"]
mod common;
mod decode;
mod dma_buf;
mod encode;

use std::fs::File;

use ffmpeg_rs::vaapi::{Capability, Display};
use ffmpeg_rs::{Codec, CpuFrame, PixelFormat};

/// Opens the GPU, or returns `None` if it can't do what the test needs.
fn open(codec: Codec, capabilities: fn(&Display) -> Vec<Capability>) -> Option<Display> {
    let display = match Display::open() {
        Ok(display) => display,
        Err(error) => {
            eprintln!("skipped: {error}");
            return None;
        }
    };
    let is_supported = capabilities(&display).iter().any(|c| c.codec == codec);
    if !is_supported {
        eprintln!(
            "skipped: {codec:?} is not supported by {}",
            display.driver()
        );
    }
    is_supported.then_some(display)
}

/// Like [`common::lock_hardware`], but allows other tests to use the hardware for decoding.
fn lock_hardware_for_decoding() -> File {
    let file = common::lock_file();
    file.lock_shared().unwrap();
    file
}

/// Returns the visible samples of an 8-bit 4:2:0 frame in the layout of NV12.
fn nv12_planes(frame: &CpuFrame) -> [Vec<u8>; 2] {
    let size = (frame.width(), frame.height());
    let (layouts, _) = frame.format().plane_layouts(size.0, size.1).unwrap();
    let plane = |p: usize| -> Vec<u8> {
        let rows = frame.plane(p).chunks(frame.stride(p));
        let rows = rows.take(layouts[p].height);
        rows.flat_map(|row| &row[..layouts[p].width_bytes])
            .copied()
            .collect()
    };
    match frame.format() {
        PixelFormat::Nv12 => [plane(0), plane(1)],
        PixelFormat::Yuv420p => {
            let uv = plane(1).into_iter().zip(plane(2));
            [plane(0), uv.flat_map(<[u8; 2]>::from).collect()]
        }
        format => panic!("{format:?} is not 4:2:0"),
    }
}

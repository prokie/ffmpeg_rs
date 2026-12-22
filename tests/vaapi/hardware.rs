//! Helpers for all hardware tests. `crate::backend` contains the types under test, because the tests
//! for Direct3D 11 use this file too.

use ffmpeg_rs::{Codec, CpuFrame, PixelFormat};

use crate::backend::{Capability, Display};

/// Opens the GPU, or returns `None` if it can't do what the test needs.
pub fn open(codec: Codec, capabilities: fn(&Display) -> Vec<Capability>) -> Option<Display> {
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

/// Returns the visible samples of an 8-bit 4:2:0 frame in the layout of NV12.
pub fn nv12_planes(frame: &CpuFrame) -> [Vec<u8>; 2] {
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

//! Release-mode latency benchmark for hardware encoding and decoding.
#![cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    allow(dead_code, unused_imports)
)]

use std::time::{Duration, Instant};

use ffmpeg_rs::{CpuFrame, PixelFormat, Result, VideoEncoder};

#[cfg(target_os = "linux")]
mod vaapi {
    pub use ffmpeg_rs::vaapi::{DecoderConfig, Display as Device, Encoder, EncoderConfig};
    use ffmpeg_rs::{Result, vaapi::Decoder, vaapi::SurfaceFrame};

    /// Returns a function that decodes a packet and waits for the picture.
    pub fn decoder(
        device: &Device,
        config: DecoderConfig,
        _size: (u32, u32),
    ) -> Result<impl FnMut(&[u8]) -> Result<SurfaceFrame>> {
        let mut decoder = Decoder::new(device, config)?;
        Ok(move |packet: &[u8]| {
            let frame = decoder.decode_to_surfaces(packet, 0)?.remove(0).frame;
            // Exporting waits until the picture is decoded.
            frame.export_dma_buf()?;
            Ok(frame)
        })
    }
}

#[cfg(target_os = "linux")]
mod vulkan {
    pub use ffmpeg_rs::vulkan::{DecoderConfig, Device, Encoder, EncoderConfig};
    use ffmpeg_rs::{Result, vulkan::Decoder, vulkan::ImageFrame};

    /// Returns a function that decodes a packet and waits for the picture.
    pub fn decoder(
        device: &Device,
        config: DecoderConfig,
        _size: (u32, u32),
    ) -> Result<impl FnMut(&[u8]) -> Result<ImageFrame>> {
        let mut decoder = Decoder::new(device, config)?;
        Ok(move |packet: &[u8]| {
            let frame = decoder.decode_to_images(packet, 0)?.remove(0).frame;
            // Only copying waits until the picture is decoded, so this copy is measured too.
            frame.to_cpu()?;
            Ok(frame)
        })
    }
}

#[cfg(target_os = "windows")]
mod d3d11 {
    use ffmpeg_rs::Result;
    use ffmpeg_rs::d3d11::{Decoder, SharedTexture, TextureFrame};
    pub use ffmpeg_rs::d3d11::{DecoderConfig, Device, Encoder, EncoderConfig};

    /// Returns a function that decodes a packet and waits for the picture.
    pub fn decoder(
        device: &Device,
        config: DecoderConfig,
        size: (u32, u32),
    ) -> Result<impl FnMut(&[u8]) -> Result<TextureFrame>> {
        let mut decoder = Decoder::new(device, config)?;
        let target = SharedTexture::new(device, size.0, size.1)?;
        Ok(move |packet: &[u8]| {
            let frame = decoder.decode_to_textures(packet, 0)?.remove(0).frame;
            // This makes a copy that can be shared, and waits for it.
            frame.copy_to(&target)?;
            Ok(frame)
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("Hardware codecs are only available on Linux and Windows");
}

const FRAMES: usize = 200;
/// Frames at the start that are not measured.
const WARMUP: usize = 20;

/// Returns the median and the 99th percentile in milliseconds.
fn summary(mut times: Vec<Duration>) -> String {
    times.sort();
    let ms = |i: usize| times[i].as_secs_f64() * 1000.0;
    format!(
        "{:6.2} {:6.2}",
        ms(times.len() / 2),
        ms(times.len() * 99 / 100)
    )
}

/// Returns a picture with sharp edges, like a desktop with text, that is scrolled by `offset`.
fn picture(width: u32, height: u32, offset: usize) -> CpuFrame {
    let mut frame = CpuFrame::new(width, height, PixelFormat::Bgra).expect("valid size");
    let stride = frame.stride(0);
    for (y, row) in frame.plane_mut(0).chunks_mut(stride).enumerate() {
        let y = y + offset;
        for (x, pixel) in row.as_chunks_mut().0.iter_mut().enumerate() {
            let glyph = (x / 8 * 31 + y / 16 * 17) % 64;
            let is_ink = y % 16 < 12 && ((glyph * 2_654_435_761) >> (x % 8 + y % 16)) & 1 == 1;
            let value = if is_ink { 220 } else { 30 };
            *pixel = [value, value, value, 255];
        }
    }
    frame
}

/// Measures all encoders of a device. The backends have the same interface, but no common traits for
/// GPU pictures.
#[cfg(any(target_os = "linux", target_os = "windows"))]
macro_rules! benchmark {
    ($backend:ident, $device:expr) => {{
        use $backend::{DecoderConfig, Encoder, EncoderConfig};

        let device = $device;
        println!("{}", device.driver());
        println!("Median and 99th percentile in ms for BGRA frames.\n");
        println!(
            "{:<17} {:^13} {:^13} {:^13} {:^13} {:^13}",
            "", "convert", "upload", "encode", "decode", "copy to CPU"
        );
        for capability in device.encoders() {
            for (width, height) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
                let codec = capability.codec;
                let config = EncoderConfig {
                    codec,
                    width,
                    height,
                    frame_rate: 60,
                    bitrate: width * height * 4,
                    keyframe_interval: None,
                };
                let mut encoder = Encoder::new(device, config)?;
                let config = DecoderConfig {
                    codec,
                    low_delay: true,
                };
                let mut decode = $backend::decoder(device, config, (width, height))?;
                let frames: Vec<_> = (0..8).map(|i| picture(width, height, i * 3)).collect();
                let mut times: [Vec<Duration>; 5] = Default::default();
                for i in 0..WARMUP + FRAMES {
                    let packet = encoder.encode(&frames[i % 8].as_ref(), i as u64)?;
                    let start = Instant::now();
                    let frame = decode(&packet.data)?;
                    let decoded = Instant::now();
                    frame.to_cpu()?;
                    let copied = Instant::now();
                    if i >= WARMUP {
                        let stages = encoder.last_stage_times();
                        for (times, time) in times.iter_mut().zip([
                            stages.convert,
                            stages.upload,
                            stages.encode,
                            decoded - start,
                            copied - decoded,
                        ]) {
                            times.push(time);
                        }
                    }
                }
                let columns = times.map(summary).join(" ");
                println!("{:<4} {width}x{height:<7} {columns}", format!("{codec:?}"));
            }
        }
        Ok(())
    }};
}

#[cfg(target_os = "linux")]
fn main() -> Result<()> {
    match vaapi::Device::open() {
        Ok(device) if !device.encoders().is_empty() => benchmark!(vaapi, &device),
        _ => benchmark!(vulkan, &vulkan::Device::open()?),
    }
}

#[cfg(target_os = "windows")]
fn main() -> Result<()> {
    benchmark!(d3d11, &d3d11::Device::open()?)
}

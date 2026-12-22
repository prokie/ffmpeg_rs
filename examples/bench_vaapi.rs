//! Release-mode latency benchmark for hardware encoding and decoding.

#[cfg(target_os = "linux")]
fn main() -> ffmpeg_rs::Result<()> {
    linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("VA-API is only available on Linux");
}

#[cfg(target_os = "linux")]
mod linux {
    use std::time::{Duration, Instant};

    use ffmpeg_rs::vaapi::{Decoder, DecoderConfig, Display, Encoder, EncoderConfig};
    use ffmpeg_rs::{CpuFrame, PixelFormat, Result, VideoEncoder};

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

    pub fn main() -> Result<()> {
        let display = Display::open()?;
        println!("{}", display.driver());
        println!("Median and 99th percentile in ms for BGRA frames.\n");
        println!(
            "{:<17} {:^13} {:^13} {:^13} {:^13} {:^13}",
            "", "convert", "upload", "encode", "decode", "copy to CPU"
        );
        for capability in display.encoders() {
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
                let mut encoder = Encoder::new(&display, config)?;
                let config = DecoderConfig {
                    codec,
                    low_delay: true,
                };
                let mut decoder = Decoder::new(&display, config)?;
                let frames: Vec<_> = (0..8).map(|i| picture(width, height, i * 3)).collect();
                let mut times: [Vec<Duration>; 5] = Default::default();
                for i in 0..WARMUP + FRAMES {
                    let packet = encoder.encode(&frames[i % 8].as_ref(), i as u64)?;
                    let start = Instant::now();
                    let surfaces = decoder.decode_to_surfaces(&packet.data, i as u64)?;
                    // Exporting waits until the picture is decoded.
                    surfaces[0].frame.export_dma_buf()?;
                    let decoded = Instant::now();
                    surfaces[0].frame.to_cpu()?;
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
    }
}

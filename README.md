# ffmpeg_rs

Focused pure-Rust replacement for the FFmpeg parts `entmoot-video` needs: limited-range BT.709 color conversion/scaling and hardware H.264/HEVC/AV1 codecs (Linux with VA-API so far). See [PLAN.md](PLAN.md) for the roadmap.

## Hardware Encoding & Decoding

```rust
use ffmpeg_rs::vaapi::{Decoder, DecoderConfig, Display, Encoder, EncoderConfig};
use ffmpeg_rs::{Codec, CpuFrame, PixelFormat, VideoDecoder, VideoEncoder};

fn main() -> ffmpeg_rs::Result<()> {
    let display = Display::open()?;
    println!("{:?}", display.encoders());
    let mut encoder = Encoder::new(
        &display,
        EncoderConfig {
            codec: Codec::Hevc,
            width: 1920,
            height: 1080,
            frame_rate: 60,
            bitrate: 8_000_000,
            keyframe_interval: None,
        },
    )?;
    let mut decoder = Decoder::new(
        &display,
        DecoderConfig { codec: Codec::Hevc, low_delay: true },
    )?;

    // Frames of any format and size are converted to those of the video.
    let frame = CpuFrame::new(2560, 1440, PixelFormat::Bgra)?;
    let packet = encoder.encode(&frame.as_ref(), 0)?;
    let frames = decoder.decode(&packet.data, packet.pts_us)?;
    assert_eq!(frames[0].frame.width(), 1920);
    Ok(())
}
```

`Encoder::encode_dma_buf` and `SurfaceFrame::export_dma_buf` share pictures with other APIs without copying them to the CPU.

## Build & Test

```sh
# Pure-Rust library build (no FFmpeg headers or linkage)
cargo build

# Run unit tests + Linux FFmpeg differential tests (requires FFmpeg 6.1+ dev libs)
cargo test

# Encode and decode 10,000 frames per codec and check the memory usage
cargo test --test vaapi_memory -- --ignored
```

## Benchmark

```sh
# Compares CpuScaler against libswscale on Linux (ffmpeg-oracle is enabled via dev-dependencies)
cargo run --release --example bench_scaler

# Latency of hardware encoding and decoding
cargo run --release --example bench_vaapi
```

Explicitly passing `--features ffmpeg-oracle` does the same:

```sh
cargo run --release --features ffmpeg-oracle --example bench_scaler
```

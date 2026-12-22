# ffmpeg_rs

Focused pure-Rust replacement for the FFmpeg parts `entmoot-video` needs: limited-range BT.709 color conversion/scaling and hardware H.264/HEVC/AV1 codecs (VA-API and Vulkan Video on Linux, Direct3D 11 and Media Foundation on Windows). See [PLAN.md](PLAN.md) for the roadmap.

## Usage

The crate is not on crates.io. Pin a commit, because the API still changes:

```toml
[dependencies]
ffmpeg_rs = { git = "https://github.com/prokie/ffmpeg_rs", rev = "<commit>" }
```

## Hardware Encoding & Decoding

```rust
// On Windows: use ffmpeg_rs::d3d11::{Decoder, DecoderConfig, Device as Display, Encoder, EncoderConfig};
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

On Linux, `ffmpeg_rs::vulkan` supports H.264 and HEVC on NVIDIA GPUs, whose driver has no VA-API encoder. Its `Device`, `Encoder`, and `Decoder` work like those of `vaapi`. NVIDIA's driver allows up to 8 encoders at the same time.

All hardware backends share pictures with other APIs without copying them to the CPU:

- VA-API: `Encoder::encode_dma_buf` and `SurfaceFrame::export_dma_buf`.
- Vulkan: `Encoder::encode_dma_buf` and `ImageFrame::export_dma_buf`. NVIDIA's driver only allows this for users who can open `/dev/dri/renderD*` (group `render` or `video`, or the active login session). Allocate pictures with one of the layouts from `Device::dma_buf_modifiers`.
- Direct3D 11: `Encoder::encode_texture` and `TextureFrame::copy_to` with a `SharedTexture`, which wraps an `ID3D11Texture2D` or an NT handle from another device, API, or process. `Device::from_raw` uses an existing `ID3D11Device`.

## Software Fallbacks

Optional features add the module `ffmpeg_rs::software` for systems whose GPU can't encode or decode a video. Its `Encoder` and `Decoder` work like the hardware ones, but need no `Display`:

| Feature | Codec | Library | Needed for building |
|---|---|---|---|
| `software-h264` | H.264 encoding and decoding | [OpenH264](https://github.com/cisco/openh264) (BSD-2-Clause) | C++ compiler, [NASM](https://nasm.us) for good speed |
| `software-av1` | AV1 decoding | [rav1d](https://github.com/memorysafety/rav1d) (BSD-2-Clause) | NASM |

- H.264 streams with B-frames are rejected, because OpenH264 decodes some of them wrongly.
- H.264 pictures can have up to 3840x2160 pixels for encoding and 4096x2304 for decoding, also in portrait format.
- Cisco only pays the H.264 patent fees for its own binaries, not for builds from source like this one.
- NASM 3.02 crashes when it writes debug information. Projects that use `software-h264` need this in their `Cargo.toml` if they build with debug information:

  ```toml
  [profile.dev.package.openh264-sys2]
  debug = false
  ```

## Build & Test

```sh
# Pure-Rust library build (no FFmpeg headers or linkage)
cargo build

# Run unit tests + FFmpeg differential tests (requires FFmpeg 6.1+ dev libs, NASM, and a C++ compiler)
cargo test

# Encode and decode 10,000 frames per codec and check the memory usage
cargo test --test vaapi_memory -- --ignored # Linux
cargo test --test vulkan_memory -- --ignored # Linux with an NVIDIA GPU
cargo test --test d3d11_memory -- --ignored # Windows
```

On Linux, `pkg-config` finds FFmpeg. On Windows, the tests need two variables:

- `FFMPEG_DIR`: a shared FFmpeg build with `include`, `lib`, and `bin` directories, such as `ffmpeg-n8.1-latest-win64-gpl-shared` from [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases). Its `bin` directory doesn't have to be on the `PATH`.
- `LIBCLANG_PATH`: the directory of `libclang.dll`, which LLVM installs.

NASM has to be in `PATH`, also for `rust-analyzer`.

## Benchmark

```sh
# Compares CpuScaler against libswscale (ffmpeg-oracle is enabled via dev-dependencies)
cargo run --release --example bench_scaler

# Latency of hardware encoding and decoding
cargo run --release --example bench_hardware
```

Explicitly passing `--features ffmpeg-oracle` does the same:

```sh
cargo run --release --features ffmpeg-oracle --example bench_scaler
```

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.

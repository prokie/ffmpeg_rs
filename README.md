# ffmpeg_rs

Focused pure-Rust replacement for the FFmpeg parts `entmoot-video` needs: limited-range BT.709 color conversion/scaling and planned hardware H.264/HEVC/AV1 codecs. See [PLAN.md](PLAN.md) for the roadmap.

## Build & Test

```sh
# Pure-Rust library build (no FFmpeg headers or linkage)
cargo build

# Run unit tests + Linux libswscale differential tests (requires FFmpeg 6.1+ dev libs)
cargo test
```

## Benchmark

```sh
# Compares CpuScaler against libswscale on Linux (ffmpeg-oracle is enabled via dev-dependencies)
cargo run --release --example bench_scaler
```

Explicitly passing `--features ffmpeg-oracle` does the same:

```sh
cargo run --release --features ffmpeg-oracle --example bench_scaler
```

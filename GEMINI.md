# GEMINI.md
Be concise.

## Project
`ffmpeg_rs` is a focused Rust library replacing the FFmpeg pieces `entmoot-video` needs: BT.709 color conversion/scaling, hardware H.264/HEVC/AV1 encode/decode, and minimal software fallbacks. The roadmap and scope are in `PLAN.md`.

- `src/lib.rs` — public library entry point.
- `src/codec.rs` — packet and frame types shared by all codecs.
- `src/dma_buf.rs` — description of pictures in shared memory for `vaapi` and `vulkan`.
- `src/bitstream/{h264,hevc,av1}/` — header parsers/writers and DPBs. `syntax.rs` defines the `Syntax` trait: each header has one function that both parses and writes it.
- `src/vaapi/` — hardware encoding/decoding on Linux: `ffi.rs` (hand-written libva bindings), `display.rs`, `surface.rs`, `dma_buf.rs`, `converter.rs` (GPU color conversion), and one file per codec in `encoder/` and `decoder/`.
- `src/vulkan/` — hardware encoding/decoding of H.264 and HEVC with Vulkan Video, for NVIDIA GPUs on Linux: `ffi.rs` (hand-written Vulkan bindings), `device.rs`, `profile.rs` (capabilities), `memory.rs`, `commands.rs`, `session.rs`, `image.rs` (decoded pictures), `dma_buf.rs`, `converter.rs` (GPU color conversion with `convert.wgsl`), `h264.rs` & `hevc.rs` (parameter sets), and one file per codec in `encoder/` and `decoder/`. After changing the shader, run `naga src/vulkan/convert.wgsl src/vulkan/convert.spv` (`cargo install naga-cli`).
- `src/linux.rs` — loading libraries and macros for the bindings of `vaapi` and `vulkan`.
- `src/d3d11/` — hardware encoding/decoding on Windows: `ffi.rs` (hand-written Direct3D 11, DXVA, and Media Foundation bindings), `device.rs`, `texture.rs`, `shared.rs` (texture sharing), `converter.rs` (GPU color conversion), `decoder/` (D3D11VA, one file per codec), and `encoder/` (Media Foundation transforms).
- `src/software/` — optional CPU fallbacks: H.264 with OpenH264 (feature `software-h264`) and AV1 decoding with `rav1d` (feature `software-av1`). Our parsers and DPBs check streams before the libraries see them.
- `src/common.rs` — settings, capabilities, and stream checks shared by `vaapi`, `vulkan`, `d3d11`, and `software`.
- `src/ffmpeg_oracle.rs` — test-only raw bindings and version/logging helpers for FFmpeg on Linux and Windows (feature `ffmpeg-oracle`). `ffmpeg_oracle/codec.rs` wraps encoders/decoders, `ffmpeg_oracle/dma_buf.rs`, `ffmpeg_oracle/gbm.rs`, and `ffmpeg_oracle/d3d11.rs` share GPU pictures, and `ffmpeg_oracle/trace.rs` records `trace_headers` output.
- `tests/ffmpeg_compare.rs` — differential comparison tests and pixel/PSNR helpers.
- `tests/bitstream/` — header, DPB, and corruption tests per codec. Encode with hardware only through `common::encode`, which keeps hardware encoders from running at the same time.
- `tests/vaapi/` — hardware encoder, decoder, and DMA-BUF tests. They are skipped without a suitable GPU. Broken streams can hang the video engine, so send only a few to the hardware.
- `tests/vulkan/` — the decoder and encoder tests of `tests/vaapi/` with the Vulkan types, and DMA-BUF tests, which are skipped without access to `/dev/dri/renderD*`. Open devices with `crate::open`, because NVIDIA's driver crashes if FFmpeg opens its Vulkan device later. NVIDIA's driver only allows 8 encoders at the same time in all processes, so tests that create encoders call `limit_encoders`.
- `tests/d3d11/` — the decoder and encoder tests of `tests/vaapi/` with the Direct3D 11 types, and texture sharing tests. Decoders for different codecs must not exist at the same time, because AMD's driver mixes them up. `src/d3d11/decoder/pool.rs` never releases AV1 decoders on AMD for a similar reason.
- `tests/software/` — the decoder and encoder tests of `tests/vaapi/` with the software fallbacks, and tests for their limits.
- `tests/vaapi_memory.rs`, `tests/vulkan_memory.rs` & `tests/d3d11_memory.rs` — 10,000-frame leak checks, which only run on request.
- `build.rs` & `wrapper.h` — generates allowlisted `bindgen` bindings only when `ffmpeg-oracle` is enabled. FFmpeg is found with `pkg-config`, or in `FFMPEG_DIR`, which Windows requires together with `LIBCLANG_PATH`. The software fallbacks, which tests enable too, need NASM in `PATH` and a C++ compiler.

## Architecture rules
- Normal builds (`cargo build`) must never link FFmpeg or require FFmpeg headers. FFmpeg is strictly a test/benchmark oracle behind the `ffmpeg-oracle` feature (auto-enabled by `[dev-dependencies]` during `cargo test`). They have no dependencies either: the software fallbacks are optional features.
- Keep `[dependencies]` minimal: never leave unused crates in `Cargo.toml` (Rust 1.100+ warns on `cargo::unused_dependencies`), and avoid C/C++ codec dependencies except explicitly planned software fallbacks (`PLAN.md`).
- Every `unsafe` block must have a `// SAFETY:` comment stating the upheld invariants. Isolate FFI inside thin RAII wrappers.
- Never rely on `ffmpeg` or `ffprobe` CLI binaries in tests; call `libavcodec`/`libavutil`/`libswscale` directly through `ffmpeg_oracle`.
- Keep `wrapper.h` and `build.rs` compatible across FFmpeg 6.1+ through 8.x (e.g. `FFMPEG_RS_SWS_FAST_BILINEAR` for macro vs enum `SWS_FAST_BILINEAR`).

## Differential testing
Every new converter, bitstream parser, encoder, or decoder must include tests comparing directly against `ffmpeg_oracle`:
- Pixel/PSNR diffs against `libswscale` for color conversion and scaling.
- Cross-decoding both ways (Rust encoder → FFmpeg decoder and FFmpeg encoder → Rust decoder).
- Edge cases: non-16/64-aligned sizes (`1920x1080`, `1366x768`, `320x180`), mid-stream resolution/bitrate changes, forced IDR keyframes (PLI), and static-screen 0-frame delay where applicable.

## Verification & Quality Checks
- **Build:** `cargo build` (must succeed with zero warnings and zero FFmpeg linkage)
- **Tests:** `cargo test` (automatically runs FFmpeg oracle comparison tests)
- **Leaks (after changes to `src/vaapi`, `src/vulkan`, or `src/d3d11`):** `cargo test --test vaapi_memory -- --ignored`, or the same with `vulkan_memory` or `d3d11_memory` (takes a few minutes)
- **Clippy:** `cargo clippy --all-targets -- -D warnings`
- **Format:** `cargo fmt --all` / `cargo fmt --check`
- **Docs:** `cargo doc --no-deps` (no warnings; keep rustdoc on public items and non-obvious code)
- **Platform code:** code for the other platform is not compiled. `cargo check --lib --target x86_64-unknown-linux-gnu` checks the Linux library on Windows, but not its tests. State what is unverified.

## Commit messages & Logging
- Imperative, capitalized, no trailing period, ≤72 chars, one change per commit.
- Never use `println!` in library code; use `tracing` once logging is added (nothing or `trace!` on per-frame/per-pixel hot paths).

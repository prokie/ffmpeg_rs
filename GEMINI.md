# GEMINI.md
Be concise.

## Project
`ffmpeg_rs` is a focused Rust library replacing the FFmpeg pieces `entmoot-video` needs: BT.709 color conversion/scaling, hardware H.264/HEVC/AV1 encode/decode, and minimal software fallbacks. The roadmap and scope are in `PLAN.md`.

- `src/lib.rs` — public library entry point.
- `src/codec.rs` — packet and frame types shared by all codecs.
- `src/bitstream/{h264,hevc,av1}/` — header parsers/writers and DPBs. `syntax.rs` defines the `Syntax` trait: each header has one function that both parses and writes it.
- `src/vaapi/` — hardware encoding/decoding on Linux: `ffi.rs` (hand-written libva bindings), `display.rs`, `surface.rs`, `dma_buf.rs`, `converter.rs` (GPU color conversion), and one file per codec in `encoder/` and `decoder/`.
- `src/ffmpeg_oracle.rs` — test-only raw bindings and version/logging helpers for Linux system FFmpeg (`#[cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]`). `ffmpeg_oracle/codec.rs` wraps encoders/decoders, `ffmpeg_oracle/dma_buf.rs` shares GPU pictures, and `ffmpeg_oracle/trace.rs` records `trace_headers` output.
- `tests/ffmpeg_compare.rs` — differential comparison tests and pixel/PSNR helpers.
- `tests/bitstream/` — header, DPB, and corruption tests per codec. Encode VA-API streams only through `common::encode`, which keeps hardware encoders from running at the same time.
- `tests/vaapi/` — hardware encoder, decoder, and DMA-BUF tests. They are skipped without a suitable GPU. Broken streams can hang the video engine, so send only a few to the hardware.
- `tests/vaapi_memory.rs` — 10,000-frame leak check, which only runs on request.
- `build.rs` & `wrapper.h` — generates allowlisted `bindgen` bindings only when `ffmpeg-oracle` is enabled on Linux.

## Architecture rules
- Normal builds (`cargo build`) must never link FFmpeg or require FFmpeg headers. FFmpeg is strictly a Linux test/benchmark oracle behind the `ffmpeg-oracle` feature (auto-enabled by `[dev-dependencies]` during `cargo test`).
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
- **Tests:** `cargo test` (automatically runs Linux FFmpeg oracle comparison tests)
- **Leaks (after changes to `src/vaapi`):** `cargo test --test vaapi_memory -- --ignored` (takes a minute)
- **Clippy:** `cargo clippy --all-targets -- -D warnings`
- **Format:** `cargo fmt --all` / `cargo fmt --check`
- **Docs:** `cargo doc --no-deps` (no warnings; keep rustdoc on public items and non-obvious code)
- **Platform code:** Windows-only code (`cfg(target_os = "windows")`) is not compiled on Linux; state when it is unverified.

## Commit messages & Logging
- Imperative, capitalized, no trailing period, ≤72 chars, one change per commit.
- Never use `println!` in library code; use `tracing` once logging is added (nothing or `trace!` on per-frame/per-pixel hot paths).

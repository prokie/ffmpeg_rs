# ffmpeg_rs — Architecture & Implementation Plan

## Goal & Scope

Replace the FFmpeg pieces `entmoot-video` actually needs with a focused Rust library for real-time, low-latency screen sharing and webcam video:

- **In scope:**
  - Limited-range BT.709 color conversion and scaling (`libswscale` replacement).
  - Hardware-accelerated H.264, HEVC, and AV1 encoding and decoding (Linux + Windows), including zero-copy GPU surface paths where supported.
  - Runtime hardware capability probing and minimal software fallbacks.
- **Out of scope:**
  - Container muxing/demuxing (`libavformat`).
  - General filtergraphs (`libavfilter`).
  - Audio codecs.
  - Writing software H.264, HEVC, or AV1 codecs from scratch.

## Core Design

- **Zero FFmpeg in normal builds:** `cargo build` stays pure Rust with no FFmpeg headers or linkage. `cargo test` automatically enables the `ffmpeg-oracle` feature on Linux via self `[dev-dependencies]` so every module can be tested and benchmarked directly against system `libavcodec`, `libavutil`, and `libswscale`.
- **Trait boundaries:** Expose stable, codec-agnostic traits (`VideoScaler`, `VideoEncoder`, `VideoDecoder`) supporting:
  - CPU pixel formats: `BGRA`, `RGBA`, `YUYV`, `YUV420P`, `YUV444P`, and `NV12`.
  - GPU surfaces: DMA-BUF (Linux), D3D11 textures (Windows), and Vulkan images.
  - Low-latency defaults: 0 B-frames, fast keyframe (PLI) insertion, dynamic bitrate/dimension updates, and bounded output buffering (0-frame stall on static screens).

## Differential Verification & Benchmark Harness

- **Cross-decode interoperability:**
  - Rust encoder → FFmpeg decoder (validates SPS/PPS/VPS/OBU headers, timestamps, IDR flags, and cropping metadata).
  - FFmpeg encoder → Rust decoder (validates bitstream parsing, DPB/reference management, and output NV12 planes).
- **Metrics:**
  - Color conversion/scaling: per-byte `max_abs_diff` (target `±1–2` LSB) and PSNR against `libswscale`.
  - Codecs: PSNR / SSIM and bitrate accuracy vs FFmpeg on synthetic, desktop-text (1440p IDE/terminal), and high-motion golden clips.
  - Performance & stability: per-stage latency (`convert`, `upload`, `encode`, `decode`) and 10,000-frame RSS/VRAM leak checks.
- **Required edge cases:**
  - Non-16/64-aligned sizes (`1920x1080`, `1366x768`, `320x180`).
  - Mid-stream resolution changes (window resize) and dynamic bitrate changes.
  - Forced IDR keyframes (PLI) and static-screen 0-frame buffering delay.
  - Malformed, truncated, and oversized packets (strict dimension/pixel limits).
- **Hardware test matrix:**
  - Bring up each phase on the local GPU + FFmpeg oracle first.
  - Harden across three vendor families: **AMD** (strictest padding/surface quirks, e.g. 64-px AV1 height rounding and NV12 array limits), **NVIDIA** (NVENC/NVDEC and proprietary Linux driver behavior), and **Intel** (`iHD` VA-API, QuickSync, Arc AV1).
  - Keep one older GPU without AV1 / Vulkan Video to verify capability probing and fallback paths.

## Phased Roadmap

### Phase 0 — Scaffold & FFmpeg Oracle (Done)
- Minimal crate with empty `[dependencies]`, `ffmpeg-oracle` feature, `build.rs` + `wrapper.h` (FFmpeg 6.1–8.x compatible via `pkg-config` + `bindgen`), and `tests/ffmpeg_compare.rs` smoke tests.

### Phase 1 — Color Conversion & Scaling (`libswscale` Replacement) (Done)
- Implement limited-range BT.709 conversion and scaling between `BGRA`/`RGBA`/`YUYV`/`YUV420P`/`YUV444P` and `NV12` (SIMD CPU and/or `wgpu` compute shader).
- Diff pixel-by-pixel against `libswscale` across even, odd-height, and downscaled sizes, and benchmark 1080p/1440p/4K ms/frame.
- **Optional follow-up (if CPU scaling or CPU `NV12→RGB` is on the hot path):**
  - Vectorize horizontal filtering (`scale_h_u8_to_u16_avx2`) and feed Y/U/V ring buffers from a single `rgb_row_to_yuv444` pass per source row to speed up CPU downscales (currently ~25 ms for 1440p→1080p and ~54 ms for 4K→1080p `BGRA→NV12` vs `libswscale` at ~7 ms and ~10 ms).
  - Vectorize NV12 UV deinterleave and 2×2 chroma upsampling for `NV12→BGRA/RGBA` (currently ~5.1 ms at 1080p).

### Phase 2 — Bitstream & Codec Foundations (Done)
- Define shared frame/packet types and error handling (add minimal dependencies only as needed).
- Implement Annex-B / OBU parsers, header writers, and DPB / reference-picture management in strict order: **H.264 → HEVC → AV1**.
- Verify generated headers against FFmpeg streams and `trace_headers`.
- **Decisions:**
  - One function per header does both parsing and writing (`bitstream::syntax::Syntax`), so the two can't diverge. Tests compare every element with `trace_headers`.
  - `Dpb<T>` stores pictures of any type, so hardware backends can keep their surfaces in it.
  - The `VideoEncoder` / `VideoDecoder` traits follow in Phase 3 with their first implementation.
- **Not supported:** interlaced H.264, H.264 slice groups, HEVC multilayer and screen content extensions, and AV1 spatial layers return `Error::Unsupported`. AV1 tile lists are ignored.
- **Oracle limitation:** capturing FFmpeg's log relies on the x86_64 `va_list`, so `cargo test` doesn't build on ARM Linux yet. Normal builds are not affected.
- **For the backends:**
  - After `Error::MissingReference`, request a keyframe. H.264 and HEVC detect lost packets. AV1 mostly can't, unless the stream has frame ids, so the transport has to report losses.
  - `PackedFrameHeader::positions` tells AV1 hardware encoders which header fields to patch.

### Phase 3 — Linux Hardware Backend (Done for AMD)
- Build VA-API directly, without crates such as `cros-codecs` or `vk-video`.
- Bring-up order: H.264 decode → H.264 encode → HEVC → AV1, plus DMA-BUF zero-copy import/export and runtime capability probing.
- **Decisions:**
  - `vaapi::ffi` is written by hand and loads libva with `dlopen`, so builds need no headers, and programs start on systems without libva.
  - Encoders use a constant bitrate, one reference frame, and a 100 ms rate control buffer. AMD's encoders miss the bitrate by up to 50 % with buffers between 150 and 500 ms.
  - RGB DMA-BUFs are converted by the GPU, which differed from `CpuScaler` by at most 1 level on AMD. NV12 ones are encoded without a copy if they have the size of the video and enough padding.
  - AV1 has no cropping, and AMD only codes multiples of 64x16 pixels. The real size is sent as render size, which our decoder applies. FFmpeg ignores it and shows the padding, and other players may do the same.
- **Open:**
  - Only tested on an AMD Radeon 780M with Mesa 26.2. Code for other drivers (B-slices on Intel hardware without P-slices, AV1 header offsets, HEVC defaults for old drivers) never ran.
  - NVIDIA's driver has no VA-API encoder, so NVIDIA GPUs on Linux need a Vulkan Video backend.
- **FFmpeg bug:** its software HEVC decoder deblocks chroma differently from the specification with 16x16 CTUs, so the test with that size turns deblocking off.

### Phase 4 — Windows Hardware Backend
- Build Media Foundation (MFT) + D3D11 zero-copy (`IMFDXGIDeviceManager`) and/or Vulkan Video covering NVIDIA, AMD, and Intel GPUs.

### Phase 5 — Software Fallbacks & Entmoot Integration
- Integrate existing software fallbacks (`rav1d` for AV1 decode, `openh264` for H.264 fallback).
- Run end-to-end quality, latency, and soak benchmarks against `entmoot-video`.
- Plug into `entmoot-video`'s `VideoEncoder` / `VideoDecoder` traits and gate FFmpeg off by default.

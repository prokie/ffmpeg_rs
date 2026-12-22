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

- **Zero FFmpeg in normal builds:** `cargo build` stays pure Rust with no FFmpeg headers or linkage. `cargo test` automatically enables the `ffmpeg-oracle` feature on Linux and Windows via self `[dev-dependencies]` so every module can be tested and benchmarked directly against system `libavcodec`, `libavutil`, and `libswscale`.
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
- **CPU downscaling** was vectorized in Phase 5: `BGRA→NV12` takes 2.9 ms for 1440p→1080p and 5.3 ms for 4K→1080p on a Ryzen 5 8600G, `libswscale` 5.8 ms and 8.5 ms.
- **Optional follow-up (if CPU `NV12→RGB` is on the hot path):**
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

### Phase 4 — Windows Hardware Backend (Done for AMD)
- Port `ffmpeg_oracle` to Windows, including `trace_headers`.
- Build Media Foundation and D3D11 directly, without wrapper crates.
- Bring-up order: H.264 decode → H.264 encode → HEVC → AV1 → D3D11 texture sharing.
- **Decisions:**
  - Decoders use D3D11VA with our own parsers and DPBs, like the VA-API ones, because Media Foundation needs Store extensions to decode HEVC and AV1. Encoders are the asynchronous Media Foundation transforms of the GPU drivers, the only encoding API that all vendors support.
  - `d3d11::ffi` is written by hand and loads the DLLs at runtime, because Windows N editions have no Media Foundation.
  - `src/common.rs` contains the settings and checks that both backends share, and `tests/d3d11` runs the decoder and encoder tests of `tests/vaapi`.
  - Settings have to be sent before the media types, otherwise AMD's encoders double the bitrate. Starting them without valid types crashes the driver.
  - AMD's encoders pad H.264 and HEVC to the constant bitrate, which is removed. A minimum QP of 12 stops them from refining static pictures forever.
  - AMD's AV1 transform only starts with multiples of 64x16 pixels and 1920x1080. The media types are accepted for all sizes, and starting the stream then fails with `E_FAIL`. Other sizes are padded, and the real size is patched into the frame headers as render size, as with VA-API. FFmpeg's `av1_mf` fails for them.
  - Decoded pictures are copied on the GPU before they are shared with other devices, because drivers don't have to support sharing decoder textures. On the same device, they are used directly.
  - The video processor converts textures. With smooth pictures, it differs from `CpuScaler` by at most 3 levels in luma. Chroma samples are for the left pixel of each pair (the default of H.264 and HEVC), while `CpuScaler` averages both.
- **Open:**
  - Only tested on an AMD Radeon 760M with driver 32.0.32031. NVIDIA and Intel GPUs were never used, nor was a system with several GPUs.
  - The smallest size for encoders is 128x128 on AMD.
  - `Transform::output` expects encoders to allocate the output samples, as AMD's do. Check `MFT_OUTPUT_STREAM_PROVIDES_SAMPLES` for Intel and NVIDIA.
  - AMD's video processor shifts scaled pictures by up to half a pixel, because it doesn't align pixel centers, and enlarges them with a sharper filter. No setting changes that. A shader would be exact on all GPUs.
  - Textures with a keyed mutex, sRGB formats, and HDR are rejected.
- **Bugs in AMD's driver** (FFmpeg shows the first and the last one as well, the second one was not tried with it):
  - Decoders for different codecs in one process disturb each other if one of them is for AV1: all later pictures of a decoder can be missing without an error or status report. Encoders and other processes are not affected. Tests therefore never use decoders for different codecs at the same time.
  - Releasing an AV1 decoder can have the same effect on other AV1 decoders, also on those that are created later. The cause is unknown. Kept decoders don't affect other codecs: `tests/d3d11/order.rs` checks this, and fails if AV1 decoders are released while the tests in `texture.rs` run at the same time. Locks, flushing, and waiting for the GPU don't help, so AV1 decoders are never released on AMD, but reused for videos of the same size (`src/d3d11/decoder/pool.rs`). Each one keeps up to 37 MB (720p), 49 MB (1080p), or 74 MB (4K) of GPU memory until the process ends.
  - Each H.264 and HEVC encoder leaves three handles open.
  - The first two were only seen with Adrenalin 26.12.1 (32.0.32031), the only tested version. Users report that videos repeat old frames with it on RDNA 3, and not with 26.11.2. This may be the same bug, so test other versions.
- **Inaccurate bitrate:** AMD's HEVC encoder exceeds 500 kbit/s by up to 15 % with all settings, so tests allow 25 % (`MAX_BITRATE_RATIO`).

### Phase 5 — Software Fallbacks & Entmoot Integration (In Progress)
- [x] Vectorize CPU downscaling (see Phase 1).
- [x] Integrate existing software fallbacks (`rav1d` for AV1 decode, `openh264` for H.264 fallback).
- [ ] Plug into `entmoot-video`'s `VideoEncoder` / `VideoDecoder` traits, next to FFmpeg.
- [ ] Run end-to-end quality, latency, and soak benchmarks against `entmoot-video`.
- [ ] Gate FFmpeg off by default.
- **Decisions:**
  - `software` has the interface of the hardware backends, and `tests/software` runs their tests. Our parsers and DPBs find lost packets, unsupported streams, and too large pictures, and put pictures in output order. The libraries only decode the samples.
  - `openh264-sys2` is used directly, because the `openh264` crate lacks threads, slices, and CABAC, and has more dependencies.
  - `rav1d` is pinned to a commit after 1.1.0. That release aborts the process when a frame is damaged ([#1497](https://github.com/memorysafety/rav1d/issues/1497)). In a stress test with 280,000 packets, most of them damaged, the commit neither crashed nor hung. Go back to crates.io with the next release.
- **OpenH264 2.7 problems**, none of which is reported as an error:
  - B-frames are decoded wrongly with temporal direct prediction, and with deblocking of 8x8 transforms, so they are rejected. `entmoot-video` never sends any.
  - Pictures are delayed unless the profile is Scalable Baseline, and `FlushFrame` leaks them. The SPS is therefore rewritten with that profile, which has the same syntax as High.
  - Scaling lists are only updated if the PPS gets another identifier, so a new decoder is created if a keyframe replaces parameter sets.
  - Frame rates above 60 are encoded as 60, so the bitrate is scaled down for them.
  - Keyframes have a QP of at most 32. With detailed text, they can be 30 times as large as the average frame. The bitrate is accurate over time.
- **Speed** at 1080p (Ryzen 5 8600G): H.264 encoding 4.4 ms with 4 slices, H.264 decoding 4.9 ms, and AV1 decoding 1.3 ms.
- **Open:**
  - The software fallbacks never ran on Linux. `build.rs` hides their symbols there, because FFmpeg would otherwise use them instead of its own dav1d and OpenH264. A program that links both needs `-Wl,--exclude-libs,ALL` too.
  - Not covered without FFmpeg: software AV1 and HEVC encoding, software HEVC decoding, 4:4:4 video, and encoding on NVIDIA GPUs on Linux.

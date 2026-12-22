//! Compares header parsing, header writing, and reference picture management with FFmpeg.
#![cfg(all(
    feature = "ffmpeg-oracle",
    any(target_os = "linux", target_os = "windows")
))]

mod av1;
mod av1_generated;
mod av1_headers;
mod common;
mod h264;
mod hevc;

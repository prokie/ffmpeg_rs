//! Compares header parsing, header writing, and reference picture management with FFmpeg.
#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

mod av1;
mod av1_generated;
mod av1_headers;
mod common;
mod h264;
mod hevc;

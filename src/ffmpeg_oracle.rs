//! Minimal FFmpeg bindings used by Linux integration tests as a reference oracle.

use std::ffi::c_int;
use std::sync::Once;

/// Raw `bindgen`-generated bindings for system `libavcodec`, `libavutil`, and `libswscale`.
#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::all
)]
pub mod raw {
    include!(concat!(env!("OUT_DIR"), "/ffmpeg_bindings.rs"));
}

static LOG_INIT: Once = Once::new();

/// Silences FFmpeg's C stderr logging once per process.
pub fn silence_logs() {
    LOG_INIT.call_once(|| {
        // SAFETY: `av_log_set_level` is safe to invoke once before codec operations.
        unsafe {
            raw::av_log_set_level(raw::AV_LOG_QUIET as c_int);
        }
    });
}

fn unpack_version(version: u32) -> (u32, u32, u32) {
    (version >> 16, (version >> 8) & 0xff, version & 0xff)
}

/// Runtime `(major, minor, micro)` versions of the linked FFmpeg libraries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibraryVersions {
    /// `libavcodec` version.
    pub avcodec: (u32, u32, u32),
    /// `libavutil` version.
    pub avutil: (u32, u32, u32),
    /// `libswscale` version.
    pub swscale: (u32, u32, u32),
}

/// Returns the runtime versions of `libavcodec`, `libavutil`, and `libswscale`.
pub fn library_versions() -> LibraryVersions {
    // SAFETY: FFmpeg version accessors take no arguments and return packed integers.
    unsafe {
        LibraryVersions {
            avcodec: unpack_version(raw::avcodec_version()),
            avutil: unpack_version(raw::avutil_version()),
            swscale: unpack_version(raw::swscale_version()),
        }
    }
}

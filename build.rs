//! Generates the FFmpeg bindings for the feature `ffmpeg-oracle`. Other builds need nothing.

#![cfg_attr(not(feature = "ffmpeg-oracle"), allow(dead_code))]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// The FFmpeg libraries that the oracle links. `AV_FRAME_FLAG_KEY` requires FFmpeg 6.1+
/// (libavcodec 60.31, libavutil 58.29, libswscale 7.5).
const LIBRARIES: [(&str, (u32, u32)); 3] = [
    ("libavcodec", (60, 31)),
    ("libavutil", (58, 29)),
    ("libswscale", (7, 5)),
];

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=FFMPEG_DIR");
    #[cfg(feature = "ffmpeg-oracle")]
    generate_bindings();
}

/// Links FFmpeg and generates bindings for the functions that the oracle uses.
#[cfg(feature = "ffmpeg-oracle")]
fn generate_bindings() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if !matches!(&*target_os, "linux" | "windows") {
        return;
    }
    let has_software = ["CARGO_FEATURE_SOFTWARE_AV1", "CARGO_FEATURE_SOFTWARE_H264"]
        .iter()
        .any(|feature| env::var_os(feature).is_some());
    if has_software && target_os == "linux" {
        // `rav1d` and OpenH264 define the functions that FFmpeg expects from its own copies of dav1d
        // and OpenH264. Without this, FFmpeg would call those in the test program.
        println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
    }

    let include_paths = match env::var_os("FFMPEG_DIR") {
        Some(dir) => link_directory(Path::new(&dir)),
        None if target_os == "windows" => panic!(
            "set FFMPEG_DIR to a shared FFmpeg 6.1+ build with include, lib, and bin directories"
        ),
        None => probe_pkg_config(),
    };

    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate_comments(false)
        // Version, logging, and error helpers.
        .allowlist_function("avcodec_version")
        .allowlist_function("avutil_version")
        .allowlist_function("swscale_version")
        .allowlist_function("av_log_set_callback")
        .allowlist_function("av_log_format_line2")
        .allowlist_function("av_strerror")
        // Codec lifecycle.
        .allowlist_function("avcodec_find_encoder_by_name")
        .allowlist_function("avcodec_find_decoder_by_name")
        .allowlist_function("avcodec_find_decoder")
        .allowlist_function("avcodec_alloc_context3")
        .allowlist_function("avcodec_free_context")
        .allowlist_function("avcodec_open2")
        .allowlist_function("avcodec_send_frame")
        .allowlist_function("avcodec_receive_packet")
        .allowlist_function("avcodec_send_packet")
        .allowlist_function("avcodec_receive_frame")
        .allowlist_function("avcodec_flush_buffers")
        // Header parsing and tracing.
        .allowlist_function("av_bsf_get_by_name")
        .allowlist_function("av_bsf_alloc")
        .allowlist_function("av_bsf_init")
        .allowlist_function("av_bsf_send_packet")
        .allowlist_function("av_bsf_receive_packet")
        .allowlist_function("av_bsf_free")
        .allowlist_function("av_parser_init")
        .allowlist_function("av_parser_parse2")
        .allowlist_function("av_parser_close")
        // Frames, packets, options, buffers, and hardware contexts.
        .allowlist_function("av_frame_alloc")
        .allowlist_function("av_frame_free")
        .allowlist_function("av_frame_get_buffer")
        .allowlist_function("av_frame_make_writable")
        .allowlist_function("av_frame_unref")
        .allowlist_function("av_packet_alloc")
        .allowlist_function("av_packet_free")
        .allowlist_function("av_packet_unref")
        .allowlist_function("av_new_packet")
        .allowlist_function("av_opt_set")
        .allowlist_function("av_opt_set_int")
        .allowlist_function("av_dict_set")
        .allowlist_function("av_dict_free")
        .allowlist_function("av_buffer_ref")
        .allowlist_function("av_buffer_unref")
        .allowlist_function("av_buffer_create")
        .allowlist_function("av_image_fill_plane_sizes")
        .allowlist_function("av_hwdevice_ctx_create")
        .allowlist_function("av_hwframe_ctx_alloc")
        .allowlist_function("av_hwframe_ctx_init")
        .allowlist_function("av_hwframe_get_buffer")
        .allowlist_function("av_hwframe_map")
        .allowlist_function("av_hwframe_transfer_data")
        // libswscale.
        .allowlist_function("sws_alloc_context")
        .allowlist_function("sws_init_context")
        .allowlist_function("sws_getContext")
        .allowlist_function("sws_scale")
        .allowlist_function("sws_scale_frame")
        .allowlist_function("sws_freeContext")
        .allowlist_function("sws_getCoefficients")
        .allowlist_function("sws_setColorspaceDetails")
        // Types.
        .allowlist_type("AVBufferRef")
        .allowlist_type("AVCodec")
        .allowlist_type("AVCodecContext")
        .allowlist_type("AVCodecID")
        .allowlist_type("AVDictionary")
        .allowlist_type("AVDRMFrameDescriptor")
        .allowlist_type("AVFrame")
        .allowlist_type("AVHWDeviceType")
        .allowlist_type("AVHWFramesContext")
        .allowlist_type("AVPacket")
        .allowlist_type("AVPictureType")
        .allowlist_type("AVPixelFormat")
        .allowlist_type("AVColorSpace")
        .allowlist_type("AVColorRange")
        .allowlist_type("AVRational")
        .allowlist_type("SwsContext")
        .allowlist_type("AVD3D11VADeviceContext")
        .allowlist_type("AVD3D11VAFramesContext")
        // Constants.
        .allowlist_var("AV_PKT_FLAG_KEY")
        .allowlist_var("AV_FRAME_FLAG_KEY")
        .allowlist_var("AV_BUFFER_FLAG_READONLY")
        .allowlist_var("AV_CODEC_FLAG_LOW_DELAY")
        .allowlist_var("AV_HWFRAME_MAP_READ")
        .allowlist_var("AV_HWFRAME_MAP_WRITE")
        .allowlist_var("AV_NOPTS_VALUE")
        .allowlist_var("FF_COMPLIANCE_STRICT")
        .allowlist_var("FF_DEBUG_MMCO")
        .allowlist_var("FFMPEG_RS_SWS_FAST_BILINEAR")
        .allowlist_var("FFMPEG_RS_SWS_BILINEAR")
        .allowlist_var("FFMPEG_RS_SWS_AREA")
        .allowlist_var("FFMPEG_RS_SWS_ACCURATE_RND")
        .allowlist_var("FFMPEG_RS_SWS_FULL_CHR_H_INT")
        .allowlist_var("FFMPEG_RS_SWS_FULL_CHR_H_INP")
        .allowlist_var("SWS_CS_ITU709")
        .allowlist_var("EAGAIN");

    for inc in include_paths {
        builder = builder.clang_arg(format!("-I{}", inc.display()));
    }
    // The D3D11 contexts of FFmpeg only need pointers to these interfaces.
    let d3d11 = "ID3D11(Device|DeviceContext|VideoDevice|VideoContext|Texture2D)";
    builder = builder.allowlist_type(d3d11).opaque_type(d3d11);

    let bindings = builder
        .generate()
        .expect("unable to generate FFmpeg bindings via bindgen");

    let out_path = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    bindings
        .write_to_file(out_path.join("ffmpeg_bindings.rs"))
        .expect("unable to write ffmpeg_bindings.rs");
}

/// Finds FFmpeg with `pkg-config`, which also tells Cargo to link it.
#[cfg(feature = "ffmpeg-oracle")]
fn probe_pkg_config() -> Vec<PathBuf> {
    let mut include_paths = Vec::new();
    for (lib_name, (major, minor)) in LIBRARIES {
        let min_ver = format!("{major}.{minor}");
        let lib = pkg_config::Config::new()
            .atleast_version(&min_ver)
            .probe(lib_name)
            .unwrap_or_else(|e| {
                panic!(
                    "failed to locate {lib_name} >= {min_ver} (FFmpeg 6.1+) via pkg-config ({e}); \
                     set FFMPEG_DIR to use another FFmpeg build"
                )
            });
        include_paths.extend(lib.include_paths);
    }
    include_paths
}

/// Links the FFmpeg build in `dir`, which has `include`, `lib`, and on Windows `bin` directories.
fn link_directory(dir: &Path) -> Vec<PathBuf> {
    let include = dir.join("include");
    for (lib_name, minimum) in LIBRARIES {
        let version = header_version(&include, lib_name);
        assert!(
            version >= minimum,
            "{lib_name} in {} has version {version:?}, but FFmpeg 6.1+ is required",
            dir.display()
        );
        println!("cargo:rustc-link-lib=dylib={}", &lib_name[3..]);
    }
    println!(
        "cargo:rustc-link-search=native={}",
        dir.join("lib").display()
    );

    // Cargo puts directories in the target directory on the search path for DLLs when it runs
    // tests and examples, so the DLLs are copied there.
    let bin = dir.join("bin");
    if bin.is_dir() {
        let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing")).join("ffmpeg-bin");
        fs::create_dir_all(&out).expect("unable to create the DLL directory");
        let entries = fs::read_dir(&bin).expect("unable to list the FFmpeg bin directory");
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.extension().is_some_and(|extension| extension == "dll") {
                let target = out.join(path.file_name().expect("file name"));
                // Running programs prevent the DLLs that they use from being replaced.
                if !is_up_to_date(&path, &target) {
                    fs::copy(&path, &target).expect("unable to copy an FFmpeg DLL");
                }
            }
        }
        println!("cargo:rustc-link-search=native={}", out.display());
    }
    vec![include]
}

/// Returns whether `copy` has the size of `file` and is not older.
fn is_up_to_date(file: &Path, copy: &Path) -> bool {
    let info = |path| {
        let metadata = fs::metadata(path).ok()?;
        Some((metadata.len(), metadata.modified().ok()?))
    };
    match (info(file), info(copy)) {
        (Some(file), Some(copy)) => file.0 == copy.0 && file.1 <= copy.1,
        _ => false,
    }
}

/// Reads the `(major, minor)` version of an FFmpeg library from its headers.
fn header_version(include: &Path, lib_name: &str) -> (u32, u32) {
    let prefix = format!("LIB{}_VERSION_", lib_name[3..].to_uppercase());
    let mut version = (None, None);
    for file in ["version_major.h", "version.h"] {
        let path = include.join(lib_name).join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let (Some("#define"), Some(name), Some(value)) =
                (words.next(), words.next(), words.next())
            else {
                continue;
            };
            let value = value.parse().ok();
            match name.strip_prefix(&prefix) {
                Some("MAJOR") => version.0 = version.0.or(value),
                Some("MINOR") => version.1 = version.1.or(value),
                _ => {}
            }
        }
    }
    match version {
        (Some(major), Some(minor)) => (major, minor),
        _ => panic!("no {lib_name} headers in {}", include.display()),
    }
}

#![cfg(all(
    feature = "ffmpeg-oracle",
    any(target_os = "linux", target_os = "windows")
))]

use std::ffi::c_int;

use ffmpeg_rs::ffmpeg_oracle::{SWS_BOX_REFERENCE_FLAGS, SWS_REFERENCE_FLAGS, SwsOracle, raw};
use ffmpeg_rs::{
    CpuFrame, CpuFrameRef, CpuScaler, PixelFormat, ScaleFilter, ScalerConfig, VideoScaler,
};

const ALL_FORMATS: [PixelFormat; 6] = [
    PixelFormat::Bgra,
    PixelFormat::Rgba,
    PixelFormat::Yuyv,
    PixelFormat::Yuv420p,
    PixelFormat::Yuv444p,
    PixelFormat::Nv12,
];

/// Returns the maximum absolute per-byte difference between two equally sized planes.
fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "buffer lengths must match");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

/// Computes PSNR in dB for two equally sized 8-bit buffers (`f64::INFINITY` when identical).
fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "buffer lengths must match");
    if a.is_empty() {
        return f64::INFINITY;
    }
    let sum_sq: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = i64::from(x) - i64::from(y);
            (d * d) as u64
        })
        .sum();
    if sum_sq == 0 {
        return f64::INFINITY;
    }
    let mse = sum_sq as f64 / a.len() as f64;
    10.0 * (255.0_f64.powi(2) / mse).log10()
}

/// Extracts all active bytes of plane `p` (stripping trailing stride padding).
fn active_plane_bytes(frame: &CpuFrameRef<'_>, p: usize) -> Vec<u8> {
    let (layouts, _) = frame
        .format()
        .plane_layouts(frame.width(), frame.height())
        .unwrap();
    let layout = layouts[p];
    let stride = frame.stride(p);
    let plane = frame.plane(p);
    let mut out = Vec::with_capacity(layout.width_bytes * layout.height);
    for y in 0..layout.height {
        out.extend_from_slice(&plane[y * stride..y * stride + layout.width_bytes]);
    }
    out
}

/// Builds a smooth deterministic RGBA/BGRA image exercising the full RGB dynamic range.
fn make_synthetic_rgb(w: u32, h: u32, format: PixelFormat, align: usize) -> CpuFrame {
    assert!(format.is_rgb());
    let mut frame = CpuFrame::with_stride_alignment(w, h, format, align).unwrap();
    let stride = frame.stride(0);
    let data = frame.plane_mut(0);
    let is_bgra = format == PixelFormat::Bgra;
    for y in 0..h as usize {
        let fy = y as f64 / (h.max(2) - 1) as f64;
        for x in 0..w as usize {
            let fx = x as f64 / (w.max(2) - 1) as f64;
            let wave1 = (fx * std::f64::consts::TAU * 1.5).sin() * 0.5 + 0.5;
            let wave2 = (fy * std::f64::consts::TAU * 1.2).cos() * 0.5 + 0.5;
            let r = ((0.65 * fx + 0.35 * wave1) * 230.0 + 12.0).round() as u8;
            let g = ((0.65 * fy + 0.35 * wave2) * 230.0 + 12.0).round() as u8;
            let b = ((0.5 * (1.0 - fx) + 0.5 * fy) * 230.0 + 12.0).round() as u8;
            let idx = y * stride + x * 4;
            if is_bgra {
                data[idx] = b;
                data[idx + 1] = g;
                data[idx + 2] = r;
            } else {
                data[idx] = r;
                data[idx + 1] = g;
                data[idx + 2] = b;
            }
            data[idx + 3] = 255;
        }
    }
    frame
}

/// Builds a synthetic source frame in any supported format by converting from BGRA via `libswscale`.
fn make_synthetic_frame(w: u32, h: u32, format: PixelFormat, align: usize) -> CpuFrame {
    if format.is_rgb() {
        return make_synthetic_rgb(w, h, format, align);
    }
    let rgb = make_synthetic_rgb(w, h, PixelFormat::Bgra, 1);
    let mut dst = CpuFrame::with_stride_alignment(w, h, format, align).unwrap();
    SwsOracle::scale_frame(&rgb.as_ref(), &mut dst.as_mut(), SWS_REFERENCE_FLAGS).unwrap();
    dst
}

/// High-frequency test content, which exposes filter differences that smooth gradients hide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sharp {
    /// Independent noise in every sample.
    Noise,
    /// Saturated blocks with edges at odd positions, like text and UI borders.
    Edges,
    /// Noise that only varies horizontally (all rows are equal).
    NoiseColumns,
    /// Noise that only varies vertically (all columns are equal).
    NoiseRows,
}

/// Returns the bytes per horizontally repeating group of samples in plane `p`.
fn group_bytes(format: PixelFormat, p: usize) -> usize {
    match (format, p) {
        (PixelFormat::Bgra | PixelFormat::Rgba | PixelFormat::Yuyv, _) => 4,
        (PixelFormat::Nv12, 1) => 2,
        _ => 1,
    }
}

/// Builds a deterministic sharp frame directly in `format`, without converting it from RGB.
fn make_sharp_frame(w: u32, h: u32, format: PixelFormat, kind: Sharp) -> CpuFrame {
    let mut frame = CpuFrame::with_stride_alignment(w, h, format, 64).unwrap();
    let (lo, hi) = if format.is_rgb() { (0, 255) } else { (16, 235) };
    let noise = |x: usize, y: usize, p: usize| {
        let mut v = (x as u32)
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add((y as u32).wrapping_mul(0x85EB_CA77))
            .wrapping_add((p as u32).wrapping_mul(0xC2B2_AE3D));
        v = (v ^ (v >> 15)).wrapping_mul(0x2C1B_3C6D);
        v = (v ^ (v >> 12)).wrapping_mul(0x297A_2D39);
        lo + (v ^ (v >> 15)) % (hi - lo + 1)
    };
    for p in 0..frame.plane_count() {
        let stride = frame.stride(p);
        let group = group_bytes(format, p);
        for (i, out) in frame.plane_mut(p).iter_mut().enumerate() {
            let (x, y) = (i % stride, i / stride);
            let value = match kind {
                _ if format.is_rgb() && x % 4 == 3 => 255,
                Sharp::Noise => noise(x, y, p),
                Sharp::Edges if (x / group / 3 + y / 5 + x % group + p).is_multiple_of(2) => lo,
                Sharp::Edges => hi,
                Sharp::NoiseColumns => noise(x, 0, p),
                Sharp::NoiseRows => noise(x % group, y, p),
            };
            *out = value as u8;
        }
    }
    frame
}

/// Converts `src` with a new [`CpuScaler`].
fn convert_rust(src: &CpuFrame, w: u32, h: u32, fmt: PixelFormat, filter: ScaleFilter) -> CpuFrame {
    let mut dst = CpuFrame::with_stride_alignment(w, h, fmt, 64).unwrap();
    CpuScaler::new(ScalerConfig {
        filter,
        ..ScalerConfig::default()
    })
    .scale(&src.as_ref(), &mut dst.as_mut())
    .unwrap();
    dst
}

/// Converts `src` with `libswscale`.
/// Converts `src` with `libswscale`, avoiding two inexact same-size conversions of FFmpeg 6.1:
///
/// - 4:2:0 -> RGB only copies or averages chroma rows, so this converts to YUV444P first.
/// - NV12 -> NV12 leaves the chroma plane empty, so this returns the source.
fn convert_sws(src: &CpuFrame, w: u32, h: u32, fmt: PixelFormat, flags: c_int) -> CpuFrame {
    if (src.width(), src.height()) == (w, h) {
        if is_420(src.format()) && fmt.is_rgb() {
            let full_chroma = convert_sws(src, w, h, PixelFormat::Yuv444p, flags);
            return convert_sws(&full_chroma, w, h, fmt, flags);
        }
        if (src.format(), fmt) == (PixelFormat::Nv12, PixelFormat::Nv12) {
            return src.clone();
        }
    }
    let mut dst = CpuFrame::with_stride_alignment(w, h, fmt, 64).unwrap();
    SwsOracle::scale_frame(&src.as_ref(), &mut dst.as_mut(), flags).unwrap();
    dst
}

/// Extends `src` to even dimensions by repeating its last column and row.
///
/// `libswscale` stretches the chroma of odd-sized 4:2:0 frames. Converting the padded frame and
/// cropping the result gives a reference with the exact 2:1 alignment of `CpuScaler` instead.
fn pad_to_even(src: &CpuFrame) -> CpuFrame {
    let (w, h, fmt) = (src.width(), src.height(), src.format());
    let (even_w, even_h) = (w.next_multiple_of(2), h.next_multiple_of(2));
    let mut out = CpuFrame::with_stride_alignment(even_w, even_h, fmt, 64).unwrap();
    let (src_layouts, count) = fmt.plane_layouts(w, h).unwrap();
    let (out_layouts, _) = fmt.plane_layouts(even_w, even_h).unwrap();
    for p in 0..count {
        let (src_bytes, out_bytes) = (src_layouts[p].width_bytes, out_layouts[p].width_bytes);
        let (src_stride, out_stride) = (src.stride(p), out.stride(p));
        for y in 0..out_layouts[p].height {
            let src_y = y.min(src_layouts[p].height - 1);
            let row = &mut out.plane_mut(p)[y * out_stride..][..out_bytes];
            row[..src_bytes].copy_from_slice(&src.plane(p)[src_y * src_stride..][..src_bytes]);
            for x in src_bytes..out_bytes {
                row[x] = row[x - group_bytes(fmt, p)];
            }
        }
    }
    out
}

/// Borrows the top-left `w x h` pixels of `frame`.
fn crop(frame: &CpuFrame, w: u32, h: u32) -> CpuFrameRef<'_> {
    let view = frame.as_ref();
    CpuFrameRef::new(w, h, view.format(), view.planes(), view.strides()).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn assert_matches_sws(
    label: &str,
    src: &CpuFrame,
    dst_w: u32,
    dst_h: u32,
    dst_fmt: PixelFormat,
    dst_align: usize,
    max_diff_limit: &[u8],
    min_psnr: f64,
) {
    let mut rust_dst = CpuFrame::with_stride_alignment(dst_w, dst_h, dst_fmt, dst_align).unwrap();
    let mut scaler = CpuScaler::default();
    scaler.scale(&src.as_ref(), &mut rust_dst.as_mut()).unwrap();
    let sws_dst = convert_sws(src, dst_w, dst_h, dst_fmt, SWS_REFERENCE_FLAGS);

    assert_frames_match(
        label,
        &rust_dst.as_ref(),
        &sws_dst.as_ref(),
        max_diff_limit,
        min_psnr,
    );
}

/// Asserts that every plane is within its `max_diff_limit` (the last one repeats) and `min_psnr`.
fn assert_frames_match(
    label: &str,
    rust: &CpuFrameRef<'_>,
    sws: &CpuFrameRef<'_>,
    max_diff_limit: &[u8],
    min_psnr: f64,
) {
    assert_eq!(rust.desc(), sws.desc(), "{label}: frame descriptors differ");
    for p in 0..rust.plane_count() {
        let a = active_plane_bytes(rust, p);
        let b = active_plane_bytes(sws, p);
        let diff = max_abs_diff(&a, &b);
        let psnr = psnr_u8(&a, &b);
        let limit = max_diff_limit[p.min(max_diff_limit.len() - 1)];
        if diff > limit || psnr < min_psnr {
            let (layouts, _) = rust
                .format()
                .plane_layouts(rust.width(), rust.height())
                .unwrap();
            let row_w = layouts[p].width_bytes;
            let (mut wx, mut wy, mut wa, mut wb) = (0usize, 0usize, 0u8, 0u8);
            let mut count_gt = 0usize;
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                let d = x.abs_diff(y);
                if d > limit {
                    count_gt += 1;
                }
                if d == diff && count_gt <= 1 || d > wa.abs_diff(wb) {
                    wx = i % row_w;
                    wy = i / row_w;
                    wa = x;
                    wb = y;
                }
            }
            panic!(
                "{label} plane {p}: max_abs_diff={diff} (limit {limit}), psnr={psnr:.2} dB (min {min_psnr:.2} dB), count_gt_limit={count_gt}, worst=(x={wx}, y={wy}, rust={wa}, sws={wb})"
            );
        }
    }
}

#[test]
fn ffmpeg_oracle_links_and_reports_versions() {
    ffmpeg_rs::ffmpeg_oracle::silence_logs();
    let versions = ffmpeg_rs::ffmpeg_oracle::library_versions();
    assert!(
        versions.avcodec.0 >= 60,
        "expected libavcodec >= 60 (FFmpeg 6.1+), got {:?}",
        versions.avcodec
    );
    assert!(
        versions.avutil.0 >= 58,
        "expected libavutil >= 58 (FFmpeg 6.1+), got {:?}",
        versions.avutil
    );
    assert!(
        versions.swscale.0 >= 7,
        "expected libswscale >= 7 (FFmpeg 6.1+), got {:?}",
        versions.swscale
    );
}

#[test]
fn comparison_metrics_sanity() {
    let reference = [16u8, 64, 128, 235];
    assert_eq!(max_abs_diff(&reference, &reference), 0);
    assert_eq!(psnr_u8(&reference, &reference), f64::INFINITY);

    let shifted = [16u8, 65, 128, 234];
    assert_eq!(max_abs_diff(&reference, &shifted), 1);
    let psnr = psnr_u8(&reference, &shifted);
    assert!(
        psnr.is_finite() && psnr > 50.0,
        "expected high PSNR for +/-1 delta, got {psnr}"
    );
}

#[test]
fn lossless_rearrange_matches_sws_exact() {
    for &(w, h) in &[(320u32, 180u32), (640, 360), (320, 181), (1366, 768)] {
        let bgra = make_synthetic_frame(w, h, PixelFormat::Bgra, 1);
        let rgba = make_synthetic_frame(w, h, PixelFormat::Rgba, 1);
        let yuv420p = make_synthetic_frame(w, h, PixelFormat::Yuv420p, 1);
        let nv12 = make_synthetic_frame(w, h, PixelFormat::Nv12, 1);

        assert_matches_sws(
            &format!("BGRA->RGBA {w}x{h}"),
            &bgra,
            w,
            h,
            PixelFormat::Rgba,
            1,
            &[0],
            f64::INFINITY,
        );
        assert_matches_sws(
            &format!("RGBA->BGRA {w}x{h}"),
            &rgba,
            w,
            h,
            PixelFormat::Bgra,
            1,
            &[0],
            f64::INFINITY,
        );
        assert_matches_sws(
            &format!("YUV420P->NV12 {w}x{h}"),
            &yuv420p,
            w,
            h,
            PixelFormat::Nv12,
            1,
            &[0, 0],
            f64::INFINITY,
        );
        assert_matches_sws(
            &format!("NV12->YUV420P {w}x{h}"),
            &nv12,
            w,
            h,
            PixelFormat::Yuv420p,
            1,
            &[0, 0, 0],
            f64::INFINITY,
        );
    }
}

#[test]
fn same_size_conversions_match_sws() {
    let sizes = [
        (320u32, 180u32, 1usize),
        (640, 360, 64),
        (1366, 768, 1),
        (1920, 1080, 1),
        (320, 181, 1),
        (640, 361, 64),
    ];

    for &(w, h, align) in &sizes {
        let bgra = make_synthetic_frame(w, h, PixelFormat::Bgra, align);
        let rgba = make_synthetic_frame(w, h, PixelFormat::Rgba, align);
        let yuyv = make_synthetic_frame(w, h, PixelFormat::Yuyv, align);
        let yuv444p = make_synthetic_frame(w, h, PixelFormat::Yuv444p, align);
        let nv12 = make_synthetic_frame(w, h, PixelFormat::Nv12, align);
        let yuv420p = make_synthetic_frame(w, h, PixelFormat::Yuv420p, align);

        for (name, src, dst_fmt, limits) in [
            ("BGRA->NV12", &bgra, PixelFormat::Nv12, &[2u8, 2][..]),
            ("RGBA->NV12", &rgba, PixelFormat::Nv12, &[2, 2][..]),
            ("BGRA->YUV420P", &bgra, PixelFormat::Yuv420p, &[2, 2, 2][..]),
            ("BGRA->YUV444P", &bgra, PixelFormat::Yuv444p, &[2, 2, 2][..]),
            ("BGRA->YUYV", &bgra, PixelFormat::Yuyv, &[2][..]),
            ("YUYV->NV12", &yuyv, PixelFormat::Nv12, &[0, 2][..]),
            ("YUV444P->NV12", &yuv444p, PixelFormat::Nv12, &[0, 2][..]),
            ("NV12->BGRA", &nv12, PixelFormat::Bgra, &[2][..]),
            ("NV12->RGBA", &nv12, PixelFormat::Rgba, &[2][..]),
            ("NV12->YUV444P", &nv12, PixelFormat::Yuv444p, &[0, 2, 2][..]),
            ("NV12->YUYV", &nv12, PixelFormat::Yuyv, &[2][..]),
            ("YUV420P->BGRA", &yuv420p, PixelFormat::Bgra, &[2][..]),
            ("YUYV->BGRA", &yuyv, PixelFormat::Bgra, &[2][..]),
            ("YUV444P->BGRA", &yuv444p, PixelFormat::Bgra, &[2][..]),
        ] {
            // `libswscale` stretches odd-height 4:2:0 chroma by `ceil(h/2)/h`, whereas `CpuScaler`
            // preserves exact 2:1 crop alignment for H.264/HEVC/AV1 streams.
            let is_odd_420_to_rgb = !h.is_multiple_of(2)
                && matches!(src.format(), PixelFormat::Nv12 | PixelFormat::Yuv420p)
                && dst_fmt.is_rgb();
            let (eff_limits, min_psnr): (&[u8], f64) = if is_odd_420_to_rgb {
                (&[3], 50.0)
            } else {
                (limits, 48.0)
            };
            assert_matches_sws(
                &format!("{name} {w}x{h} align={align}"),
                src,
                w,
                h,
                dst_fmt,
                align,
                eff_limits,
                min_psnr,
            );
        }
    }
}

#[test]
fn scaled_conversions_match_sws() {
    let cases = [
        (1920u32, 1080u32, 1280u32, 720u32),
        (1920, 1080, 960, 540),
        (1366, 768, 320, 180),
        (640, 361, 320, 181),
        (320, 180, 640, 360),
    ];

    for &(sw, sh, dw, dh) in &cases {
        for (src_fmt, dst_fmt) in [
            (PixelFormat::Bgra, PixelFormat::Nv12),
            (PixelFormat::Rgba, PixelFormat::Nv12),
            (PixelFormat::Yuyv, PixelFormat::Nv12),
            (PixelFormat::Yuv420p, PixelFormat::Nv12),
            (PixelFormat::Yuv444p, PixelFormat::Nv12),
            (PixelFormat::Nv12, PixelFormat::Nv12),
            (PixelFormat::Nv12, PixelFormat::Bgra),
            (PixelFormat::Nv12, PixelFormat::Rgba),
            (PixelFormat::Bgra, PixelFormat::Bgra),
        ] {
            let src = make_synthetic_frame(sw, sh, src_fmt, 1);
            // `libswscale` stretches odd-height 4:2:0 chroma by `ceil(h/2)/h`, whereas `CpuScaler`
            // preserves exact 2:1 crop alignment for H.264/HEVC/AV1 streams.
            let is_odd_420_to_rgb = (!sh.is_multiple_of(2) || !dh.is_multiple_of(2))
                && matches!(src_fmt, PixelFormat::Nv12 | PixelFormat::Yuv420p)
                && dst_fmt.is_rgb();
            let (limits, min_psnr): (&[u8], f64) = if is_odd_420_to_rgb {
                (&[3, 3, 3], 50.0)
            } else {
                (&[2, 2, 2], 48.0)
            };
            assert_matches_sws(
                &format!("{src_fmt:?}->{dst_fmt:?} {sw}x{sh}->{dw}x{dh}"),
                &src,
                dw,
                dh,
                dst_fmt,
                1,
                limits,
                min_psnr,
            );
        }
    }
}

#[test]
fn mid_stream_resize_matches_sws() {
    let mut scaler = CpuScaler::default();
    for &(sw, sh, dw, dh, sf, df) in &[
        (
            640u32,
            360u32,
            320u32,
            180u32,
            PixelFormat::Bgra,
            PixelFormat::Nv12,
        ),
        (1366, 768, 640, 360, PixelFormat::Rgba, PixelFormat::Nv12),
        (320, 180, 640, 360, PixelFormat::Nv12, PixelFormat::Bgra),
    ] {
        let src = make_synthetic_frame(sw, sh, sf, 1);
        let mut rust_dst = CpuFrame::new(dw, dh, df).unwrap();
        let mut sws_dst = CpuFrame::new(dw, dh, df).unwrap();
        scaler.scale(&src.as_ref(), &mut rust_dst.as_mut()).unwrap();
        SwsOracle::scale_frame(&src.as_ref(), &mut sws_dst.as_mut(), SWS_REFERENCE_FLAGS).unwrap();

        let rr = rust_dst.as_ref();
        let sr = sws_dst.as_ref();
        for p in 0..rr.plane_count() {
            let a = active_plane_bytes(&rr, p);
            let b = active_plane_bytes(&sr, p);
            let diff = max_abs_diff(&a, &b);
            let psnr = psnr_u8(&a, &b);
            assert!(
                diff <= 2 && psnr >= 48.0,
                "mid-stream {sf:?}->{df:?} {sw}x{sh}->{dw}x{dh} p{p}: diff={diff}, psnr={psnr:.2}"
            );
        }
    }
}

fn is_420(format: PixelFormat) -> bool {
    matches!(format, PixelFormat::Nv12 | PixelFormat::Yuv420p)
}

#[test]
fn same_size_sharp_content_matches_sws() {
    for (w, h) in [(320u32, 180u32), (321, 180), (322, 181), (321, 181)] {
        for (src_fmt, dst_fmt) in ALL_FORMATS
            .into_iter()
            .flat_map(|s| ALL_FORMATS.map(|d| (s, d)))
        {
            // YUYV has no odd widths. `yuv420_to_yuyv_matches_sws_per_axis` covers 4:2:0 -> YUYV.
            let has_yuyv = src_fmt == PixelFormat::Yuyv || dst_fmt == PixelFormat::Yuyv;
            if has_yuyv && !w.is_multiple_of(2) || is_420(src_fmt) && dst_fmt == PixelFormat::Yuyv {
                continue;
            }
            for kind in [Sharp::Noise, Sharp::Edges] {
                let src = make_sharp_frame(w, h, src_fmt, kind);
                let rust = convert_rust(&src, w, h, dst_fmt, ScaleFilter::Bilinear);
                let padded = pad_to_even(&src);
                let sws = convert_sws(
                    &padded,
                    padded.width(),
                    padded.height(),
                    dst_fmt,
                    SWS_BOX_REFERENCE_FLAGS,
                );
                assert_frames_match(
                    &format!("{kind:?} {src_fmt:?}->{dst_fmt:?} {w}x{h}"),
                    &rust.as_ref(),
                    &crop(&sws, w, h),
                    &[if dst_fmt.is_rgb() { 2 } else { 1 }],
                    50.0,
                );
            }
        }
    }
}

/// `libswscale` only approximates the vertical chroma blend of same-size 4:2:0 -> YUYV, so this
/// checks the horizontal axis directly and the vertical one through YUV444P.
#[test]
fn yuv420_to_yuyv_matches_sws_per_axis() {
    for (w, h) in [(320u32, 180u32), (322, 180), (322, 182)] {
        for src_fmt in [PixelFormat::Nv12, PixelFormat::Yuv420p] {
            let src = make_sharp_frame(w, h, src_fmt, Sharp::NoiseColumns);
            let rust = convert_rust(&src, w, h, PixelFormat::Yuyv, ScaleFilter::Bilinear);
            let sws = convert_sws(&src, w, h, PixelFormat::Yuyv, SWS_REFERENCE_FLAGS);
            assert_frames_match(
                &format!("horizontal {src_fmt:?}->Yuyv {w}x{h}"),
                &rust.as_ref(),
                &sws.as_ref(),
                &[0],
                f64::INFINITY,
            );

            let src = make_sharp_frame(w, h, src_fmt, Sharp::NoiseRows);
            let rust = convert_rust(&src, w, h, PixelFormat::Yuyv, ScaleFilter::Bilinear);
            let sws_444 = convert_sws(&src, w, h, PixelFormat::Yuv444p, SWS_REFERENCE_FLAGS);
            let mut sws = CpuFrame::with_stride_alignment(w, h, PixelFormat::Yuyv, 64).unwrap();
            let stride = sws.stride(0);
            for (i, out) in sws.plane_mut(0).iter_mut().enumerate() {
                let (x, y) = (i % stride, i / stride);
                if x < w as usize * 2 {
                    let p = [0, 1, 0, 2][x % 4];
                    *out = sws_444.plane(p)[y * sws_444.stride(p) + x / 2];
                }
            }
            assert_frames_match(
                &format!("vertical {src_fmt:?}->Yuyv {w}x{h}"),
                &rust.as_ref(),
                &sws.as_ref(),
                &[0],
                f64::INFINITY,
            );
        }
    }
}

/// Borrows `frame` without its top 4 rows and left 4 columns.
fn skip_top_left(frame: &CpuFrame) -> CpuFrameRef<'_> {
    let view = frame.as_ref();
    let (skipped, count) = view.format().plane_layouts(4, 4).unwrap();
    let planes: Vec<&[u8]> = (0..count)
        .map(|p| &view.plane(p)[skipped[p].height * view.stride(p) + skipped[p].width_bytes..])
        .collect();
    let (w, h) = (view.width() - 4, view.height() - 4);
    CpuFrameRef::new(w, h, view.format(), &planes, view.strides()).unwrap()
}

#[test]
fn scaled_sharp_content_matches_sws() {
    for (sw, sh, dw, dh) in [(640u32, 360u32, 480u32, 270u32), (320, 180, 640, 360)] {
        for (src_fmt, dst_fmt) in ALL_FORMATS
            .into_iter()
            .flat_map(|s| ALL_FORMATS.map(|d| (s, d)))
        {
            for kind in [Sharp::Noise, Sharp::Edges] {
                let src = make_sharp_frame(sw, sh, src_fmt, kind);
                let rust = convert_rust(&src, dw, dh, dst_fmt, ScaleFilter::Bilinear);
                let sws = convert_sws(&src, dw, dh, dst_fmt, SWS_REFERENCE_FLAGS);
                let label = format!("{kind:?} {src_fmt:?}->{dst_fmt:?} {sw}x{sh}->{dw}x{dh}");
                // When downscaling, `libswscale` weights the top and left borders inexactly (over
                // 5 levels off an exact filter, against 0.5 for `CpuScaler`).
                assert_frames_match(&label, &rust.as_ref(), &sws.as_ref(), &[20], 50.0);
                // Conversion to RGB scales chroma rounding differences by up to 2.1.
                let yuv_to_rgb = !src_fmt.is_rgb() && dst_fmt.is_rgb();
                assert_frames_match(
                    &format!("{label} without top/left border"),
                    &skip_top_left(&rust),
                    &skip_top_left(&sws),
                    &[if yuv_to_rgb { 4 } else { 2 }],
                    50.0,
                );
            }
        }
    }
}

#[test]
fn fast_bilinear_matches_sws() {
    for kind in [Sharp::Noise, Sharp::Edges] {
        for (src_fmt, dst_fmt) in ALL_FORMATS
            .into_iter()
            .flat_map(|s| ALL_FORMATS.map(|d| (s, d)))
        {
            // Upscaling uses the same two taps as the regular bilinear filter.
            let src = make_sharp_frame(320, 180, src_fmt, kind);
            let rust = convert_rust(&src, 640, 360, dst_fmt, ScaleFilter::FastBilinear);
            let sws = convert_sws(&src, 640, 360, dst_fmt, SWS_REFERENCE_FLAGS);
            assert_frames_match(
                &format!("{kind:?} {src_fmt:?}->{dst_fmt:?} fast upscale"),
                &rust.as_ref(),
                &sws.as_ref(),
                &[2],
                50.0,
            );
        }
        // Two centered taps at exactly 2:1 are a box average, if chroma is reduced 2:1 as well.
        for (src_fmt, dst_fmt) in [
            (PixelFormat::Bgra, PixelFormat::Bgra),
            (PixelFormat::Bgra, PixelFormat::Rgba),
            (PixelFormat::Bgra, PixelFormat::Yuv444p),
            (PixelFormat::Yuyv, PixelFormat::Yuyv),
            (PixelFormat::Yuv444p, PixelFormat::Yuv444p),
            (PixelFormat::Yuv420p, PixelFormat::Yuv420p),
            (PixelFormat::Yuv420p, PixelFormat::Nv12),
            (PixelFormat::Nv12, PixelFormat::Nv12),
        ] {
            let src = make_sharp_frame(640, 360, src_fmt, kind);
            let rust = convert_rust(&src, 320, 180, dst_fmt, ScaleFilter::FastBilinear);
            let sws = convert_sws(&src, 320, 180, dst_fmt, SWS_BOX_REFERENCE_FLAGS);
            assert_frames_match(
                &format!("{kind:?} {src_fmt:?}->{dst_fmt:?} fast 2:1 downscale"),
                &rust.as_ref(),
                &sws.as_ref(),
                &[1],
                50.0,
            );
        }
    }

    // `SWS_FAST_BILINEAR` samples drift off center, so only smooth content is comparable.
    for (sw, sh, dw, dh) in [(640u32, 360u32, 480u32, 270u32), (1366, 768, 320, 180)] {
        for src_fmt in [PixelFormat::Bgra, PixelFormat::Nv12] {
            let src = make_synthetic_frame(sw, sh, src_fmt, 64);
            let rust = convert_rust(&src, dw, dh, PixelFormat::Nv12, ScaleFilter::FastBilinear);
            let flags = raw::FFMPEG_RS_SWS_FAST_BILINEAR;
            let sws = convert_sws(&src, dw, dh, PixelFormat::Nv12, flags);
            assert_frames_match(
                &format!("smooth {src_fmt:?}->Nv12 {sw}x{sh}->{dw}x{dh} fast"),
                &rust.as_ref(),
                &sws.as_ref(),
                &[2],
                45.0,
            );
        }
    }
}

#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

use ffmpeg_rs::ffmpeg_oracle::{SWS_REFERENCE_FLAGS, SwsOracle};
use ffmpeg_rs::{CpuFrame, CpuFrameRef, CpuScaler, PixelFormat, VideoScaler};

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
    let mut sws_dst = CpuFrame::with_stride_alignment(dst_w, dst_h, dst_fmt, dst_align).unwrap();

    let mut scaler = CpuScaler::default();
    scaler.scale(&src.as_ref(), &mut rust_dst.as_mut()).unwrap();
    SwsOracle::scale_frame(&src.as_ref(), &mut sws_dst.as_mut(), SWS_REFERENCE_FLAGS).unwrap();

    let rust_ref = rust_dst.as_ref();
    let sws_ref = sws_dst.as_ref();
    for p in 0..rust_ref.plane_count() {
        let a = active_plane_bytes(&rust_ref, p);
        let b = active_plane_bytes(&sws_ref, p);
        let diff = max_abs_diff(&a, &b);
        let psnr = psnr_u8(&a, &b);
        let limit = max_diff_limit[p.min(max_diff_limit.len() - 1)];
        if diff > limit || psnr < min_psnr {
            let (layouts, _) = dst_fmt.plane_layouts(dst_w, dst_h).unwrap();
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

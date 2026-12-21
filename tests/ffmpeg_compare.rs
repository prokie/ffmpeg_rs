#![cfg(all(feature = "ffmpeg-oracle", target_os = "linux"))]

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

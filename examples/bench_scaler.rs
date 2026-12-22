//! Release-mode throughput benchmark for `CpuScaler` (and `libswscale` with `--features ffmpeg-oracle`).

use std::hint::black_box;
use std::time::Instant;

use ffmpeg_rs::{CpuFrame, CpuScaler, PixelFormat, VideoScaler};

struct BenchCase {
    label: &'static str,
    sw: u32,
    sh: u32,
    sf: PixelFormat,
    dw: u32,
    dh: u32,
    df: PixelFormat,
    iters: usize,
}

fn fill_pattern(frame: &mut CpuFrame) {
    let fmt = frame.format();
    for p in 0..frame.plane_count() {
        let plane = frame.plane_mut(p);
        for (i, b) in plane.iter_mut().enumerate() {
            *b = match (fmt, p) {
                (PixelFormat::Bgra | PixelFormat::Rgba, _) if i % 4 == 3 => 255,
                _ => ((i * 37 + p * 71) & 0xFF) as u8,
            };
        }
    }
}

fn bench_rust(case: &BenchCase, src: &CpuFrame, dst: &mut CpuFrame) -> f64 {
    let mut scaler = CpuScaler::default();
    // Warmup and precompute filter tables.
    for _ in 0..5 {
        scaler.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();
    }
    let start = Instant::now();
    for _ in 0..case.iters {
        scaler.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();
        black_box(dst.plane(0)[0]);
    }
    start.elapsed().as_secs_f64() * 1000.0 / case.iters as f64
}

#[cfg(all(
    feature = "ffmpeg-oracle",
    any(target_os = "linux", target_os = "windows")
))]
fn bench_sws(case: &BenchCase, src: &CpuFrame, dst: &mut CpuFrame) -> f64 {
    use ffmpeg_rs::ffmpeg_oracle::{SWS_REFERENCE_FLAGS, SwsOracle};
    let mut oracle = SwsOracle::new(
        case.sw,
        case.sh,
        case.sf,
        case.dw,
        case.dh,
        case.df,
        SWS_REFERENCE_FLAGS,
    )
    .unwrap();
    for _ in 0..5 {
        oracle.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();
    }
    let start = Instant::now();
    for _ in 0..case.iters {
        oracle.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();
        black_box(dst.plane(0)[0]);
    }
    start.elapsed().as_secs_f64() * 1000.0 / case.iters as f64
}

fn main() {
    let cases = [
        BenchCase {
            label: "1080p BGRA->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Bgra,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 100,
        },
        BenchCase {
            label: "1080p RGBA->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Rgba,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 100,
        },
        BenchCase {
            label: "1080p BGRA->YUV420P",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Bgra,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Yuv420p,
            iters: 100,
        },
        BenchCase {
            label: "1080p YUYV->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Yuyv,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 100,
        },
        BenchCase {
            label: "1080p YUV420P->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Yuv420p,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 100,
        },
        BenchCase {
            label: "1080p YUV444P->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Yuv444p,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 100,
        },
        BenchCase {
            label: "1080p NV12->BGRA",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Nv12,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Bgra,
            iters: 100,
        },
        BenchCase {
            label: "1440p BGRA->NV12",
            sw: 2560,
            sh: 1440,
            sf: PixelFormat::Bgra,
            dw: 2560,
            dh: 1440,
            df: PixelFormat::Nv12,
            iters: 60,
        },
        BenchCase {
            label: "1440p NV12->BGRA",
            sw: 2560,
            sh: 1440,
            sf: PixelFormat::Nv12,
            dw: 2560,
            dh: 1440,
            df: PixelFormat::Bgra,
            iters: 60,
        },
        BenchCase {
            label: "1440p->1080p BGRA->NV12",
            sw: 2560,
            sh: 1440,
            sf: PixelFormat::Bgra,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 40,
        },
        BenchCase {
            label: "4K BGRA->NV12",
            sw: 3840,
            sh: 2160,
            sf: PixelFormat::Bgra,
            dw: 3840,
            dh: 2160,
            df: PixelFormat::Nv12,
            iters: 30,
        },
        BenchCase {
            label: "4K NV12->BGRA",
            sw: 3840,
            sh: 2160,
            sf: PixelFormat::Nv12,
            dw: 3840,
            dh: 2160,
            df: PixelFormat::Bgra,
            iters: 30,
        },
        BenchCase {
            label: "4K->1080p BGRA->NV12",
            sw: 3840,
            sh: 2160,
            sf: PixelFormat::Bgra,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 20,
        },
        BenchCase {
            label: "4K->1080p NV12->NV12",
            sw: 3840,
            sh: 2160,
            sf: PixelFormat::Nv12,
            dw: 1920,
            dh: 1080,
            df: PixelFormat::Nv12,
            iters: 40,
        },
        BenchCase {
            label: "1440p->360p BGRA->NV12",
            sw: 2560,
            sh: 1440,
            sf: PixelFormat::Bgra,
            dw: 640,
            dh: 360,
            df: PixelFormat::Nv12,
            iters: 40,
        },
        BenchCase {
            label: "1080p->720p YUYV->NV12",
            sw: 1920,
            sh: 1080,
            sf: PixelFormat::Yuyv,
            dw: 1280,
            dh: 720,
            df: PixelFormat::Nv12,
            iters: 60,
        },
    ];

    #[cfg(all(
        feature = "ffmpeg-oracle",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        println!(
            "{:<26} {:>10} {:>10} {:>9}",
            "Case", "Rust (ms)", "SWS (ms)", "Speedup"
        );
        println!("{}", "-".repeat(58));
    }
    #[cfg(not(all(
        feature = "ffmpeg-oracle",
        any(target_os = "linux", target_os = "windows")
    )))]
    {
        println!("{:<26} {:>10}", "Case", "Rust (ms)");
        println!("{}", "-".repeat(38));
    }

    for case in &cases {
        let mut src = CpuFrame::new(case.sw, case.sh, case.sf).unwrap();
        let mut dst = CpuFrame::new(case.dw, case.dh, case.df).unwrap();
        fill_pattern(&mut src);
        let rust_ms = bench_rust(case, &src, &mut dst);

        #[cfg(all(
            feature = "ffmpeg-oracle",
            any(target_os = "linux", target_os = "windows")
        ))]
        {
            let sws_ms = bench_sws(case, &src, &mut dst);
            println!(
                "{:<26} {:>10.3} {:>10.3} {:>8.2}x",
                case.label,
                rust_ms,
                sws_ms,
                sws_ms / rust_ms
            );
        }
        #[cfg(not(all(
            feature = "ffmpeg-oracle",
            any(target_os = "linux", target_os = "windows")
        )))]
        {
            println!("{:<26} {:>10.3}", case.label, rust_ms);
        }
    }
}

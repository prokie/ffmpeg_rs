//! Limited-range BT.709 color conversion and separable scaling (`libswscale` replacement).

mod bt709;
mod filter;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

pub use filter::ScaleFilter;

use crate::error::Result;
use crate::frame::{ColorRange, ColorSpace, CpuFrameMut, CpuFrameRef, FrameDesc, PixelFormat};

use bt709::{
    nv12_to_yuv420p_uv_row_scalar, rgb_row_to_yuv444_scalar, rgb_row_to_yuyv_scalar,
    rgb_to_nv12_scalar, rgb_to_yuv420p_scalar, swap_rb_row_scalar, upsample_chroma_2x_h,
    upsample_chroma_2x_v, upsample_chroma_2x2_row, yuv420p_to_nv12_uv_row_scalar,
    yuv444_row_to_rgb_scalar, yuv444p_to_nv12_uv_row_scalar, yuv444p_to_yuv420p_uv_row_scalar,
    yuyv_to_nv12_scalar,
};
use filter::{RingBufferScaler, scale_h_rgba_to_u16_scalar, scale_h_u8_to_u16_scalar};

/// Configuration for a [`VideoScaler`] implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScalerConfig {
    /// Color matrix / primaries space (default: [`ColorSpace::Bt709`]).
    pub color_space: ColorSpace,
    /// YUV signal range (default: [`ColorRange::Limited`]).
    pub color_range: ColorRange,
    /// Resampling filter used when input and output dimensions differ.
    pub filter: ScaleFilter,
}

/// Trait implemented by CPU or GPU video color converters and scalers.
pub trait VideoScaler {
    /// Converts and/or scales `src` into `dst`.
    ///
    /// Both frame descriptors are validated by their constructors; implementations may
    /// reallocate internal scratch buffers when dimensions or formats change mid-stream.
    fn scale(&mut self, src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>) -> Result<()>;
}

struct CachedScalers {
    src: FrameDesc,
    dst: FrameDesc,
    y_scaler: Option<RingBufferScaler>,
    u_scaler: Option<RingBufferScaler>,
    v_scaler: Option<RingBufferScaler>,
    rgba_scaler: Option<RingBufferScaler>,
}

/// Pure-Rust CPU video color converter and scaler with runtime AVX2 dispatch on x86_64.
///
/// # Chroma resampling
///
/// - Subsampled chroma is centered between its luma samples at an exact 2:1 ratio, including for
///   odd sizes, where `libswscale` stretches it over the frame instead.
/// - Same-size conversions that reduce the chroma resolution average each 2x2 (4:2:0) or 2x1
///   (4:2:2) block like `SWS_AREA`, which is sharper than the wider `SWS_BILINEAR` filter.
/// - Resizing applies [`ScalerConfig::filter`] to chroma as well as luma.
pub struct CpuScaler {
    config: ScalerConfig,
    use_avx2: bool,
    cache: Option<CachedScalers>,
    // Reusable single-row scratch buffers to keep per-frame allocations at zero.
    tmp_y: Vec<u8>,
    tmp_u: Vec<u8>,
    tmp_v: Vec<u8>,
    tmp_u_b: Vec<u8>,
    tmp_v_b: Vec<u8>,
    tmp_u_half0: Vec<u8>,
    tmp_u_half1: Vec<u8>,
    tmp_v_half0: Vec<u8>,
    tmp_v_half1: Vec<u8>,
    tmp_out_u0: Vec<u8>,
    tmp_out_u1: Vec<u8>,
    tmp_out_v0: Vec<u8>,
    tmp_out_v1: Vec<u8>,
}

impl Default for CpuScaler {
    fn default() -> Self {
        Self::new(ScalerConfig::default())
    }
}

impl CpuScaler {
    /// Creates a new [`CpuScaler`] with the given configuration.
    #[must_use]
    pub fn new(config: ScalerConfig) -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Self {
            config,
            use_avx2,
            cache: None,
            tmp_y: Vec::new(),
            tmp_u: Vec::new(),
            tmp_v: Vec::new(),
            tmp_u_b: Vec::new(),
            tmp_v_b: Vec::new(),
            tmp_u_half0: Vec::new(),
            tmp_u_half1: Vec::new(),
            tmp_v_half0: Vec::new(),
            tmp_v_half1: Vec::new(),
            tmp_out_u0: Vec::new(),
            tmp_out_u1: Vec::new(),
            tmp_out_v0: Vec::new(),
            tmp_out_v1: Vec::new(),
        }
    }

    /// Precomputes filter tables and scratch buffers for converting `src` frames into `dst` frames.
    pub fn prepare(&mut self, src: FrameDesc, dst: FrameDesc) -> Result<()> {
        src.format.validate_dimensions(src.width, src.height)?;
        dst.format.validate_dimensions(dst.width, dst.height)?;

        if self
            .cache
            .as_ref()
            .is_some_and(|c| c.src == src && c.dst == dst)
        {
            return Ok(());
        }

        let sw = src.width as usize;
        let sh = src.height as usize;
        let dw = dst.width as usize;
        let dh = dst.height as usize;
        let is_scaled = sw != dw || sh != dh;

        let mut y_scaler = None;
        let mut u_scaler = None;
        let mut v_scaler = None;
        let mut rgba_scaler = None;

        if is_scaled {
            let rx_luma = sw as f64 / dw as f64;
            let ry_luma = sh as f64 / dh as f64;
            if src.format.is_rgb() && dst.format.is_rgb() {
                rgba_scaler = Some(RingBufferScaler::new(
                    sw,
                    sh,
                    dw,
                    dh,
                    rx_luma,
                    ry_luma,
                    self.config.filter,
                    4,
                ));
            } else {
                let (src_cw, src_ch, src_sx, src_sy) = chroma_dims_and_sub(src.format, sw, sh);
                let (dst_cw, dst_ch, dst_sx, dst_sy) = chroma_dims_and_sub(dst.format, dw, dh);

                // For RGB -> YUV we scale from full-res RGB-derived U/V directly to dst chroma.
                let (u_sw, u_sh, rx_c, ry_c) = if src.format.is_rgb() {
                    (sw, sh, rx_luma * dst_sx as f64, ry_luma * dst_sy as f64)
                } else {
                    (
                        src_cw,
                        src_ch,
                        rx_luma * (dst_sx as f64 / src_sx as f64),
                        ry_luma * (dst_sy as f64 / src_sy as f64),
                    )
                };

                y_scaler = Some(RingBufferScaler::new(
                    sw,
                    sh,
                    dw,
                    dh,
                    rx_luma,
                    ry_luma,
                    self.config.filter,
                    1,
                ));
                u_scaler = Some(RingBufferScaler::new(
                    u_sw,
                    u_sh,
                    dst_cw,
                    dst_ch,
                    rx_c,
                    ry_c,
                    self.config.filter,
                    1,
                ));
                v_scaler = Some(RingBufferScaler::new(
                    u_sw,
                    u_sh,
                    dst_cw,
                    dst_ch,
                    rx_c,
                    ry_c,
                    self.config.filter,
                    1,
                ));
            }
        }

        let max_w = sw.max(dw);
        let max_cw = max_w.div_ceil(2);
        self.tmp_y.resize(max_w, 0);
        self.tmp_u.resize(max_w, 0);
        self.tmp_v.resize(max_w, 0);
        self.tmp_u_b.resize(max_w, 0);
        self.tmp_v_b.resize(max_w, 0);
        self.tmp_u_half0.resize(max_cw, 0);
        self.tmp_u_half1.resize(max_cw, 0);
        self.tmp_v_half0.resize(max_cw, 0);
        self.tmp_v_half1.resize(max_cw, 0);
        self.tmp_out_u0.resize(max_w, 0);
        self.tmp_out_u1.resize(max_w, 0);
        self.tmp_out_v0.resize(max_w, 0);
        self.tmp_out_v1.resize(max_w, 0);

        self.cache = Some(CachedScalers {
            src,
            dst,
            y_scaler,
            u_scaler,
            v_scaler,
            rgba_scaler,
        });
        Ok(())
    }

    #[inline]
    fn rgb_row_to_yuv444(
        is_bgra: bool,
        use_avx2: bool,
        src_row: &[u8],
        dst_y: &mut [u8],
        dst_u: &mut [u8],
        dst_v: &mut [u8],
    ) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
            unsafe {
                if is_bgra {
                    simd_x86::rgb_row_to_yuv444_avx2::<true>(src_row, dst_y, dst_u, dst_v);
                } else {
                    simd_x86::rgb_row_to_yuv444_avx2::<false>(src_row, dst_y, dst_u, dst_v);
                }
            }
            return;
        }
        let _ = use_avx2;
        if is_bgra {
            rgb_row_to_yuv444_scalar::<true>(src_row, dst_y, dst_u, dst_v);
        } else {
            rgb_row_to_yuv444_scalar::<false>(src_row, dst_y, dst_u, dst_v);
        }
    }

    #[inline]
    fn yuv444_row_to_rgb(
        is_bgra: bool,
        use_avx2: bool,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        dst_rgb: &mut [u8],
    ) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
            unsafe {
                if is_bgra {
                    simd_x86::yuv444_row_to_rgb_avx2::<true>(src_y, src_u, src_v, dst_rgb);
                } else {
                    simd_x86::yuv444_row_to_rgb_avx2::<false>(src_y, src_u, src_v, dst_rgb);
                }
            }
            return;
        }
        let _ = use_avx2;
        if is_bgra {
            yuv444_row_to_rgb_scalar::<true>(src_y, src_u, src_v, dst_rgb);
        } else {
            yuv444_row_to_rgb_scalar::<false>(src_y, src_u, src_v, dst_rgb);
        }
    }

    #[inline]
    fn swap_rb_row(use_avx2: bool, src: &[u8], dst: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
            unsafe {
                simd_x86::swap_rb_row_avx2(src, dst);
            }
            return;
        }
        let _ = use_avx2;
        swap_rb_row_scalar(src, dst);
    }

    #[inline]
    fn yuv420p_to_nv12_uv_row(use_avx2: bool, u: &[u8], v: &[u8], uv: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
            unsafe {
                simd_x86::yuv420p_to_nv12_uv_row_avx2(u, v, uv);
            }
            return;
        }
        let _ = use_avx2;
        yuv420p_to_nv12_uv_row_scalar(u, v, uv);
    }

    #[inline]
    fn nv12_to_yuv420p_uv_row(use_avx2: bool, uv: &[u8], u: &mut [u8], v: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
            unsafe {
                simd_x86::nv12_to_yuv420p_uv_row_avx2(uv, u, v);
            }
            return;
        }
        let _ = use_avx2;
        nv12_to_yuv420p_uv_row_scalar(uv, u, v);
    }

    fn scale_same_size(&mut self, src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>) {
        let w = src.width() as usize;
        let h = src.height() as usize;
        let sf = src.format();
        let df = dst.format();
        let use_avx2 = self.use_avx2;

        if sf == df {
            copy_frame(src, dst);
            return;
        }

        match (sf, df) {
            (PixelFormat::Bgra | PixelFormat::Rgba, PixelFormat::Nv12) => {
                let is_bgra = sf == PixelFormat::Bgra;
                let s = src.plane(0);
                let ss = src.stride(0);
                let dst_ys = dst.stride(0);
                let dst_uvs = dst.stride(1);
                let planes = dst.planes_mut_split();
                let (dy, rest) = planes.split_at_mut(1);
                let dst_y = &mut dy[0];
                let dst_uv = &mut rest[0];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        if is_bgra {
                            simd_x86::rgb_to_nv12_avx2::<true>(
                                s, ss, dst_y, dst_ys, dst_uv, dst_uvs, w, h,
                            );
                        } else {
                            simd_x86::rgb_to_nv12_avx2::<false>(
                                s, ss, dst_y, dst_ys, dst_uv, dst_uvs, w, h,
                            );
                        }
                    }
                    return;
                }
                if is_bgra {
                    rgb_to_nv12_scalar::<true>(s, ss, dst_y, dst_ys, dst_uv, dst_uvs, w, h);
                } else {
                    rgb_to_nv12_scalar::<false>(s, ss, dst_y, dst_ys, dst_uv, dst_uvs, w, h);
                }
            }
            (PixelFormat::Bgra | PixelFormat::Rgba, PixelFormat::Yuv420p) => {
                let is_bgra = sf == PixelFormat::Bgra;
                let s = src.plane(0);
                let ss = src.stride(0);
                let ys = dst.stride(0);
                let us = dst.stride(1);
                let vs = dst.stride(2);
                let planes = dst.planes_mut_split();
                let (p0, rest) = planes.split_at_mut(1);
                let (p1, p2) = rest.split_at_mut(1);
                if is_bgra {
                    rgb_to_yuv420p_scalar::<true>(s, ss, p0[0], ys, p1[0], us, p2[0], vs, w, h);
                } else {
                    rgb_to_yuv420p_scalar::<false>(s, ss, p0[0], ys, p1[0], us, p2[0], vs, w, h);
                }
            }
            (PixelFormat::Bgra | PixelFormat::Rgba, PixelFormat::Yuv444p) => {
                let is_bgra = sf == PixelFormat::Bgra;
                let s = src.plane(0);
                let ss = src.stride(0);
                let ys = dst.stride(0);
                let us = dst.stride(1);
                let vs = dst.stride(2);
                let planes = dst.planes_mut_split();
                let (p0, rest) = planes.split_at_mut(1);
                let (p1, p2) = rest.split_at_mut(1);
                for y in 0..h {
                    let srow = &s[y * ss..y * ss + w * 4];
                    let dy = &mut p0[0][y * ys..y * ys + w];
                    let du = &mut p1[0][y * us..y * us + w];
                    let dv = &mut p2[0][y * vs..y * vs + w];
                    Self::rgb_row_to_yuv444(is_bgra, use_avx2, srow, dy, du, dv);
                }
            }
            (PixelFormat::Bgra | PixelFormat::Rgba, PixelFormat::Yuyv) => {
                let is_bgra = sf == PixelFormat::Bgra;
                let s = src.plane(0);
                let ss = src.stride(0);
                let ds = dst.stride(0);
                let dp = dst.plane_mut(0);
                for y in 0..h {
                    let srow = &s[y * ss..y * ss + w * 4];
                    let drow = &mut dp[y * ds..y * ds + w * 2];
                    if is_bgra {
                        rgb_row_to_yuyv_scalar::<true>(srow, drow);
                    } else {
                        rgb_row_to_yuyv_scalar::<false>(srow, drow);
                    }
                }
            }
            (PixelFormat::Bgra, PixelFormat::Rgba) | (PixelFormat::Rgba, PixelFormat::Bgra) => {
                let s = src.plane(0);
                let ss = src.stride(0);
                let ds = dst.stride(0);
                let dp = dst.plane_mut(0);
                for y in 0..h {
                    let srow = &s[y * ss..y * ss + w * 4];
                    let drow = &mut dp[y * ds..y * ds + w * 4];
                    Self::swap_rb_row(use_avx2, srow, drow);
                }
            }
            (PixelFormat::Yuyv, PixelFormat::Nv12) => {
                let s = src.plane(0);
                let ss = src.stride(0);
                let ys = dst.stride(0);
                let uvs = dst.stride(1);
                let planes = dst.planes_mut_split();
                let (dy, rest) = planes.split_at_mut(1);
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")`.
                    unsafe {
                        simd_x86::yuyv_to_nv12_avx2(s, ss, dy[0], ys, rest[0], uvs, w, h);
                    }
                    return;
                }
                yuyv_to_nv12_scalar(s, ss, dy[0], ys, rest[0], uvs, w, h);
            }
            (PixelFormat::Yuv420p, PixelFormat::Nv12) => {
                let ch = h.div_ceil(2);
                let cw = w.div_ceil(2);
                let dys = dst.stride(0);
                copy_plane_rows(src.plane(0), src.stride(0), dst.plane_mut(0), dys, w, h);
                let su = src.plane(1);
                let sus = src.stride(1);
                let sv = src.plane(2);
                let svs = src.stride(2);
                let duvs = dst.stride(1);
                let duv = dst.plane_mut(1);
                for cy in 0..ch {
                    Self::yuv420p_to_nv12_uv_row(
                        use_avx2,
                        &su[cy * sus..cy * sus + cw],
                        &sv[cy * svs..cy * svs + cw],
                        &mut duv[cy * duvs..cy * duvs + cw * 2],
                    );
                }
            }
            (PixelFormat::Nv12, PixelFormat::Yuv420p) => {
                let ch = h.div_ceil(2);
                let cw = w.div_ceil(2);
                let dys = dst.stride(0);
                copy_plane_rows(src.plane(0), src.stride(0), dst.plane_mut(0), dys, w, h);
                let suv = src.plane(1);
                let suvs = src.stride(1);
                let us = dst.stride(1);
                let vs = dst.stride(2);
                let planes = dst.planes_mut_split();
                let (_, rest) = planes.split_at_mut(1);
                let (du, dv) = rest.split_at_mut(1);
                for cy in 0..ch {
                    Self::nv12_to_yuv420p_uv_row(
                        use_avx2,
                        &suv[cy * suvs..cy * suvs + cw * 2],
                        &mut du[0][cy * us..cy * us + cw],
                        &mut dv[0][cy * vs..cy * vs + cw],
                    );
                }
            }
            (PixelFormat::Yuv444p, PixelFormat::Nv12) => {
                let ch = h.div_ceil(2);
                let cw = w.div_ceil(2);
                let dys = dst.stride(0);
                copy_plane_rows(src.plane(0), src.stride(0), dst.plane_mut(0), dys, w, h);
                let su = src.plane(1);
                let sus = src.stride(1);
                let sv = src.plane(2);
                let svs = src.stride(2);
                let duvs = dst.stride(1);
                let duv = dst.plane_mut(1);
                for cy in 0..ch {
                    let y0 = cy * 2;
                    let y1 = (y0 + 1).min(h - 1);
                    yuv444p_to_nv12_uv_row_scalar(
                        &su[y0 * sus..y0 * sus + w],
                        &su[y1 * sus..y1 * sus + w],
                        &sv[y0 * svs..y0 * svs + w],
                        &sv[y1 * svs..y1 * svs + w],
                        &mut duv[cy * duvs..cy * duvs + cw * 2],
                        w,
                    );
                }
            }
            (_, PixelFormat::Bgra | PixelFormat::Rgba) => {
                let is_bgra = df == PixelFormat::Bgra;
                let ds = dst.stride(0);
                let dp = dst.plane_mut(0);
                for y in 0..h {
                    let sy = extract_y_row(src, y, &mut self.tmp_y);
                    extract_chroma_444_row(
                        src,
                        y,
                        &mut self.tmp_u,
                        &mut self.tmp_v,
                        &mut self.tmp_u_half0,
                        &mut self.tmp_u_half1,
                        &mut self.tmp_v_half0,
                        &mut self.tmp_v_half1,
                        &mut self.tmp_u_b,
                        &mut self.tmp_v_b,
                    );
                    let drow = &mut dp[y * ds..y * ds + w * 4];
                    Self::yuv444_row_to_rgb(
                        is_bgra,
                        use_avx2,
                        sy,
                        &self.tmp_u[..w],
                        &self.tmp_v[..w],
                        drow,
                    );
                }
            }
            // Remaining YUV <-> YUV same-size conversions: exact Y copy + chroma resample.
            _ => {
                copy_y_plane(src, dst, &mut self.tmp_y);
                convert_same_size_yuv_chroma(
                    src,
                    dst,
                    &mut self.tmp_u,
                    &mut self.tmp_v,
                    &mut self.tmp_u_b,
                    &mut self.tmp_v_b,
                    &mut self.tmp_u_half0,
                    &mut self.tmp_u_half1,
                    &mut self.tmp_v_half0,
                    &mut self.tmp_v_half1,
                    &mut self.tmp_out_u0,
                    &mut self.tmp_out_v0,
                );
            }
        }
    }

    fn scale_resized(&mut self, src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>) {
        let sw = src.width() as usize;
        let dw = dst.width() as usize;
        let dh = dst.height() as usize;
        let sf = src.format();
        let df = dst.format();
        let use_avx2 = self.use_avx2;

        let cache = self
            .cache
            .as_mut()
            .expect("prepare must run before scale_resized");

        if sf.is_rgb() && df.is_rgb() {
            let swap_rb = sf != df;
            let scaler = cache.rgba_scaler.as_mut().expect("rgba_scaler missing");
            scaler.reset();
            let sp = src.plane(0);
            let ss = src.stride(0);
            let ds = dst.stride(0);
            let dp = dst.plane_mut(0);
            for y in 0..dh {
                let drow = &mut dp[y * ds..y * ds + dw * 4];
                scaler.produce_rgba_row(y, drow, swap_rb, use_avx2, |sy, ring_row, h_table| {
                    let srow = &sp[sy * ss..sy * ss + sw * 4];
                    scale_h_rgba_to_u16_scalar(srow, ring_row, h_table);
                });
            }
            return;
        }

        let y_scaler = cache.y_scaler.as_mut().expect("y_scaler missing");
        let u_scaler = cache.u_scaler.as_mut().expect("u_scaler missing");
        let v_scaler = cache.v_scaler.as_mut().expect("v_scaler missing");
        y_scaler.reset();
        u_scaler.reset();
        v_scaler.reset();

        if sf.is_rgb() && !df.is_rgb() {
            let is_bgra = sf == PixelFormat::Bgra;
            let sp = src.plane(0);
            let ss = src.stride(0);
            let tmp_y = &mut self.tmp_y[..sw];
            let tmp_u = &mut self.tmp_u[..sw];
            let tmp_v = &mut self.tmp_v[..sw];
            let d_cw = dw.div_ceil(2);
            let d_ch = dh.div_ceil(2);
            let mut cached_rgb_sy = usize::MAX;
            let ensure_rgb =
                |sy: usize, cached: &mut usize, ty: &mut [u8], tu: &mut [u8], tv: &mut [u8]| {
                    if *cached != sy {
                        let srow = &sp[sy * ss..sy * ss + sw * 4];
                        Self::rgb_row_to_yuv444(is_bgra, use_avx2, srow, ty, tu, tv);
                        *cached = sy;
                    }
                };

            match df {
                PixelFormat::Nv12 => {
                    let dys = dst.stride(0);
                    let duvs = dst.stride(1);
                    let planes = dst.planes_mut_split();
                    let (dy_slice, rest) = planes.split_at_mut(1);
                    let dy = &mut dy_slice[0];
                    let duv = &mut rest[0];
                    let out_u = &mut self.tmp_out_u0[..d_cw];
                    let out_v = &mut self.tmp_out_v0[..d_cw];
                    for cy in 0..d_ch {
                        let y0 = cy * 2;
                        y_scaler.produce_u8_row(
                            y0,
                            &mut dy[y0 * dys..y0 * dys + dw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                            },
                        );
                        let y1 = y0 + 1;
                        if y1 < dh {
                            y_scaler.produce_u8_row(
                                y1,
                                &mut dy[y1 * dys..y1 * dys + dw],
                                use_avx2,
                                |sy, ring_row, h_table| {
                                    ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                    scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                                },
                            );
                        }
                        u_scaler.produce_u8_row(cy, out_u, use_avx2, |sy, ring_row, h_table| {
                            ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                            scale_h_u8_to_u16_scalar(tmp_u, ring_row, h_table);
                        });
                        v_scaler.produce_u8_row(cy, out_v, use_avx2, |sy, ring_row, h_table| {
                            ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                            scale_h_u8_to_u16_scalar(tmp_v, ring_row, h_table);
                        });
                        Self::yuv420p_to_nv12_uv_row(
                            use_avx2,
                            out_u,
                            out_v,
                            &mut duv[cy * duvs..cy * duvs + d_cw * 2],
                        );
                    }
                }
                PixelFormat::Yuv420p => {
                    let dys = dst.stride(0);
                    let us = dst.stride(1);
                    let vs = dst.stride(2);
                    let planes = dst.planes_mut_split();
                    let (dy_slice, rest) = planes.split_at_mut(1);
                    let (du, dv) = rest.split_at_mut(1);
                    let dy = &mut dy_slice[0];
                    for cy in 0..d_ch {
                        let y0 = cy * 2;
                        y_scaler.produce_u8_row(
                            y0,
                            &mut dy[y0 * dys..y0 * dys + dw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                            },
                        );
                        let y1 = y0 + 1;
                        if y1 < dh {
                            y_scaler.produce_u8_row(
                                y1,
                                &mut dy[y1 * dys..y1 * dys + dw],
                                use_avx2,
                                |sy, ring_row, h_table| {
                                    ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                    scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                                },
                            );
                        }
                        u_scaler.produce_u8_row(
                            cy,
                            &mut du[0][cy * us..cy * us + d_cw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_u, ring_row, h_table);
                            },
                        );
                        v_scaler.produce_u8_row(
                            cy,
                            &mut dv[0][cy * vs..cy * vs + d_cw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_v, ring_row, h_table);
                            },
                        );
                    }
                }
                PixelFormat::Yuv444p => {
                    let dys = dst.stride(0);
                    let us = dst.stride(1);
                    let vs = dst.stride(2);
                    let planes = dst.planes_mut_split();
                    let (dy_slice, rest) = planes.split_at_mut(1);
                    let (du, dv) = rest.split_at_mut(1);
                    let dy = &mut dy_slice[0];
                    for y in 0..dh {
                        y_scaler.produce_u8_row(
                            y,
                            &mut dy[y * dys..y * dys + dw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                            },
                        );
                        u_scaler.produce_u8_row(
                            y,
                            &mut du[0][y * us..y * us + dw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_u, ring_row, h_table);
                            },
                        );
                        v_scaler.produce_u8_row(
                            y,
                            &mut dv[0][y * vs..y * vs + dw],
                            use_avx2,
                            |sy, ring_row, h_table| {
                                ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                                scale_h_u8_to_u16_scalar(tmp_v, ring_row, h_table);
                            },
                        );
                    }
                }
                PixelFormat::Yuyv => {
                    let ds = dst.stride(0);
                    let dp = dst.plane_mut(0);
                    let out_y = &mut self.tmp_out_u1[..dw];
                    let out_u = &mut self.tmp_out_u0[..d_cw];
                    let out_v = &mut self.tmp_out_v0[..d_cw];
                    for y in 0..dh {
                        y_scaler.produce_u8_row(y, out_y, use_avx2, |sy, ring_row, h_table| {
                            ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                            scale_h_u8_to_u16_scalar(tmp_y, ring_row, h_table);
                        });
                        u_scaler.produce_u8_row(y, out_u, use_avx2, |sy, ring_row, h_table| {
                            ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                            scale_h_u8_to_u16_scalar(tmp_u, ring_row, h_table);
                        });
                        v_scaler.produce_u8_row(y, out_v, use_avx2, |sy, ring_row, h_table| {
                            ensure_rgb(sy, &mut cached_rgb_sy, tmp_y, tmp_u, tmp_v);
                            scale_h_u8_to_u16_scalar(tmp_v, ring_row, h_table);
                        });
                        let drow = &mut dp[y * ds..y * ds + dw * 2];
                        for cx in 0..d_cw {
                            drow[cx * 4] = out_y[cx * 2];
                            drow[cx * 4 + 1] = out_u[cx];
                            drow[cx * 4 + 2] = out_y[cx * 2 + 1];
                            drow[cx * 4 + 3] = out_v[cx];
                        }
                    }
                }
                _ => unreachable!(),
            }
            return;
        }

        if !sf.is_rgb() && df.is_rgb() {
            let is_bgra = df == PixelFormat::Bgra;
            let ds = dst.stride(0);
            let dp = dst.plane_mut(0);
            let out_y = &mut self.tmp_y[..dw];
            let out_u = &mut self.tmp_out_u0[..dw];
            let out_v = &mut self.tmp_out_v0[..dw];
            let src_y_tmp = &mut self.tmp_u_b[..sw];
            let src_cw = sw.div_ceil(2);
            let src_u_tmp = &mut self.tmp_u_half0[..src_cw];
            let src_v_tmp = &mut self.tmp_v_half0[..src_cw];

            for y in 0..dh {
                y_scaler.produce_u8_row(y, out_y, use_avx2, |sy, ring_row, h_table| {
                    let srow = extract_y_row(src, sy, src_y_tmp);
                    scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                });
                u_scaler.produce_u8_row(y, out_u, use_avx2, |sy, ring_row, h_table| {
                    let srow = extract_u_plane_row(src, sy, src_u_tmp);
                    scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                });
                v_scaler.produce_u8_row(y, out_v, use_avx2, |sy, ring_row, h_table| {
                    let srow = extract_v_plane_row(src, sy, src_v_tmp);
                    scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                });
                let drow = &mut dp[y * ds..y * ds + dw * 4];
                Self::yuv444_row_to_rgb(is_bgra, use_avx2, out_y, out_u, out_v, drow);
            }
            return;
        }

        // YUV -> YUV scaled.
        let src_y_tmp = &mut self.tmp_y[..sw];
        let src_cw = sw.div_ceil(2);
        let src_u_tmp = &mut self.tmp_u_half0[..src_cw];
        let src_v_tmp = &mut self.tmp_v_half0[..src_cw];
        let d_cw = dw.div_ceil(2);
        let d_ch = dh.div_ceil(2);

        if df == PixelFormat::Yuyv {
            let ds = dst.stride(0);
            let dp = dst.plane_mut(0);
            let out_y = &mut self.tmp_out_u1[..dw];
            for y in 0..dh {
                y_scaler.produce_u8_row(y, out_y, use_avx2, |sy, ring_row, h_table| {
                    let srow = extract_y_row(src, sy, src_y_tmp);
                    scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                });
                let drow = &mut dp[y * ds..y * ds + dw * 2];
                for x in 0..dw {
                    drow[x * 2] = out_y[x];
                }
            }
        } else {
            for y in 0..dh {
                let drow = dst_y_row_mut(dst, y, dw);
                y_scaler.produce_u8_row(y, drow, use_avx2, |sy, ring_row, h_table| {
                    let srow = extract_y_row(src, sy, src_y_tmp);
                    scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                });
            }
        }

        match df {
            PixelFormat::Nv12 => {
                let dst_uvs = dst.stride(1);
                let dst_uv = dst.plane_mut(1);
                let out_u = &mut self.tmp_out_u0[..d_cw];
                let out_v = &mut self.tmp_out_v0[..d_cw];
                for cy in 0..d_ch {
                    u_scaler.produce_u8_row(cy, out_u, use_avx2, |sy, ring_row, h_table| {
                        let srow = extract_u_plane_row(src, sy, src_u_tmp);
                        scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                    });
                    v_scaler.produce_u8_row(cy, out_v, use_avx2, |sy, ring_row, h_table| {
                        let srow = extract_v_plane_row(src, sy, src_v_tmp);
                        scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                    });
                    Self::yuv420p_to_nv12_uv_row(
                        use_avx2,
                        out_u,
                        out_v,
                        &mut dst_uv[cy * dst_uvs..cy * dst_uvs + d_cw * 2],
                    );
                }
            }
            PixelFormat::Yuv420p => {
                let us = dst.stride(1);
                let vs = dst.stride(2);
                let planes = dst.planes_mut_split();
                let (_, rest) = planes.split_at_mut(1);
                let (du, dv) = rest.split_at_mut(1);
                for cy in 0..d_ch {
                    u_scaler.produce_u8_row(
                        cy,
                        &mut du[0][cy * us..cy * us + d_cw],
                        use_avx2,
                        |sy, ring_row, h_table| {
                            let srow = extract_u_plane_row(src, sy, src_u_tmp);
                            scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                        },
                    );
                    v_scaler.produce_u8_row(
                        cy,
                        &mut dv[0][cy * vs..cy * vs + d_cw],
                        use_avx2,
                        |sy, ring_row, h_table| {
                            let srow = extract_v_plane_row(src, sy, src_v_tmp);
                            scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                        },
                    );
                }
            }
            PixelFormat::Yuv444p => {
                let us = dst.stride(1);
                let vs = dst.stride(2);
                let planes = dst.planes_mut_split();
                let (_, rest) = planes.split_at_mut(1);
                let (du, dv) = rest.split_at_mut(1);
                for y in 0..dh {
                    u_scaler.produce_u8_row(
                        y,
                        &mut du[0][y * us..y * us + dw],
                        use_avx2,
                        |sy, ring_row, h_table| {
                            let srow = extract_u_plane_row(src, sy, src_u_tmp);
                            scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                        },
                    );
                    v_scaler.produce_u8_row(
                        y,
                        &mut dv[0][y * vs..y * vs + dw],
                        use_avx2,
                        |sy, ring_row, h_table| {
                            let srow = extract_v_plane_row(src, sy, src_v_tmp);
                            scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                        },
                    );
                }
            }
            PixelFormat::Yuyv => {
                let ds = dst.stride(0);
                let dp = dst.plane_mut(0);
                let out_u = &mut self.tmp_out_u0[..d_cw];
                let out_v = &mut self.tmp_out_v0[..d_cw];
                for y in 0..dh {
                    u_scaler.produce_u8_row(y, out_u, use_avx2, |sy, ring_row, h_table| {
                        let srow = extract_u_plane_row(src, sy, src_u_tmp);
                        scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                    });
                    v_scaler.produce_u8_row(y, out_v, use_avx2, |sy, ring_row, h_table| {
                        let srow = extract_v_plane_row(src, sy, src_v_tmp);
                        scale_h_u8_to_u16_scalar(srow, ring_row, h_table);
                    });
                    let drow = &mut dp[y * ds..y * ds + dw * 2];
                    for cx in 0..d_cw {
                        drow[cx * 4 + 1] = out_u[cx];
                        drow[cx * 4 + 3] = out_v[cx];
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

impl VideoScaler for CpuScaler {
    fn scale(&mut self, src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>) -> Result<()> {
        self.prepare(src.desc(), dst.desc())?;
        if src.width() == dst.width() && src.height() == dst.height() {
            self.scale_same_size(src, dst);
        } else {
            self.scale_resized(src, dst);
        }
        Ok(())
    }
}

fn chroma_dims_and_sub(fmt: PixelFormat, w: usize, h: usize) -> (usize, usize, usize, usize) {
    match fmt {
        PixelFormat::Nv12 | PixelFormat::Yuv420p => (w.div_ceil(2), h.div_ceil(2), 2, 2),
        PixelFormat::Yuyv => (w / 2, h, 2, 1),
        PixelFormat::Yuv444p | PixelFormat::Bgra | PixelFormat::Rgba => (w, h, 1, 1),
    }
}

fn copy_plane_rows(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    row_bytes: usize,
    rows: usize,
) {
    if src_stride == row_bytes && dst_stride == row_bytes {
        let len = row_bytes * rows;
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }
    for y in 0..rows {
        let s = &src[y * src_stride..y * src_stride + row_bytes];
        let d = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        d.copy_from_slice(s);
    }
}

fn copy_frame(src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>) {
    let (layouts, count) = src
        .format()
        .plane_layouts(src.width(), src.height())
        .expect("validated frame");
    for (i, layout) in layouts.iter().enumerate().take(count) {
        let ds = dst.stride(i);
        copy_plane_rows(
            src.plane(i),
            src.stride(i),
            dst.plane_mut(i),
            ds,
            layout.width_bytes,
            layout.height,
        );
    }
}

fn copy_y_plane(src: &CpuFrameRef<'_>, dst: &mut CpuFrameMut<'_>, tmp_y: &mut [u8]) {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let buf = &mut tmp_y[..w];
    if dst.format() == PixelFormat::Yuyv {
        let ds = dst.stride(0);
        let dp = dst.plane_mut(0);
        for y in 0..h {
            let srow = extract_y_row(src, y, buf);
            let drow = &mut dp[y * ds..y * ds + w * 2];
            for x in 0..w {
                drow[x * 2] = srow[x];
            }
        }
        return;
    }
    for y in 0..h {
        let srow = extract_y_row(src, y, buf);
        let drow = dst_y_row_mut(dst, y, w);
        drow.copy_from_slice(srow);
    }
}

fn dst_y_row_mut<'a>(dst: &'a mut CpuFrameMut<'_>, y: usize, w: usize) -> &'a mut [u8] {
    debug_assert_ne!(dst.format(), PixelFormat::Yuyv);
    let s = dst.stride(0);
    let p = dst.plane_mut(0);
    &mut p[y * s..y * s + w]
}

fn extract_y_row<'a>(src: &'a CpuFrameRef<'_>, y: usize, scratch: &'a mut [u8]) -> &'a [u8] {
    let w = src.width() as usize;
    match src.format() {
        PixelFormat::Yuyv => {
            let s = src.stride(0);
            let row = &src.plane(0)[y * s..y * s + w * 2];
            for x in 0..w {
                scratch[x] = row[x * 2];
            }
            &scratch[..w]
        }
        _ => {
            let s = src.stride(0);
            &src.plane(0)[y * s..y * s + w]
        }
    }
}

fn extract_u_plane_row<'a>(src: &'a CpuFrameRef<'_>, cy: usize, scratch: &'a mut [u8]) -> &'a [u8] {
    let w = src.width() as usize;
    match src.format() {
        PixelFormat::Yuv420p => {
            let cw = w.div_ceil(2);
            let s = src.stride(1);
            &src.plane(1)[cy * s..cy * s + cw]
        }
        PixelFormat::Yuv444p => {
            let s = src.stride(1);
            &src.plane(1)[cy * s..cy * s + w]
        }
        PixelFormat::Nv12 => {
            let cw = w.div_ceil(2);
            let s = src.stride(1);
            let row = &src.plane(1)[cy * s..cy * s + cw * 2];
            for cx in 0..cw {
                scratch[cx] = row[cx * 2];
            }
            &scratch[..cw]
        }
        PixelFormat::Yuyv => {
            let cw = w / 2;
            let s = src.stride(0);
            let row = &src.plane(0)[cy * s..cy * s + cw * 4];
            for cx in 0..cw {
                scratch[cx] = row[cx * 4 + 1];
            }
            &scratch[..cw]
        }
        _ => unreachable!(),
    }
}

fn extract_v_plane_row<'a>(src: &'a CpuFrameRef<'_>, cy: usize, scratch: &'a mut [u8]) -> &'a [u8] {
    let w = src.width() as usize;
    match src.format() {
        PixelFormat::Yuv420p => {
            let cw = w.div_ceil(2);
            let s = src.stride(2);
            &src.plane(2)[cy * s..cy * s + cw]
        }
        PixelFormat::Yuv444p => {
            let s = src.stride(2);
            &src.plane(2)[cy * s..cy * s + w]
        }
        PixelFormat::Nv12 => {
            let cw = w.div_ceil(2);
            let s = src.stride(1);
            let row = &src.plane(1)[cy * s..cy * s + cw * 2];
            for cx in 0..cw {
                scratch[cx] = row[cx * 2 + 1];
            }
            &scratch[..cw]
        }
        PixelFormat::Yuyv => {
            let cw = w / 2;
            let s = src.stride(0);
            let row = &src.plane(0)[cy * s..cy * s + cw * 4];
            for cx in 0..cw {
                scratch[cx] = row[cx * 4 + 3];
            }
            &scratch[..cw]
        }
        _ => unreachable!(),
    }
}

/// Returns the nearest and second-nearest 4:2:0 chroma rows for luma row `y` of `h`.
fn chroma_420_rows(y: usize, h: usize) -> (usize, usize) {
    let last = h.div_ceil(2) - 1;
    let near = (y / 2).min(last);
    let far = if y.is_multiple_of(2) {
        near.saturating_sub(1)
    } else {
        (near + 1).min(last)
    };
    (near, far)
}

/// Extracts full-width `U` and `V` rows for luma row `y` from any YUV source frame.
#[allow(clippy::too_many_arguments)]
fn extract_chroma_444_row(
    src: &CpuFrameRef<'_>,
    y: usize,
    out_u: &mut [u8],
    out_v: &mut [u8],
    u_half0: &mut [u8],
    u_half1: &mut [u8],
    v_half0: &mut [u8],
    v_half1: &mut [u8],
    u_tmp_b: &mut [u8],
    v_tmp_b: &mut [u8],
) {
    let w = src.width() as usize;
    let h = src.height() as usize;
    match src.format() {
        PixelFormat::Yuv444p => {
            let us = src.stride(1);
            let vs = src.stride(2);
            out_u[..w].copy_from_slice(&src.plane(1)[y * us..y * us + w]);
            out_v[..w].copy_from_slice(&src.plane(2)[y * vs..y * vs + w]);
        }
        PixelFormat::Yuyv => {
            let cw = w / 2;
            let s = src.stride(0);
            let row = &src.plane(0)[y * s..y * s + cw * 4];
            for cx in 0..cw {
                u_half0[cx] = row[cx * 4 + 1];
                v_half0[cx] = row[cx * 4 + 3];
            }
            upsample_chroma_2x_h(&u_half0[..cw], &mut out_u[..w]);
            upsample_chroma_2x_h(&v_half0[..cw], &mut out_v[..w]);
        }
        PixelFormat::Nv12 | PixelFormat::Yuv420p => {
            let (near_cy, far_cy) = chroma_420_rows(y, h);
            let u_near = extract_u_plane_row(src, near_cy, u_half0);
            let v_near = extract_v_plane_row(src, near_cy, v_half0);
            if near_cy == far_cy {
                upsample_chroma_2x_h(u_near, &mut out_u[..w]);
                upsample_chroma_2x_h(v_near, &mut out_v[..w]);
            } else {
                let u_far = extract_u_plane_row(src, far_cy, u_half1);
                let v_far = extract_v_plane_row(src, far_cy, v_half1);
                upsample_chroma_2x2_row(u_near, u_far, &mut out_u[..w]);
                upsample_chroma_2x2_row(v_near, v_far, &mut out_v[..w]);
            }
            let _ = (u_tmp_b, v_tmp_b);
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_same_size_yuv_chroma(
    src: &CpuFrameRef<'_>,
    dst: &mut CpuFrameMut<'_>,
    out_u: &mut [u8],
    out_v: &mut [u8],
    tmp_u_b: &mut [u8],
    tmp_v_b: &mut [u8],
    u_half0: &mut [u8],
    u_half1: &mut [u8],
    v_half0: &mut [u8],
    v_half1: &mut [u8],
    row_u0: &mut [u8],
    row_v0: &mut [u8],
) {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let ch = h.div_ceil(2);
    let cw = w.div_ceil(2);

    match dst.format() {
        PixelFormat::Yuv444p => {
            let us = dst.stride(1);
            let vs = dst.stride(2);
            let planes = dst.planes_mut_split();
            let (_, rest) = planes.split_at_mut(1);
            let (du, dv) = rest.split_at_mut(1);
            for y in 0..h {
                extract_chroma_444_row(
                    src,
                    y,
                    &mut du[0][y * us..y * us + w],
                    &mut dv[0][y * vs..y * vs + w],
                    u_half0,
                    u_half1,
                    v_half0,
                    v_half1,
                    tmp_u_b,
                    tmp_v_b,
                );
            }
        }
        PixelFormat::Yuyv => {
            let ds = dst.stride(0);
            let dp = dst.plane_mut(0);
            let d_cw = w / 2;
            for y in 0..h {
                if src.format() == PixelFormat::Yuv444p {
                    extract_chroma_444_row(
                        src, y, out_u, out_v, u_half0, u_half1, v_half0, v_half1, tmp_u_b, tmp_v_b,
                    );
                    for cx in 0..d_cw {
                        let x0 = cx * 2;
                        out_u[cx] =
                            ((u16::from(out_u[x0]) + u16::from(out_u[x0 + 1]) + 1) >> 1) as u8;
                        out_v[cx] =
                            ((u16::from(out_v[x0]) + u16::from(out_v[x0 + 1]) + 1) >> 1) as u8;
                    }
                } else {
                    // 4:2:0 and 4:2:2 share a chroma width, so only interpolate vertically: a
                    // round trip through full width would blur chroma horizontally.
                    let (near_cy, far_cy) = chroma_420_rows(y, h);
                    upsample_chroma_2x_v(
                        extract_u_plane_row(src, near_cy, u_half0),
                        extract_u_plane_row(src, far_cy, u_half1),
                        &mut out_u[..d_cw],
                    );
                    upsample_chroma_2x_v(
                        extract_v_plane_row(src, near_cy, v_half0),
                        extract_v_plane_row(src, far_cy, v_half1),
                        &mut out_v[..d_cw],
                    );
                }
                let drow = &mut dp[y * ds..y * ds + w * 2];
                let sy = extract_y_row(src, y, tmp_u_b);
                for cx in 0..d_cw {
                    let x0 = cx * 2;
                    drow[cx * 4] = sy[x0];
                    drow[cx * 4 + 1] = out_u[cx];
                    drow[cx * 4 + 2] = sy[x0 + 1];
                    drow[cx * 4 + 3] = out_v[cx];
                }
            }
        }
        PixelFormat::Nv12 => {
            let duvs = dst.stride(1);
            let duv = dst.plane_mut(1);
            for cy in 0..ch {
                let y0 = cy * 2;
                let y1 = (y0 + 1).min(h - 1);
                extract_chroma_444_row(
                    src,
                    y0,
                    &mut row_u0[..w],
                    &mut row_v0[..w],
                    u_half0,
                    u_half1,
                    v_half0,
                    v_half1,
                    tmp_u_b,
                    tmp_v_b,
                );
                extract_chroma_444_row(
                    src, y1, out_u, out_v, u_half0, u_half1, v_half0, v_half1, tmp_u_b, tmp_v_b,
                );
                yuv444p_to_nv12_uv_row_scalar(
                    &row_u0[..w],
                    &out_u[..w],
                    &row_v0[..w],
                    &out_v[..w],
                    &mut duv[cy * duvs..cy * duvs + cw * 2],
                    w,
                );
            }
        }
        PixelFormat::Yuv420p => {
            let us = dst.stride(1);
            let vs = dst.stride(2);
            let planes = dst.planes_mut_split();
            let (_, rest) = planes.split_at_mut(1);
            let (du, dv) = rest.split_at_mut(1);
            for cy in 0..ch {
                let y0 = cy * 2;
                let y1 = (y0 + 1).min(h - 1);
                if src.format() == PixelFormat::Yuyv {
                    let s0 = &src.plane(0)[y0 * src.stride(0)..y0 * src.stride(0) + cw * 4];
                    let s1 = &src.plane(0)[y1 * src.stride(0)..y1 * src.stride(0) + cw * 4];
                    for cx in 0..cw {
                        du[0][cy * us + cx] =
                            ((u16::from(s0[cx * 4 + 1]) + u16::from(s1[cx * 4 + 1]) + 1) >> 1)
                                as u8;
                        dv[0][cy * vs + cx] =
                            ((u16::from(s0[cx * 4 + 3]) + u16::from(s1[cx * 4 + 3]) + 1) >> 1)
                                as u8;
                    }
                } else {
                    extract_chroma_444_row(
                        src,
                        y0,
                        &mut row_u0[..w],
                        &mut row_v0[..w],
                        u_half0,
                        u_half1,
                        v_half0,
                        v_half1,
                        tmp_u_b,
                        tmp_v_b,
                    );
                    extract_chroma_444_row(
                        src, y1, out_u, out_v, u_half0, u_half1, v_half0, v_half1, tmp_u_b, tmp_v_b,
                    );
                    yuv444p_to_yuv420p_uv_row_scalar(
                        &row_u0[..w],
                        &out_u[..w],
                        &row_v0[..w],
                        &out_v[..w],
                        &mut du[0][cy * us..cy * us + cw],
                        &mut dv[0][cy * vs..cy * vs + cw],
                        w,
                    );
                }
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::frame::CpuFrame;

    fn make_pattern_rgba(w: u32, h: u32, is_bgra: bool) -> CpuFrame {
        let fmt = if is_bgra {
            PixelFormat::Bgra
        } else {
            PixelFormat::Rgba
        };
        let mut frame = CpuFrame::new(w, h, fmt).unwrap();
        let stride = frame.stride(0);
        let buf = frame.plane_mut(0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = ((x * 7 + y * 3) % 256) as u8;
                let g = ((x * 3 + y * 11 + 40) % 256) as u8;
                let b = ((x * 13 + y * 5 + 90) % 256) as u8;
                let a = ((x + y) % 256) as u8;
                let p = y * stride + x * 4;
                if is_bgra {
                    buf[p] = b;
                    buf[p + 1] = g;
                    buf[p + 2] = r;
                } else {
                    buf[p] = r;
                    buf[p + 1] = g;
                    buf[p + 2] = b;
                }
                buf[p + 3] = a;
            }
        }
        frame
    }

    #[test]
    fn frame_validation_rejects_invalid_inputs() {
        assert!(matches!(
            CpuFrame::new(0, 16, PixelFormat::Nv12),
            Err(Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            CpuFrame::new(20_000, 16, PixelFormat::Bgra),
            Err(Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            CpuFrame::new(15, 16, PixelFormat::Yuyv),
            Err(Error::InvalidDimensions { .. })
        ));
        let buf = vec![0u8; 10];
        assert!(matches!(
            CpuFrameRef::from_packed(16, 16, PixelFormat::Bgra, &buf, 16),
            Err(Error::InvalidStride { .. })
        ));
        assert!(matches!(
            CpuFrameRef::from_packed(16, 16, PixelFormat::Bgra, &buf, 64),
            Err(Error::BufferTooSmall { .. })
        ));
    }

    #[test]
    fn bt709_gray_and_corners() {
        for (r, g, b, ey, eu, ev) in [
            (0u8, 0, 0, 16u8, 128u8, 128u8),
            (128, 128, 128, 126, 128, 128),
            (255, 255, 255, 235, 128, 128),
            (255, 0, 0, 63, 102, 240),
            (0, 255, 0, 173, 42, 26),
            (0, 0, 255, 32, 240, 118),
        ] {
            let mut src = CpuFrame::new(16, 16, PixelFormat::Rgba).unwrap();
            for px in src.plane_mut(0).as_chunks_mut::<4>().0 {
                px.copy_from_slice(&[r, g, b, 255]);
            }
            let mut dst = CpuFrame::new(16, 16, PixelFormat::Nv12).unwrap();
            let mut scaler = CpuScaler::default();
            scaler.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();
            assert!(
                (i16::from(dst.plane(0)[0]) - i16::from(ey)).abs() <= 1,
                "Y mismatch"
            );
            assert!(
                (i16::from(dst.plane(1)[0]) - i16::from(eu)).abs() <= 1,
                "U mismatch"
            );
            assert!(
                (i16::from(dst.plane(1)[1]) - i16::from(ev)).abs() <= 1,
                "V mismatch"
            );
        }
    }

    #[test]
    fn avx2_matches_scalar_bit_for_bit() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for &(w, h) in &[(18u32, 7u32), (33, 15), (64, 32), (97, 37)] {
            let src_bgra = make_pattern_rgba(w, h, true);
            let mut scaler_avx2 = CpuScaler::default();
            let mut scaler_scalar = CpuScaler {
                use_avx2: false,
                ..CpuScaler::default()
            };

            for dst_fmt in [PixelFormat::Nv12, PixelFormat::Yuv444p, PixelFormat::Rgba] {
                let mut a = CpuFrame::new(w, h, dst_fmt).unwrap();
                let mut b = CpuFrame::new(w, h, dst_fmt).unwrap();
                scaler_avx2
                    .scale(&src_bgra.as_ref(), &mut a.as_mut())
                    .unwrap();
                scaler_scalar
                    .scale(&src_bgra.as_ref(), &mut b.as_mut())
                    .unwrap();
                for p in 0..a.plane_count() {
                    assert_eq!(
                        a.plane(p),
                        b.plane(p),
                        "mismatch for {dst_fmt:?} {w}x{h} p{p}"
                    );
                }
            }

            // NV12 -> BGRA and NV12 -> YUV420P
            let mut nv12 = CpuFrame::new(w, h, PixelFormat::Nv12).unwrap();
            scaler_scalar
                .scale(&src_bgra.as_ref(), &mut nv12.as_mut())
                .unwrap();
            for dst_fmt in [PixelFormat::Bgra, PixelFormat::Rgba, PixelFormat::Yuv420p] {
                let mut a = CpuFrame::new(w, h, dst_fmt).unwrap();
                let mut b = CpuFrame::new(w, h, dst_fmt).unwrap();
                scaler_avx2.scale(&nv12.as_ref(), &mut a.as_mut()).unwrap();
                scaler_scalar
                    .scale(&nv12.as_ref(), &mut b.as_mut())
                    .unwrap();
                for p in 0..a.plane_count() {
                    assert_eq!(
                        a.plane(p),
                        b.plane(p),
                        "mismatch for NV12->{dst_fmt:?} {w}x{h} p{p}"
                    );
                }
            }

            // Scaled downscale AVX2 == scalar
            let mut a = CpuFrame::new(19, 11, PixelFormat::Nv12).unwrap();
            let mut b = CpuFrame::new(19, 11, PixelFormat::Nv12).unwrap();
            scaler_avx2
                .scale(&src_bgra.as_ref(), &mut a.as_mut())
                .unwrap();
            scaler_scalar
                .scale(&src_bgra.as_ref(), &mut b.as_mut())
                .unwrap();
            for p in 0..a.plane_count() {
                assert_eq!(a.plane(p), b.plane(p), "scaled mismatch {w}x{h} p{p}");
            }
        }
    }

    #[test]
    fn padded_strides_preserve_trailing_padding() {
        let src = make_pattern_rgba(64, 32, true);
        let mut dst = CpuFrame::with_stride_alignment(64, 32, PixelFormat::Nv12, 128).unwrap();
        dst.plane_mut(0).fill(0xAA);
        dst.plane_mut(1).fill(0x55);

        let mut scaler = CpuScaler::default();
        scaler.scale(&src.as_ref(), &mut dst.as_mut()).unwrap();

        let ys = dst.stride(0);
        for y in 0..32 {
            assert!(
                dst.plane(0)[y * ys + 64..(y + 1) * ys]
                    .iter()
                    .all(|&b| b == 0xAA)
            );
        }
        let uvs = dst.stride(1);
        for cy in 0..16 {
            assert!(
                dst.plane(1)[cy * uvs + 64..(cy + 1) * uvs]
                    .iter()
                    .all(|&b| b == 0x55)
            );
        }
    }

    #[test]
    fn mid_stream_resize_and_reformat() {
        let mut scaler = CpuScaler::default();
        let src1 = make_pattern_rgba(64, 36, true);
        let mut dst1 = CpuFrame::new(32, 18, PixelFormat::Nv12).unwrap();
        scaler.scale(&src1.as_ref(), &mut dst1.as_mut()).unwrap();

        let src2 = make_pattern_rgba(80, 46, false);
        let mut dst2 = CpuFrame::new(40, 24, PixelFormat::Bgra).unwrap();
        scaler.scale(&src2.as_ref(), &mut dst2.as_mut()).unwrap();
    }

    /// Converts an NV12 frame whose `U` samples are `u` (row by row) at the same size.
    fn convert_nv12_u(w: u32, h: u32, u: &[u8], dst_fmt: PixelFormat) -> CpuFrame {
        let mut src = CpuFrame::new(w, h, PixelFormat::Nv12).unwrap();
        for (uv, &value) in src.plane_mut(1).as_chunks_mut::<2>().0.iter_mut().zip(u) {
            *uv = [value, 128];
        }
        let mut dst = CpuFrame::new(w, h, dst_fmt).unwrap();
        CpuScaler::default()
            .scale(&src.as_ref(), &mut dst.as_mut())
            .unwrap();
        dst
    }

    #[test]
    fn odd_sizes_interpolate_last_chroma_sample() {
        let u = [16, 16, 240];
        let expected = [16, 16, 16, 72, 184];
        // One chroma row takes the horizontal-only path; two take the 2x2 path.
        let one_row = convert_nv12_u(5, 1, &u, PixelFormat::Yuv444p);
        assert_eq!(one_row.plane(1), expected);
        let two_rows = convert_nv12_u(5, 3, &[u, u].concat(), PixelFormat::Yuv444p);
        for row in two_rows.plane(1).chunks(5) {
            assert_eq!(row, expected);
        }
        let column = convert_nv12_u(1, 5, &u, PixelFormat::Yuv444p);
        assert_eq!(column.plane(1), expected);

        let single = convert_nv12_u(1, 1, &[200], PixelFormat::Yuv444p);
        assert_eq!(single.plane(1), [200]);
    }

    #[test]
    fn nv12_to_yuyv_keeps_horizontal_chroma() {
        let u = [16, 16, 240, 240, 16, 240, 16, 16];
        let dst = convert_nv12_u(16, 4, &[u, u].concat(), PixelFormat::Yuyv);
        for row in dst.plane(0).chunks(32) {
            let row_u: Vec<u8> = row.iter().skip(1).step_by(4).copied().collect();
            assert_eq!(row_u, u);
        }
    }
}

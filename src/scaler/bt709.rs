//! Limited-range BT.709 fixed-point color conversion math and scalar kernels.
//!
//! All integer coefficients and rounding constants here define the exact contract
//! matched bit-for-bit by the x86_64 AVX2 kernels.

// RGB -> YUV (limited-range BT.709, 15-bit fixed point, SCALE = 32768).
pub(crate) const YR: i32 = 5983;
pub(crate) const YG: i32 = 20127;
pub(crate) const YB: i32 = 2032;

pub(crate) const UR: i32 = -3298;
pub(crate) const UG: i32 = -11094;
pub(crate) const UB: i32 = 14392;

pub(crate) const VR: i32 = 14392;
pub(crate) const VG: i32 = -13072;
pub(crate) const VB: i32 = -1320;

// YUV -> RGB (limited-range BT.709, 13-bit fixed point, SCALE = 8192).
pub(crate) const CY: i32 = 9539;
pub(crate) const CRV: i32 = 14686;
pub(crate) const CGU: i32 = -1747;
pub(crate) const CGV: i32 = -4366;
pub(crate) const CBU: i32 = 17305;

#[inline(always)]
fn load_rgb<const IS_BGRA: bool>(px: &[u8]) -> (i32, i32, i32) {
    if IS_BGRA {
        (i32::from(px[2]), i32::from(px[1]), i32::from(px[0]))
    } else {
        (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]))
    }
}

#[inline(always)]
fn rgb_to_y(r: i32, g: i32, b: i32) -> u8 {
    (((YR * r + YG * g + YB * b + 16_384) >> 15) + 16).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_to_u(r: i32, g: i32, b: i32) -> u8 {
    (((UR * r + UG * g + UB * b + 16_384) >> 15) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_to_v(r: i32, g: i32, b: i32) -> u8 {
    (((VR * r + VG * g + VB * b + 16_384) >> 15) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_sum4_to_u(r_sum: i32, g_sum: i32, b_sum: i32) -> u8 {
    (((UR * r_sum + UG * g_sum + UB * b_sum + 65_536) >> 17) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_sum4_to_v(r_sum: i32, g_sum: i32, b_sum: i32) -> u8 {
    (((VR * r_sum + VG * g_sum + VB * b_sum + 65_536) >> 17) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_sum2_to_u(r_sum: i32, g_sum: i32, b_sum: i32) -> u8 {
    (((UR * r_sum + UG * g_sum + UB * b_sum + 32_768) >> 16) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn rgb_sum2_to_v(r_sum: i32, g_sum: i32, b_sum: i32) -> u8 {
    (((VR * r_sum + VG * g_sum + VB * b_sum + 32_768) >> 16) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let yy = CY * (i32::from(y) - 16);
    let du = i32::from(u) - 128;
    let dv = i32::from(v) - 128;
    let r = ((yy + CRV * dv + 4096) >> 13).clamp(0, 255) as u8;
    let g = ((yy + CGU * du + CGV * dv + 4096) >> 13).clamp(0, 255) as u8;
    let b = ((yy + CBU * du + 4096) >> 13).clamp(0, 255) as u8;
    (r, g, b)
}

/// Converts one packed BGRA/RGBA row to planar Y, U, V (4:4:4) rows.
pub(crate) fn rgb_row_to_yuv444_scalar<const IS_BGRA: bool>(
    src_row: &[u8],
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
) {
    let width = dst_y.len();
    for x in 0..width {
        let (r, g, b) = load_rgb::<IS_BGRA>(&src_row[x * 4..x * 4 + 4]);
        dst_y[x] = rgb_to_y(r, g, b);
        dst_u[x] = rgb_to_u(r, g, b);
        dst_v[x] = rgb_to_v(r, g, b);
    }
}

/// Converts one pair of packed BGRA/RGBA rows to NV12 Y0, Y1, and interleaved UV rows.
pub(crate) fn rgb_row_pair_to_nv12_scalar<const IS_BGRA: bool>(
    src0: &[u8],
    src1: &[u8],
    dst_y0: &mut [u8],
    dst_y1: Option<&mut [u8]>,
    dst_uv: &mut [u8],
    width: usize,
) {
    let pairs = width / 2;
    for cx in 0..pairs {
        let x0 = cx * 2;
        let x1 = x0 + 1;
        let (r00, g00, b00) = load_rgb::<IS_BGRA>(&src0[x0 * 4..x0 * 4 + 4]);
        let (r01, g01, b01) = load_rgb::<IS_BGRA>(&src0[x1 * 4..x1 * 4 + 4]);
        let (r10, g10, b10) = load_rgb::<IS_BGRA>(&src1[x0 * 4..x0 * 4 + 4]);
        let (r11, g11, b11) = load_rgb::<IS_BGRA>(&src1[x1 * 4..x1 * 4 + 4]);
        dst_y0[x0] = rgb_to_y(r00, g00, b00);
        dst_y0[x1] = rgb_to_y(r01, g01, b01);
        let rs = r00 + r01 + r10 + r11;
        let gs = g00 + g01 + g10 + g11;
        let bs = b00 + b01 + b10 + b11;
        dst_uv[cx * 2] = rgb_sum4_to_u(rs, gs, bs);
        dst_uv[cx * 2 + 1] = rgb_sum4_to_v(rs, gs, bs);
    }
    if let Some(y1) = dst_y1 {
        for x in 0..(pairs * 2) {
            let (r, g, b) = load_rgb::<IS_BGRA>(&src1[x * 4..x * 4 + 4]);
            y1[x] = rgb_to_y(r, g, b);
        }
        if !width.is_multiple_of(2) {
            let x = width - 1;
            let (r1, g1, b1) = load_rgb::<IS_BGRA>(&src1[x * 4..x * 4 + 4]);
            y1[x] = rgb_to_y(r1, g1, b1);
        }
    }
    if !width.is_multiple_of(2) {
        let x = width - 1;
        let (r0, g0, b0) = load_rgb::<IS_BGRA>(&src0[x * 4..x * 4 + 4]);
        let (r1, g1, b1) = load_rgb::<IS_BGRA>(&src1[x * 4..x * 4 + 4]);
        dst_y0[x] = rgb_to_y(r0, g0, b0);
        let rs = (r0 + r1) * 2;
        let gs = (g0 + g1) * 2;
        let bs = (b0 + b1) * 2;
        let cx = pairs;
        dst_uv[cx * 2] = rgb_sum4_to_u(rs, gs, bs);
        dst_uv[cx * 2 + 1] = rgb_sum4_to_v(rs, gs, bs);
    }
}

/// Converts a full packed BGRA/RGBA frame to NV12 (scalar fallback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rgb_to_nv12_scalar<const IS_BGRA: bool>(
    src: &[u8],
    src_stride: usize,
    dst_y: &mut [u8],
    dst_y_stride: usize,
    dst_uv: &mut [u8],
    dst_uv_stride: usize,
    width: usize,
    height: usize,
) {
    let uv_height = height.div_ceil(2);
    let uv_width_bytes = width.div_ceil(2) * 2;
    for cy in 0..uv_height {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(height - 1);
        let s0 = &src[y0 * src_stride..y0 * src_stride + width * 4];
        let s1 = &src[y1 * src_stride..y1 * src_stride + width * 4];
        let uv_row = &mut dst_uv[cy * dst_uv_stride..cy * dst_uv_stride + uv_width_bytes];
        if y1 > y0 {
            let (head, tail) = dst_y[y0 * dst_y_stride..].split_at_mut(dst_y_stride);
            rgb_row_pair_to_nv12_scalar::<IS_BGRA>(
                s0,
                s1,
                &mut head[..width],
                Some(&mut tail[..width]),
                uv_row,
                width,
            );
        } else {
            let dy0 = &mut dst_y[y0 * dst_y_stride..y0 * dst_y_stride + width];
            rgb_row_pair_to_nv12_scalar::<IS_BGRA>(s0, s1, dy0, None, uv_row, width);
        }
    }
}

/// Converts a full packed BGRA/RGBA frame to planar YUV420P (scalar).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rgb_to_yuv420p_scalar<const IS_BGRA: bool>(
    src: &[u8],
    src_stride: usize,
    dst_y: &mut [u8],
    dst_y_stride: usize,
    dst_u: &mut [u8],
    dst_u_stride: usize,
    dst_v: &mut [u8],
    dst_v_stride: usize,
    width: usize,
    height: usize,
) {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    for cy in 0..ch {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(height - 1);
        let s0 = &src[y0 * src_stride..y0 * src_stride + width * 4];
        let s1 = &src[y1 * src_stride..y1 * src_stride + width * 4];
        let u_row = &mut dst_u[cy * dst_u_stride..cy * dst_u_stride + cw];
        let v_row = &mut dst_v[cy * dst_v_stride..cy * dst_v_stride + cw];
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(width - 1);
            let (r00, g00, b00) = load_rgb::<IS_BGRA>(&s0[x0 * 4..x0 * 4 + 4]);
            let (r01, g01, b01) = load_rgb::<IS_BGRA>(&s0[x1 * 4..x1 * 4 + 4]);
            let (r10, g10, b10) = load_rgb::<IS_BGRA>(&s1[x0 * 4..x0 * 4 + 4]);
            let (r11, g11, b11) = load_rgb::<IS_BGRA>(&s1[x1 * 4..x1 * 4 + 4]);
            dst_y[y0 * dst_y_stride + x0] = rgb_to_y(r00, g00, b00);
            if x1 > x0 {
                dst_y[y0 * dst_y_stride + x1] = rgb_to_y(r01, g01, b01);
            }
            if y1 > y0 {
                dst_y[y1 * dst_y_stride + x0] = rgb_to_y(r10, g10, b10);
                if x1 > x0 {
                    dst_y[y1 * dst_y_stride + x1] = rgb_to_y(r11, g11, b11);
                }
            }
            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            u_row[cx] = rgb_sum4_to_u(rs, gs, bs);
            v_row[cx] = rgb_sum4_to_v(rs, gs, bs);
        }
    }
}

/// Converts one packed BGRA/RGBA row to packed 4:2:2 YUYV (`Y0, U, Y1, V`).
pub(crate) fn rgb_row_to_yuyv_scalar<const IS_BGRA: bool>(src_row: &[u8], dst_yuyv: &mut [u8]) {
    let pairs = dst_yuyv.len() / 4;
    for cx in 0..pairs {
        let x0 = cx * 2;
        let x1 = x0 + 1;
        let (r0, g0, b0) = load_rgb::<IS_BGRA>(&src_row[x0 * 4..x0 * 4 + 4]);
        let (r1, g1, b1) = load_rgb::<IS_BGRA>(&src_row[x1 * 4..x1 * 4 + 4]);
        dst_yuyv[cx * 4] = rgb_to_y(r0, g0, b0);
        dst_yuyv[cx * 4 + 1] = rgb_sum2_to_u(r0 + r1, g0 + g1, b0 + b1);
        dst_yuyv[cx * 4 + 2] = rgb_to_y(r1, g1, b1);
        dst_yuyv[cx * 4 + 3] = rgb_sum2_to_v(r0 + r1, g0 + g1, b0 + b1);
    }
}

/// Converts planar Y, U, V (4:4:4) rows into one packed BGRA/RGBA row (`A = 255`).
pub(crate) fn yuv444_row_to_rgb_scalar<const IS_BGRA: bool>(
    src_y: &[u8],
    src_u: &[u8],
    src_v: &[u8],
    dst_rgb: &mut [u8],
) {
    let width = src_y.len();
    for x in 0..width {
        let (r, g, b) = yuv_to_rgb(src_y[x], src_u[x], src_v[x]);
        let px = &mut dst_rgb[x * 4..x * 4 + 4];
        if IS_BGRA {
            px[0] = b;
            px[1] = g;
            px[2] = r;
            px[3] = 255;
        } else {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
    }
}

/// Swaps red and blue channels across a packed BGRA/RGBA row, preserving green and alpha.
pub(crate) fn swap_rb_row_scalar(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

/// Converts one pair of YUYV rows into NV12 Y0, Y1 (optional on odd last row), and UV rows.
pub(crate) fn yuyv_row_pair_to_nv12_scalar(
    src0: &[u8],
    src1: &[u8],
    dst_y0: &mut [u8],
    dst_y1: Option<&mut [u8]>,
    dst_uv: &mut [u8],
    width: usize,
) {
    let pairs = width / 2;
    for cx in 0..pairs {
        let i = cx * 4;
        dst_y0[cx * 2] = src0[i];
        dst_y0[cx * 2 + 1] = src0[i + 2];
        dst_uv[cx * 2] = ((u16::from(src0[i + 1]) + u16::from(src1[i + 1]) + 1) >> 1) as u8;
        dst_uv[cx * 2 + 1] = ((u16::from(src0[i + 3]) + u16::from(src1[i + 3]) + 1) >> 1) as u8;
    }
    if let Some(y1) = dst_y1 {
        for cx in 0..pairs {
            let i = cx * 4;
            y1[cx * 2] = src1[i];
            y1[cx * 2 + 1] = src1[i + 2];
        }
    }
}

/// Converts a full YUYV frame to NV12 (scalar).
#[allow(clippy::too_many_arguments)]
pub(crate) fn yuyv_to_nv12_scalar(
    src: &[u8],
    src_stride: usize,
    dst_y: &mut [u8],
    dst_y_stride: usize,
    dst_uv: &mut [u8],
    dst_uv_stride: usize,
    width: usize,
    height: usize,
) {
    let uv_height = height.div_ceil(2);
    for cy in 0..uv_height {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(height - 1);
        let s0 = &src[y0 * src_stride..y0 * src_stride + width * 2];
        let s1 = &src[y1 * src_stride..y1 * src_stride + width * 2];
        let uv_row = &mut dst_uv[cy * dst_uv_stride..cy * dst_uv_stride + width];
        if y1 > y0 {
            let (head, tail) = dst_y[y0 * dst_y_stride..].split_at_mut(dst_y_stride);
            yuyv_row_pair_to_nv12_scalar(
                s0,
                s1,
                &mut head[..width],
                Some(&mut tail[..width]),
                uv_row,
                width,
            );
        } else {
            let dy0 = &mut dst_y[y0 * dst_y_stride..y0 * dst_y_stride + width];
            yuyv_row_pair_to_nv12_scalar(s0, s1, dy0, None, uv_row, width);
        }
    }
}

/// Interleaves planar `U` and `V` rows into an `NV12` `UV` row.
pub(crate) fn yuv420p_to_nv12_uv_row_scalar(u: &[u8], v: &[u8], uv: &mut [u8]) {
    for i in 0..u.len() {
        uv[i * 2] = u[i];
        uv[i * 2 + 1] = v[i];
    }
}

/// Deinterleaves an `NV12` `UV` row into planar `U` and `V` rows.
pub(crate) fn nv12_to_yuv420p_uv_row_scalar(uv: &[u8], u: &mut [u8], v: &mut [u8]) {
    for i in 0..u.len() {
        u[i] = uv[i * 2];
        v[i] = uv[i * 2 + 1];
    }
}

/// Downsamples a pair of 4:4:4 `U`/`V` rows into one interleaved 4:2:0 `UV` row (2x2 box average).
pub(crate) fn yuv444p_to_nv12_uv_row_scalar(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    dst_uv: &mut [u8],
    width: usize,
) {
    let cw = width.div_ceil(2);
    for cx in 0..cw {
        let x0 = cx * 2;
        let x1 = (x0 + 1).min(width - 1);
        let u_avg =
            (u16::from(u0[x0]) + u16::from(u0[x1]) + u16::from(u1[x0]) + u16::from(u1[x1]) + 2)
                >> 2;
        let v_avg =
            (u16::from(v0[x0]) + u16::from(v0[x1]) + u16::from(v1[x0]) + u16::from(v1[x1]) + 2)
                >> 2;
        dst_uv[cx * 2] = u_avg as u8;
        dst_uv[cx * 2 + 1] = v_avg as u8;
    }
}

/// Downsamples a pair of 4:4:4 `U`/`V` rows into planar 4:2:0 `U` and `V` rows (2x2 box average).
pub(crate) fn yuv444p_to_yuv420p_uv_row_scalar(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    width: usize,
) {
    let cw = width.div_ceil(2);
    for cx in 0..cw {
        let x0 = cx * 2;
        let x1 = (x0 + 1).min(width - 1);
        dst_u[cx] =
            ((u16::from(u0[x0]) + u16::from(u0[x1]) + u16::from(u1[x0]) + u16::from(u1[x1]) + 2)
                >> 2) as u8;
        dst_v[cx] =
            ((u16::from(v0[x0]) + u16::from(v0[x1]) + u16::from(v1[x0]) + u16::from(v1[x1]) + 2)
                >> 2) as u8;
    }
}

/// Upsamples a horizontally half-width chroma row to full width using centered `[3/4, 1/4]` weights.
pub(crate) fn upsample_chroma_2x_h(src_half: &[u8], dst_full: &mut [u8]) {
    let cw = src_half.len();
    let w = dst_full.len();
    if w == 0 || cw == 0 {
        return;
    }
    dst_full[0] = src_half[0];
    if w == 1 {
        return;
    }
    let last_c = cw - 1;
    let pairs = w / 2;
    for c in 0..pairs {
        let cur = u16::from(src_half[c]);
        let next = u16::from(src_half[(c + 1).min(last_c)]);
        if c > 0 {
            let prev = u16::from(src_half[c - 1]);
            dst_full[c * 2] = ((prev + cur * 3 + 2) >> 2) as u8;
        }
        dst_full[c * 2 + 1] = ((cur * 3 + next + 2) >> 2) as u8;
    }
    // The last column of an odd width is a left-hand sample like every other even column.
    if !w.is_multiple_of(2) {
        let prev = u16::from(src_half[last_c - 1]);
        let cur = u16::from(src_half[last_c]);
        dst_full[w - 1] = ((prev + cur * 3 + 2) >> 2) as u8;
    }
}

/// Upsamples a 2-row 4:2:0 chroma neighborhood directly to a full-width row with a single `>> 4`
/// rounding pass (centered `[3/4, 1/4]` weights both vertically and horizontally).
pub(crate) fn upsample_chroma_2x2_row(near: &[u8], far: &[u8], dst_full: &mut [u8]) {
    let cw = near.len();
    let w = dst_full.len();
    if w == 0 || cw == 0 {
        return;
    }
    let v = |c: usize| 3 * u16::from(near[c]) + u16::from(far[c]);
    dst_full[0] = ((v(0) + 2) >> 2) as u8;
    if w == 1 {
        return;
    }
    let last_c = cw - 1;
    let pairs = w / 2;
    for c in 0..pairs {
        let cur = v(c);
        let next = v((c + 1).min(last_c));
        if c > 0 {
            let prev = v(c - 1);
            dst_full[c * 2] = ((prev + 3 * cur + 8) >> 4) as u8;
        }
        dst_full[c * 2 + 1] = ((3 * cur + next + 8) >> 4) as u8;
    }
    // The last column of an odd width is a left-hand sample like every other even column.
    if !w.is_multiple_of(2) {
        dst_full[w - 1] = ((v(last_c - 1) + 3 * v(last_c) + 8) >> 4) as u8;
    }
}

/// Blends the nearest and second-nearest 4:2:0 chroma rows of a luma row with `[3/4, 1/4]` weights,
/// keeping the horizontal resolution.
pub(crate) fn upsample_chroma_2x_v(near: &[u8], far: &[u8], dst: &mut [u8]) {
    for ((&n, &f), out) in near.iter().zip(far).zip(dst.iter_mut()) {
        *out = ((3 * u16::from(n) + u16::from(f) + 2) >> 2) as u8;
    }
}

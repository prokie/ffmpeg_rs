//! x86_64 AVX2 SIMD kernels matching [`super::bt709`] and [`super::filter`] bit-for-bit.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::{
    __m128i, __m256i, _mm_and_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_or_si128,
    _mm_set1_epi16, _mm_storeu_si128, _mm_unpacklo_epi64, _mm256_add_epi16, _mm256_add_epi32,
    _mm256_avg_epu8, _mm256_castsi256_si128, _mm256_cvtepi16_epi32, _mm256_cvtepu8_epi16,
    _mm256_hadd_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mullo_epi32,
    _mm256_packus_epi16, _mm256_packus_epi32, _mm256_permute2x128_si256, _mm256_permute4x64_epi64,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_srai_epi32, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpacklo_epi8,
    _mm256_unpacklo_epi16,
};

use super::bt709::{
    CBU, CGU, CGV, CRV, CY, UB, UG, UR, VB, VG, VR, YB, YG, YR, nv12_to_yuv420p_uv_row_scalar,
    rgb_row_pair_to_nv12_scalar, rgb_row_to_yuv444_scalar, swap_rb_row_scalar,
    yuv420p_to_nv12_uv_row_scalar, yuv444_row_to_rgb_scalar, yuyv_row_pair_to_nv12_scalar,
};
use super::filter::FilterTable;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32_16_to_u8_16(lo: __m256i, hi: __m256i) -> __m128i {
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(lo, hi));
    let p8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p16, p16));
    _mm256_castsi256_si128(p8)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_i16_pair(c0: i32, c1: i32) -> __m256i {
    let packed = ((c0 as i16 as u16) as u32) | (((c1 as i16 as u16) as u32) << 16);
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    _mm256_set1_epi32(packed as i32)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rgb_rg_mask<const IS_BGRA: bool>() -> __m256i {
    // Maps each 4-byte pixel into `(R, 0, G, 0)` as two little-endian `i16` values.
    let (r, g) = if IS_BGRA { (2, 1) } else { (0, 1) };
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    _mm256_setr_epi8(
        r,
        -1,
        g,
        -1,
        r + 4,
        -1,
        g + 4,
        -1,
        r + 8,
        -1,
        g + 8,
        -1,
        r + 12,
        -1,
        g + 12,
        -1,
        r,
        -1,
        g,
        -1,
        r + 4,
        -1,
        g + 4,
        -1,
        r + 8,
        -1,
        g + 8,
        -1,
        r + 12,
        -1,
        g + 12,
        -1,
    )
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rgb_b_mask<const IS_BGRA: bool>() -> __m256i {
    // Maps each 4-byte pixel into `(B, 0, 0, 0)` as two little-endian `i16` values.
    let b = if IS_BGRA { 0 } else { 2 };
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    _mm256_setr_epi8(
        b,
        -1,
        -1,
        -1,
        b + 4,
        -1,
        -1,
        -1,
        b + 8,
        -1,
        -1,
        -1,
        b + 12,
        -1,
        -1,
        -1,
        b,
        -1,
        -1,
        -1,
        b + 4,
        -1,
        -1,
        -1,
        b + 8,
        -1,
        -1,
        -1,
        b + 12,
        -1,
        -1,
        -1,
    )
}

/// Converts one packed BGRA/RGBA row to planar Y, U, V (4:4:4) rows using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rgb_row_to_yuv444_avx2<const IS_BGRA: bool>(
    src_row: &[u8],
    dst_y: &mut [u8],
    dst_u: &mut [u8],
    dst_v: &mut [u8],
) {
    let width = dst_y.len();
    let simd_w = width & !15;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within the validated slice bounds `[x..x+16]`.
    unsafe {
        let rg_mask = rgb_rg_mask::<IS_BGRA>();
        let b_mask = rgb_b_mask::<IS_BGRA>();
        let c_yrg = pack_i16_pair(YR, YG);
        let c_yb = pack_i16_pair(YB, 0);
        let c_urg = pack_i16_pair(UR, UG);
        let c_ub = pack_i16_pair(UB, 0);
        let c_vrg = pack_i16_pair(VR, VG);
        let c_vb = pack_i16_pair(VB, 0);
        let round = _mm256_set1_epi32(16_384);
        let off_y = _mm256_set1_epi32(16);
        let off_uv = _mm256_set1_epi32(128);

        let mut x = 0usize;
        while x < simd_w {
            let p0 = _mm256_loadu_si256(src_row.as_ptr().add(x * 4).cast());
            let p1 = _mm256_loadu_si256(src_row.as_ptr().add(x * 4 + 32).cast());

            let rg0 = _mm256_shuffle_epi8(p0, rg_mask);
            let b0 = _mm256_shuffle_epi8(p0, b_mask);
            let rg1 = _mm256_shuffle_epi8(p1, rg_mask);
            let b1 = _mm256_shuffle_epi8(p1, b_mask);

            let y0 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg0, c_yrg), _mm256_madd_epi16(b0, c_yb)),
                    round,
                )),
                off_y,
            );
            let y1 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg1, c_yrg), _mm256_madd_epi16(b1, c_yb)),
                    round,
                )),
                off_y,
            );
            let u0 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg0, c_urg), _mm256_madd_epi16(b0, c_ub)),
                    round,
                )),
                off_uv,
            );
            let u1 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg1, c_urg), _mm256_madd_epi16(b1, c_ub)),
                    round,
                )),
                off_uv,
            );
            let v0 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg0, c_vrg), _mm256_madd_epi16(b0, c_vb)),
                    round,
                )),
                off_uv,
            );
            let v1 = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg1, c_vrg), _mm256_madd_epi16(b1, c_vb)),
                    round,
                )),
                off_uv,
            );

            _mm_storeu_si128(
                dst_y.as_mut_ptr().add(x).cast(),
                pack_i32_16_to_u8_16(y0, y1),
            );
            _mm_storeu_si128(
                dst_u.as_mut_ptr().add(x).cast(),
                pack_i32_16_to_u8_16(u0, u1),
            );
            _mm_storeu_si128(
                dst_v.as_mut_ptr().add(x).cast(),
                pack_i32_16_to_u8_16(v0, v1),
            );
            x += 16;
        }
    }
    if simd_w < width {
        rgb_row_to_yuv444_scalar::<IS_BGRA>(
            &src_row[simd_w * 4..],
            &mut dst_y[simd_w..],
            &mut dst_u[simd_w..],
            &mut dst_v[simd_w..],
        );
    }
}

/// Converts a pair of packed BGRA/RGBA rows to NV12 `Y0`, `Y1` (optional), and `UV` rows using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rgb_row_pair_to_nv12_avx2<const IS_BGRA: bool>(
    src0: &[u8],
    src1: &[u8],
    dst_y0: &mut [u8],
    mut dst_y1: Option<&mut [u8]>,
    dst_uv: &mut [u8],
    width: usize,
) {
    let simd_w = width & !15;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay strictly within the validated slice bounds.
    unsafe {
        let rg_mask = rgb_rg_mask::<IS_BGRA>();
        let b_mask = rgb_b_mask::<IS_BGRA>();
        let c_yrg = pack_i16_pair(YR, YG);
        let c_yb = pack_i16_pair(YB, 0);
        let c_urg = pack_i16_pair(UR, UG);
        let c_ub = pack_i16_pair(UB, 0);
        let c_vrg = pack_i16_pair(VR, VG);
        let c_vb = pack_i16_pair(VB, 0);
        let round_y = _mm256_set1_epi32(16_384);
        let round_uv = _mm256_set1_epi32(65_536);
        let off_y = _mm256_set1_epi32(16);
        let off_uv = _mm256_set1_epi32(128);
        let mask_even_u8 = _mm_set1_epi16(0x00FFu16 as i16);
        let mask_odd_u8 = _mm_set1_epi16(0xFF00u16 as i16);

        let mut x = 0usize;
        while x < simd_w {
            let p0a = _mm256_loadu_si256(src0.as_ptr().add(x * 4).cast());
            let p0b = _mm256_loadu_si256(src0.as_ptr().add(x * 4 + 32).cast());
            let p1a = _mm256_loadu_si256(src1.as_ptr().add(x * 4).cast());
            let p1b = _mm256_loadu_si256(src1.as_ptr().add(x * 4 + 32).cast());

            let rg0a = _mm256_shuffle_epi8(p0a, rg_mask);
            let b0a = _mm256_shuffle_epi8(p0a, b_mask);
            let rg0b = _mm256_shuffle_epi8(p0b, rg_mask);
            let b0b = _mm256_shuffle_epi8(p0b, b_mask);

            let rg1a = _mm256_shuffle_epi8(p1a, rg_mask);
            let b1a = _mm256_shuffle_epi8(p1a, b_mask);
            let rg1b = _mm256_shuffle_epi8(p1b, rg_mask);
            let b1b = _mm256_shuffle_epi8(p1b, b_mask);

            let y0a = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg0a, c_yrg), _mm256_madd_epi16(b0a, c_yb)),
                    round_y,
                )),
                off_y,
            );
            let y0b = _mm256_add_epi32(
                _mm256_srai_epi32::<15>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rg0b, c_yrg), _mm256_madd_epi16(b0b, c_yb)),
                    round_y,
                )),
                off_y,
            );
            _mm_storeu_si128(
                dst_y0.as_mut_ptr().add(x).cast(),
                pack_i32_16_to_u8_16(y0a, y0b),
            );

            if let Some(ref mut y1_slice) = dst_y1 {
                let y1a = _mm256_add_epi32(
                    _mm256_srai_epi32::<15>(_mm256_add_epi32(
                        _mm256_add_epi32(
                            _mm256_madd_epi16(rg1a, c_yrg),
                            _mm256_madd_epi16(b1a, c_yb),
                        ),
                        round_y,
                    )),
                    off_y,
                );
                let y1b = _mm256_add_epi32(
                    _mm256_srai_epi32::<15>(_mm256_add_epi32(
                        _mm256_add_epi32(
                            _mm256_madd_epi16(rg1b, c_yrg),
                            _mm256_madd_epi16(b1b, c_yb),
                        ),
                        round_y,
                    )),
                    off_y,
                );
                _mm_storeu_si128(
                    y1_slice.as_mut_ptr().add(x).cast(),
                    pack_i32_16_to_u8_16(y1a, y1b),
                );
            }

            // 2x2 sum for R, G, B (each pixel 2k and 2k+1 holds the identical 2x2 sum).
            let rg_va = _mm256_add_epi16(rg0a, rg1a);
            let rg_sa = _mm256_add_epi16(rg_va, _mm256_shuffle_epi32::<0xB1>(rg_va));
            let b_va = _mm256_add_epi16(b0a, b1a);
            let b_sa = _mm256_add_epi16(b_va, _mm256_shuffle_epi32::<0xB1>(b_va));

            let rg_vb = _mm256_add_epi16(rg0b, rg1b);
            let rg_sb = _mm256_add_epi16(rg_vb, _mm256_shuffle_epi32::<0xB1>(rg_vb));
            let b_vb = _mm256_add_epi16(b0b, b1b);
            let b_sb = _mm256_add_epi16(b_vb, _mm256_shuffle_epi32::<0xB1>(b_vb));

            let ua = _mm256_add_epi32(
                _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(rg_sa, c_urg),
                        _mm256_madd_epi16(b_sa, c_ub),
                    ),
                    round_uv,
                )),
                off_uv,
            );
            let ub = _mm256_add_epi32(
                _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(rg_sb, c_urg),
                        _mm256_madd_epi16(b_sb, c_ub),
                    ),
                    round_uv,
                )),
                off_uv,
            );
            let va = _mm256_add_epi32(
                _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(rg_sa, c_vrg),
                        _mm256_madd_epi16(b_sa, c_vb),
                    ),
                    round_uv,
                )),
                off_uv,
            );
            let vb = _mm256_add_epi32(
                _mm256_srai_epi32::<17>(_mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(rg_sb, c_vrg),
                        _mm256_madd_epi16(b_sb, c_vb),
                    ),
                    round_uv,
                )),
                off_uv,
            );

            let u_bytes = pack_i32_16_to_u8_16(ua, ub);
            let v_bytes = pack_i32_16_to_u8_16(va, vb);
            let uv_interleaved = _mm_or_si128(
                _mm_and_si128(u_bytes, mask_even_u8),
                _mm_and_si128(v_bytes, mask_odd_u8),
            );
            _mm_storeu_si128(dst_uv.as_mut_ptr().add(x).cast(), uv_interleaved);

            x += 16;
        }
    }
    if simd_w < width {
        let tail_y1 = dst_y1.map(|s| &mut s[simd_w..]);
        rgb_row_pair_to_nv12_scalar::<IS_BGRA>(
            &src0[simd_w * 4..],
            &src1[simd_w * 4..],
            &mut dst_y0[simd_w..],
            tail_y1,
            &mut dst_uv[simd_w..],
            width - simd_w,
        );
    }
}

/// Converts a full packed BGRA/RGBA frame to NV12 using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rgb_to_nv12_avx2<const IS_BGRA: bool>(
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
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
            unsafe {
                rgb_row_pair_to_nv12_avx2::<IS_BGRA>(
                    s0,
                    s1,
                    &mut head[..width],
                    Some(&mut tail[..width]),
                    uv_row,
                    width,
                );
            }
        } else {
            let dy0 = &mut dst_y[y0 * dst_y_stride..y0 * dst_y_stride + width];
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
            unsafe {
                rgb_row_pair_to_nv12_avx2::<IS_BGRA>(s0, s1, dy0, None, uv_row, width);
            }
        }
    }
}

/// Converts planar `Y`, `U`, `V` (4:4:4) rows to one packed BGRA/RGBA row (`A = 255`) using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn yuv444_row_to_rgb_avx2<const IS_BGRA: bool>(
    src_y: &[u8],
    src_u: &[u8],
    src_v: &[u8],
    dst_rgb: &mut [u8],
) {
    let width = src_y.len();
    let simd_w = width & !15;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within `[x..x+16]` / `[x*4..x*4+64]`.
    unsafe {
        let off_y = _mm256_set1_epi16(16);
        let off_uv = _mm256_set1_epi16(128);
        let c_y = _mm256_set1_epi32(CY);
        let c_rv = _mm256_set1_epi32(CRV);
        let c_gu = _mm256_set1_epi32(CGU);
        let c_gv = _mm256_set1_epi32(CGV);
        let c_bu = _mm256_set1_epi32(CBU);
        let round = _mm256_set1_epi32(4096);
        let alpha = _mm256_set1_epi16(-1); // 0xFF bytes across all lanes.

        let mut x = 0usize;
        while x < simd_w {
            let y16 = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(src_y.as_ptr().add(x).cast())),
                off_y,
            );
            let u16v = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(src_u.as_ptr().add(x).cast())),
                off_uv,
            );
            let v16v = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(src_v.as_ptr().add(x).cast())),
                off_uv,
            );

            let y_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(y16));
            let u_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(u16v));
            let v_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16v));

            let y_hi = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<
                0xEE,
            >(y16)));
            let u_hi = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<
                0xEE,
            >(u16v)));
            let v_hi = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<
                0xEE,
            >(v16v)));

            let yy_lo = _mm256_add_epi32(_mm256_mullo_epi32(y_lo, c_y), round);
            let yy_hi = _mm256_add_epi32(_mm256_mullo_epi32(y_hi, c_y), round);

            let r_lo =
                _mm256_srai_epi32::<13>(_mm256_add_epi32(yy_lo, _mm256_mullo_epi32(v_lo, c_rv)));
            let r_hi =
                _mm256_srai_epi32::<13>(_mm256_add_epi32(yy_hi, _mm256_mullo_epi32(v_hi, c_rv)));
            let g_lo = _mm256_srai_epi32::<13>(_mm256_add_epi32(
                _mm256_add_epi32(yy_lo, _mm256_mullo_epi32(u_lo, c_gu)),
                _mm256_mullo_epi32(v_lo, c_gv),
            ));
            let g_hi = _mm256_srai_epi32::<13>(_mm256_add_epi32(
                _mm256_add_epi32(yy_hi, _mm256_mullo_epi32(u_hi, c_gu)),
                _mm256_mullo_epi32(v_hi, c_gv),
            ));
            let b_lo =
                _mm256_srai_epi32::<13>(_mm256_add_epi32(yy_lo, _mm256_mullo_epi32(u_lo, c_bu)));
            let b_hi =
                _mm256_srai_epi32::<13>(_mm256_add_epi32(yy_hi, _mm256_mullo_epi32(u_hi, c_bu)));

            // Pack into u8 in linear order across low 128-bit lanes (16 bytes each),
            // duplicating into high 128-bit lane so unpacklo/hi work in 256-bit cleanly.
            let r_p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r_lo, r_hi));
            let g_p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(g_lo, g_hi));
            let b_p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(b_lo, b_hi));

            let r8 = _mm256_packus_epi16(r_p16, r_p16);
            let g8 = _mm256_packus_epi16(g_p16, g_p16);
            let b8 = _mm256_packus_epi16(b_p16, b_p16);

            // `packus_epi16(x, x)` stores bytes [0..8] in qword 0 and [8..16] in qword 2;
            // `unpacklo_epi8` consumes those exact low 64 bits of each 128-bit lane.
            let (ch0, ch2) = if IS_BGRA { (b8, r8) } else { (r8, b8) };
            let ch01 = _mm256_unpacklo_epi8(ch0, g8);
            let ch23 = _mm256_unpacklo_epi8(ch2, alpha);
            // ch01: lane0 has px 0..7 (16 bytes), lane1 has px 8..15 (16 bytes)
            // After unpacklo/hi_epi16:
            let lo_px = _mm256_unpacklo_epi16(ch01, ch23); // lane0: px 0..3, lane1: px 8..11
            let hi_px = _mm256_unpackhi_epi16(ch01, ch23); // lane0: px 4..7, lane1: px 12..15

            let out0 = _mm256_permute2x128_si256::<0x20>(lo_px, hi_px); // px 0..7
            let out1 = _mm256_permute2x128_si256::<0x31>(lo_px, hi_px); // px 8..15

            _mm256_storeu_si256(dst_rgb.as_mut_ptr().add(x * 4).cast(), out0);
            _mm256_storeu_si256(dst_rgb.as_mut_ptr().add(x * 4 + 32).cast(), out1);

            x += 16;
        }
    }
    if simd_w < width {
        yuv444_row_to_rgb_scalar::<IS_BGRA>(
            &src_y[simd_w..],
            &src_u[simd_w..],
            &src_v[simd_w..],
            &mut dst_rgb[simd_w * 4..],
        );
    }
}

/// Converts a pair of YUYV rows into NV12 `Y0`, `Y1` (optional), and `UV` rows using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn yuyv_row_pair_to_nv12_avx2(
    src0: &[u8],
    src1: &[u8],
    dst_y0: &mut [u8],
    mut dst_y1: Option<&mut [u8]>,
    dst_uv: &mut [u8],
    width: usize,
) {
    let simd_w = width & !31;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within `[x..x+32]` / `[x*2..x*2+64]`.
    unsafe {
        let y_mask = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14,
            -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let uv_mask = _mm256_setr_epi8(
            1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, 1, 3, 5, 7, 9, 11, 13, 15,
            -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let mut x = 0usize;
        while x < simd_w {
            let r0a = _mm256_loadu_si256(src0.as_ptr().add(x * 2).cast());
            let r0b = _mm256_loadu_si256(src0.as_ptr().add(x * 2 + 32).cast());
            let r1a = _mm256_loadu_si256(src1.as_ptr().add(x * 2).cast());
            let r1b = _mm256_loadu_si256(src1.as_ptr().add(x * 2 + 32).cast());

            let y0a = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r0a, y_mask));
            let y0b = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r0b, y_mask));
            let y0_all = _mm256_permute2x128_si256::<0x20>(y0a, y0b);
            _mm256_storeu_si256(dst_y0.as_mut_ptr().add(x).cast(), y0_all);

            if let Some(ref mut y1_slice) = dst_y1 {
                let y1a = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r1a, y_mask));
                let y1b = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r1b, y_mask));
                let y1_all = _mm256_permute2x128_si256::<0x20>(y1a, y1b);
                _mm256_storeu_si256(y1_slice.as_mut_ptr().add(x).cast(), y1_all);
            }

            let uv0a = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r0a, uv_mask));
            let uv0b = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r0b, uv_mask));
            let uv1a = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r1a, uv_mask));
            let uv1b = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(r1b, uv_mask));

            let uv0_all = _mm256_permute2x128_si256::<0x20>(uv0a, uv0b);
            let uv1_all = _mm256_permute2x128_si256::<0x20>(uv1a, uv1b);
            let uv_avg = _mm256_avg_epu8(uv0_all, uv1_all);
            _mm256_storeu_si256(dst_uv.as_mut_ptr().add(x).cast(), uv_avg);

            x += 32;
        }
    }
    if simd_w < width {
        let tail_y1 = dst_y1.map(|s| &mut s[simd_w..]);
        yuyv_row_pair_to_nv12_scalar(
            &src0[simd_w * 2..],
            &src1[simd_w * 2..],
            &mut dst_y0[simd_w..],
            tail_y1,
            &mut dst_uv[simd_w..],
            width - simd_w,
        );
    }
}

/// Converts a full YUYV frame to NV12 using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn yuyv_to_nv12_avx2(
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
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
            unsafe {
                yuyv_row_pair_to_nv12_avx2(
                    s0,
                    s1,
                    &mut head[..width],
                    Some(&mut tail[..width]),
                    uv_row,
                    width,
                );
            }
        } else {
            let dy0 = &mut dst_y[y0 * dst_y_stride..y0 * dst_y_stride + width];
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
            unsafe {
                yuyv_row_pair_to_nv12_avx2(s0, s1, dy0, None, uv_row, width);
            }
        }
    }
}

/// Interleaves planar `U` and `V` rows into an `NV12` `UV` row using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn yuv420p_to_nv12_uv_row_avx2(u: &[u8], v: &[u8], uv: &mut [u8]) {
    let len = u.len();
    let simd_len = len & !31;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within the validated slice bounds.
    unsafe {
        let mut i = 0usize;
        while i < simd_len {
            let uv0 = _mm256_loadu_si256(u.as_ptr().add(i).cast());
            let vv0 = _mm256_loadu_si256(v.as_ptr().add(i).cast());
            let lo = _mm256_unpacklo_epi8(uv0, vv0);
            let hi = _mm256_unpackhi_epi8(uv0, vv0);
            let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
            let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
            _mm256_storeu_si256(uv.as_mut_ptr().add(i * 2).cast(), out0);
            _mm256_storeu_si256(uv.as_mut_ptr().add(i * 2 + 32).cast(), out1);
            i += 32;
        }
    }
    if simd_len < len {
        yuv420p_to_nv12_uv_row_scalar(&u[simd_len..], &v[simd_len..], &mut uv[simd_len * 2..]);
    }
}

/// Deinterleaves an `NV12` `UV` row into planar `U` and `V` rows using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn nv12_to_yuv420p_uv_row_avx2(uv: &[u8], u: &mut [u8], v: &mut [u8]) {
    let len = u.len();
    let simd_len = len & !31;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within the validated slice bounds.
    unsafe {
        let u_mask = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14,
            -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let v_mask = _mm256_setr_epi8(
            1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, 1, 3, 5, 7, 9, 11, 13, 15,
            -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let mut i = 0usize;
        while i < simd_len {
            let a = _mm256_loadu_si256(uv.as_ptr().add(i * 2).cast());
            let b = _mm256_loadu_si256(uv.as_ptr().add(i * 2 + 32).cast());
            let ua = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(a, u_mask));
            let ub = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(b, u_mask));
            let va = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(a, v_mask));
            let vb = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(b, v_mask));
            _mm256_storeu_si256(
                u.as_mut_ptr().add(i).cast(),
                _mm256_permute2x128_si256::<0x20>(ua, ub),
            );
            _mm256_storeu_si256(
                v.as_mut_ptr().add(i).cast(),
                _mm256_permute2x128_si256::<0x20>(va, vb),
            );
            i += 32;
        }
    }
    if simd_len < len {
        nv12_to_yuv420p_uv_row_scalar(&uv[simd_len * 2..], &mut u[simd_len..], &mut v[simd_len..]);
    }
}

/// Swaps red and blue channels across a packed BGRA/RGBA row using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn swap_rb_row_avx2(src: &[u8], dst: &mut [u8]) {
    let bytes = src.len();
    let simd_bytes = bytes & !31;
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`, and all
    // pointer loads/stores stay within `[i..i+32]`.
    unsafe {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8,
            11, 14, 13, 12, 15,
        );
        let mut i = 0usize;
        while i < simd_bytes {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let s = _mm256_shuffle_epi8(v, mask);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), s);
            i += 32;
        }
    }
    if simd_bytes < bytes {
        swap_rb_row_scalar(&src[simd_bytes..], &mut dst[simd_bytes..]);
    }
}

/// A [`FilterTable`] laid out for AVX2, which filters 8 output samples at a time.
///
/// Every output sample gets the same number of weights, so that no branches are needed.
#[derive(Debug, Clone)]
pub(crate) struct HorizontalFilter {
    src_len: usize,
    dst_len: usize,
    /// Number of blocks of 8 source samples per output sample.
    blocks: usize,
    /// First source sample of each output sample, padded to groups of 8.
    starts: Vec<[u32; 8]>,
    /// Weights of 8 source samples of output sample `i`, then of output sample `i + 4`: `blocks`
    /// of these for each `i` in `0..4`, for each group of 8 output samples.
    weights: Vec<[i16; 16]>,
}

impl HorizontalFilter {
    /// Returns `None` if the source is too narrow for this layout.
    pub(crate) fn new(table: &FilterTable, src_len: usize) -> Option<Self> {
        let blocks = table.max_taps.div_ceil(8);
        let last_start = src_len.checked_sub(blocks * 8)?;
        let groups = table.dst_len.div_ceil(8);
        let mut starts = vec![[0; 8]; groups];
        let mut weights = vec![[0; 16]; groups * 4 * blocks];
        for (x, &tap) in table.taps.iter().enumerate() {
            let (group, lane) = (x / 8, x % 8);
            // Samples near the right edge begin earlier, with weights of 0, to stay in the row.
            let start = (tap.start as usize).min(last_start);
            let skipped = tap.start as usize - start;
            starts[group][lane] = start as u32;
            for (k, &weight) in table.weights_for(tap).iter().enumerate() {
                let k = k + skipped;
                let block = &mut weights[(group * 4 + lane % 4) * blocks + k / 8];
                block[lane / 4 * 8 + k % 8] = weight;
            }
        }
        Some(Self {
            src_len,
            dst_len: table.dst_len,
            blocks,
            starts,
            weights,
        })
    }

    /// Filters one row like [`super::filter::scale_h_u8_to_u16_scalar`].
    ///
    /// # Safety
    ///
    /// Caller must ensure the `avx2` target feature is supported at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn apply(&self, src: &[u8], dst: &mut [u16]) {
        assert!(src.len() >= self.src_len);
        assert_eq!(dst.len(), self.dst_len);
        // The number of blocks is known at compile time for ratios up to 7.
        // SAFETY: AVX2 is supported, and the lengths were checked.
        unsafe {
            match self.blocks {
                1 => self.apply_blocks::<1>(src, dst),
                2 => self.apply_blocks::<2>(src, dst),
                _ => self.apply_blocks::<0>(src, dst),
            }
        }
    }

    /// `BLOCKS` is `self.blocks`, or 0 for any number.
    ///
    /// # Safety
    ///
    /// Caller must ensure that AVX2 is supported, and that `src` has at least `self.src_len`
    /// samples.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_blocks<const BLOCKS: usize>(&self, src: &[u8], dst: &mut [u16]) {
        let blocks = if BLOCKS == 0 { self.blocks } else { BLOCKS };
        let groups = self
            .starts
            .iter()
            .zip(self.weights.chunks_exact(4 * blocks))
            .zip(dst.chunks_mut(8));
        for ((starts, weights), out) in groups {
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`. `new` limits
            // each start to `src_len - blocks * 8`, so blocks of 8 bytes are within `src`.
            let row = unsafe {
                let mut sums = [_mm256_setzero_si256(); 4];
                for (i, sum) in sums.iter_mut().enumerate() {
                    let low = src.as_ptr().add(starts[i] as usize);
                    let high = src.as_ptr().add(starts[i + 4] as usize);
                    for block in 0..blocks {
                        let samples = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(
                            _mm_loadl_epi64(low.add(block * 8).cast()),
                            _mm_loadl_epi64(high.add(block * 8).cast()),
                        ));
                        let w = _mm256_loadu_si256(weights[i * blocks + block].as_ptr().cast());
                        *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(samples, w));
                    }
                }
                // Adding neighbors twice leaves the sums of samples 0 to 3 in the low half, and
                // of 4 to 7 in the high one.
                let sums = _mm256_hadd_epi32(
                    _mm256_hadd_epi32(sums[0], sums[1]),
                    _mm256_hadd_epi32(sums[2], sums[3]),
                );
                let rounded =
                    _mm256_srai_epi32::<8>(_mm256_add_epi32(sums, _mm256_set1_epi32(128)));
                // The weights add up to `WEIGHT_ONE`, so results are at most 255 * 64.
                _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(
                    rounded, rounded,
                )))
            };
            if let Ok(out) = <&mut [u16; 8]>::try_from(&mut *out) {
                // SAFETY: `out` has 16 bytes.
                unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), row) };
            } else {
                let mut values = [0u16; 8];
                // SAFETY: `values` has 16 bytes.
                unsafe { _mm_storeu_si128(values.as_mut_ptr().cast(), row) };
                out.copy_from_slice(&values[..out.len()]);
            }
        }
    }
}

/// Vertically filters cached intermediate `u16` rows from a flat row-major buffer (with
/// `ring_stride` elements between rows) into a destination `u8` row using AVX2.
///
/// # Safety
///
/// Caller must ensure the `avx2` target feature is supported at runtime.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn scale_v_u16_to_u8_avx2(
    ring: &[u16],
    ring_stride: usize,
    ring_slots: &[usize],
    weights: &[i16],
    dst: &mut [u8],
) {
    let width = dst.len();
    if width == 0 {
        return;
    }
    let simd_w = width & !15;
    let n_taps = weights.len();
    assert!(ring_stride >= width);
    assert!(ring_slots.len() >= n_taps);
    let num_slots = ring.len() / ring_stride;
    assert!(ring_slots[..n_taps].iter().all(|&slot| slot < num_slots));
    let ring_ptr = ring.as_ptr();
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`. The assertions
    // above guarantee `slot < num_slots` for every tap in `0..n_taps` and
    // `x + 16 <= width <= ring_stride` for all SIMD loads/stores.
    unsafe {
        let round = _mm256_set1_epi32(1 << 19);
        let mut x = 0usize;
        while x < simd_w {
            let mut acc_lo = round;
            let mut acc_hi = round;
            let mut k = 0usize;
            while k + 1 < n_taps {
                let r0 = _mm256_loadu_si256(ring_ptr.add(ring_slots[k] * ring_stride + x).cast());
                let r1 =
                    _mm256_loadu_si256(ring_ptr.add(ring_slots[k + 1] * ring_stride + x).cast());
                let w_pair = pack_i16_pair(i32::from(weights[k]), i32::from(weights[k + 1]));
                let lo = _mm256_unpacklo_epi16(r0, r1);
                let hi = _mm256_unpackhi_epi16(r0, r1);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(lo, w_pair));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(hi, w_pair));
                k += 2;
            }
            if k < n_taps {
                let r0 = _mm256_loadu_si256(ring_ptr.add(ring_slots[k] * ring_stride + x).cast());
                let zero = _mm256_setzero_si256();
                let w_pair = pack_i16_pair(i32::from(weights[k]), 0);
                let lo = _mm256_unpacklo_epi16(r0, zero);
                let hi = _mm256_unpackhi_epi16(r0, zero);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(lo, w_pair));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(hi, w_pair));
            }
            let res_lo = _mm256_srai_epi32::<20>(acc_lo);
            let res_hi = _mm256_srai_epi32::<20>(acc_hi);
            // res_lo holds [s0..s3 | s8..s11], res_hi holds [s4..s7 | s12..s15];
            // in-lane packus_epi32 interleaves them directly back to linear order [0..15]!
            let p16 = _mm256_packus_epi32(res_lo, res_hi);
            let p8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p16, p16));
            _mm_storeu_si128(dst.as_mut_ptr().add(x).cast(), _mm256_castsi256_si128(p8));
            x += 16;
        }
    }
    if simd_w < width {
        let round = 1i32 << 19;
        for (x, out) in dst.iter_mut().enumerate().take(width).skip(simd_w) {
            let mut sum = 0i32;
            for (&slot, &w) in ring_slots.iter().zip(weights.iter()) {
                sum += i32::from(ring[slot * ring_stride + x]) * i32::from(w);
            }
            *out = ((sum + round) >> 20).clamp(0, 255) as u8;
        }
    }
}

//! Separable fixed-point resampling tables and streaming ring-buffer scalers.

/// Filtering algorithm used when resizing video frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScaleFilter {
    /// Bilinear tent filter with widened support when downscaling (matches `SWS_BILINEAR`).
    #[default]
    Bilinear,
    /// Fixed 2-tap bilinear filter regardless of downscale ratio (faster, but aliases when
    /// downscaling).
    ///
    /// The counterpart of `SWS_FAST_BILINEAR`, but not pixel-identical to it: samples stay centered
    /// as with [`Self::Bilinear`], whereas `libswscale` lets them drift to the right across the row
    /// (by 0.5 source pixels at 4:3 and over 5 at 4:1).
    FastBilinear,
}

/// Fixed-point weight precision (1.0 == `1 << 14`).
pub(crate) const WEIGHT_SHIFT: u32 = 14;
pub(crate) const WEIGHT_ONE: i32 = 1 << WEIGHT_SHIFT;

/// Describes the contiguous source indices and weight slice for one output sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FilterTap {
    pub(crate) start: u32,
    pub(crate) len: u16,
    pub(crate) offset: u32,
}

/// Precomputed 1D separable fixed-point resampling table.
#[derive(Debug, Clone)]
pub(crate) struct FilterTable {
    pub(crate) dst_len: usize,
    pub(crate) taps: Vec<FilterTap>,
    pub(crate) weights: Vec<i16>,
    pub(crate) max_taps: usize,
}

impl FilterTable {
    /// Builds a 1D tent filter table mapping `src_len` samples onto `dst_len` samples.
    ///
    /// `ratio` is the spatial step per destination sample in source-sample units
    /// (allowing subsampled chroma planes to remain phase-aligned with luma).
    pub(crate) fn new(src_len: usize, dst_len: usize, ratio: f64, filter: ScaleFilter) -> Self {
        let mut taps = Vec::with_capacity(dst_len);
        let mut weights = Vec::with_capacity(dst_len * 4);
        let mut max_taps = 0usize;

        let support = if filter == ScaleFilter::Bilinear && ratio > 1.0 {
            ratio
        } else {
            1.0
        };

        let src_max = src_len.saturating_sub(1);
        let mut accum: Vec<f64> = Vec::new();

        for d in 0..dst_len {
            let center = (d as f64 + 0.5) * ratio - 0.5;
            let raw_start = (center - support).floor() as isize;
            let raw_end = (center + support).ceil() as isize;

            let clamped_min = raw_start.max(0) as usize;
            let clamped_max = raw_end.max(0).min(src_max as isize) as usize;
            let start = clamped_min.min(src_max);
            let span = (clamped_max - start) + 1;

            accum.clear();
            accum.resize(span, 0.0);
            let mut sum = 0.0f64;

            for i in raw_start..=raw_end {
                let dist = (i as f64 - center).abs();
                let w = (1.0 - dist / support).max(0.0);
                if w > 0.0 {
                    let ci = i.clamp(0, src_max as isize) as usize;
                    accum[ci - start] += w;
                    sum += w;
                }
            }

            // Trim zero-weight edges.
            let mut first = 0usize;
            while first < span && accum[first] == 0.0 {
                first += 1;
            }
            let mut last = span;
            while last > first && accum[last - 1] == 0.0 {
                last -= 1;
            }

            let tap_start = start + first;
            let tap_slice = &accum[first..last];

            let offset = weights.len() as u32;
            let len = if tap_slice.is_empty() || sum == 0.0 {
                weights.push(WEIGHT_ONE as i16);
                1usize
            } else {
                let inv = (WEIGHT_ONE as f64) / sum;
                let mut qsum = 0i32;
                let mut best_idx = 0usize;
                let mut best_val = i32::MIN;
                for (k, &w) in tap_slice.iter().enumerate() {
                    let q = (w * inv).round() as i32;
                    weights.push(q as i16);
                    qsum += q;
                    if q > best_val {
                        best_val = q;
                        best_idx = k;
                    }
                }
                let diff = WEIGHT_ONE - qsum;
                let adjusted = i32::from(weights[offset as usize + best_idx]) + diff;
                weights[offset as usize + best_idx] = adjusted as i16;
                tap_slice.len()
            };

            max_taps = max_taps.max(len);
            taps.push(FilterTap {
                start: tap_start as u32,
                len: len as u16,
                offset,
            });
        }

        Self {
            dst_len,
            taps,
            weights,
            max_taps: max_taps.max(1),
        }
    }

    #[inline(always)]
    pub(crate) fn weights_for(&self, tap: FilterTap) -> &[i16] {
        let start = tap.offset as usize;
        &self.weights[start..start + tap.len as usize]
    }
}

/// Horizontally filters one `u8` row into intermediate `u16` values (`>> 8`, preserving 6 frac bits).
pub(crate) fn scale_h_u8_to_u16_scalar(src: &[u8], dst: &mut [u16], table: &FilterTable) {
    debug_assert_eq!(dst.len(), table.dst_len);
    if table.max_taps <= 2 {
        for (tap, out) in table.taps.iter().zip(dst.iter_mut()) {
            let s = tap.start as usize;
            let o = tap.offset as usize;
            let sum = if tap.len == 1 {
                i32::from(src[s]) * i32::from(table.weights[o])
            } else {
                i32::from(src[s]) * i32::from(table.weights[o])
                    + i32::from(src[s + 1]) * i32::from(table.weights[o + 1])
            };
            *out = (((sum + 128) >> 8).clamp(0, 16_384)) as u16;
        }
        return;
    }

    for (tap, out) in table.taps.iter().zip(dst.iter_mut()) {
        let s = tap.start as usize;
        let len = tap.len as usize;
        let o = tap.offset as usize;
        let mut sum = 0i32;
        for k in 0..len {
            sum += i32::from(src[s + k]) * i32::from(table.weights[o + k]);
        }
        *out = (((sum + 128) >> 8).clamp(0, 16_384)) as u16;
    }
}

/// Horizontally filters one packed 4-channel (`BGRA`/`RGBA`) row into interleaved `u16` values.
pub(crate) fn scale_h_rgba_to_u16_scalar(src: &[u8], dst: &mut [u16], table: &FilterTable) {
    debug_assert_eq!(dst.len(), table.dst_len * 4);
    for (x, tap) in table.taps.iter().enumerate() {
        let s = tap.start as usize;
        let len = tap.len as usize;
        let o = tap.offset as usize;
        let mut c0 = 0i32;
        let mut c1 = 0i32;
        let mut c2 = 0i32;
        let mut c3 = 0i32;
        for k in 0..len {
            let w = i32::from(table.weights[o + k]);
            let base = (s + k) * 4;
            c0 += i32::from(src[base]) * w;
            c1 += i32::from(src[base + 1]) * w;
            c2 += i32::from(src[base + 2]) * w;
            c3 += i32::from(src[base + 3]) * w;
        }
        let d = x * 4;
        dst[d] = (((c0 + 128) >> 8).clamp(0, 16_384)) as u16;
        dst[d + 1] = (((c1 + 128) >> 8).clamp(0, 16_384)) as u16;
        dst[d + 2] = (((c2 + 128) >> 8).clamp(0, 16_384)) as u16;
        dst[d + 3] = (((c3 + 128) >> 8).clamp(0, 16_384)) as u16;
    }
}

/// Vertically filters cached intermediate `u16` rows from a flat row-major buffer (with
/// `ring_stride` elements between rows) into a destination `u8` row.
pub(crate) fn scale_v_u16_to_u8_scalar(
    ring: &[u16],
    ring_stride: usize,
    ring_slots: &[usize],
    weights: &[i16],
    dst: &mut [u8],
) {
    let width = dst.len();
    let round = 1i32 << 19;
    match weights.len() {
        1 => {
            let r0 = &ring[ring_slots[0] * ring_stride..][..width];
            let w0 = i32::from(weights[0]);
            for x in 0..width {
                let sum = i32::from(r0[x]) * w0;
                dst[x] = ((sum + round) >> 20).clamp(0, 255) as u8;
            }
        }
        2 => {
            let r0 = &ring[ring_slots[0] * ring_stride..][..width];
            let r1 = &ring[ring_slots[1] * ring_stride..][..width];
            let w0 = i32::from(weights[0]);
            let w1 = i32::from(weights[1]);
            for x in 0..width {
                let sum = i32::from(r0[x]) * w0 + i32::from(r1[x]) * w1;
                dst[x] = ((sum + round) >> 20).clamp(0, 255) as u8;
            }
        }
        n => {
            for (x, out) in dst.iter_mut().enumerate().take(width) {
                let mut sum = 0i32;
                for k in 0..n {
                    sum += i32::from(ring[ring_slots[k] * ring_stride + x]) * i32::from(weights[k]);
                }
                *out = ((sum + round) >> 20).clamp(0, 255) as u8;
            }
        }
    }
}

/// Vertically filters cached packed 4-channel `u16` rows from a flat row-major buffer (with
/// `ring_stride` elements between rows) into `BGRA`/`RGBA`, optionally swapping R and B.
pub(crate) fn scale_v_u16_to_rgba_scalar(
    ring: &[u16],
    ring_stride: usize,
    ring_slots: &[usize],
    weights: &[i16],
    dst: &mut [u8],
    swap_rb: bool,
) {
    let round = 1i32 << 19;
    let width = dst.len() / 4;
    if !swap_rb {
        for x in 0..(width * 4) {
            let mut sum = 0i32;
            for (&slot, &w) in ring_slots.iter().zip(weights.iter()) {
                sum += i32::from(ring[slot * ring_stride + x]) * i32::from(w);
            }
            dst[x] = ((sum + round) >> 20).clamp(0, 255) as u8;
        }
    } else {
        let row_len = width * 4;
        for px in 0..width {
            let base = px * 4;
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            let mut s3 = 0i32;
            for (&slot, &w) in ring_slots.iter().zip(weights.iter()) {
                let row = &ring[slot * ring_stride..slot * ring_stride + row_len];
                let wi = i32::from(w);
                s0 += i32::from(row[base]) * wi;
                s1 += i32::from(row[base + 1]) * wi;
                s2 += i32::from(row[base + 2]) * wi;
                s3 += i32::from(row[base + 3]) * wi;
            }
            dst[base] = ((s2 + round) >> 20).clamp(0, 255) as u8;
            dst[base + 1] = ((s1 + round) >> 20).clamp(0, 255) as u8;
            dst[base + 2] = ((s0 + round) >> 20).clamp(0, 255) as u8;
            dst[base + 3] = ((s3 + round) >> 20).clamp(0, 255) as u8;
        }
    }
}

/// Streaming separable scaler caching horizontally filtered rows in a flat ring buffer.
///
/// Each source row is horizontally filtered at most once as destination rows advance top-to-bottom.
#[derive(Debug, Clone)]
pub(crate) struct RingBufferScaler {
    pub(crate) h_table: FilterTable,
    pub(crate) v_table: FilterTable,
    channels: usize,
    ring: Vec<u16>,
    row_len: usize,
    ring_stride: usize,
    ring_src_y: Vec<usize>,
    slot_indices: Vec<usize>,
}

impl RingBufferScaler {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        ratio_x: f64,
        ratio_y: f64,
        filter: ScaleFilter,
        channels: usize,
    ) -> Self {
        let h_table = FilterTable::new(src_w, dst_w, ratio_x, filter);
        let v_table = FilterTable::new(src_h, dst_h, ratio_y, filter);
        let ring_size = v_table.max_taps;
        let row_len = dst_w * channels;
        // Pad to an odd multiple of 32 u16s (64 bytes) for 32-byte AVX2 row alignment
        // while avoiding power-of-two / 4 KiB L1D cache-set aliasing across rows.
        let mut ring_stride = row_len.next_multiple_of(32);
        if ring_stride > 0 && ring_stride.is_multiple_of(64) {
            ring_stride += 32;
        }
        let ring = vec![0u16; ring_size * ring_stride];
        let ring_src_y = vec![usize::MAX; ring_size];
        let slot_indices = Vec::with_capacity(ring_size);
        Self {
            h_table,
            v_table,
            channels,
            ring,
            row_len,
            ring_stride,
            ring_src_y,
            slot_indices,
        }
    }

    /// Resets cached source row indices before starting a new frame.
    pub(crate) fn reset(&mut self) {
        self.ring_src_y.fill(usize::MAX);
    }

    /// Produces one single-channel destination row, invoking `fill_h(src_y, ring_row, &h_table)`
    /// on cache misses.
    pub(crate) fn produce_u8_row<F>(
        &mut self,
        dst_y: usize,
        dst: &mut [u8],
        use_avx2: bool,
        mut fill_h: F,
    ) where
        F: FnMut(usize, &mut [u16], &FilterTable),
    {
        debug_assert_eq!(self.channels, 1);
        let tap = self.v_table.taps[dst_y];
        let start = tap.start as usize;
        let len = tap.len as usize;
        let ring_size = self.ring_src_y.len();
        self.slot_indices.clear();

        for k in 0..len {
            let sy = start + k;
            let slot = sy % ring_size;
            if self.ring_src_y[slot] != sy {
                let base = slot * self.ring_stride;
                fill_h(sy, &mut self.ring[base..base + self.row_len], &self.h_table);
                self.ring_src_y[slot] = sy;
            }
            self.slot_indices.push(slot);
        }

        let weights = self.v_table.weights_for(tap);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `is_x86_feature_detected!("avx2")`.
            unsafe {
                super::simd_x86::scale_v_u16_to_u8_avx2(
                    &self.ring,
                    self.ring_stride,
                    &self.slot_indices,
                    weights,
                    dst,
                );
            }
            return;
        }
        let _ = use_avx2;
        scale_v_u16_to_u8_scalar(
            &self.ring,
            self.ring_stride,
            &self.slot_indices,
            weights,
            dst,
        );
    }

    /// Produces one packed 4-channel RGBA/BGRA destination row, invoking
    /// `fill_h(src_y, ring_row, &h_table)` on cache misses.
    pub(crate) fn produce_rgba_row<F>(
        &mut self,
        dst_y: usize,
        dst: &mut [u8],
        swap_rb: bool,
        use_avx2: bool,
        mut fill_h: F,
    ) where
        F: FnMut(usize, &mut [u16], &FilterTable),
    {
        debug_assert_eq!(self.channels, 4);
        let tap = self.v_table.taps[dst_y];
        let start = tap.start as usize;
        let len = tap.len as usize;
        let ring_size = self.ring_src_y.len();
        self.slot_indices.clear();

        for k in 0..len {
            let sy = start + k;
            let slot = sy % ring_size;
            if self.ring_src_y[slot] != sy {
                let base = slot * self.ring_stride;
                fill_h(sy, &mut self.ring[base..base + self.row_len], &self.h_table);
                self.ring_src_y[slot] = sy;
            }
            self.slot_indices.push(slot);
        }

        let weights = self.v_table.weights_for(tap);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && !swap_rb {
            // SAFETY: caller checked `is_x86_feature_detected!("avx2")`.
            unsafe {
                super::simd_x86::scale_v_u16_to_u8_avx2(
                    &self.ring,
                    self.ring_stride,
                    &self.slot_indices,
                    weights,
                    dst,
                );
            }
            return;
        }
        let _ = use_avx2;
        scale_v_u16_to_rgba_scalar(
            &self.ring,
            self.ring_stride,
            &self.slot_indices,
            weights,
            dst,
            swap_rb,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_stride_aligned_and_avoids_4k_aliasing() {
        for &(dst_w, channels) in &[
            (1, 1),
            (15, 1),
            (16, 1),
            (1920, 1),
            (2048, 1),
            (512, 4),
            (1366, 4),
        ] {
            let scaler = RingBufferScaler::new(
                dst_w,
                64,
                dst_w,
                32,
                1.0,
                2.0,
                ScaleFilter::Bilinear,
                channels,
            );
            let row_len = dst_w * channels;
            assert!(scaler.ring_stride >= row_len);
            assert_eq!(scaler.ring_stride % 32, 0, "rows must be 32-byte aligned");
            assert_ne!(
                scaler.ring_stride % 64,
                0,
                "stride should be an odd multiple of 32 u16s to avoid 4 KiB set aliasing"
            );
            assert_eq!(
                scaler.ring.len(),
                scaler.ring_src_y.len() * scaler.ring_stride
            );
        }
    }

    #[test]
    fn scale_v_u16_to_u8_strided_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        let num_slots = 6usize;
        for &(width, n_taps) in &[
            (0usize, 2usize),
            (1, 1),
            (15, 3),
            (16, 4),
            (37, 5),
            (64, 2),
            (133, 6),
        ] {
            let mut stride = width.next_multiple_of(32);
            if stride > 0 && stride.is_multiple_of(64) {
                stride += 32;
            }
            let stride = stride.max(1);
            // Fill padding with a sentinel value so any out-of-row read would perturb output.
            let mut ring = vec![16_384u16; num_slots * stride];
            for slot in 0..num_slots {
                for x in 0..width {
                    ring[slot * stride + x] = (((slot * 313 + x * 17) % 256) * 64) as u16;
                }
            }
            let slots: Vec<usize> = (0..n_taps).map(|k| (k * 5 + 1) % num_slots).collect();
            let weights: Vec<i16> = (0..n_taps)
                .map(|k| match n_taps {
                    1 => 16_384,
                    _ if k + 1 == n_taps => {
                        let sum: i32 = (0..k).map(|i| 16_384 / n_taps as i32 - (i as i32)).sum();
                        (16_384 - sum) as i16
                    }
                    _ => (16_384 / n_taps as i32 - (k as i32)) as i16,
                })
                .collect();

            let mut scalar_dst = vec![0xAAu8; width];
            scale_v_u16_to_u8_scalar(&ring, stride, &slots, &weights, &mut scalar_dst);

            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                let mut avx2_dst = vec![0x55u8; width];
                // SAFETY: guarded by `is_x86_feature_detected!("avx2")`.
                unsafe {
                    super::super::simd_x86::scale_v_u16_to_u8_avx2(
                        &ring,
                        stride,
                        &slots,
                        &weights,
                        &mut avx2_dst,
                    );
                }
                assert_eq!(avx2_dst, scalar_dst, "width={width}, n_taps={n_taps}");
            }
            let _ = has_avx2;
        }
    }
}

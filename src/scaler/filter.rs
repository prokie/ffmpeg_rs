//! Separable fixed-point resampling tables and streaming ring-buffer scalers.

use std::ops::Range;

#[cfg(target_arch = "x86_64")]
use super::simd_x86::HorizontalFilter;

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
/// `ring_stride` elements between rows) into `BGRA`/`RGBA`, swapping R and B.
pub(crate) fn scale_v_u16_to_rgba_swapped_scalar(
    ring: &[u16],
    ring_stride: usize,
    ring_slots: &[usize],
    weights: &[i16],
    dst: &mut [u8],
) {
    let round = 1i32 << 19;
    let row_len = dst.len();
    for (px, out) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let base = px * 4;
        let mut sums = [round; 4];
        for (&slot, &w) in ring_slots.iter().zip(weights) {
            let row = &ring[slot * ring_stride..][..row_len];
            for (sum, &value) in sums.iter_mut().zip(&row[base..base + 4]) {
                *sum += i32::from(value) * i32::from(w);
            }
        }
        for (value, channel) in out.iter_mut().zip([2, 1, 0, 3]) {
            *value = (sums[channel] >> 20).clamp(0, 255) as u8;
        }
    }
}

/// Streaming separable scaler caching horizontally filtered rows in a flat ring buffer.
///
/// To produce a destination row, first [`store`](Self::store_row) the
/// [source rows](Self::source_rows) that aren't [cached](Self::contains_row) yet. Each source row
/// is horizontally filtered at most once as destination rows advance top-to-bottom.
#[derive(Debug, Clone)]
pub(crate) struct RingBufferScaler {
    h_table: FilterTable,
    v_table: FilterTable,
    use_avx2: bool,
    #[cfg(target_arch = "x86_64")]
    h_avx2: Option<HorizontalFilter>,
    channels: usize,
    ring: Vec<u16>,
    row_len: usize,
    ring_stride: usize,
    ring_src_y: Vec<usize>,
    slot_indices: Vec<usize>,
}

impl RingBufferScaler {
    /// `use_avx2` may only be true if the CPU supports AVX2.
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
        use_avx2: bool,
    ) -> Self {
        let h_table = FilterTable::new(src_w, dst_w, ratio_x, filter);
        let v_table = FilterTable::new(src_h, dst_h, ratio_y, filter);
        #[cfg(target_arch = "x86_64")]
        let h_avx2 = (use_avx2 && channels == 1)
            .then(|| HorizontalFilter::new(&h_table, src_w))
            .flatten();
        let row_len = dst_w * channels;
        // Pad to an odd multiple of 32 u16s (64 bytes) for 32-byte AVX2 row alignment
        // while avoiding power-of-two / 4 KiB L1D cache-set aliasing across rows.
        let mut ring_stride = row_len.next_multiple_of(32);
        if ring_stride > 0 && ring_stride.is_multiple_of(64) {
            ring_stride += 32;
        }
        let ring_size = v_table.max_taps;
        let mut scaler = Self {
            h_table,
            v_table,
            use_avx2,
            #[cfg(target_arch = "x86_64")]
            h_avx2,
            channels,
            ring: Vec::new(),
            row_len,
            ring_stride,
            ring_src_y: Vec::new(),
            slot_indices: Vec::with_capacity(ring_size),
        };
        scaler.set_ring_size(ring_size);
        scaler
    }

    /// Changes how many of the last source rows are kept, and drops the cached ones.
    fn set_ring_size(&mut self, rows: usize) {
        assert!(rows >= self.v_table.max_taps);
        self.ring = vec![0; rows * self.ring_stride];
        self.ring_src_y = vec![usize::MAX; rows];
    }

    /// Resets cached source row indices before starting a new frame.
    pub(crate) fn reset(&mut self) {
        self.ring_src_y.fill(usize::MAX);
    }

    /// Returns the source rows that destination row `dst_y` is made of.
    pub(crate) fn source_rows(&self, dst_y: usize) -> Range<usize> {
        let tap = self.v_table.taps[dst_y];
        let start = tap.start as usize;
        start..start + tap.len as usize
    }

    /// Returns whether source row `src_y` is cached.
    pub(crate) fn contains_row(&self, src_y: usize) -> bool {
        self.ring_src_y[src_y % self.ring_src_y.len()] == src_y
    }

    /// Horizontally filters and caches source row `src_y`.
    pub(crate) fn store_row(&mut self, src_y: usize, src: &[u8]) {
        let slot = src_y % self.ring_src_y.len();
        let base = slot * self.ring_stride;
        let row = &mut self.ring[base..base + self.row_len];
        self.ring_src_y[slot] = src_y;
        if self.channels == 4 {
            scale_h_rgba_to_u16_scalar(src, row, &self.h_table);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(filter) = &self.h_avx2 {
            // SAFETY: `h_avx2` is only set if the CPU supports AVX2.
            unsafe { filter.apply(src, row) };
            return;
        }
        scale_h_u8_to_u16_scalar(src, row, &self.h_table);
    }

    /// Finds the cached rows of `dst_y`.
    fn select_rows(&mut self, dst_y: usize) {
        let ring_size = self.ring_src_y.len();
        self.slot_indices.clear();
        for src_y in self.source_rows(dst_y) {
            debug_assert!(self.contains_row(src_y), "source row {src_y} isn't cached");
            self.slot_indices.push(src_y % ring_size);
        }
    }

    /// Produces one single-channel destination row from cached source rows.
    pub(crate) fn produce_u8_row(&mut self, dst_y: usize, dst: &mut [u8]) {
        debug_assert_eq!(self.channels, 1);
        self.produce_row(dst_y, dst);
    }

    /// Produces one packed 4-channel RGBA/BGRA destination row from cached source rows.
    pub(crate) fn produce_rgba_row(&mut self, dst_y: usize, dst: &mut [u8], swap_rb: bool) {
        debug_assert_eq!(self.channels, 4);
        if !swap_rb {
            self.produce_row(dst_y, dst);
            return;
        }
        self.select_rows(dst_y);
        let weights = self.v_table.weights_for(self.v_table.taps[dst_y]);
        scale_v_u16_to_rgba_swapped_scalar(
            &self.ring,
            self.ring_stride,
            &self.slot_indices,
            weights,
            dst,
        );
    }

    fn produce_row(&mut self, dst_y: usize, dst: &mut [u8]) {
        self.select_rows(dst_y);
        let weights = self.v_table.weights_for(self.v_table.taps[dst_y]);
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: `use_avx2` is only true if the CPU supports AVX2.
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
        scale_v_u16_to_u8_scalar(
            &self.ring,
            self.ring_stride,
            &self.slot_indices,
            weights,
            dst,
        );
    }
}

/// Lets the scalers of the Y, U, and V planes cache the same source rows, for sources whose rows
/// are converted for all planes at once.
///
/// `luma_rows` is the number of luma rows per chroma row in the destination.
pub(crate) fn share_source_rows(
    y: &mut RingBufferScaler,
    u: &mut RingBufferScaler,
    v: &mut RingBufferScaler,
    luma_rows: usize,
) {
    // Keeps everything from the first to the last row that one chroma row and its luma rows need.
    let mut rows = 0;
    for (chroma_y, luma) in (0..y.v_table.dst_len).step_by(luma_rows).enumerate() {
        let mut needed = u.source_rows(chroma_y);
        for dst_y in luma..(luma + luma_rows).min(y.v_table.dst_len) {
            let luma_rows = y.source_rows(dst_y);
            needed.start = needed.start.min(luma_rows.start);
            needed.end = needed.end.max(luma_rows.end);
        }
        rows = rows.max(needed.len());
    }
    for scaler in [y, u, v] {
        scaler.set_ring_size(rows);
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
                false,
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
    fn shared_rows_stay_cached_until_unused() {
        for filter in [ScaleFilter::Bilinear, ScaleFilter::FastBilinear] {
            for (src_h, dst_h) in [(1440, 1080), (2160, 1080), (1080, 1440), (101, 7), (7, 101)] {
                for luma_rows in [1, 2] {
                    let new = |rows: usize, ratio: f64| {
                        RingBufferScaler::new(8, src_h, 8, rows, 1.0, ratio, filter, 1, false)
                    };
                    let ratio = src_h as f64 / dst_h as f64;
                    let mut y = new(dst_h, ratio);
                    let mut u = new(dst_h.div_ceil(luma_rows), ratio * luma_rows as f64);
                    let mut v = u.clone();
                    share_source_rows(&mut y, &mut u, &mut v, luma_rows);

                    let mut loaded = vec![0; src_h];
                    let mut load = |rows: Range<usize>, y: &mut RingBufferScaler| {
                        for sy in rows {
                            if !y.contains_row(sy) {
                                y.store_row(sy, &[0; 8]);
                                loaded[sy] += 1;
                            }
                        }
                    };
                    for cy in 0..dst_h.div_ceil(luma_rows) {
                        for dst_y in cy * luma_rows..((cy + 1) * luma_rows).min(dst_h) {
                            load(y.source_rows(dst_y), &mut y);
                        }
                        load(u.source_rows(cy), &mut y);
                    }
                    assert!(
                        loaded.iter().all(|&count| count <= 1),
                        "{filter:?} {src_h}->{dst_h} loads a row twice"
                    );
                }
            }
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

//! CPU video frame descriptors, pixel formats, and borrowed/owned frame views.

use crate::error::{Error, Result};

/// Maximum supported frame width or height in pixels.
pub const MAX_DIMENSION: u32 = 16_384;

/// Supported 8-bit CPU pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Packed 32-bit `B, G, R, A` (1 plane, 4 bytes/pixel).
    Bgra,
    /// Packed 32-bit `R, G, B, A` (1 plane, 4 bytes/pixel).
    Rgba,
    /// Packed 4:2:2 `Y0, U, Y1, V` (1 plane, 2 bytes/pixel, even width required).
    Yuyv,
    /// Planar 4:2:0 `Y`, `U`, `V` (3 planes).
    Yuv420p,
    /// Planar 4:4:4 `Y`, `U`, `V` (3 planes).
    Yuv444p,
    /// Semi-planar 4:2:0 `Y` and interleaved `UV` (2 planes).
    Nv12,
}

impl PixelFormat {
    /// Returns the number of memory planes for this format.
    #[must_use]
    pub const fn plane_count(self) -> usize {
        match self {
            Self::Bgra | Self::Rgba | Self::Yuyv => 1,
            Self::Nv12 => 2,
            Self::Yuv420p | Self::Yuv444p => 3,
        }
    }

    /// Returns `true` if this is a packed RGB format (`BGRA` or `RGBA`).
    #[must_use]
    pub const fn is_rgb(self) -> bool {
        matches!(self, Self::Bgra | Self::Rgba)
    }

    /// Validates that `width` and `height` are legal for this pixel format.
    pub fn validate_dimensions(self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "dimensions must be non-zero",
            });
        }
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "dimension exceeds MAX_DIMENSION",
            });
        }
        if matches!(self, Self::Yuyv) && !width.is_multiple_of(2) {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "YUYV width must be even",
            });
        }
        Ok(())
    }

    /// Computes active row byte width and row count for every plane of `width x height`.
    ///
    /// Returns `(layouts, plane_count)` where only the first `plane_count` entries are active.
    pub fn plane_layouts(self, width: u32, height: u32) -> Result<([PlaneLayout; 3], usize)> {
        self.validate_dimensions(width, height)?;
        let w = width as usize;
        let h = height as usize;
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let empty = PlaneLayout {
            width_bytes: 0,
            height: 0,
        };
        let (layouts, count) = match self {
            Self::Bgra | Self::Rgba => (
                [
                    PlaneLayout {
                        width_bytes: w * 4,
                        height: h,
                    },
                    empty,
                    empty,
                ],
                1,
            ),
            Self::Yuyv => (
                [
                    PlaneLayout {
                        width_bytes: w * 2,
                        height: h,
                    },
                    empty,
                    empty,
                ],
                1,
            ),
            Self::Nv12 => (
                [
                    PlaneLayout {
                        width_bytes: w,
                        height: h,
                    },
                    PlaneLayout {
                        width_bytes: cw * 2,
                        height: ch,
                    },
                    empty,
                ],
                2,
            ),
            Self::Yuv420p => (
                [
                    PlaneLayout {
                        width_bytes: w,
                        height: h,
                    },
                    PlaneLayout {
                        width_bytes: cw,
                        height: ch,
                    },
                    PlaneLayout {
                        width_bytes: cw,
                        height: ch,
                    },
                ],
                3,
            ),
            Self::Yuv444p => (
                [
                    PlaneLayout {
                        width_bytes: w,
                        height: h,
                    },
                    PlaneLayout {
                        width_bytes: w,
                        height: h,
                    },
                    PlaneLayout {
                        width_bytes: w,
                        height: h,
                    },
                ],
                3,
            ),
        };
        Ok((layouts, count))
    }
}

/// Color matrix / primaries space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ColorSpace {
    /// ITU-R BT.709 (HD).
    #[default]
    Bt709,
}

/// Signal range for YUV components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ColorRange {
    /// Limited / studio / MPEG range (`Y: 16..=235`, `U/V: 16..=240`).
    #[default]
    Limited,
}

/// Dimensions and pixel format of a video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameDesc {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
}

impl FrameDesc {
    /// Creates a new [`FrameDesc`] after validating dimensions for `format`.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<Self> {
        format.validate_dimensions(width, height)?;
        Ok(Self {
            width,
            height,
            format,
        })
    }
}

/// Active dimensions (in bytes horizontally, rows vertically) of a single plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneLayout {
    /// Active bytes per row.
    pub width_bytes: usize,
    /// Number of active rows.
    pub height: usize,
}

impl PlaneLayout {
    /// Minimum buffer length in bytes required for this plane with the given row `stride`.
    ///
    /// Permits both tightly packed last rows and fully stride-padded buffers.
    pub fn required_bytes(self, plane: usize, stride: usize) -> Result<usize> {
        if stride < self.width_bytes {
            return Err(Error::InvalidStride {
                plane,
                stride,
                min_stride: self.width_bytes,
            });
        }
        if self.height == 0 {
            return Ok(0);
        }
        (self.height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(self.width_bytes))
            .ok_or(Error::BufferTooSmall {
                plane,
                len: 0,
                required: usize::MAX,
            })
    }
}

fn validate_plane_meta(
    width: u32,
    height: u32,
    format: PixelFormat,
    plane_lens: &[usize],
    strides: &[usize],
) -> Result<(FrameDesc, [PlaneLayout; 3], usize)> {
    let (layouts, count) = format.plane_layouts(width, height)?;
    if plane_lens.len() != count {
        return Err(Error::InvalidPlaneCount {
            format,
            expected: count,
            actual: plane_lens.len(),
        });
    }
    if strides.len() != count {
        return Err(Error::InvalidPlaneCount {
            format,
            expected: count,
            actual: strides.len(),
        });
    }
    for i in 0..count {
        let required = layouts[i].required_bytes(i, strides[i])?;
        if plane_lens[i] < required {
            return Err(Error::BufferTooSmall {
                plane: i,
                len: plane_lens[i],
                required,
            });
        }
    }
    Ok((
        FrameDesc {
            width,
            height,
            format,
        },
        layouts,
        count,
    ))
}

/// Immutable borrowed view of a CPU video frame.
#[derive(Debug, Clone, Copy)]
pub struct CpuFrameRef<'a> {
    desc: FrameDesc,
    plane_count: usize,
    planes: [&'a [u8]; 3],
    strides: [usize; 3],
}

impl<'a> CpuFrameRef<'a> {
    /// Constructs a validated immutable frame view from plane slices and row strides.
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        planes: &[&'a [u8]],
        strides: &[usize],
    ) -> Result<Self> {
        let lens: Vec<usize> = planes.iter().map(|p| p.len()).collect();
        let (desc, _, count) = validate_plane_meta(width, height, format, &lens, strides)?;
        let mut p_arr: [&'a [u8]; 3] = [&[], &[], &[]];
        let mut s_arr = [0usize; 3];
        p_arr[..count].copy_from_slice(&planes[..count]);
        s_arr[..count].copy_from_slice(&strides[..count]);
        Ok(Self {
            desc,
            plane_count: count,
            planes: p_arr,
            strides: s_arr,
        })
    }

    /// Constructs a validated single-plane packed frame view (`BGRA`, `RGBA`, or `YUYV`).
    pub fn from_packed(
        width: u32,
        height: u32,
        format: PixelFormat,
        data: &'a [u8],
        stride: usize,
    ) -> Result<Self> {
        Self::new(width, height, format, &[data], &[stride])
    }

    /// Constructs a validated `NV12` frame view from `Y` and interleaved `UV` planes.
    pub fn from_nv12(
        width: u32,
        height: u32,
        y: &'a [u8],
        y_stride: usize,
        uv: &'a [u8],
        uv_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Nv12,
            &[y, uv],
            &[y_stride, uv_stride],
        )
    }

    /// Constructs a validated `YUV420P` frame view from `Y`, `U`, and `V` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_yuv420p(
        width: u32,
        height: u32,
        y: &'a [u8],
        y_stride: usize,
        u: &'a [u8],
        u_stride: usize,
        v: &'a [u8],
        v_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Yuv420p,
            &[y, u, v],
            &[y_stride, u_stride, v_stride],
        )
    }

    /// Constructs a validated `YUV444P` frame view from `Y`, `U`, and `V` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_yuv444p(
        width: u32,
        height: u32,
        y: &'a [u8],
        y_stride: usize,
        u: &'a [u8],
        u_stride: usize,
        v: &'a [u8],
        v_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Yuv444p,
            &[y, u, v],
            &[y_stride, u_stride, v_stride],
        )
    }

    /// Returns the frame descriptor.
    #[must_use]
    pub const fn desc(&self) -> FrameDesc {
        self.desc
    }

    /// Returns the frame width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.desc.width
    }

    /// Returns the frame height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.desc.height
    }

    /// Returns the pixel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.desc.format
    }

    /// Returns the number of active planes.
    #[must_use]
    pub const fn plane_count(&self) -> usize {
        self.plane_count
    }

    /// Returns the slice for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn plane(&self, idx: usize) -> &'a [u8] {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.planes[idx]
    }

    /// Returns the row stride in bytes for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn stride(&self, idx: usize) -> usize {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.strides[idx]
    }

    /// Returns the active plane slices.
    #[must_use]
    pub fn planes(&self) -> &[&'a [u8]] {
        &self.planes[..self.plane_count]
    }

    /// Returns the active row strides in bytes.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.plane_count]
    }
}

/// Mutable borrowed view of a CPU video frame.
#[derive(Debug)]
pub struct CpuFrameMut<'a> {
    desc: FrameDesc,
    plane_count: usize,
    planes: [&'a mut [u8]; 3],
    strides: [usize; 3],
}

impl<'a> CpuFrameMut<'a> {
    /// Constructs a validated mutable frame view from plane slices and row strides.
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        planes: Vec<&'a mut [u8]>,
        strides: &[usize],
    ) -> Result<Self> {
        let lens: Vec<usize> = planes.iter().map(|p| p.len()).collect();
        let (desc, _, count) = validate_plane_meta(width, height, format, &lens, strides)?;
        let mut iter = planes.into_iter();
        let p0 = iter.next().unwrap_or(&mut []);
        let p1 = iter.next().unwrap_or(&mut []);
        let p2 = iter.next().unwrap_or(&mut []);
        let mut s_arr = [0usize; 3];
        s_arr[..count].copy_from_slice(&strides[..count]);
        Ok(Self {
            desc,
            plane_count: count,
            planes: [p0, p1, p2],
            strides: s_arr,
        })
    }

    /// Constructs a validated mutable single-plane packed frame view (`BGRA`, `RGBA`, or `YUYV`).
    pub fn from_packed(
        width: u32,
        height: u32,
        format: PixelFormat,
        data: &'a mut [u8],
        stride: usize,
    ) -> Result<Self> {
        Self::new(width, height, format, vec![data], &[stride])
    }

    /// Constructs a validated mutable `NV12` frame view from `Y` and interleaved `UV` planes.
    pub fn from_nv12(
        width: u32,
        height: u32,
        y: &'a mut [u8],
        y_stride: usize,
        uv: &'a mut [u8],
        uv_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Nv12,
            vec![y, uv],
            &[y_stride, uv_stride],
        )
    }

    /// Constructs a validated mutable `YUV420P` frame view from `Y`, `U`, and `V` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_yuv420p(
        width: u32,
        height: u32,
        y: &'a mut [u8],
        y_stride: usize,
        u: &'a mut [u8],
        u_stride: usize,
        v: &'a mut [u8],
        v_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Yuv420p,
            vec![y, u, v],
            &[y_stride, u_stride, v_stride],
        )
    }

    /// Constructs a validated mutable `YUV444P` frame view from `Y`, `U`, and `V` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_yuv444p(
        width: u32,
        height: u32,
        y: &'a mut [u8],
        y_stride: usize,
        u: &'a mut [u8],
        u_stride: usize,
        v: &'a mut [u8],
        v_stride: usize,
    ) -> Result<Self> {
        Self::new(
            width,
            height,
            PixelFormat::Yuv444p,
            vec![y, u, v],
            &[y_stride, u_stride, v_stride],
        )
    }

    /// Returns the frame descriptor.
    #[must_use]
    pub const fn desc(&self) -> FrameDesc {
        self.desc
    }

    /// Returns the frame width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.desc.width
    }

    /// Returns the frame height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.desc.height
    }

    /// Returns the pixel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.desc.format
    }

    /// Returns the number of active planes.
    #[must_use]
    pub const fn plane_count(&self) -> usize {
        self.plane_count
    }

    /// Returns an immutable slice for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn plane(&self, idx: usize) -> &[u8] {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.planes[idx]
    }

    /// Returns a mutable slice for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn plane_mut(&mut self, idx: usize) -> &mut [u8] {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.planes[idx]
    }

    /// Returns the row stride in bytes for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn stride(&self, idx: usize) -> usize {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.strides[idx]
    }

    /// Returns the active row strides in bytes.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.plane_count]
    }

    /// Returns disjoint mutable slices for the active planes (internal helper).
    pub(crate) fn planes_mut_split(&mut self) -> &mut [&'a mut [u8]] {
        &mut self.planes[..self.plane_count]
    }

    /// Reborrows this mutable view as an immutable [`CpuFrameRef`].
    #[must_use]
    pub fn as_ref(&self) -> CpuFrameRef<'_> {
        CpuFrameRef {
            desc: self.desc,
            plane_count: self.plane_count,
            planes: [self.planes[0], self.planes[1], self.planes[2]],
            strides: self.strides,
        }
    }
}

/// Owned CPU video frame backed by a single contiguous byte allocation.
#[derive(Debug, Clone)]
pub struct CpuFrame {
    desc: FrameDesc,
    plane_count: usize,
    data: Vec<u8>,
    offsets: [usize; 3],
    lengths: [usize; 3],
    strides: [usize; 3],
}

impl CpuFrame {
    /// Allocates a tightly packed frame for `width x height` and `format`.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<Self> {
        Self::with_stride_alignment(width, height, format, 1)
    }

    /// Allocates a frame whose plane row strides are rounded up to a multiple of `align`.
    ///
    /// An `align` of `0` is treated as `1` (tightly packed).
    pub fn with_stride_alignment(
        width: u32,
        height: u32,
        format: PixelFormat,
        align: usize,
    ) -> Result<Self> {
        let (layouts, count) = format.plane_layouts(width, height)?;
        let align = align.max(1);
        let mut offsets = [0usize; 3];
        let mut lengths = [0usize; 3];
        let mut strides = [0usize; 3];
        let mut total = 0usize;
        for i in 0..count {
            let stride = layouts[i].width_bytes.div_ceil(align) * align;
            let len = stride
                .checked_mul(layouts[i].height)
                .ok_or(Error::InvalidDimensions {
                    width,
                    height,
                    reason: "frame byte size overflow",
                })?;
            offsets[i] = total;
            lengths[i] = len;
            strides[i] = stride;
            total = total.checked_add(len).ok_or(Error::InvalidDimensions {
                width,
                height,
                reason: "frame byte size overflow",
            })?;
        }
        Ok(Self {
            desc: FrameDesc {
                width,
                height,
                format,
            },
            plane_count: count,
            data: vec![0u8; total],
            offsets,
            lengths,
            strides,
        })
    }

    /// Returns the frame descriptor.
    #[must_use]
    pub const fn desc(&self) -> FrameDesc {
        self.desc
    }

    /// Returns the frame width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.desc.width
    }

    /// Returns the frame height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.desc.height
    }

    /// Returns the pixel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.desc.format
    }

    /// Returns the number of active planes.
    #[must_use]
    pub const fn plane_count(&self) -> usize {
        self.plane_count
    }

    /// Returns an immutable slice for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn plane(&self, idx: usize) -> &[u8] {
        assert!(idx < self.plane_count, "plane index out of bounds");
        let start = self.offsets[idx];
        &self.data[start..start + self.lengths[idx]]
    }

    /// Returns a mutable slice for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn plane_mut(&mut self, idx: usize) -> &mut [u8] {
        assert!(idx < self.plane_count, "plane index out of bounds");
        let start = self.offsets[idx];
        &mut self.data[start..start + self.lengths[idx]]
    }

    /// Returns the row stride in bytes for plane `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.plane_count()`.
    #[must_use]
    pub fn stride(&self, idx: usize) -> usize {
        assert!(idx < self.plane_count, "plane index out of bounds");
        self.strides[idx]
    }

    /// Borrows this owned frame as an immutable [`CpuFrameRef`].
    #[must_use]
    pub fn as_ref(&self) -> CpuFrameRef<'_> {
        let mut planes: [&[u8]; 3] = [&[], &[], &[]];
        for (i, slot) in planes.iter_mut().enumerate().take(self.plane_count) {
            let start = self.offsets[i];
            *slot = &self.data[start..start + self.lengths[i]];
        }
        CpuFrameRef {
            desc: self.desc,
            plane_count: self.plane_count,
            planes,
            strides: self.strides,
        }
    }

    /// Borrows this owned frame as a mutable [`CpuFrameMut`].
    #[must_use]
    pub fn as_mut(&mut self) -> CpuFrameMut<'_> {
        let (p0, rest) = self.data.split_at_mut(self.lengths[0]);
        let (p1, rest) = if self.plane_count >= 2 {
            rest.split_at_mut(self.lengths[1])
        } else {
            (&mut [][..], rest)
        };
        let p2 = if self.plane_count >= 3 {
            &mut rest[..self.lengths[2]]
        } else {
            &mut [][..]
        };
        CpuFrameMut {
            desc: self.desc,
            plane_count: self.plane_count,
            planes: [p0, p1, p2],
            strides: self.strides,
        }
    }
}

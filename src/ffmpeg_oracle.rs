//! Minimal FFmpeg bindings used by Linux and Windows integration tests as a reference oracle.

use std::ffi::c_int;
use std::ptr;

use crate::frame::{CpuFrameMut, CpuFrameRef, PixelFormat};

/// Raw `bindgen`-generated bindings for system `libavcodec`, `libavutil`, and `libswscale`.
#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::all
)]
pub mod raw {
    include!(concat!(env!("OUT_DIR"), "/ffmpeg_bindings.rs"));
}

mod codec;
#[cfg(target_os = "windows")]
mod d3d11;
#[cfg(target_os = "linux")]
mod dma_buf;
#[cfg(target_os = "linux")]
mod gbm;
mod trace;

pub use codec::{EncoderOptions, OracleDecoder, OracleEncoder, picture_numbers};
#[cfg(target_os = "windows")]
pub use d3d11::{export_texture, read_texture};
#[cfg(target_os = "linux")]
pub use dma_buf::{export_dma_buf, read_dma_buf};
#[cfg(target_os = "linux")]
pub use gbm::{Gbm, prepare_vulkan, read_linear_dma_buf, write_dma_buf, write_dma_buf_with_cpu};
pub(crate) use trace::record_element;
pub use trace::{SyntaxElement, capture_log, record_syntax, silence_logs, trace_headers};

/// Reference `libswscale` flags for accurate limited-range BT.709 comparison.
pub const SWS_REFERENCE_FLAGS: c_int = raw::FFMPEG_RS_SWS_BILINEAR
    | raw::FFMPEG_RS_SWS_ACCURATE_RND
    | raw::FFMPEG_RS_SWS_FULL_CHR_H_INT
    | raw::FFMPEG_RS_SWS_FULL_CHR_H_INP;

/// Like [`SWS_REFERENCE_FLAGS`], but reduces resolution with an exact box average.
///
/// This is the reference for same-size chroma subsampling, which `CpuScaler` also box-averages.
/// Upsampling is bilinear with both sets of flags.
pub const SWS_BOX_REFERENCE_FLAGS: c_int = raw::FFMPEG_RS_SWS_AREA
    | raw::FFMPEG_RS_SWS_ACCURATE_RND
    | raw::FFMPEG_RS_SWS_FULL_CHR_H_INT
    | raw::FFMPEG_RS_SWS_FULL_CHR_H_INP;

fn unpack_version(version: u32) -> (u32, u32, u32) {
    (version >> 16, (version >> 8) & 0xff, version & 0xff)
}

/// Runtime `(major, minor, micro)` versions of the linked FFmpeg libraries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibraryVersions {
    /// `libavcodec` version.
    pub avcodec: (u32, u32, u32),
    /// `libavutil` version.
    pub avutil: (u32, u32, u32),
    /// `libswscale` version.
    pub swscale: (u32, u32, u32),
}

/// Returns the runtime versions of `libavcodec`, `libavutil`, and `libswscale`.
pub fn library_versions() -> LibraryVersions {
    // SAFETY: FFmpeg version accessors take no arguments and return packed integers.
    unsafe {
        LibraryVersions {
            avcodec: unpack_version(raw::avcodec_version()),
            avutil: unpack_version(raw::avutil_version()),
            swscale: unpack_version(raw::swscale_version()),
        }
    }
}

/// Converts a [`PixelFormat`] to FFmpeg's `AVPixelFormat`.
pub fn to_av_pixel_format(format: PixelFormat) -> raw::AVPixelFormat {
    match format {
        PixelFormat::Bgra => raw::AVPixelFormat_AV_PIX_FMT_BGRA,
        PixelFormat::Rgba => raw::AVPixelFormat_AV_PIX_FMT_RGBA,
        PixelFormat::Yuyv => raw::AVPixelFormat_AV_PIX_FMT_YUYV422,
        PixelFormat::Yuv420p => raw::AVPixelFormat_AV_PIX_FMT_YUV420P,
        PixelFormat::Yuv444p => raw::AVPixelFormat_AV_PIX_FMT_YUV444P,
        PixelFormat::Nv12 => raw::AVPixelFormat_AV_PIX_FMT_NV12,
    }
}

/// Thin RAII wrapper around `SwsContext` configured for limited-range BT.709.
pub struct SwsOracle {
    ctx: *mut raw::SwsContext,
    src_w: u32,
    src_h: u32,
    src_fmt: PixelFormat,
    dst_w: u32,
    dst_h: u32,
    dst_fmt: PixelFormat,
}

impl SwsOracle {
    /// Creates a new `SwsContext` configured for limited-range BT.709 conversion/scaling.
    pub fn new(
        src_w: u32,
        src_h: u32,
        src_fmt: PixelFormat,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: PixelFormat,
        flags: c_int,
    ) -> Result<Self, String> {
        silence_logs();
        // SAFETY: arguments are validated primitives and null pointers for optional filters.
        let ctx = unsafe {
            raw::sws_getContext(
                src_w as c_int,
                src_h as c_int,
                to_av_pixel_format(src_fmt),
                dst_w as c_int,
                dst_h as c_int,
                to_av_pixel_format(dst_fmt),
                flags,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            )
        };
        if ctx.is_null() {
            return Err(format!(
                "sws_getContext failed for {src_w}x{src_h} {src_fmt:?} -> {dst_w}x{dst_h} {dst_fmt:?}"
            ));
        }

        // SAFETY: `ctx` is non-null and `sws_getCoefficients` returns static coefficient tables.
        let ret = unsafe {
            let coeffs = raw::sws_getCoefficients(raw::SWS_CS_ITU709 as c_int);
            raw::sws_setColorspaceDetails(
                ctx,
                coeffs,
                0, // srcRange: limited
                coeffs,
                0,       // dstRange: limited
                0,       // brightness
                1 << 16, // contrast
                1 << 16, // saturation
            )
        };
        if ret < 0 && src_fmt.is_rgb() != dst_fmt.is_rgb() {
            // SAFETY: `ctx` is owned and non-null.
            unsafe {
                raw::sws_freeContext(ctx);
            }
            return Err(format!(
                "sws_setColorspaceDetails failed ({ret}) for {src_fmt:?} -> {dst_fmt:?}"
            ));
        }

        Ok(Self {
            ctx,
            src_w,
            src_h,
            src_fmt,
            dst_w,
            dst_h,
            dst_fmt,
        })
    }

    /// Runs `sws_scale` on validated CPU frames matching the context configuration.
    pub fn scale(
        &mut self,
        src: &CpuFrameRef<'_>,
        dst: &mut CpuFrameMut<'_>,
    ) -> Result<(), String> {
        if src.width() != self.src_w
            || src.height() != self.src_h
            || src.format() != self.src_fmt
            || dst.width() != self.dst_w
            || dst.height() != self.dst_h
            || dst.format() != self.dst_fmt
        {
            return Err("frame descriptor mismatch for SwsOracle".to_string());
        }

        let mut src_ptrs: [*const u8; 4] = [ptr::null(); 4];
        let mut src_strides: [c_int; 4] = [0; 4];
        for i in 0..src.plane_count() {
            src_ptrs[i] = src.plane(i).as_ptr();
            src_strides[i] = src.stride(i) as c_int;
        }

        let mut dst_ptrs: [*mut u8; 4] = [ptr::null_mut(); 4];
        let mut dst_strides: [c_int; 4] = [0; 4];
        for (i, slot) in dst_strides.iter_mut().enumerate().take(dst.plane_count()) {
            *slot = dst.stride(i) as c_int;
        }
        let dst_planes = dst.planes_mut_split();
        for (i, plane) in dst_planes.iter_mut().enumerate() {
            dst_ptrs[i] = plane.as_mut_ptr();
        }

        // SAFETY: `self.ctx` is valid, and plane pointers/strides are validated by
        // `CpuFrameRef` / `CpuFrameMut` for the exact configured dimensions and formats.
        let out_h = unsafe {
            raw::sws_scale(
                self.ctx,
                src_ptrs.as_ptr(),
                src_strides.as_ptr(),
                0,
                self.src_h as c_int,
                dst_ptrs.as_mut_ptr(),
                dst_strides.as_mut_ptr(),
            )
        };
        if out_h != self.dst_h as c_int {
            return Err(format!(
                "sws_scale returned height {out_h}, expected {}",
                self.dst_h
            ));
        }
        Ok(())
    }

    /// Convenience helper creating a temporary `SwsOracle` and scaling one frame.
    ///
    /// FFmpeg reads and writes aligned copies of the frames, because `libswscale` picks other
    /// routines for unaligned ones: those of FFmpeg 6.1 crash or round differently.
    pub fn scale_frame(
        src: &CpuFrameRef<'_>,
        dst: &mut CpuFrameMut<'_>,
        flags: c_int,
    ) -> Result<(), String> {
        let mut oracle = Self::new(
            src.width(),
            src.height(),
            src.format(),
            dst.width(),
            dst.height(),
            dst.format(),
            flags,
        )?;
        let mut aligned_src = AlignedFrame::new(src.width(), src.height(), src.format())?;
        aligned_src.copy_from(src);
        let mut aligned_dst = AlignedFrame::new(dst.width(), dst.height(), dst.format())?;
        oracle.scale(&aligned_src.as_ref()?, &mut aligned_dst.as_mut()?)?;
        aligned_dst.copy_to(dst);
        Ok(())
    }
}

/// A frame whose rows start at multiples of 64 bytes and have at least 64 bytes of padding.
struct AlignedFrame {
    width: u32,
    height: u32,
    format: PixelFormat,
    data: Vec<u8>,
    /// Bytes in `data` before the first aligned one.
    offset: usize,
    row_bytes: Vec<usize>,
    strides: Vec<usize>,
    lengths: Vec<usize>,
}

impl AlignedFrame {
    const ALIGNMENT: usize = 64;

    fn new(width: u32, height: u32, format: PixelFormat) -> Result<Self, String> {
        let (layouts, count) = format
            .plane_layouts(width, height)
            .map_err(|e| e.to_string())?;
        let layouts = &layouts[..count];
        let row_bytes: Vec<_> = layouts.iter().map(|l| l.width_bytes).collect();
        let strides: Vec<_> = row_bytes
            .iter()
            .map(|bytes| (bytes + Self::ALIGNMENT).next_multiple_of(Self::ALIGNMENT))
            .collect();
        let lengths: Vec<_> = layouts
            .iter()
            .zip(&strides)
            .map(|(l, stride)| l.height * stride)
            .collect();
        let data = vec![0; lengths.iter().sum::<usize>() + Self::ALIGNMENT];
        let offset = data.as_ptr().align_offset(Self::ALIGNMENT);
        Ok(Self {
            width,
            height,
            format,
            data,
            offset,
            row_bytes,
            strides,
            lengths,
        })
    }

    fn as_ref(&self) -> Result<CpuFrameRef<'_>, String> {
        let mut rest = &self.data[self.offset..];
        let mut planes = Vec::new();
        for &length in &self.lengths {
            let (plane, after) = rest.split_at(length);
            planes.push(plane);
            rest = after;
        }
        CpuFrameRef::new(self.width, self.height, self.format, &planes, &self.strides)
            .map_err(|e| e.to_string())
    }

    fn as_mut(&mut self) -> Result<CpuFrameMut<'_>, String> {
        let mut rest = &mut self.data[self.offset..];
        let mut planes = Vec::new();
        for &length in &self.lengths {
            let (plane, after) = rest.split_at_mut(length);
            planes.push(plane);
            rest = after;
        }
        CpuFrameMut::new(self.width, self.height, self.format, planes, &self.strides)
            .map_err(|e| e.to_string())
    }

    fn copy_from(&mut self, frame: &CpuFrameRef<'_>) {
        let mut start = self.offset;
        for (i, &bytes) in self.row_bytes.iter().enumerate() {
            let rows = self.data[start..][..self.lengths[i]].chunks_mut(self.strides[i]);
            for (to, from) in rows.zip(frame.plane(i).chunks(frame.stride(i))) {
                to[..bytes].copy_from_slice(&from[..bytes]);
            }
            start += self.lengths[i];
        }
    }

    fn copy_to(&self, frame: &mut CpuFrameMut<'_>) {
        let mut start = self.offset;
        for (i, &bytes) in self.row_bytes.iter().enumerate() {
            let stride = frame.stride(i);
            let rows = self.data[start..][..self.lengths[i]].chunks(self.strides[i]);
            for (from, to) in rows.zip(frame.planes_mut_split()[i].chunks_mut(stride)) {
                to[..bytes].copy_from_slice(&from[..bytes]);
            }
            start += self.lengths[i];
        }
    }
}

impl Drop for SwsOracle {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: `self.ctx` was created by `sws_getContext` and is freed exactly once here.
            unsafe {
                raw::sws_freeContext(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

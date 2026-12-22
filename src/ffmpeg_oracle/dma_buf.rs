//! Shares pictures in GPU memory between FFmpeg and this library.

use std::ffi::{c_int, c_void};
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::ptr;
use std::sync::Arc;

use super::codec::{Handle, check, copy_frame, new_frame, to_av_frame, upload, vaapi_surfaces};
use super::{raw, silence_logs};
use crate::dma_buf::{DmaBuf, DmaBufPlane};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};

/// Copies `frame` to GPU memory with FFmpeg, and shares the result.
pub fn export_dma_buf(frame: &CpuFrameRef<'_>) -> Result<DmaBuf, String> {
    silence_logs();
    let size = (frame.width(), frame.height());
    let format = match frame.format() {
        PixelFormat::Nv12 => *b"NV12",
        PixelFormat::Bgra => *b"AR24",
        PixelFormat::Rgba => *b"AB24",
        format => return Err(format!("cannot share {format:?}")),
    };
    let surfaces = vaapi_surfaces(frame.format(), size, 1)?;
    let surface = upload(&surfaces, &to_av_frame(frame)?)?;
    let shared = new_frame()?;
    // SAFETY: both frames are valid. A mapped frame in this format points to a descriptor, whose
    // file descriptors are open as long as the frame exists.
    unsafe {
        (*shared.ptr()).format = raw::AVPixelFormat_AV_PIX_FMT_DRM_PRIME;
        let flags = raw::AV_HWFRAME_MAP_READ as c_int;
        let result = raw::av_hwframe_map(shared.ptr(), surface.ptr(), flags);
        check("av_hwframe_map", result)?;
        let descriptor = &*(*shared.ptr()).data[0].cast::<raw::AVDRMFrameDescriptor>();
        let objects = &descriptor.objects[..descriptor.nb_objects as usize];
        let memory = objects.iter().map(|object| {
            let fd = BorrowedFd::borrow_raw(object.fd).try_clone_to_owned();
            fd.map(Arc::new).map_err(|error| error.to_string())
        });
        let memory = memory.collect::<Result<Vec<Arc<OwnedFd>>, _>>()?;
        // FFmpeg describes each plane as a layer.
        let layers = &descriptor.layers[..descriptor.nb_layers as usize];
        let planes = layers.iter().flat_map(|layer| {
            layer.planes[..layer.nb_planes as usize]
                .iter()
                .map(|plane| DmaBufPlane {
                    fd: Arc::clone(&memory[plane.object_index as usize]),
                    offset: plane.offset as u32,
                    stride: plane.pitch as u32,
                })
        });
        Ok(DmaBuf::new(
            size.0,
            size.1,
            u32::from_le_bytes(format),
            objects[0].format_modifier,
            planes.collect(),
        ))
    }
}

/// Reads an NV12 picture with FFmpeg, including cropped rows and columns.
pub fn read_dma_buf(picture: &DmaBuf) -> Result<CpuFrame, String> {
    silence_logs();
    let size = (picture.width, picture.height);
    let surfaces = vaapi_surfaces(PixelFormat::Nv12, size, 0)?;
    let fd = &picture.planes.first().ok_or("no planes")?.fd;
    if !picture
        .planes
        .iter()
        .all(|plane| Arc::ptr_eq(&plane.fd, fd))
    {
        return Err("FFmpeg only reads planes in the same memory".into());
    }
    // SAFETY: the type consists of integers.
    let mut descriptor: raw::AVDRMFrameDescriptor = unsafe { std::mem::zeroed() };
    descriptor.nb_layers = 1;
    let layer = &mut descriptor.layers[0];
    layer.format = picture.format;
    layer.nb_planes = picture.planes.len() as c_int;
    descriptor.nb_objects = 1;
    descriptor.objects[0].fd = fd.as_raw_fd();
    descriptor.objects[0].format_modifier = picture.modifier;
    for (i, plane) in picture.planes.iter().enumerate() {
        layer.planes[i].offset = plane.offset as isize;
        layer.planes[i].pitch = plane.stride as isize;
    }

    // SAFETY: all frames are valid. The shared one points to a valid descriptor, which outlives the
    // mapping, because `surface` is dropped first.
    unsafe {
        let shared = to_drm_frame(&mut descriptor, size)?;
        let (surface, copy) = (new_frame()?, new_frame()?);
        let f = &mut *surface.ptr();
        f.format = raw::AVPixelFormat_AV_PIX_FMT_VAAPI;
        f.hw_frames_ctx = raw::av_buffer_ref(surfaces.ptr());
        let flags = raw::AV_HWFRAME_MAP_READ as c_int;
        let result = raw::av_hwframe_map(surface.ptr(), shared.ptr(), flags);
        check("av_hwframe_map", result)?;
        (*copy.ptr()).format = raw::AVPixelFormat_AV_PIX_FMT_NV12;
        check(
            "av_hwframe_transfer_data",
            raw::av_hwframe_transfer_data(copy.ptr(), surface.ptr(), 0),
        )?;
        Ok(copy_frame(&*copy.ptr())?.frame)
    }
}

/// Returns a frame that refers to a DMA-BUF.
///
/// # Safety
///
/// `descriptor` must be valid, and exist as long as the frame and everything it is mapped to.
pub(super) unsafe fn to_drm_frame(
    descriptor: &mut raw::AVDRMFrameDescriptor,
    (width, height): (u32, u32),
) -> Result<Handle<raw::AVFrame>, String> {
    let frame = new_frame()?;
    // SAFETY: the frame is valid and empty. The caller guarantees that the descriptor is.
    unsafe {
        let f = &mut *frame.ptr();
        f.format = raw::AVPixelFormat_AV_PIX_FMT_DRM_PRIME;
        f.width = width as c_int;
        f.height = height as c_int;
        f.data[0] = ptr::from_mut(descriptor).cast();
        let len = size_of_val(descriptor);
        // FFmpeg can only map frames with reference counts.
        f.buf[0] = raw::av_buffer_create(f.data[0], len, Some(keep), ptr::null_mut(), 0);
    }
    Ok(frame)
}

/// Does nothing when a buffer that Rust owns is not used anymore.
unsafe extern "C" fn keep(_: *mut c_void, _: *mut u8) {}

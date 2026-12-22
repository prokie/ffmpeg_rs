//! Shares pictures in GPU memory between FFmpeg and this library.

use std::os::windows::io::{BorrowedHandle, OwnedHandle};

use super::codec::{Handle, check, copy_frame, hardware_frames, new_frame, to_av_frame, upload};
use super::{raw, silence_logs};
use crate::d3d11::{Device, SharedTexture};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};

/// `D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET`.
const BIND_FLAGS: u32 = 0x8 | 0x20;
/// `D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE`.
const SHARED_FLAGS: u32 = 0x2 | 0x800;

/// Creates a source of textures on a new device of FFmpeg, and returns it with the device.
fn textures(
    format: PixelFormat,
    size: (u32, u32),
) -> Result<(Handle<raw::AVBufferRef>, Device), String> {
    let mut device = std::ptr::null_mut();
    let textures = hardware_frames(
        raw::AVHWDeviceType_AV_HWDEVICE_TYPE_D3D11VA,
        raw::AVPixelFormat_AV_PIX_FMT_D3D11,
        format,
        size,
        // Without a pool, each picture has its own texture.
        0,
        // SAFETY: these are the types of the contexts for Direct3D 11.
        |frames| unsafe {
            let context = &mut *frames.hwctx.cast::<raw::AVD3D11VAFramesContext>();
            context.BindFlags = BIND_FLAGS;
            context.MiscFlags = SHARED_FLAGS;
            let context = &*(*frames.device_ctx)
                .hwctx
                .cast::<raw::AVD3D11VADeviceContext>();
            device = context.device.cast();
        },
    )?;
    // SAFETY: the device exists as long as `textures`.
    let device = unsafe { Device::from_raw(device) }.map_err(|e| e.to_string())?;
    Ok((textures, device))
}

/// Copies `frame` to GPU memory with FFmpeg, and shares the result.
pub fn export_texture(frame: &CpuFrameRef<'_>) -> Result<OwnedHandle, String> {
    silence_logs();
    let (textures, device) = textures(frame.format(), (frame.width(), frame.height()))?;
    let texture = upload(&textures, &to_av_frame(frame)?)?;
    device.wait().map_err(|e| e.to_string())?;
    // SAFETY: frames of this format contain a texture of the device and the index of the picture.
    let shared = unsafe {
        let data = (*texture.ptr()).data;
        SharedTexture::from_raw(&device, data[0].cast(), data[1] as u32)
    };
    shared
        .and_then(|shared| shared.export())
        .map_err(|e| e.to_string())
}

/// Reads an NV12 picture of the given size with FFmpeg.
pub fn read_texture(handle: BorrowedHandle<'_>, size: (u32, u32)) -> Result<CpuFrame, String> {
    silence_logs();
    let (textures, device) = textures(PixelFormat::Nv12, size)?;
    let shared = SharedTexture::open(&device, handle).map_err(|e| e.to_string())?;
    let (texture, copy) = (new_frame()?, new_frame()?);
    // SAFETY: all frames are valid. The texture belongs to the device, and outlives its use.
    unsafe {
        let f = &mut *texture.ptr();
        f.format = raw::AVPixelFormat_AV_PIX_FMT_D3D11;
        (f.width, f.height) = (size.0 as i32, size.1 as i32);
        f.hw_frames_ctx = raw::av_buffer_ref(textures.ptr());
        f.data[0] = shared.as_raw().cast();
        (*copy.ptr()).format = raw::AVPixelFormat_AV_PIX_FMT_NV12;
        check(
            "av_hwframe_transfer_data",
            raw::av_hwframe_transfer_data(copy.ptr(), texture.ptr(), 0),
        )?;
        Ok(copy_frame(&*copy.ptr())?.frame)
    }
}

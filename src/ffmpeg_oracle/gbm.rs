//! Pictures in memory that GBM allocates, as for compositors. FFmpeg writes and reads them.

use std::ffi::{CString, c_int, c_void};
use std::fs::{self, File, OpenOptions};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use super::codec::{
    Handle, check, copy_frame, frames_on_device, new_frame, open_device, to_av_frame,
};
use super::dma_buf::to_drm_frame;
use super::{raw, silence_logs};
use crate::dma_buf::{DmaBuf, DmaBufPlane, LINEAR, fourcc, memory_size};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};
use crate::linux::SharedLibrary;

/// `GBM_BO_USE_RENDERING`
const USE_RENDERING: u32 = 4;

type CreateWithModifiers =
    unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const u64, u32, u32) -> *mut c_void;

/// Opens the first GPU that the user can access.
fn open_device_file() -> Result<(PathBuf, File), String> {
    let entries = fs::read_dir("/dev/dri").map_err(|error| error.to_string())?;
    let paths = entries.flatten().map(|entry| entry.path());
    let mut paths = paths.filter(|path| path.to_string_lossy().contains("renderD"));
    paths
        .find_map(|path| {
            let file = OpenOptions::new().read(true).write(true).open(&path).ok()?;
            Some((path, file))
        })
        .ok_or("no access to /dev/dri/renderD*".into())
}

/// Allocates pictures in GPU memory.
pub struct Gbm {
    device: *mut c_void,
    /// The device file, which has to stay open.
    _file: File,
    destroy_device: unsafe extern "C" fn(*mut c_void),
    create: CreateWithModifiers,
    destroy: unsafe extern "C" fn(*mut c_void),
    modifier: unsafe extern "C" fn(*mut c_void) -> u64,
    plane_count: unsafe extern "C" fn(*mut c_void) -> c_int,
    fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    offset: unsafe extern "C" fn(*mut c_void, c_int) -> u32,
    stride: unsafe extern "C" fn(*mut c_void, c_int) -> u32,
}

impl Gbm {
    /// Opens the first GPU that the user can access.
    #[allow(clippy::missing_transmute_annotations)] // The fields declare the types.
    pub fn open() -> Result<Self, String> {
        let (_, file) = open_device_file()?;
        let library = SharedLibrary::open(c"libgbm.so.1").ok_or("GBM is not installed")?;
        let find = |name: &str| library.symbol(name).ok_or("GBM is too old");
        // SAFETY: these are the addresses of the functions with these names, which have the declared
        // signatures. The file is a GPU.
        unsafe {
            let create_device: unsafe extern "C" fn(c_int) -> *mut c_void =
                std::mem::transmute(find("gbm_create_device\0")?);
            let gbm = Self {
                destroy_device: std::mem::transmute(find("gbm_device_destroy\0")?),
                create: std::mem::transmute(find("gbm_bo_create_with_modifiers2\0")?),
                destroy: std::mem::transmute(find("gbm_bo_destroy\0")?),
                modifier: std::mem::transmute(find("gbm_bo_get_modifier\0")?),
                plane_count: std::mem::transmute(find("gbm_bo_get_plane_count\0")?),
                fd: std::mem::transmute(find("gbm_bo_get_fd_for_plane\0")?),
                offset: std::mem::transmute(find("gbm_bo_get_offset\0")?),
                stride: std::mem::transmute(find("gbm_bo_get_stride_for_plane\0")?),
                device: create_device(file.as_raw_fd()),
                _file: file,
            };
            (!gbm.device.is_null())
                .then_some(gbm)
                .ok_or("gbm_create_device failed".into())
        }
    }

    /// Allocates a picture with a DRM format, in one of the given memory layouts.
    pub fn allocate(
        &self,
        (width, height): (u32, u32),
        format: &[u8; 4],
        modifiers: &[u64],
    ) -> Result<DmaBuf, String> {
        let format = fourcc(format);
        // SAFETY: the device exists as long as `self`, and so does the picture until it is destroyed.
        // The file descriptors belong to the caller, and keep the memory.
        unsafe {
            let count = modifiers.len() as u32;
            let list = modifiers.as_ptr();
            let picture = (self.create)(
                self.device,
                width,
                height,
                format,
                list,
                count,
                USE_RENDERING,
            );
            if picture.is_null() {
                return Err("gbm_bo_create_with_modifiers2 failed".into());
            }
            // All planes are in the same memory.
            let fd = (self.fd)(picture, 0);
            let fd = (fd >= 0).then(|| Arc::new(OwnedFd::from_raw_fd(fd)));
            let modifier = (self.modifier)(picture);
            let planes = (0..(self.plane_count)(picture)).filter_map(|i| {
                Some(DmaBufPlane {
                    fd: Arc::clone(fd.as_ref()?),
                    offset: (self.offset)(picture, i),
                    stride: (self.stride)(picture, i),
                })
            });
            let planes: Vec<_> = planes.collect();
            (self.destroy)(picture);
            Ok(DmaBuf::new(width, height, format, modifier, planes))
        }
    }

    /// Allocates an NV12 picture with separate memory for each plane.
    pub fn allocate_planes(
        &self,
        (width, height): (u32, u32),
        modifiers: &[u64],
    ) -> Result<DmaBuf, String> {
        let y = self.allocate((width, height), b"R8  ", modifiers)?;
        let size = (width.div_ceil(2), height.div_ceil(2));
        let uv = self.allocate(size, b"GR88", &[y.modifier])?;
        let planes = [y.planes, uv.planes].concat();
        Ok(DmaBuf::new(
            width,
            height,
            fourcc(b"NV12"),
            y.modifier,
            planes,
        ))
    }
}

impl Drop for Gbm {
    fn drop(&mut self) {
        // SAFETY: the device exists, and all pictures were destroyed.
        unsafe { (self.destroy_device)(self.device) };
    }
}

/// FFmpeg's Vulkan device.
struct VulkanDevice(Handle<raw::AVBufferRef>);

// SAFETY: reference counts are atomic, and the device is not bound to a thread.
unsafe impl Send for VulkanDevice {}

/// Opens FFmpeg's Vulkan device if this was not done before, and reserves it.
fn lock_vulkan_device() -> MutexGuard<'static, Result<VulkanDevice, String>> {
    static DEVICE: LazyLock<Mutex<Result<VulkanDevice, String>>> = LazyLock::new(|| {
        silence_logs();
        let device = open_device(raw::AVHWDeviceType_AV_HWDEVICE_TYPE_VULKAN, Some(c"0"));
        Mutex::new(device.map(VulkanDevice))
    });
    DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Opens the device for [`write_dma_buf`], which stays open.
///
/// This has to be called before anything else uses Vulkan. NVIDIA's driver crashes if FFmpeg opens
/// its device while another thread creates a Vulkan instance, and doesn't let FFmpeg open a device
/// after the process has used Vulkan for encoding.
pub fn prepare_vulkan() {
    drop(lock_vulkan_device());
}

/// Copies `frame` to `picture` with FFmpeg's support for Vulkan. The planes must be at the start of
/// their memory, because FFmpeg writes to a wrong position on NVIDIA GPUs otherwise.
///
/// About 1 % of FFmpeg 6.1's writes are lost on NVIDIA GPUs, without an error. The picture stays
/// black, and FFmpeg reads it like that too. The reason may be that FFmpeg creates the image without
/// `VK_IMAGE_USAGE_TRANSFER_DST_BIT`. Such writes are repeated.
pub fn write_dma_buf(picture: &DmaBuf, frame: &CpuFrameRef<'_>) -> Result<(), String> {
    for _ in 0..5 {
        if try_write_dma_buf(picture, frame)? {
            return Ok(());
        }
    }
    Err("FFmpeg doesn't write the picture".into())
}

/// Copies `frame` to `picture`, and returns whether FFmpeg reads the same samples afterwards.
fn try_write_dma_buf(picture: &DmaBuf, frame: &CpuFrameRef<'_>) -> Result<bool, String> {
    silence_logs();
    if picture.planes.iter().any(|plane| plane.offset != 0) {
        return Err("a plane is not at the start of its memory".into());
    }
    let device = lock_vulkan_device();
    let device = device.as_ref().map_err(String::clone)?;
    let frames = frames_on_device(
        &device.0,
        raw::AVPixelFormat_AV_PIX_FMT_VULKAN,
        frame.format(),
        (picture.width, picture.height),
        0,
        |_| {},
    )?;
    let formats: &[&[u8; 4]] = match frame.format() {
        PixelFormat::Nv12 => &[b"R8  ", b"GR88"],
        PixelFormat::Bgra => &[b"AR24"],
        PixelFormat::Rgba => &[b"AB24"],
        format => return Err(format!("cannot share {format:?}")),
    };
    // SAFETY: the type consists of integers.
    let mut descriptor: raw::AVDRMFrameDescriptor = unsafe { std::mem::zeroed() };
    descriptor.nb_objects = formats.len() as c_int;
    descriptor.nb_layers = formats.len() as c_int;
    for (i, (plane, format)) in picture.planes.iter().zip(formats).enumerate() {
        let object = &mut descriptor.objects[i];
        object.fd = plane.fd.as_raw_fd();
        object.size = memory_size(&plane.fd).map_err(|error| error.to_string())? as _;
        object.format_modifier = picture.modifier;
        let layer = &mut descriptor.layers[i];
        layer.format = fourcc(format);
        layer.nb_planes = 1;
        layer.planes[0].object_index = i as c_int;
        layer.planes[0].pitch = plane.stride as isize;
    }
    let source = to_av_frame(frame)?;
    let (layouts, count) = frame
        .format()
        .plane_layouts(frame.width(), frame.height())
        .map_err(|error| error.to_string())?;
    // SAFETY: all frames are valid. The descriptor outlives the mapping, because `target` is dropped
    // first. FFmpeg allocates `copy` with the size and format of `frame`.
    unsafe {
        let shared = to_drm_frame(&mut descriptor, (picture.width, picture.height))?;
        let target = new_frame()?;
        let f = &mut *target.ptr();
        f.format = raw::AVPixelFormat_AV_PIX_FMT_VULKAN;
        f.hw_frames_ctx = raw::av_buffer_ref(frames.ptr());
        let flags = raw::AV_HWFRAME_MAP_READ | raw::AV_HWFRAME_MAP_WRITE;
        let result = raw::av_hwframe_map(target.ptr(), shared.ptr(), flags as c_int);
        check("av_hwframe_map", result)?;
        let result = raw::av_hwframe_transfer_data(target.ptr(), source.ptr(), 0);
        check("av_hwframe_transfer_data", result)?;
        // FFmpeg only waits for the GPU when it copies in the other direction. Until then, `source`
        // is still being read.
        let copy = new_frame()?;
        let result = raw::av_hwframe_transfer_data(copy.ptr(), target.ptr(), 0);
        check("av_hwframe_transfer_data", result)?;
        let copy = &*copy.ptr();
        Ok((0..count).all(|p| {
            let rows = frame.plane(p).chunks(frame.stride(p));
            let mut rows = rows.take(layouts[p].height).enumerate();
            rows.all(|(y, row)| {
                let start = copy.data[p].offset(y as isize * copy.linesize[p] as isize);
                let len = layouts[p].width_bytes;
                std::slice::from_raw_parts(start, len) == &row[..len]
            })
        }))
    }
}

/// Reads an NV12 picture whose layout is linear with FFmpeg, including cropped rows and columns.
pub fn read_linear_dma_buf(picture: &DmaBuf) -> Result<CpuFrame, String> {
    silence_logs();
    let [y, uv] = &picture.planes[..] else {
        return Err("not NV12".into());
    };
    if picture.modifier != LINEAR || !Arc::ptr_eq(&y.fd, &uv.fd) {
        return Err("not linear, or in different memory".into());
    }
    let (path, _) = open_device_file()?;
    let path = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: the type consists of integers.
    let mut descriptor: raw::AVDRMFrameDescriptor = unsafe { std::mem::zeroed() };
    descriptor.nb_objects = 1;
    descriptor.objects[0].fd = y.fd.as_raw_fd();
    descriptor.objects[0].size = memory_size(&y.fd).map_err(|error| error.to_string())? as _;
    descriptor.nb_layers = 1;
    let layer = &mut descriptor.layers[0];
    layer.format = picture.format;
    layer.nb_planes = 2;
    for (target, plane) in layer.planes.iter_mut().zip([y, uv]) {
        target.offset = plane.offset as isize;
        target.pitch = plane.stride as isize;
    }
    let device = open_device(raw::AVHWDeviceType_AV_HWDEVICE_TYPE_DRM, Some(&path))?;
    let frames = frames_on_device(
        &device,
        raw::AVPixelFormat_AV_PIX_FMT_DRM_PRIME,
        PixelFormat::Nv12,
        (picture.width, picture.height),
        0,
        |_| {},
    )?;
    // SAFETY: all frames are valid, and the descriptor outlives the copy.
    unsafe {
        let shared = to_drm_frame(&mut descriptor, (picture.width, picture.height))?;
        (*shared.ptr()).hw_frames_ctx = raw::av_buffer_ref(frames.ptr());
        let copy = new_frame()?;
        (*copy.ptr()).format = raw::AVPixelFormat_AV_PIX_FMT_NV12;
        let result = raw::av_hwframe_transfer_data(copy.ptr(), shared.ptr(), 0);
        check("av_hwframe_transfer_data", result)?;
        Ok(copy_frame(&*copy.ptr())?.frame)
    }
}

/// Writes `frame` to `picture` with the CPU. The layout must be linear, or one of NVIDIA's
/// block-linear ones, which `drm_fourcc.h` describes as `DRM_FORMAT_MOD_NVIDIA_BLOCK_LINEAR_2D`.
///
/// Unlike [`write_dma_buf`], this doesn't depend on the driver, and supports planes at all positions.
pub fn write_dma_buf_with_cpu(picture: &DmaBuf, frame: &CpuFrameRef<'_>) -> Result<(), String> {
    const VENDOR: u64 = 3;
    let is_linear = picture.modifier == LINEAR;
    if !is_linear && (picture.modifier >> 56 != VENDOR || picture.modifier & 0x10 == 0) {
        return Err(format!("unknown layout {:#x}", picture.modifier));
    }
    // Blocks consist of rows of 64 bytes, and are stored one after the other. This is how the CPU
    // sees them, but the GPU stores each 8 rows in another order.
    let max_block_height = 8usize << (picture.modifier & 15);
    let (layouts, count) = frame
        .format()
        .plane_layouts(frame.width(), frame.height())
        .map_err(|error| error.to_string())?;
    for (p, (plane, layout)) in picture.planes.iter().zip(&layouts[..count]).enumerate() {
        // NVIDIA's driver uses smaller blocks if the whole plane fits into one.
        let block_height = layout.height.next_power_of_two().clamp(8, max_block_height);
        let len = memory_size(&plane.fd).map_err(|error| error.to_string())?;
        let mut memory = Mapping::new(&plane.fd, len)?;
        let memory = &mut memory.bytes_mut()[plane.offset as usize..];
        for (y, row) in frame.plane(p).chunks(frame.stride(p)).enumerate() {
            if y == layout.height {
                break;
            }
            if is_linear {
                memory[y * plane.stride as usize..][..layout.width_bytes]
                    .copy_from_slice(&row[..layout.width_bytes]);
                continue;
            }
            let block_row = y / block_height * (plane.stride as usize / 64);
            for (i, samples) in row[..layout.width_bytes].chunks(64).enumerate() {
                let start = ((block_row + i) * block_height + y % block_height) * 64;
                memory[start..][..samples.len()].copy_from_slice(samples);
            }
        }
    }
    Ok(())
}

/// A DMA-BUF that the CPU can access.
struct Mapping {
    data: *mut u8,
    len: usize,
}

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        len: usize,
        protection: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, len: usize) -> c_int;
}

impl Mapping {
    fn new(fd: &OwnedFd, len: usize) -> Result<Self, String> {
        const READ_WRITE: c_int = 3;
        const SHARED: c_int = 1;
        // SAFETY: this creates a new mapping, which doesn't affect other memory.
        let data = unsafe { mmap(ptr::null_mut(), len, READ_WRITE, SHARED, fd.as_raw_fd(), 0) };
        if data.addr() == usize::MAX {
            return Err("mmap failed".into());
        }
        Ok(Self {
            data: data.cast(),
            len,
        })
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the memory is mapped until `self` is dropped. The tests don't use it at the same
        // time in other ways.
        unsafe { std::slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the memory was mapped with this size.
        unsafe { munmap(self.data.cast(), self.len) };
    }
}

//! Decoded pictures, and copies to CPU memory and to shared memory.

use std::fmt;
use std::ops::Deref;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::commands::{COPY_READ, COPY_WRITE, CPU_READ, Commands, DECODE, Recorder, transition};
use super::device::{DECODE_USAGE, Device, QueueKind};
use super::dma_buf;
use super::ffi::*;
use super::memory::{Buffer, BufferLayout, GpuBuffer, Image};
use super::profile::Profile;
use crate::bitstream::CropRect;
use crate::dma_buf::{DmaBuf, DmaBufPlane, LINEAR, fourcc};
use crate::error::Result;
use crate::frame::{CpuFrame, PixelFormat};

/// How decoded pictures are stored whenever no commands are being executed.
pub(super) const DECODED_LAYOUT: u32 = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR;

/// Reuses pictures of the same size, because allocating them is slow.
#[derive(Clone)]
pub(super) struct ImagePool(Arc<PoolState>);

struct PoolState {
    /// Copies pictures. Dropped first, which waits for the GPU.
    copy: Mutex<Option<Commands>>,
    device: Device,
    profile: Profile,
    size: (u32, u32),
    free: Mutex<Vec<Image>>,
    /// Used for all copies to CPU memory.
    download: Mutex<Option<Buffer>>,
    /// Memory for shared copies that is not in use.
    free_exports: Mutex<Vec<Export>>,
}

impl ImagePool {
    pub(super) fn new(device: &Device, profile: Profile, size: (u32, u32)) -> Self {
        Self(Arc::new(PoolState {
            copy: Mutex::default(),
            device: device.clone(),
            profile,
            size,
            free: Mutex::default(),
            download: Mutex::default(),
            free_exports: Mutex::default(),
        }))
    }

    /// Returns a picture that nothing else uses. It goes back to the pool when it is dropped.
    pub(super) fn acquire(&self) -> Result<PooledImage> {
        let free = lock(&self.0.free).pop();
        let image = match free {
            Some(image) => image,
            None => Image::new(&self.0.device, self.0.profile, DECODE_USAGE, self.0.size)?,
        };
        Ok(PooledImage {
            image: Some(image),
            pool: self.clone(),
        })
    }
}

/// Locks a mutex whose content is valid even if another thread panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A picture that is currently not in its pool.
///
/// Decoders keep it until the GPU has written it, so the GPU doesn't use pictures in the pool.
pub(super) struct PooledImage {
    /// Present until this is dropped.
    image: Option<Image>,
    pool: ImagePool,
}

impl Deref for PooledImage {
    type Target = Image;

    fn deref(&self) -> &Image {
        self.image.as_ref().expect("only taken when dropped")
    }
}

impl Drop for PooledImage {
    fn drop(&mut self) {
        lock(&self.pool.0.free).extend(self.image.take());
    }
}

impl PoolState {
    /// Waits until `image` is decoded, and copies it to `target`. `finish` records what follows the
    /// copy.
    ///
    /// # Safety
    ///
    /// The picture must have been submitted for decoding before. `target` must be a buffer with the
    /// size of `layout` that nothing else uses, and exist as long as `self`. `finish` must only
    /// record valid commands.
    unsafe fn copy(
        &self,
        image: &Image,
        target: VkBuffer,
        layout: &BufferLayout,
        finish: impl FnOnce(&Recorder<'_>),
    ) -> Result<()> {
        let mut commands = lock(&self.copy);
        let commands = match &mut *commands {
            Some(commands) => commands,
            none => none.insert(Commands::new(&self.device, QueueKind::Decode)?),
        };
        let regions = image.copy_regions(layout);
        // SAFETY: the picture is stored in `DECODED_LAYOUT` by all commands before and after these
        // ones. The caller guarantees the rest. The call to `wait` makes sure that the picture
        // exists until the commands were executed, unless the GPU doesn't respond.
        unsafe {
            commands.run(None, |recorder| {
                let functions = &recorder.device.0.functions;
                let copied = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                let before = transition(image, (DECODED_LAYOUT, DECODE), (copied, COPY_READ));
                recorder.barrier(None, &[before]);
                (functions.vkCmdCopyImageToBuffer)(
                    recorder.buffer,
                    image.handle(),
                    copied,
                    target,
                    regions.len() as u32,
                    regions.as_ptr(),
                );
                let after = transition(image, (copied, COPY_READ), (DECODED_LAYOUT, DECODE));
                recorder.barrier(None, &[after]);
                finish(recorder);
            })?;
        }
        commands.wait()
    }
}

/// Memory for a copy that other APIs and processes can use.
struct Export {
    buffer: GpuBuffer,
    fd: Arc<OwnedFd>,
}

/// Memory of a shared copy, which goes back to the pool when it is dropped.
struct PooledExport {
    /// Present until this is dropped.
    export: Option<Export>,
    pool: ImagePool,
}

impl Drop for PooledExport {
    fn drop(&mut self) {
        lock(&self.pool.0.free_exports).extend(self.export.take());
    }
}

/// The distance between rows of shared copies is a multiple of this, which other GPUs may need.
const EXPORT_ALIGNMENT: u32 = 256;

/// A decoded NV12 picture in GPU memory.
///
/// Clones refer to the same picture. The decoder reuses the memory when all of them are dropped.
#[derive(Clone)]
pub struct ImageFrame {
    image: Arc<PooledImage>,
    crop: CropRect,
}

impl fmt::Debug for ImageFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageFrame")
            .field("width", &self.width())
            .field("height", &self.height())
            .finish_non_exhaustive()
    }
}

impl ImageFrame {
    /// `coded_size` is the size of the video before cropping, and may be smaller than the image.
    pub(super) fn new(image: Arc<PooledImage>, coded_size: (u32, u32), crop: CropRect) -> Self {
        let size = image.size();
        Self {
            crop: CropRect {
                right: crop.right + size.0.saturating_sub(coded_size.0),
                bottom: crop.bottom + size.1.saturating_sub(coded_size.1),
                ..crop
            },
            image,
        }
    }

    pub(super) fn image(&self) -> &Arc<PooledImage> {
        &self.image
    }

    /// Returns the width of the visible part of the picture in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.crop.apply(self.image.size()).0
    }

    /// Returns the height of the visible part of the picture in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.crop.apply(self.image.size()).1
    }

    /// Waits until the picture is decoded, and copies its visible part to CPU memory.
    pub fn to_cpu(&self) -> Result<CpuFrame> {
        let (width, height) = (self.width(), self.height());
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12)?;
        let (layouts, _) = PixelFormat::Nv12.plane_layouts(width, height)?;

        let pool = &self.image.pool.0;
        let layout = BufferLayout::new(pool.size, 1);
        let mut download = lock(&pool.download);
        let download = match &mut *download {
            Some(download) => download,
            none => {
                let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                none.insert(Buffer::new(&pool.device, None, usage, layout.len)?)
            }
        };
        // SAFETY: decoders submit pictures before they return them. The buffer has the right size,
        // is locked, and stays in the pool. The GPU has finished writing to it after the copy.
        let source = unsafe {
            pool.copy(&self.image, download.handle(), &layout, |recorder| {
                recorder.barrier(Some((COPY_WRITE, CPU_READ)), &[]);
            })?;
            download.bytes()
        };
        let source_stride = layout.stride as usize;
        let planes = [source, &source[layout.chroma_offset..]];
        for (i, plane) in planes.into_iter().enumerate() {
            // Both planes have one byte per column, but half of the rows are missing in UV.
            let top = self.crop.top as usize >> i;
            let left = self.crop.left as usize & !i;
            let stride = frame.stride(i);
            let rows = plane.chunks(source_stride).skip(top);
            let target_rows = frame.plane_mut(i).chunks_mut(stride);
            for (row, target) in rows.zip(target_rows).take(layouts[i].height) {
                let len = layouts[i].width_bytes;
                target[..len].copy_from_slice(&row[left..][..len]);
            }
        }
        Ok(frame)
    }
    /// Waits until the picture is decoded, and copies it to memory that other APIs and processes can
    /// use. The GPU cannot decode to such memory.
    ///
    /// The memory is reused when the result and all its clones are dropped.
    ///
    /// Returns [`Error::NotAvailable`](crate::Error::NotAvailable) if the driver doesn't support it,
    /// or if the user has no access to the GPU's device file (`/dev/dri/renderD*`).
    pub fn export_dma_buf(&self) -> Result<DmaBuf> {
        let pool = &self.image.pool;
        let device = &pool.0.device;
        dma_buf::sharing(device)?;
        let (width, height) = pool.0.size;
        let layout = BufferLayout::new((width, height), EXPORT_ALIGNMENT);
        let free = lock(&pool.0.free_exports).pop();
        let export = match free {
            Some(export) => export,
            None => {
                let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                let buffer = GpuBuffer::exportable(device, usage, layout.len)?;
                let fd = Arc::new(dma_buf::export(device, buffer.memory())?);
                Export { buffer, fd }
            }
        };
        let buffer = export.buffer.handle();
        let plane = |offset: usize| DmaBufPlane {
            fd: Arc::clone(&export.fd),
            offset: offset as u32,
            stride: layout.stride,
        };
        let planes = vec![plane(0), plane(layout.chroma_offset)];
        let source = PooledExport {
            export: Some(export),
            pool: pool.clone(),
        };
        // SAFETY: decoders submit pictures before they return them. The buffer has the right size,
        // is not in the pool, and goes back to it if this fails.
        unsafe {
            pool.0.copy(&self.image, buffer, &layout, |recorder| {
                dma_buf::release_buffer(recorder, QueueKind::Decode, buffer);
            })?;
        }
        Ok(DmaBuf {
            crop: self.crop,
            _source: Some(Arc::new(source)),
            ..DmaBuf::new(width, height, fourcc(b"NV12"), LINEAR, planes)
        })
    }
}

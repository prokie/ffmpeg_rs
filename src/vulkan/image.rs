//! Decoded pictures, and copies to CPU memory.

use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::commands::{COPY_READ, COPY_WRITE, CPU_READ, Commands, DECODE, transition};
use super::device::{DECODE_USAGE, Device};
use super::ffi::*;
use super::memory::{Buffer, Image};
use super::profile::{Operation, Profile};
use crate::bitstream::CropRect;
use crate::error::Result;
use crate::frame::{CpuFrame, PixelFormat};

/// How decoded pictures are stored whenever no commands are being executed.
pub(super) const DECODED_LAYOUT: u32 = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR;

/// Reuses pictures of the same size, because allocating them is slow.
#[derive(Clone)]
pub(super) struct ImagePool(Arc<PoolState>);

struct PoolState {
    device: Device,
    profile: Profile,
    size: (u32, u32),
    free: Mutex<Vec<Image>>,
    /// Used for all copies to CPU memory.
    download: Mutex<Option<Download>>,
}

impl ImagePool {
    pub(super) fn new(device: &Device, profile: Profile, size: (u32, u32)) -> Self {
        Self(Arc::new(PoolState {
            device: device.clone(),
            profile,
            size,
            free: Mutex::default(),
            download: Mutex::default(),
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

/// Copies pictures to CPU memory.
struct Download {
    // Dropped before the memory it writes to.
    commands: Commands,
    buffer: Buffer,
}

impl Download {
    fn new(device: &Device, size: (u32, u32)) -> Result<Self> {
        let (len, _) = Image::buffer_layout(size);
        Ok(Self {
            commands: Commands::new(device, Operation::Decode)?,
            buffer: Buffer::new(device, None, VK_BUFFER_USAGE_TRANSFER_DST_BIT, len)?,
        })
    }

    /// Waits until `image` is decoded, and returns its planes, whose rows have no gaps.
    fn read(&mut self, image: &Image) -> Result<&[u8]> {
        let regions = image.copy_regions();
        // SAFETY: the picture was submitted for decoding before, and is stored in `DECODED_LAYOUT`
        // by all commands before and after these ones. The buffer has space for all of it. Both
        // exist until the commands were executed, because of the call to `wait` and the order of
        // the fields.
        unsafe {
            self.commands.run(|recorder| {
                let functions = &recorder.device.0.functions;
                let copied = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                let before = transition(image, (DECODED_LAYOUT, DECODE), (copied, COPY_READ));
                recorder.barrier(None, &[before]);
                (functions.vkCmdCopyImageToBuffer)(
                    recorder.buffer,
                    image.handle(),
                    copied,
                    self.buffer.handle(),
                    regions.len() as u32,
                    regions.as_ptr(),
                );
                let after = transition(image, (copied, COPY_READ), (DECODED_LAYOUT, DECODE));
                recorder.barrier(Some((COPY_WRITE, CPU_READ)), &[after]);
            })?;
        }
        self.commands.wait()?;
        // SAFETY: the GPU has finished writing.
        Ok(unsafe { self.buffer.bytes() })
    }
}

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
        let mut download = lock(&pool.download);
        let download = match &mut *download {
            Some(download) => download,
            none => none.insert(Download::new(&pool.device, pool.size)?),
        };
        let source = download.read(&self.image)?;
        let (_, chroma_offset) = Image::buffer_layout(pool.size);
        let source_stride = pool.size.0 as usize;
        for (i, plane) in [source, &source[chroma_offset..]].into_iter().enumerate() {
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
}

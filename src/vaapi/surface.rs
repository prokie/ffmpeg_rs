//! Pictures in GPU memory, and copies between GPU and CPU memory.

use std::ffi::c_uint;
use std::fmt;
use std::ops::Deref;
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::display::{Display, Mapping, va};
use super::ffi::*;
use crate::bitstream::CropRect;
use crate::error::{Error, Result};
use crate::frame::{CpuFrame, PixelFormat};

/// Returns a four-character code as used by VA-API and DRM.
pub(super) const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

pub(super) const NV12: u32 = fourcc(b"NV12");

/// A picture in GPU memory.
pub(super) struct Surface {
    display: Display,
    id: VASurfaceID,
    format: u32,
    width: u32,
    height: u32,
}

impl Surface {
    /// Allocates an NV12 picture.
    pub(super) fn new(display: &Display, width: u32, height: u32) -> Result<Self> {
        // SAFETY: there are no additional attributes.
        unsafe { Self::create(display, NV12, (width, height), &[]) }
    }

    /// Creates a surface with additional attributes. The format is NV12 or 32-bit RGB.
    ///
    /// # Safety
    ///
    /// Pointers in the attributes must be valid.
    pub(super) unsafe fn create(
        display: &Display,
        format: u32,
        (width, height): (u32, u32),
        attributes: &[VASurfaceAttrib],
    ) -> Result<Self> {
        let rt_format = if format == NV12 {
            VA_RT_FORMAT_YUV420
        } else {
            VA_RT_FORMAT_RGB32
        };
        let mut attributes = [
            &[integer_attribute(VASurfaceAttribPixelFormat, format)],
            attributes,
        ]
        .concat();
        let mut id = VA_INVALID_ID;
        // SAFETY: the attribute pointer and count belong together, and there is space for the
        // identifier of one surface. The caller guarantees that the attributes are valid.
        unsafe {
            va!(
                display,
                vaCreateSurfaces(
                    rt_format,
                    width,
                    height,
                    &mut id,
                    1,
                    attributes.as_mut_ptr(),
                    attributes.len() as c_uint,
                )
            )?;
        }
        Ok(Self {
            display: display.clone(),
            id,
            format,
            width,
            height,
        })
    }

    pub(super) fn display(&self) -> &Display {
        &self.display
    }

    pub(super) fn id(&self) -> VASurfaceID {
        self.id
    }

    /// Returns the VA-API name of the pixel format.
    pub(super) fn format(&self) -> u32 {
        self.format
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Waits until the GPU has finished all operations on this surface.
    pub(super) fn sync(&self) -> Result<()> {
        // SAFETY: the surface exists.
        unsafe { va!(self.display, vaSyncSurface(self.id)) }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: the surface exists and is not used anymore.
        let _ = unsafe { va!(self.display, vaDestroySurfaces(&mut self.id, 1)) };
    }
}

/// Returns a surface attribute with an integer value.
pub(super) fn integer_attribute(type_: c_uint, value: u32) -> VASurfaceAttrib {
    VASurfaceAttrib {
        type_,
        flags: VA_SURFACE_ATTRIB_SETTABLE,
        value: VAGenericValue {
            type_: VAGenericValueTypeInteger,
            value: VAGenericValueUnion {
                i: value.cast_signed(),
            },
        },
    }
}

/// An NV12 picture in CPU memory that the driver can copy to and from surfaces.
pub(super) struct Image {
    display: Display,
    image: VAImage,
}

impl Image {
    pub(super) fn new(display: &Display, width: u32, height: u32) -> Result<Self> {
        let mut format = VAImageFormat {
            fourcc: NV12,
            byte_order: 1, // VA_LSB_FIRST
            bits_per_pixel: 12,
            ..Default::default()
        };
        let mut image = VAImage::default();
        // SAFETY: both structs are valid, and `image` is written by the driver.
        unsafe {
            va!(
                display,
                vaCreateImage(&mut format, width as _, height as _, &mut image)
            )?;
        }
        Ok(Self {
            display: display.clone(),
            image,
        })
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.image.width.into(), self.image.height.into())
    }

    /// Copies `surface`, which must have the same size, to this image.
    pub(super) fn download(&mut self, surface: &Surface) -> Result<()> {
        surface.sync()?;
        let (width, height) = self.size();
        // SAFETY: the surface and the image exist, and the driver checks their sizes.
        unsafe {
            va!(
                self.display,
                vaGetImage(surface.id, 0, 0, width, height, self.image.image_id)
            )
        }
    }

    /// Copies this image to `surface`, which must have the same size.
    pub(super) fn upload(&self, surface: &Surface) -> Result<()> {
        let (width, height) = self.size();
        // SAFETY: the surface and the image exist, and the driver checks their sizes.
        unsafe {
            va!(
                self.display,
                vaPutImage(
                    surface.id,
                    self.image.image_id,
                    0,
                    0,
                    width,
                    height,
                    0,
                    0,
                    width,
                    height,
                )
            )
        }
    }

    /// Calls `access` with the Y and UV planes and their strides.
    pub(super) fn with_planes<R>(
        &mut self,
        access: impl FnOnce([(&mut [u8], usize); 2]) -> R,
    ) -> Result<R> {
        let mapping = Mapping::new(&self.display, self.image.buf)?;
        // SAFETY: the buffer of an image has `data_size` bytes and is initialized by the driver.
        // The mapping and `&mut self` prevent other uses of it until this function returns.
        let data = unsafe {
            std::slice::from_raw_parts_mut(mapping.data.cast::<u8>(), self.image.data_size as usize)
        };
        let [y_offset, uv_offset, _] = self.image.offsets.map(|offset| offset as usize);
        let [y_stride, uv_stride, _] = self.image.pitches.map(|pitch| pitch as usize);
        let (y_len, uv_len) = {
            let height = usize::from(self.image.height);
            (y_stride * height, uv_stride * height.div_ceil(2))
        };
        if self.image.num_planes != 2
            || uv_offset < y_offset + y_len
            || data.len() < uv_offset + uv_len
            || y_stride < self.image.width.into()
            || uv_stride < self.image.width.into()
        {
            return Err(Error::Driver {
                function: "vaCreateImage",
                message: "unexpected memory layout",
            });
        }
        let (y, uv) = data.split_at_mut(uv_offset);
        Ok(access([
            (&mut y[y_offset..][..y_len], y_stride),
            (&mut uv[..uv_len], uv_stride),
        ]))
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: the image exists and is not used anymore. This frees its buffer too.
        let _ = unsafe { va!(self.display, vaDestroyImage(self.image.image_id)) };
    }
}

/// Reuses surfaces of the same size, because allocating them is slow.
#[derive(Clone)]
pub(super) struct SurfacePool(Arc<PoolState>);

struct PoolState {
    display: Display,
    width: u32,
    height: u32,
    free: Mutex<Vec<Surface>>,
    /// Used for all copies to CPU memory.
    image: Mutex<Option<Image>>,
}

impl SurfacePool {
    pub(super) fn new(display: &Display, width: u32, height: u32) -> Self {
        Self(Arc::new(PoolState {
            display: display.clone(),
            width,
            height,
            free: Mutex::default(),
            image: Mutex::default(),
        }))
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.0.width, self.0.height)
    }

    /// Returns a surface that nothing else uses. It goes back to the pool when it is dropped.
    pub(super) fn acquire(&self) -> Result<PooledSurface> {
        let free = lock(&self.0.free).pop();
        let surface = match free {
            Some(surface) => surface,
            None => Surface::new(&self.0.display, self.0.width, self.0.height)?,
        };
        Ok(PooledSurface {
            surface: Some(surface),
            pool: self.clone(),
        })
    }
}

/// Locks a mutex whose content is valid even if another thread panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A surface that is currently not in its pool.
pub(super) struct PooledSurface {
    /// Present until this is dropped.
    surface: Option<Surface>,
    pool: SurfacePool,
}

impl Deref for PooledSurface {
    type Target = Surface;

    fn deref(&self) -> &Surface {
        self.surface.as_ref().expect("only taken when dropped")
    }
}

impl Drop for PooledSurface {
    fn drop(&mut self) {
        lock(&self.pool.0.free).extend(self.surface.take());
    }
}

/// A decoded NV12 picture in GPU memory.
///
/// Clones refer to the same picture. The decoder reuses the memory when all of them are dropped.
#[derive(Clone)]
pub struct SurfaceFrame {
    surface: Arc<PooledSurface>,
    crop: CropRect,
}

impl fmt::Debug for SurfaceFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SurfaceFrame")
            .field("width", &self.width())
            .field("height", &self.height())
            .finish_non_exhaustive()
    }
}

impl SurfaceFrame {
    pub(super) fn new(surface: Arc<PooledSurface>, crop: CropRect) -> Self {
        Self { surface, crop }
    }

    /// Returns the width of the visible part of the picture in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.crop.apply(self.surface.size()).0
    }

    /// Returns the height of the visible part of the picture in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.crop.apply(self.surface.size()).1
    }

    pub(super) fn surface(&self) -> &Arc<PooledSurface> {
        &self.surface
    }

    pub(super) fn crop(&self) -> CropRect {
        self.crop
    }

    /// Waits until the picture is decoded, and copies its visible part to CPU memory.
    pub fn to_cpu(&self) -> Result<CpuFrame> {
        let (width, height) = (self.width(), self.height());
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12)?;
        let (layouts, _) = PixelFormat::Nv12.plane_layouts(width, height)?;

        let pool = &self.surface.pool.0;
        let mut image = lock(&pool.image);
        let image = match &mut *image {
            Some(image) => image,
            none => none.insert(Image::new(&pool.display, pool.width, pool.height)?),
        };
        image.download(&self.surface)?;
        image.with_planes(|planes| {
            for (i, (source, source_stride)) in planes.into_iter().enumerate() {
                // Both planes have one byte per column, but half of the rows are missing in UV.
                let top = self.crop.top as usize >> i;
                let left = self.crop.left as usize & !i;
                let stride = frame.stride(i);
                let rows = source.chunks(source_stride).skip(top);
                let target_rows = frame.plane_mut(i).chunks_mut(stride);
                for (row, target) in rows.zip(target_rows).take(layouts[i].height) {
                    let len = layouts[i].width_bytes;
                    target[..len].copy_from_slice(&row[left..][..len]);
                }
            }
        })?;
        Ok(frame)
    }
}

/// Returns a surface attribute with a pointer value.
pub(super) fn pointer_attribute<T>(type_: c_uint, value: &mut T) -> VASurfaceAttrib {
    VASurfaceAttrib {
        type_,
        flags: VA_SURFACE_ATTRIB_SETTABLE,
        value: VAGenericValue {
            type_: VAGenericValueTypePointer,
            value: VAGenericValueUnion {
                p: ptr::from_mut(value).cast(),
            },
        },
    }
}

//! Sharing pictures in GPU memory with other APIs and processes, without copying them.

use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use super::display::{Display, va};
use super::ffi::*;
use super::surface::{NV12, Surface, SurfaceFrame, fourcc, integer_attribute, pointer_attribute};
use crate::bitstream::CropRect;
use crate::error::{Error, Result};
use crate::frame::{MAX_DIMENSION, PixelFormat};

/// `DRM_FORMAT_MOD_LINEAR`: rows are stored one after the other.
const LINEAR: u64 = 0;

/// Pixel formats with the DRM name, the VA-API name, and the format that has the same layout.
/// Alpha channels are ignored.
const FORMATS: [(u32, u32, PixelFormat); 5] = [
    (NV12, NV12, PixelFormat::Nv12),
    (fourcc(b"XR24"), fourcc(b"BGRX"), PixelFormat::Bgra),
    (fourcc(b"AR24"), fourcc(b"BGRA"), PixelFormat::Bgra),
    (fourcc(b"XB24"), fourcc(b"RGBX"), PixelFormat::Rgba),
    (fourcc(b"AB24"), fourcc(b"RGBA"), PixelFormat::Rgba),
];

/// A picture in GPU memory, described like in the Linux DRM subsystem.
///
/// Screen capture (PipeWire), compositors (Wayland), Vulkan, and EGL use the same description.
///
/// The kernel makes GPU operations wait for earlier ones that write to the picture, except if they
/// were submitted with explicit synchronization. In that case, wait for them before using the
/// picture.
#[derive(Debug, Clone)]
pub struct DmaBuf {
    /// Width of the picture in pixels, including cropped columns.
    pub width: u32,
    /// Height of the picture in pixels, including cropped rows.
    pub height: u32,
    /// The part of the picture that is not visible.
    pub crop: CropRect,
    /// Pixel format as a DRM four-character code (`DRM_FORMAT_*`).
    pub format: u32,
    /// Memory layout (`DRM_FORMAT_MOD_*`).
    pub modifier: u64,
    /// The planes of the format, followed by additional ones that `modifier` may require.
    pub planes: Vec<DmaBufPlane>,
    /// Prevents the decoder from reusing the memory.
    _source: Option<SurfaceFrame>,
}

/// A plane of a [`DmaBuf`].
#[derive(Debug, Clone)]
pub struct DmaBufPlane {
    /// The memory that contains the plane. Planes in the same memory share the descriptor.
    pub fd: Arc<OwnedFd>,
    /// Position of the plane in the memory, in bytes.
    pub offset: u32,
    /// Distance between the starts of rows, in bytes.
    pub stride: u32,
}

impl DmaBuf {
    /// Describes a picture without cropping.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        format: u32,
        modifier: u64,
        planes: Vec<DmaBufPlane>,
    ) -> Self {
        Self {
            width,
            height,
            crop: CropRect::default(),
            format,
            modifier,
            planes,
            _source: None,
        }
    }

    /// Returns the size of the visible part of the picture.
    #[must_use]
    pub fn visible_size(&self) -> (u32, u32) {
        self.crop.apply((self.width, self.height))
    }

    /// Checks the description, and returns the VA-API name of the format.
    fn validate(&self) -> Result<u32> {
        let (width, height) = (self.width, self.height);
        let invalid = |reason| Error::InvalidDimensions {
            width,
            height,
            reason,
        };
        let (_, va_format, format) = FORMATS
            .into_iter()
            .find(|&(drm_format, ..)| drm_format == self.format)
            .ok_or(Error::Unsupported("pixel format of a DMA-BUF"))?;
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(invalid("dimension exceeds MAX_DIMENSION"));
        }
        let (visible_width, visible_height) = self.visible_size();
        if visible_width == 0 || visible_height == 0 {
            return Err(invalid("nothing is visible"));
        }
        let (layouts, expected) = format.plane_layouts(width, height)?;
        if !(expected..=4).contains(&self.planes.len()) {
            return Err(Error::InvalidPlaneCount {
                format,
                expected,
                actual: self.planes.len(),
            });
        }
        for (i, plane) in self.planes.iter().enumerate() {
            let len = memory_size(&plane.fd)?;
            let mut required = plane.offset as usize + 1;
            // Only the driver knows where other layouts end.
            if self.modifier == LINEAR && i < expected {
                let layout = &layouts[i];
                let stride = plane.stride as usize;
                if stride < layout.width_bytes {
                    return Err(Error::InvalidStride {
                        plane: i,
                        stride,
                        min_stride: layout.width_bytes,
                    });
                }
                let last_row = stride.saturating_mul(layout.height - 1);
                required = last_row.saturating_add(plane.offset as usize + layout.width_bytes);
            }
            if len < required {
                return Err(Error::BufferTooSmall {
                    plane: i,
                    len,
                    required,
                });
            }
        }
        Ok(va_format)
    }
}

/// Returns the number of bytes that a DMA-BUF consists of.
fn memory_size(fd: &OwnedFd) -> Result<usize> {
    let size = fd
        .try_clone()
        .and_then(|fd| File::from(fd).seek(SeekFrom::End(0)))
        .map_err(|_| Error::NotAvailable("the file descriptor is not a DMA-BUF"))?;
    Ok(size.try_into().unwrap_or(usize::MAX))
}

impl Surface {
    /// Creates a surface that uses the memory of `picture`.
    pub(super) fn import(display: &Display, picture: &DmaBuf) -> Result<Self> {
        let format = picture.validate()?;
        let mut descriptor = VADRMPRIMESurfaceDescriptor {
            fourcc: format,
            width: picture.width,
            height: picture.height,
            num_layers: 1,
            ..Default::default()
        };
        let layer = &mut descriptor.layers[0];
        layer.drm_format = picture.format;
        layer.num_planes = picture.planes.len() as u32;
        let mut memory: Vec<&Arc<OwnedFd>> = Vec::new();
        for (i, plane) in picture.planes.iter().enumerate() {
            let known = memory.iter().position(|fd| Arc::ptr_eq(fd, &plane.fd));
            let index = known.unwrap_or_else(|| {
                memory.push(&plane.fd);
                memory.len() - 1
            });
            layer.object_index[i] = index as u32;
            layer.offset[i] = plane.offset;
            layer.pitch[i] = plane.stride;
        }
        descriptor.num_objects = memory.len() as u32;
        for (object, fd) in descriptor.objects.iter_mut().zip(memory) {
            *object = VADRMObject {
                fd: fd.as_raw_fd(),
                size: memory_size(fd)?.try_into().unwrap_or(u32::MAX),
                drm_format_modifier: picture.modifier,
            };
        }

        let attributes = [
            integer_attribute(
                VASurfaceAttribMemoryType,
                VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
            ),
            pointer_attribute(VASurfaceAttribExternalBufferDescriptor, &mut descriptor),
        ];
        // SAFETY: the pointer refers to `descriptor`, which has the type that belongs to the memory
        // type. The driver only uses it and the file descriptors in it until the function returns.
        unsafe {
            Self::create(
                display,
                format,
                (picture.width, picture.height),
                &attributes,
            )
        }
    }
}

impl SurfaceFrame {
    /// Waits until the picture is decoded, and shares its memory.
    ///
    /// The picture must not be modified, because the decoder may still refer to it. The decoder
    /// reuses the memory when the result and all its clones are dropped.
    pub fn export_dma_buf(&self) -> Result<DmaBuf> {
        let surface = self.surface();
        surface.sync()?;
        let mut descriptor = VADRMPRIMESurfaceDescriptor::default();
        // SAFETY: the surface exists, and the descriptor has the type that belongs to the memory
        // type.
        unsafe {
            va!(
                surface.display(),
                vaExportSurfaceHandle(
                    surface.id(),
                    VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                    VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
                    (&raw mut descriptor).cast(),
                )
            )?;
        }
        let objects = &descriptor.objects[..descriptor.num_objects.min(4) as usize];
        let memory: Vec<_> = objects
            .iter()
            // SAFETY: the driver opened these file descriptors for the caller.
            .map(|object| Arc::new(unsafe { OwnedFd::from_raw_fd(object.fd) }))
            .collect();
        let layer = &descriptor.layers[0];
        let planes = (0..layer.num_planes.min(4) as usize).map(|i| {
            Some(DmaBufPlane {
                fd: Arc::clone(memory.get(layer.object_index[i] as usize)?),
                offset: layer.offset[i],
                stride: layer.pitch[i],
            })
        });
        let planes = planes.collect::<Option<Vec<_>>>();
        let (Some(planes), Some(object), 1) = (planes, objects.first(), descriptor.num_layers)
        else {
            return Err(Error::Driver {
                function: "vaExportSurfaceHandle",
                message: "unexpected memory layout",
            });
        };
        let (width, height) = surface.size();
        Ok(DmaBuf {
            width,
            height,
            crop: self.crop(),
            format: layer.drm_format,
            modifier: object.drm_format_modifier,
            planes,
            _source: Some(self.clone()),
        })
    }
}

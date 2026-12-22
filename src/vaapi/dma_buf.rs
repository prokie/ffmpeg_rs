//! Sharing surfaces with other APIs and processes, without copying them.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use super::display::{Display, va};
use super::ffi::*;
use super::surface::{NV12, Surface, SurfaceFrame, integer_attribute, pointer_attribute};
use crate::dma_buf::{DmaBuf, DmaBufPlane, fourcc, memory_size};
use crate::error::{Error, Result};

/// DRM names of pixel formats with the VA-API names.
const VA_FORMATS: [(u32, u32); 5] = [
    (NV12, NV12),
    (fourcc(b"XR24"), fourcc(b"BGRX")),
    (fourcc(b"AR24"), fourcc(b"BGRA")),
    (fourcc(b"XB24"), fourcc(b"RGBX")),
    (fourcc(b"AB24"), fourcc(b"RGBA")),
];

impl Surface {
    /// Creates a surface that uses the memory of `picture`.
    pub(super) fn import(display: &Display, picture: &DmaBuf) -> Result<Self> {
        picture.validate()?;
        let format = VA_FORMATS
            .into_iter()
            .find(|&(drm_format, _)| drm_format == picture.format)
            .map(|(_, va_format)| va_format)
            .ok_or(Error::Unsupported("pixel format of a DMA-BUF"))?;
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
            _source: Some(Arc::new(self.clone())),
        })
    }
}

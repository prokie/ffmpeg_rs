//! Pictures in memory that other APIs and processes use too.

use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::ptr;

use super::commands::{Access, COPY_WRITE, NO_ACCESS, Recorder, SHADER_READ};
use super::device::{Candidate, Device, QueueKind, list};
use super::ffi::*;
use super::memory::{Object, WHOLE_IMAGE, allocate, bind_image, create_image};
use crate::dma_buf::{DmaBuf, DmaBufPlane, LINEAR, memory_size, pixel_format};
use crate::error::{Error, Result};
use crate::frame::PixelFormat;

/// Extensions for sharing pictures.
pub(super) const EXTENSIONS: [&CStr; 4] = [
    c"VK_KHR_external_memory_fd",
    c"VK_EXT_external_memory_dma_buf",
    c"VK_EXT_image_drm_format_modifier",
    c"VK_EXT_queue_family_foreign",
];

const HANDLE_TYPE: u32 = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

/// How shared pictures are used.
const IMPORT_USAGE: u32 = VK_IMAGE_USAGE_SAMPLED_BIT;

/// GPUs can only read pictures whose rows start at multiples of this.
const STRIDE_ALIGNMENT: u32 = 32;

/// How shared pictures are stored while the GPU reads them.
pub(super) const IMPORTED_LAYOUT: u32 = VK_IMAGE_LAYOUT_GENERAL;

/// What the driver needs for sharing pictures.
pub(super) struct Sharing {
    pub(super) functions: DmaBufFunctions,
    pub(super) layouts: Vec<Layout>,
}

/// A memory layout in which pictures can be imported.
#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    format: u32,
    modifier: u64,
    max_size: (u32, u32),
}

/// Returns the formats of the images that a picture is imported as.
///
/// NV12 is imported as one image for each plane, because NVIDIA's driver only supports linear images
/// with several planes.
fn image_formats(format: PixelFormat) -> &'static [u32] {
    match format {
        PixelFormat::Nv12 => &[VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM],
        PixelFormat::Bgra => &[VK_FORMAT_B8G8R8A8_UNORM],
        PixelFormat::Rgba => &[VK_FORMAT_R8G8B8A8_UNORM],
        PixelFormat::Yuyv | PixelFormat::Yuv420p | PixelFormat::Yuv444p => &[],
    }
}

/// Returns the layouts in which pictures can be imported, or `None` if the driver can't share
/// pictures.
pub(super) fn layouts(candidate: &Candidate<'_>, extensions: &[String]) -> Option<Vec<Layout>> {
    let has = |name: &CStr| extensions.iter().any(|e| e.as_bytes() == name.to_bytes());
    if !EXTENSIONS.iter().all(|name| has(name)) || !can_export(candidate) {
        return None;
    }
    let formats = [PixelFormat::Nv12, PixelFormat::Bgra, PixelFormat::Rgba];
    let formats = formats.into_iter().flat_map(image_formats);
    let layouts = formats.flat_map(|&format| {
        let modifiers = modifiers(candidate, format).into_iter();
        // Additional planes contain information about compression.
        let modifiers = modifiers.filter(|m| m.drmFormatModifierPlaneCount == 1);
        modifiers.filter_map(move |m| layout(candidate, format, m.drmFormatModifier))
    });
    Some(layouts.collect())
}

/// Returns whether buffers can be shared.
fn can_export(candidate: &Candidate<'_>) -> bool {
    let info = VkPhysicalDeviceExternalBufferInfo {
        usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        handleType: HANDLE_TYPE,
        ..Default::default()
    };
    let mut properties = VkExternalBufferProperties::default();
    // SAFETY: the device exists, and the structures are valid.
    unsafe {
        (candidate
            .functions
            .vkGetPhysicalDeviceExternalBufferProperties)(
            candidate.handle, &info, &mut properties
        );
    }
    let features = properties.externalMemoryProperties.externalMemoryFeatures;
    features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT != 0
}

/// Returns the memory layouts that the driver supports for a format in some way.
fn modifiers(candidate: &Candidate<'_>, format: u32) -> Vec<VkDrmFormatModifierPropertiesEXT> {
    let empty = VkDrmFormatModifierPropertiesEXT::default();
    let modifiers = list(empty, |count, modifiers| {
        let mut list = VkDrmFormatModifierPropertiesListEXT {
            drmFormatModifierCount: *count,
            pDrmFormatModifierProperties: modifiers,
            ..Default::default()
        };
        let mut properties = VkFormatProperties2 {
            pNext: ptr::from_mut(&mut list).cast(),
            ..Default::default()
        };
        // SAFETY: the device exists and supports the extension of the list, which has space for
        // `count` entries.
        unsafe {
            (candidate.functions.vkGetPhysicalDeviceFormatProperties2)(
                candidate.handle,
                format,
                &mut properties,
            );
        }
        *count = list.drmFormatModifierCount;
        VK_SUCCESS
    });
    modifiers.unwrap_or_default()
}

/// Returns a description of the memory layout, or `None` if pictures in it can't be imported.
fn layout(candidate: &Candidate<'_>, format: u32, modifier: u64) -> Option<Layout> {
    let external = VkPhysicalDeviceExternalImageFormatInfo {
        handleType: HANDLE_TYPE,
        ..Default::default()
    };
    let modifier_info = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
        pNext: ptr::from_ref(&external).cast(),
        drmFormatModifier: modifier,
        ..Default::default()
    };
    let info = VkPhysicalDeviceImageFormatInfo2 {
        pNext: ptr::from_ref(&modifier_info).cast(),
        format,
        type_: VK_IMAGE_TYPE_2D,
        tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        usage: IMPORT_USAGE,
        ..Default::default()
    };
    let mut external = VkExternalImageFormatProperties::default();
    let mut properties = VkImageFormatProperties2 {
        pNext: ptr::from_mut(&mut external).cast(),
        ..Default::default()
    };
    // SAFETY: the device exists and supports the extensions of the structures, which are valid.
    let result = unsafe {
        (candidate
            .functions
            .vkGetPhysicalDeviceImageFormatProperties2)(
            candidate.handle, &info, &mut properties
        )
    };
    let features = external.externalMemoryProperties.externalMemoryFeatures;
    let is_importable = features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT != 0;
    let max_size = properties.imageFormatProperties.maxExtent;
    (result == VK_SUCCESS && is_importable).then_some(Layout {
        format,
        modifier,
        max_size: (max_size.width, max_size.height),
    })
}

/// Returns what is needed for sharing pictures, or an error if the driver doesn't support it.
pub(super) fn sharing(device: &Device) -> Result<&Sharing> {
    device.0.sharing.as_ref().ok_or(Error::NotAvailable(
        "sharing pictures with Vulkan, which needs access to /dev/dri/renderD*",
    ))
}

impl Device {
    /// Returns the memory layouts (`DRM_FORMAT_MOD_*`) that
    /// [`Encoder::encode_dma_buf`](super::Encoder::encode_dma_buf) supports for a pixel format
    /// (`DRM_FORMAT_*`). There are none if the driver can't share pictures.
    ///
    /// Give them to whatever allocates the pictures, like PipeWire or GBM. NVIDIA's driver may
    /// choose a layout that Vulkan doesn't support otherwise.
    #[must_use]
    pub fn dma_buf_modifiers(&self, format: u32) -> Vec<u64> {
        let (Some(sharing), Some(format)) = (&self.0.sharing, pixel_format(format)) else {
            return Vec::new();
        };
        let Some((&first, others)) = image_formats(format).split_first() else {
            return Vec::new();
        };
        let has = |format: u32, modifier: u64| {
            let mut layouts = sharing.layouts.iter();
            layouts.any(|layout| (layout.format, layout.modifier) == (format, modifier))
        };
        let layouts = sharing.layouts.iter().filter(|layout| {
            layout.format == first && others.iter().all(|&other| has(other, layout.modifier))
        });
        layouts.map(|layout| layout.modifier).collect()
    }
}

/// Returns a file descriptor for memory that was allocated for being shared.
pub(super) fn export(device: &Device, memory: VkDeviceMemory) -> Result<OwnedFd> {
    let functions = &sharing(device)?.functions;
    let info = VkMemoryGetFdInfoKHR {
        memory,
        handleType: HANDLE_TYPE,
        ..Default::default()
    };
    let mut fd = -1;
    // SAFETY: the memory exists, and the file descriptor is written to a local variable. The driver
    // opens it for the caller.
    unsafe {
        let result = (functions.vkGetMemoryFdKHR)(device.0.handle, &info, &mut fd);
        check("vkGetMemoryFdKHR", result)?;
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

/// Lets others use a buffer after it was written by a copy in a queue of this kind.
///
/// # Safety
///
/// The buffer must exist until the commands were executed.
pub(super) unsafe fn release_buffer(recorder: &Recorder<'_>, queue: QueueKind, buffer: VkBuffer) {
    let Ok(family) = recorder.device.queue_family(queue) else {
        return;
    };
    let barrier = VkBufferMemoryBarrier2 {
        srcStageMask: COPY_WRITE.0,
        srcAccessMask: COPY_WRITE.1,
        srcQueueFamilyIndex: family,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_FOREIGN_EXT,
        buffer,
        size: VK_WHOLE_SIZE,
        ..Default::default()
    };
    let info = VkDependencyInfo {
        bufferMemoryBarrierCount: 1,
        pBufferMemoryBarriers: &barrier,
        ..Default::default()
    };
    // SAFETY: the command buffer is being recorded, and the structures are valid.
    unsafe { (recorder.device.0.functions.vkCmdPipelineBarrier2)(recorder.buffer, &info) };
}

/// A picture in memory of others.
pub(super) struct Import {
    planes: Vec<ImportedPlane>,
    pub(super) format: PixelFormat,
}

struct ImportedPlane {
    // Dropped in this order.
    view: Object,
    image: Object,
    _memory: Object,
}

impl Import {
    /// Waits until nothing writes to the picture anymore, and creates images that use its memory.
    pub(super) fn new(device: &Device, picture: &DmaBuf) -> Result<Self> {
        let sharing = sharing(device)?;
        let format = picture.validate()?;
        let image_formats = image_formats(format);
        if picture.planes.len() != image_formats.len() {
            return Err(Error::InvalidPlaneCount {
                format,
                expected: image_formats.len(),
                actual: picture.planes.len(),
            });
        }
        let (layouts, _) = format.plane_layouts(picture.width, picture.height)?;
        picture.wait_for_writers()?;
        let planes = picture.planes.iter().enumerate().map(|(i, plane)| {
            let image_format = image_formats[i];
            let mut supported = sharing.layouts.iter();
            let supported = supported
                .find(|l| (l.format, l.modifier) == (image_format, picture.modifier))
                .ok_or(Error::Unsupported("memory layout of a DMA-BUF"))?;
            let (row_len, height) = (layouts[i].width_bytes, layouts[i].height as u32);
            if (plane.stride as usize) < row_len {
                return Err(Error::InvalidStride {
                    plane: i,
                    stride: plane.stride as usize,
                    min_stride: row_len,
                });
            }
            // NVIDIA's driver ignores the distance between rows if the picture is divided into blocks.
            // So the images also contain what is between the rows.
            let width = match (picture.modifier, format) {
                (LINEAR, _) => picture.width.div_ceil(1 + i as u32),
                (_, PixelFormat::Nv12) => plane.stride / (1 + i as u32),
                _ => plane.stride / 4,
            };
            if width > supported.max_size.0 || height > supported.max_size.1 {
                return Err(Error::InvalidDimensions {
                    width: picture.width,
                    height: picture.height,
                    reason: "larger than the GPU can import",
                });
            }
            ImportedPlane::new(device, plane, (i, supported), (width, height))
        });
        Ok(Self {
            planes: planes.collect::<Result<_>>()?,
            format,
        })
    }

    /// Returns the views of all planes.
    pub(super) fn views(&self) -> impl ExactSizeIterator<Item = VkImageView> {
        self.planes.iter().map(|plane| plane.view.handle())
    }

    /// Takes the memory over from others for reading in shaders, or gives it back.
    ///
    /// # Safety
    ///
    /// The pictures must exist until the commands were executed.
    pub(super) unsafe fn change_owner(
        &self,
        recorder: &Recorder<'_>,
        queue: QueueKind,
        is_released: bool,
    ) {
        let Ok(family) = recorder.device.queue_family(queue) else {
            return;
        };
        let barriers = self.planes.iter().map(|plane| {
            let barrier = |(from, source): (Access, u32), (to, target): (Access, u32)| {
                VkImageMemoryBarrier2 {
                    srcStageMask: from.0,
                    srcAccessMask: from.1,
                    dstStageMask: to.0,
                    dstAccessMask: to.1,
                    oldLayout: IMPORTED_LAYOUT,
                    newLayout: IMPORTED_LAYOUT,
                    srcQueueFamilyIndex: source,
                    dstQueueFamilyIndex: target,
                    image: plane.image.handle(),
                    subresourceRange: WHOLE_IMAGE,
                    ..Default::default()
                }
            };
            let (others, own) = (
                (NO_ACCESS, VK_QUEUE_FAMILY_FOREIGN_EXT),
                (SHADER_READ, family),
            );
            if is_released {
                barrier(own, others)
            } else {
                barrier(others, own)
            }
        });
        let barriers: Vec<_> = barriers.collect();
        // SAFETY: the images exist, and others store them in this layout.
        unsafe { recorder.barrier(None, &barriers) };
    }
}

impl ImportedPlane {
    fn new(
        device: &Device,
        plane: &DmaBufPlane,
        (index, layout): (usize, &Layout),
        size: (u32, u32),
    ) -> Result<Self> {
        let functions = &sharing(device)?.functions;
        let create = |offset: u32| Self::create_image(device, layout, size, offset, plane.stride);
        let (image, mut requirements) = create(plane.offset)?;
        let subresource = VkImageSubresource {
            aspectMask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
            ..Default::default()
        };
        let mut actual = VkSubresourceLayout::default();
        // SAFETY: the image exists and has one plane, and the structures are valid.
        unsafe {
            (functions.vkGetImageSubresourceLayout)(
                device.0.handle,
                image.handle(),
                &subresource,
                &mut actual,
            );
        }
        // The driver doesn't say that it rounds the distance in linear pictures.
        if actual.rowPitch != plane.stride.into() || !plane.stride.is_multiple_of(STRIDE_ALIGNMENT)
        {
            return Err(Error::Unsupported("distance between rows of a DMA-BUF"));
        }
        // The driver has to know the size of everything that the GPU accesses, because the memory
        // could be too small for a wrong description.
        let offset = VkDeviceSize::from(plane.offset);
        let end = match offset {
            0 => requirements.size,
            _ => create(0)?.1.size + offset,
        };
        let len = memory_size(&plane.fd)?;
        if end > len as VkDeviceSize {
            return Err(Error::BufferTooSmall {
                plane: index,
                len,
                required: end as usize,
            });
        }
        // NVIDIA's driver forgets to add the offset. It then only maps the start of the plane, or
        // nothing. This is not solved by binding the memory at the offset instead, because some
        // offsets don't work then.
        if requirements.size < end {
            requirements.size = len as VkDeviceSize;
        }

        let fd = plane.fd.try_clone();
        let fd = fd.map_err(|_| Error::NotAvailable("a file descriptor for a DMA-BUF"))?;
        let mut properties = VkMemoryFdPropertiesKHR::default();
        // SAFETY: the file descriptor is open, and the structure is valid.
        check("vkGetMemoryFdPropertiesKHR", unsafe {
            (functions.vkGetMemoryFdPropertiesKHR)(
                device.0.handle,
                HANDLE_TYPE,
                fd.as_raw_fd(),
                &mut properties,
            )
        })?;
        requirements.memoryTypeBits &= properties.memoryTypeBits;
        let dedicated = VkMemoryDedicatedAllocateInfo {
            image: image.handle(),
            ..Default::default()
        };
        let import = VkImportMemoryFdInfoKHR {
            pNext: ptr::from_ref(&dedicated).cast(),
            handleType: HANDLE_TYPE,
            fd: fd.as_raw_fd(),
            ..Default::default()
        };
        // SAFETY: the extension is valid, and the memory is imported for this image, which doesn't
        // need more than there is.
        unsafe {
            let extension = ptr::from_ref(&import).cast();
            let memory = allocate(device, &requirements, &[0], extension)?;
            // The driver closes it from now on.
            let _ = fd.into_raw_fd();
            Ok(Self {
                view: bind_image(&image, &memory, layout.format)?,
                image,
                _memory: memory,
            })
        }
    }

    /// Creates an image without memory, and returns what the driver says about its memory.
    fn create_image(
        device: &Device,
        layout: &Layout,
        (width, height): (u32, u32),
        offset: u32,
        stride: u32,
    ) -> Result<(Object, VkMemoryRequirements)> {
        let plane = VkSubresourceLayout {
            offset: offset.into(),
            rowPitch: stride.into(),
            ..Default::default()
        };
        let external = VkExternalMemoryImageCreateInfo {
            handleTypes: HANDLE_TYPE,
            ..Default::default()
        };
        let modifier = VkImageDrmFormatModifierExplicitCreateInfoEXT {
            pNext: ptr::from_ref(&external).cast(),
            drmFormatModifier: layout.modifier,
            drmFormatModifierPlaneCount: 1,
            pPlaneLayouts: &plane,
            ..Default::default()
        };
        let info = VkImageCreateInfo {
            pNext: ptr::from_ref(&modifier).cast(),
            imageType: VK_IMAGE_TYPE_2D,
            format: layout.format,
            extent: VkExtent3D {
                width,
                height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: IMPORT_USAGE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            ..Default::default()
        };
        // SAFETY: the structures are valid.
        unsafe { create_image(device, &info) }
    }
}

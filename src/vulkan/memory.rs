//! Objects and memory of a device.

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use super::device::{Device, vk};
use super::ffi::*;
use super::profile::Profile;
use crate::error::{Error, Result};

/// An object that is destroyed when it is dropped.
///
/// The GPU must not use it anymore at that time.
pub(super) struct Object {
    device: Device,
    handle: VkObject,
    destroy: Destroy,
}

impl Object {
    /// Takes ownership of an object.
    ///
    /// # Safety
    ///
    /// `handle` must be an object of `device` that nothing else destroys, and `destroy` the function
    /// for its type.
    pub(super) unsafe fn new(device: &Device, handle: VkObject, destroy: Destroy) -> Self {
        Self {
            device: device.clone(),
            handle,
            destroy,
        }
    }

    pub(super) fn handle(&self) -> VkObject {
        self.handle
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: `new` guarantees that the function belongs to the object. The owner drops it only
        // when the GPU has finished.
        unsafe { (self.destroy)(self.device.0.handle, self.handle, ptr::null()) };
    }
}

/// Allocates memory of the first of the `kinds` of memory that is possible.
///
/// `extension` is null or a valid structure chain for the allocation.
fn allocate(
    device: &Device,
    requirements: &VkMemoryRequirements,
    kinds: &[u32],
    extension: Option<&VkMemoryDedicatedAllocateInfo>,
) -> Result<Object> {
    let memory_type = kinds
        .iter()
        .find_map(|&kind| device.memory_type(requirements.memoryTypeBits, kind))
        .ok_or(Error::NotAvailable("a suitable type of GPU memory"))?;
    let info = VkMemoryAllocateInfo {
        pNext: extension.map_or(ptr::null(), |extension| ptr::from_ref(extension).cast()),
        allocationSize: requirements.size,
        memoryTypeIndex: memory_type,
        ..Default::default()
    };
    let mut handle = 0;
    // SAFETY: the structures are valid, and the handle is written to a local variable. The memory
    // is freed with the right function.
    unsafe {
        vk!(device, vkAllocateMemory(&info, ptr::null(), &mut handle))?;
        Ok(Object::new(device, handle, device.0.functions.vkFreeMemory))
    }
}

/// Allocates memory for a video session, which only the GPU uses.
pub(super) fn allocate_for_session(
    device: &Device,
    requirements: &VkMemoryRequirements,
) -> Result<Object> {
    let kinds = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0];
    allocate(device, requirements, &kinds, None)
}

/// Memory that both the CPU and the GPU can access.
pub(super) struct Buffer {
    // Dropped before the memory.
    buffer: Object,
    _memory: Object,
    data: NonNull<u8>,
    size: usize,
}

// SAFETY: the memory is not bound to a thread, and only `&mut self` gives write access to it.
unsafe impl Send for Buffer {}

impl Buffer {
    /// Allocates memory. Bitstreams need the `profile` that they are used with.
    pub(super) fn new(
        device: &Device,
        profile: Option<Profile>,
        usage: u32,
        size: usize,
    ) -> Result<Self> {
        let create = |extension: *const c_void| {
            let info = VkBufferCreateInfo {
                pNext: extension,
                size: size as VkDeviceSize,
                usage,
                ..Default::default()
            };
            let mut handle = 0;
            // SAFETY: the structure is valid, and the handle is written to a local variable. The
            // buffer is destroyed with the right function.
            unsafe {
                vk!(device, vkCreateBuffer(&info, ptr::null(), &mut handle))?;
                let destroy = device.0.functions.vkDestroyBuffer;
                Ok(Object::new(device, handle, destroy))
            }
        };
        let buffer = match profile {
            Some(profile) => profile.with_list(|list| create(ptr::from_ref(list).cast())),
            None => create(ptr::null()),
        }?;
        let mut requirements = VkMemoryRequirements::default();
        // SAFETY: the buffer exists.
        unsafe {
            (device.0.functions.vkGetBufferMemoryRequirements)(
                device.0.handle,
                buffer.handle(),
                &mut requirements,
            );
        }
        let shared = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        // Reading memory that is not cached is very slow.
        let kinds = [shared | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, shared];
        let memory = allocate(device, &requirements, &kinds, None)?;
        let mut data = ptr::null_mut();
        // SAFETY: the memory was allocated for this buffer, and the CPU can access it. It stays
        // mapped until it is freed.
        unsafe {
            vk!(
                device,
                vkBindBufferMemory(buffer.handle(), memory.handle(), 0)
            )?;
            vk!(
                device,
                vkMapMemory(memory.handle(), 0, VK_WHOLE_SIZE, 0, &mut data)
            )?;
        }
        Ok(Self {
            buffer,
            _memory: memory,
            data: NonNull::new(data.cast()).ok_or(Error::Driver {
                function: "vkMapMemory",
                message: "no data",
            })?,
            size,
        })
    }

    pub(super) fn handle(&self) -> VkBuffer {
        self.buffer.handle()
    }

    pub(super) fn size(&self) -> usize {
        self.size
    }

    /// Returns the contents.
    ///
    /// # Safety
    ///
    /// The GPU must not write to the buffer while the result is used.
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: the memory is mapped and has this size. The caller guarantees that nothing
        // changes it.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }

    /// Returns the contents for writing. The GPU sees the changes in commands that are submitted
    /// later.
    ///
    /// # Safety
    ///
    /// The GPU must not use the buffer while the result is used.
    pub(super) unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the memory is mapped and has this size. The caller guarantees that nothing else
        // uses it.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.size) }
    }
}

/// An NV12 picture in GPU memory.
pub(super) struct Image {
    // Dropped in this order.
    view: Object,
    image: Object,
    _memory: Object,
    size: (u32, u32),
}

impl Image {
    /// Allocates a picture that is used by sessions with `profile`.
    pub(super) fn new(
        device: &Device,
        profile: Profile,
        usage: u32,
        (width, height): (u32, u32),
    ) -> Result<Self> {
        let image = profile.with_list(|profiles| {
            let info = VkImageCreateInfo {
                pNext: ptr::from_ref(profiles).cast(),
                imageType: VK_IMAGE_TYPE_2D,
                format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                extent: VkExtent3D {
                    width,
                    height,
                    depth: 1,
                },
                mipLevels: 1,
                arrayLayers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage,
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                ..Default::default()
            };
            let mut handle = 0;
            // SAFETY: the structure is valid, and the handle is written to a local variable. The
            // image is destroyed with the right function.
            unsafe {
                vk!(device, vkCreateImage(&info, ptr::null(), &mut handle))?;
                let destroy = device.0.functions.vkDestroyImage;
                Ok(Object::new(device, handle, destroy))
            }
        })?;
        let mut requirements = VkMemoryRequirements::default();
        // SAFETY: the image exists.
        unsafe {
            (device.0.functions.vkGetImageMemoryRequirements)(
                device.0.handle,
                image.handle(),
                &mut requirements,
            );
        }
        let dedicated = VkMemoryDedicatedAllocateInfo {
            image: image.handle(),
            ..Default::default()
        };
        let kinds = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT];
        let memory = allocate(device, &requirements, &kinds, Some(&dedicated))?;
        let view = VkImageViewCreateInfo {
            image: image.handle(),
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            subresourceRange: WHOLE_IMAGE,
            ..Default::default()
        };
        let mut handle = 0;
        // SAFETY: the memory was allocated for this image. The structure is valid, and the handle
        // is written to a local variable. The view is destroyed with the right function.
        let view = unsafe {
            vk!(
                device,
                vkBindImageMemory(image.handle(), memory.handle(), 0)
            )?;
            vk!(device, vkCreateImageView(&view, ptr::null(), &mut handle))?;
            Object::new(device, handle, device.0.functions.vkDestroyImageView)
        };
        Ok(Self {
            view,
            image,
            _memory: memory,
            size: (width, height),
        })
    }

    pub(super) fn handle(&self) -> VkImage {
        self.image.handle()
    }

    pub(super) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Describes the top left part of the picture that a video of size `coded_size` uses.
    pub(super) fn resource(&self, coded_size: (u32, u32)) -> VkVideoPictureResourceInfoKHR {
        VkVideoPictureResourceInfoKHR {
            codedExtent: VkExtent2D {
                width: coded_size.0,
                height: coded_size.1,
            },
            imageViewBinding: self.view.handle(),
            ..Default::default()
        }
    }

    /// Returns the number of bytes that the picture needs in a buffer with the layout of
    /// [`copy_regions`](Self::copy_regions), and the start of the second plane.
    pub(super) fn buffer_layout((width, height): (u32, u32)) -> (usize, usize) {
        let luma = width as usize * height as usize;
        (luma + luma / 2, luma)
    }

    /// Describes how to copy both planes between the picture and a buffer without gaps between
    /// rows.
    pub(super) fn copy_regions(&self) -> [VkBufferImageCopy; 2] {
        let (width, height) = self.size;
        let (_, chroma_offset) = Self::buffer_layout(self.size);
        let region = |offset: usize, aspect, width, height| VkBufferImageCopy {
            bufferOffset: offset as VkDeviceSize,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: aspect,
                layerCount: 1,
                ..Default::default()
            },
            imageExtent: VkExtent3D {
                width,
                height,
                depth: 1,
            },
            ..Default::default()
        };
        [
            region(0, VK_IMAGE_ASPECT_PLANE_0_BIT, width, height),
            region(
                chroma_offset,
                VK_IMAGE_ASPECT_PLANE_1_BIT,
                width / 2,
                height / 2,
            ),
        ]
    }
}

/// All parts of an image.
pub(super) const WHOLE_IMAGE: VkImageSubresourceRange = VkImageSubresourceRange {
    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
    baseMipLevel: 0,
    levelCount: 1,
    baseArrayLayer: 0,
    layerCount: 1,
};

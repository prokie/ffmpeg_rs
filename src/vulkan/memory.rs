//! Objects and memory of a device.

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use super::device::{Device, QueueKind, vk};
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
/// # Safety
///
/// `extension` must be null or a valid structure chain for the allocation.
pub(super) unsafe fn allocate(
    device: &Device,
    requirements: &VkMemoryRequirements,
    kinds: &[u32],
    extension: *const c_void,
) -> Result<Object> {
    let memory_type = kinds
        .iter()
        .find_map(|&kind| device.memory_type(requirements.memoryTypeBits, kind))
        .ok_or(Error::NotAvailable("a suitable type of GPU memory"))?;
    let info = VkMemoryAllocateInfo {
        pNext: extension,
        allocationSize: requirements.size,
        memoryTypeIndex: memory_type,
        ..Default::default()
    };
    let mut handle = 0;
    // SAFETY: the structure is valid, and so is the extension according to the caller. The handle is
    // written to a local variable, and the memory is freed with the right function.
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
    // SAFETY: there is no extension.
    unsafe { allocate(device, requirements, &kinds, ptr::null()) }
}

/// Creates a buffer that has no memory yet, and returns what kind of memory it needs.
///
/// # Safety
///
/// All pointers in the structure must be valid.
unsafe fn create_buffer(
    device: &Device,
    info: &VkBufferCreateInfo,
) -> Result<(Object, VkMemoryRequirements)> {
    let mut handle = 0;
    let mut requirements = VkMemoryRequirements::default();
    // SAFETY: the caller guarantees that the structure is valid. The handle and the requirements are
    // written to local variables. The buffer is destroyed with the right function.
    unsafe {
        vk!(device, vkCreateBuffer(info, ptr::null(), &mut handle))?;
        let buffer = Object::new(device, handle, device.0.functions.vkDestroyBuffer);
        (device.0.functions.vkGetBufferMemoryRequirements)(
            device.0.handle,
            handle,
            &mut requirements,
        );
        Ok((buffer, requirements))
    }
}

/// Creates an image that has no memory yet, and returns what kind of memory it needs.
///
/// # Safety
///
/// All pointers in the structure must be valid.
pub(super) unsafe fn create_image(
    device: &Device,
    info: &VkImageCreateInfo,
) -> Result<(Object, VkMemoryRequirements)> {
    let mut handle = 0;
    let mut requirements = VkMemoryRequirements::default();
    // SAFETY: the caller guarantees that the structure is valid. The handle and the requirements are
    // written to local variables. The image is destroyed with the right function.
    unsafe {
        vk!(device, vkCreateImage(info, ptr::null(), &mut handle))?;
        let image = Object::new(device, handle, device.0.functions.vkDestroyImage);
        (device.0.functions.vkGetImageMemoryRequirements)(
            device.0.handle,
            handle,
            &mut requirements,
        );
        Ok((image, requirements))
    }
}

/// Gives an image its memory, and creates a view of all of it.
///
/// # Safety
///
/// `memory` must have been allocated for this image, which must have the format `format`.
pub(super) unsafe fn bind_image(image: &Object, memory: &Object, format: u32) -> Result<Object> {
    let device = image.device();
    let info = VkImageViewCreateInfo {
        image: image.handle(),
        viewType: VK_IMAGE_VIEW_TYPE_2D,
        format,
        subresourceRange: WHOLE_IMAGE,
        ..Default::default()
    };
    let mut handle = 0;
    // SAFETY: the caller guarantees that the memory fits. The structure is valid, and the handle is
    // written to a local variable. The view is destroyed with the right function.
    unsafe {
        vk!(
            device,
            vkBindImageMemory(image.handle(), memory.handle(), 0)
        )?;
        vk!(device, vkCreateImageView(&info, ptr::null(), &mut handle))?;
        let destroy = device.0.functions.vkDestroyImageView;
        Ok(Object::new(device, handle, destroy))
    }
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
        // Reading memory that is not cached is very slow.
        let kinds = [
            SHARED_MEMORY | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            SHARED_MEMORY,
        ];
        let mut info = VkBufferCreateInfo {
            size: size as VkDeviceSize,
            usage,
            ..Default::default()
        };
        // SAFETY: the list of profiles is a valid extension until `with_list` returns.
        unsafe {
            match profile {
                Some(profile) => profile.with_list(|list| {
                    info.pNext = ptr::from_ref(list).cast();
                    Self::map(device, &info, &kinds)
                }),
                None => Self::map(device, &info, &kinds),
            }
        }
    }

    /// Allocates memory for data that the CPU writes once, and that shaders read often.
    pub(super) fn for_shaders(device: &Device, size: usize) -> Result<Self> {
        let info = VkBufferCreateInfo {
            size: size as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            ..Default::default()
        };
        let kinds = [
            SHARED_MEMORY | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            SHARED_MEMORY,
        ];
        // SAFETY: the structure is valid.
        unsafe { Self::map(device, &info, &kinds) }
    }

    /// Allocates memory of one of the `kinds`, which must include [`SHARED_MEMORY`].
    ///
    /// # Safety
    ///
    /// All pointers in `info` must be valid.
    unsafe fn map(device: &Device, info: &VkBufferCreateInfo, kinds: &[u32]) -> Result<Self> {
        // SAFETY: the caller guarantees that the structure is valid. The allocation has no
        // extension.
        let (buffer, memory) = unsafe {
            let (buffer, requirements) = create_buffer(device, info)?;
            (buffer, allocate(device, &requirements, kinds, ptr::null())?)
        };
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
            size: info.size as usize,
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

/// The properties of memory that the CPU and the GPU can use without further synchronization.
const SHARED_MEMORY: u32 =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

/// Memory that only GPUs access.
pub(super) struct GpuBuffer {
    // Dropped before the memory.
    buffer: Object,
    memory: Object,
}

impl GpuBuffer {
    /// Allocates memory that several queues use.
    pub(super) fn new(
        device: &Device,
        usage: u32,
        size: usize,
        queues: &[QueueKind],
    ) -> Result<Self> {
        let families = queues.iter().map(|&queue| device.queue_family(queue));
        let mut families = families.collect::<Result<Vec<_>>>()?;
        families.sort_unstable();
        families.dedup();
        let mut info = VkBufferCreateInfo {
            size: size as VkDeviceSize,
            usage,
            ..Default::default()
        };
        if families.len() > 1 {
            info.sharingMode = VK_SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = families.len() as u32;
            info.pQueueFamilyIndices = families.as_ptr();
        }
        // SAFETY: the list of queue families exists until the end of this function. The allocation
        // has no extension.
        unsafe {
            let (buffer, requirements) = create_buffer(device, &info)?;
            let kinds = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT];
            Self::bind(
                buffer,
                allocate(device, &requirements, &kinds, ptr::null())?,
            )
        }
    }

    /// Allocates memory that can be shared as DMA-BUF.
    pub(super) fn exportable(device: &Device, usage: u32, size: usize) -> Result<Self> {
        let handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        let external = VkExternalMemoryBufferCreateInfo {
            handleTypes: handle_type,
            ..Default::default()
        };
        let info = VkBufferCreateInfo {
            pNext: ptr::from_ref(&external).cast(),
            size: size as VkDeviceSize,
            usage,
            ..Default::default()
        };
        // SAFETY: all structures exist until the end of this function.
        unsafe {
            let (buffer, requirements) = create_buffer(device, &info)?;
            let dedicated = VkMemoryDedicatedAllocateInfo {
                buffer: buffer.handle(),
                ..Default::default()
            };
            let export = VkExportMemoryAllocateInfo {
                pNext: ptr::from_ref(&dedicated).cast(),
                handleTypes: handle_type,
                ..Default::default()
            };
            let kinds = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT];
            let extension = ptr::from_ref(&export).cast();
            Self::bind(buffer, allocate(device, &requirements, &kinds, extension)?)
        }
    }

    /// # Safety
    ///
    /// `memory` must have been allocated for `buffer`.
    unsafe fn bind(buffer: Object, memory: Object) -> Result<Self> {
        let device = buffer.device();
        // SAFETY: the caller guarantees that the memory fits.
        unsafe {
            vk!(
                device,
                vkBindBufferMemory(buffer.handle(), memory.handle(), 0)
            )?;
        }
        Ok(Self { buffer, memory })
    }

    pub(super) fn handle(&self) -> VkBuffer {
        self.buffer.handle()
    }

    pub(super) fn memory(&self) -> VkDeviceMemory {
        self.memory.handle()
    }
}

/// Where the planes of an NV12 picture are in a buffer.
#[derive(Debug, Clone, Copy)]
pub(super) struct BufferLayout {
    /// The distance between the starts of rows, which is the same for both planes.
    pub(super) stride: u32,
    pub(super) chroma_offset: usize,
    /// The size of both planes.
    pub(super) len: usize,
}

impl BufferLayout {
    /// Returns the layout for a picture whose rows start at multiples of `alignment`.
    pub(super) fn new((width, height): (u32, u32), alignment: u32) -> Self {
        let stride = width.next_multiple_of(alignment);
        let luma = stride as usize * height as usize;
        Self {
            stride,
            chroma_offset: luma,
            len: luma + luma / 2,
        }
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
        let (image, requirements) = profile.with_list(|profiles| {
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
            // SAFETY: the structures are valid.
            unsafe { create_image(device, &info) }
        })?;
        let dedicated = VkMemoryDedicatedAllocateInfo {
            image: image.handle(),
            ..Default::default()
        };
        let kinds = [VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT];
        // SAFETY: the extension is valid, and the memory is allocated for this image.
        let (memory, view) = unsafe {
            let extension = ptr::from_ref(&dedicated).cast();
            let memory = allocate(device, &requirements, &kinds, extension)?;
            let view = bind_image(&image, &memory, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM)?;
            (memory, view)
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

    /// Describes how to copy both planes between the picture and a buffer.
    pub(super) fn copy_regions(&self, layout: &BufferLayout) -> [VkBufferImageCopy; 2] {
        let (width, height) = self.size;
        let region = |offset: usize, stride, aspect, width, height| VkBufferImageCopy {
            bufferOffset: offset as VkDeviceSize,
            // Counts samples instead of bytes.
            bufferRowLength: stride,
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
            region(0, layout.stride, VK_IMAGE_ASPECT_PLANE_0_BIT, width, height),
            region(
                layout.chroma_offset,
                layout.stride / 2,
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

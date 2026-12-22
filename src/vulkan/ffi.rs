//! Vulkan types and functions.
//!
//! These are written by hand from the headers of Vulkan 1.4.312, so builds don't need them. Only the
//! parts that this crate uses are here. The loader is opened at runtime, because Vulkan is optional
//! on Linux systems.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::linux::{SharedLibrary, bit_fields, zeroed_default};

pub type VkStructureType = u32;
pub type VkResult = i32;
pub type VkBool32 = u32;
pub type VkDeviceSize = u64;

pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

/// Handles of objects that belong to a device. Zero means none.
pub type VkObject = u64;
pub type VkBuffer = VkObject;
pub type VkCommandPool = VkObject;
pub type VkDescriptorPool = VkObject;
pub type VkDescriptorSet = VkObject;
pub type VkDescriptorSetLayout = VkObject;
pub type VkDeviceMemory = VkObject;
pub type VkImage = VkObject;
pub type VkImageView = VkObject;
pub type VkPipeline = VkObject;
pub type VkPipelineLayout = VkObject;
pub type VkQueryPool = VkObject;
pub type VkSemaphore = VkObject;
pub type VkShaderModule = VkObject;
pub type VkVideoSessionKHR = VkObject;
pub type VkVideoSessionParametersKHR = VkObject;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_INCOMPLETE: VkResult = 5;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;

/// Vulkan 1.3, encoded like `VK_API_VERSION_1_3`.
pub const API_VERSION: u32 = 1 << 22 | 3 << 12;

pub const VK_TRUE: VkBool32 = 1;
pub const VK_WHOLE_SIZE: VkDeviceSize = VkDeviceSize::MAX;
pub const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
/// Other drivers and other GPUs.
pub const VK_QUEUE_FAMILY_FOREIGN_EXT: u32 = u32::MAX - 2;

pub const VK_QUEUE_GRAPHICS_BIT: u32 = 1;
pub const VK_QUEUE_COMPUTE_BIT: u32 = 2;
pub const VK_QUEUE_TRANSFER_BIT: u32 = 4;
pub const VK_QUEUE_VIDEO_DECODE_BIT_KHR: u32 = 0x20;
pub const VK_QUEUE_VIDEO_ENCODE_BIT_KHR: u32 = 0x40;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 1;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 2;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 4;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 8;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 1;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 2;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
pub const VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR: u32 = 0x2000;
pub const VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR: u32 = 0x8000;
pub const VK_SHARING_MODE_CONCURRENT: u32 = 1;

pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: u32 = 0x200;
pub const VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT: u32 = 2;
pub const VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT: u32 = 4;

pub const VK_IMAGE_TYPE_2D: u32 = 1;
pub const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
pub const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
pub const VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: u32 = 1_000_158_000;
pub const VK_SAMPLE_COUNT_1_BIT: u32 = 1;
pub const VK_FORMAT_R8_UNORM: u32 = 9;
pub const VK_FORMAT_R8G8_UNORM: u32 = 16;
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1_000_156_003;

pub const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 1;
pub const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 2;
pub const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 4;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR: u32 = 0x400;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR: u32 = 0x1000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR: u32 = 0x4000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR: u32 = 0x8000;

pub const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 1;
pub const VK_IMAGE_ASPECT_PLANE_0_BIT: u32 = 0x10;
pub const VK_IMAGE_ASPECT_PLANE_1_BIT: u32 = 0x20;
pub const VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT: u32 = 0x80;

pub const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR: u32 = 1_000_024_002;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR: u32 = 1_000_299_001;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR: u32 = 1_000_299_002;

pub const VK_PIPELINE_STAGE_2_NONE: u64 = 0;
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: u64 = 0x800;
pub const VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT: u64 = 0x1000;
pub const VK_PIPELINE_STAGE_2_HOST_BIT: u64 = 0x4000;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: u64 = 0x1_0000;
pub const VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR: u64 = 0x0400_0000;
pub const VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR: u64 = 0x0800_0000;

pub const VK_ACCESS_2_NONE: u64 = 0;
pub const VK_ACCESS_2_SHADER_READ_BIT: u64 = 0x20;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: u64 = 0x800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: u64 = 0x1000;
pub const VK_ACCESS_2_HOST_READ_BIT: u64 = 0x2000;
pub const VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR: u64 = 0x8_0000_0000;
pub const VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR: u64 = 0x10_0000_0000;
pub const VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR: u64 = 0x20_0000_0000;
pub const VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR: u64 = 0x40_0000_0000;

pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 2;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;
pub const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;

pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

pub const VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR: u32 = 1_000_299_000;
pub const VK_QUERY_RESULT_WITH_STATUS_BIT_KHR: u32 = 0x10;
pub const VK_QUERY_RESULT_STATUS_COMPLETE_KHR: i32 = 1;

pub const VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: u32 = 1;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: u32 = 2;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: u32 = 0x1_0000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: u32 = 0x2_0000;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR: u32 = 2;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR: u32 = 1;
pub const VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR: u32 = 2;
pub const VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR: u32 = 1;
pub const VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR: u32 = 0;

pub const VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR: u32 = 1;
pub const VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR: u32 = 2;
pub const VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR: u32 = 4;

pub const VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR: u32 = 4;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR: u32 = 1;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_USAGE_STREAMING_BIT_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_TUNING_MODE_LOW_LATENCY_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_H264_RATE_CONTROL_REGULAR_GOP_BIT_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_H264_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR: u32 = 4;
pub const VK_VIDEO_ENCODE_H265_RATE_CONTROL_REGULAR_GOP_BIT_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_H265_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR: u32 = 4;

/// Marks unused entries of reference lists, in H.264 and HEVC.
pub const STD_VIDEO_NO_REFERENCE_PICTURE: u8 = 0xff;
pub const STD_VIDEO_H264_PICTURE_TYPE_P: u32 = 0;
pub const STD_VIDEO_H264_PICTURE_TYPE_IDR: u32 = 5;
pub const STD_VIDEO_H265_PICTURE_TYPE_P: u32 = 0;
pub const STD_VIDEO_H265_PICTURE_TYPE_IDR: u32 = 3;

/// Implements `Default` with the type of the structure, and zeros for everything else.
macro_rules! structures {
    ($($name:ident: $structure_type:literal),* $(,)?) => {$(
        impl Default for $name {
            fn default() -> Self {
                Self {
                    sType: $structure_type,
                    // SAFETY: the type consists of integers, handles, and nullable pointers, for
                    // which all zeros are valid.
                    ..unsafe { std::mem::zeroed() }
                }
            }
        }
    )*};
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkOffset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExtensionProperties {
    pub extensionName: [c_char; 256],
    pub specVersion: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkConformanceVersion {
    pub major: u8,
    pub minor: u8,
    pub subminor: u8,
    pub patch: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkApplicationInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkInstanceCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pApplicationInfo: *const VkApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDeviceQueueCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDeviceCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceVulkan12Features {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub samplerMirrorClampToEdge: VkBool32,
    pub drawIndirectCount: VkBool32,
    pub storageBuffer8BitAccess: VkBool32,
    pub uniformAndStorageBuffer8BitAccess: VkBool32,
    pub storagePushConstant8: VkBool32,
    pub shaderBufferInt64Atomics: VkBool32,
    pub shaderSharedInt64Atomics: VkBool32,
    pub shaderFloat16: VkBool32,
    pub shaderInt8: VkBool32,
    pub descriptorIndexing: VkBool32,
    pub shaderInputAttachmentArrayDynamicIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayDynamicIndexing: VkBool32,
    pub shaderUniformBufferArrayNonUniformIndexing: VkBool32,
    pub shaderSampledImageArrayNonUniformIndexing: VkBool32,
    pub shaderStorageBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageImageArrayNonUniformIndexing: VkBool32,
    pub shaderInputAttachmentArrayNonUniformIndexing: VkBool32,
    pub shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32,
    pub shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32,
    pub descriptorBindingUniformBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingSampledImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageImageUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32,
    pub descriptorBindingUpdateUnusedWhilePending: VkBool32,
    pub descriptorBindingPartiallyBound: VkBool32,
    pub descriptorBindingVariableDescriptorCount: VkBool32,
    pub runtimeDescriptorArray: VkBool32,
    pub samplerFilterMinmax: VkBool32,
    pub scalarBlockLayout: VkBool32,
    pub imagelessFramebuffer: VkBool32,
    pub uniformBufferStandardLayout: VkBool32,
    pub shaderSubgroupExtendedTypes: VkBool32,
    pub separateDepthStencilLayouts: VkBool32,
    pub hostQueryReset: VkBool32,
    pub timelineSemaphore: VkBool32,
    pub bufferDeviceAddress: VkBool32,
    pub bufferDeviceAddressCaptureReplay: VkBool32,
    pub bufferDeviceAddressMultiDevice: VkBool32,
    pub vulkanMemoryModel: VkBool32,
    pub vulkanMemoryModelDeviceScope: VkBool32,
    pub vulkanMemoryModelAvailabilityVisibilityChains: VkBool32,
    pub shaderOutputViewportIndex: VkBool32,
    pub shaderOutputLayer: VkBool32,
    pub subgroupBroadcastDynamicId: VkBool32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceVulkan13Features {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub robustImageAccess: VkBool32,
    pub inlineUniformBlock: VkBool32,
    pub descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32,
    pub pipelineCreationCacheControl: VkBool32,
    pub privateData: VkBool32,
    pub shaderDemoteToHelperInvocation: VkBool32,
    pub shaderTerminateInvocation: VkBool32,
    pub subgroupSizeControl: VkBool32,
    pub computeFullSubgroups: VkBool32,
    pub synchronization2: VkBool32,
    pub textureCompressionASTC_HDR: VkBool32,
    pub shaderZeroInitializeWorkgroupMemory: VkBool32,
    pub dynamicRendering: VkBool32,
    pub shaderIntegerDotProduct: VkBool32,
    pub maintenance4: VkBool32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceProperties {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [c_char; 256],
    pub pipelineCacheUUID: [u8; 16],
    /// `VkPhysicalDeviceLimits` and `VkPhysicalDeviceSparseProperties`, which are not used.
    pub limits: [u64; 66],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceProperties2 {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceDriverProperties {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub driverID: u32,
    pub driverName: [c_char; 256],
    pub driverInfo: [c_char; 256],
    pub conformanceVersion: VkConformanceVersion,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryType {
    pub propertyFlags: u32,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [VkMemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkQueueFamilyProperties {
    pub queueFlags: u32,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: VkExtent3D,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkQueueFamilyProperties2 {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub queueFamilyProperties: VkQueueFamilyProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkQueueFamilyVideoPropertiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub videoCodecOperations: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memoryTypeBits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryAllocateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub allocationSize: VkDeviceSize,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryDedicatedAllocateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub image: VkImage,
    pub buffer: VkBuffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkBufferCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub size: VkDeviceSize,
    pub usage: u32,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub imageType: u32,
    pub format: u32,
    pub extent: VkExtent3D,
    pub mipLevels: u32,
    pub arrayLayers: u32,
    pub samples: u32,
    pub tiling: u32,
    pub usage: u32,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
    pub initialLayout: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkComponentMapping {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    pub a: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageSubresourceRange {
    pub aspectMask: u32,
    pub baseMipLevel: u32,
    pub levelCount: u32,
    pub baseArrayLayer: u32,
    pub layerCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageSubresourceLayers {
    pub aspectMask: u32,
    pub mipLevel: u32,
    pub baseArrayLayer: u32,
    pub layerCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageViewCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub image: VkImage,
    pub viewType: u32,
    pub format: u32,
    pub components: VkComponentMapping,
    pub subresourceRange: VkImageSubresourceRange,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkCommandPoolCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkCommandBufferAllocateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub commandPool: VkCommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkCommandBufferBeginInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkBufferImageCopy {
    pub bufferOffset: VkDeviceSize,
    pub bufferRowLength: u32,
    pub bufferImageHeight: u32,
    pub imageSubresource: VkImageSubresourceLayers,
    pub imageOffset: VkOffset3D,
    pub imageExtent: VkExtent3D,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkQueryPoolCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queryType: u32,
    pub queryCount: u32,
    pub pipelineStatistics: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSemaphoreCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSemaphoreTypeCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub semaphoreType: u32,
    pub initialValue: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSemaphoreWaitInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub semaphoreCount: u32,
    pub pSemaphores: *const VkSemaphore,
    pub pValues: *const u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryBarrier2 {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub srcStageMask: u64,
    pub srcAccessMask: u64,
    pub dstStageMask: u64,
    pub dstAccessMask: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageMemoryBarrier2 {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub srcStageMask: u64,
    pub srcAccessMask: u64,
    pub dstStageMask: u64,
    pub dstAccessMask: u64,
    pub oldLayout: u32,
    pub newLayout: u32,
    pub srcQueueFamilyIndex: u32,
    pub dstQueueFamilyIndex: u32,
    pub image: VkImage,
    pub subresourceRange: VkImageSubresourceRange,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDependencyInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub dependencyFlags: u32,
    pub memoryBarrierCount: u32,
    pub pMemoryBarriers: *const VkMemoryBarrier2,
    pub bufferMemoryBarrierCount: u32,
    pub pBufferMemoryBarriers: *const VkBufferMemoryBarrier2,
    pub imageMemoryBarrierCount: u32,
    pub pImageMemoryBarriers: *const VkImageMemoryBarrier2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSemaphoreSubmitInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub semaphore: VkSemaphore,
    pub value: u64,
    pub stageMask: u64,
    pub deviceIndex: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkCommandBufferSubmitInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub commandBuffer: VkCommandBuffer,
    pub deviceMask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSubmitInfo2 {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub waitSemaphoreInfoCount: u32,
    pub pWaitSemaphoreInfos: *const VkSemaphoreSubmitInfo,
    pub commandBufferInfoCount: u32,
    pub pCommandBufferInfos: *const VkCommandBufferSubmitInfo,
    pub signalSemaphoreInfoCount: u32,
    pub pSignalSemaphoreInfos: *const VkSemaphoreSubmitInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExternalMemoryBufferCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub handleTypes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExternalMemoryImageCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub handleTypes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExportMemoryAllocateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub handleTypes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImportMemoryFdInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub handleType: u32,
    pub fd: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryFdPropertiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub memoryTypeBits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkMemoryGetFdInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub memory: VkDeviceMemory,
    pub handleType: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExternalMemoryProperties {
    pub externalMemoryFeatures: u32,
    pub exportFromImportedHandleTypes: u32,
    pub compatibleHandleTypes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceExternalBufferInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub usage: u32,
    pub handleType: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExternalBufferProperties {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub externalMemoryProperties: VkExternalMemoryProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkFormatProperties {
    pub linearTilingFeatures: u32,
    pub optimalTilingFeatures: u32,
    pub bufferFeatures: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkFormatProperties2 {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub formatProperties: VkFormatProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDrmFormatModifierPropertiesEXT {
    pub drmFormatModifier: u64,
    pub drmFormatModifierPlaneCount: u32,
    pub drmFormatModifierTilingFeatures: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDrmFormatModifierPropertiesListEXT {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub drmFormatModifierCount: u32,
    pub pDrmFormatModifierProperties: *mut VkDrmFormatModifierPropertiesEXT,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceImageFormatInfo2 {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub format: u32,
    pub type_: u32,
    pub tiling: u32,
    pub usage: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceExternalImageFormatInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub handleType: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub drmFormatModifier: u64,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageFormatProperties {
    pub maxExtent: VkExtent3D,
    pub maxMipLevels: u32,
    pub maxArrayLayers: u32,
    pub sampleCounts: u32,
    pub maxResourceSize: VkDeviceSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageFormatProperties2 {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub imageFormatProperties: VkImageFormatProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkExternalImageFormatProperties {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub externalMemoryProperties: VkExternalMemoryProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageSubresource {
    pub aspectMask: u32,
    pub mipLevel: u32,
    pub arrayLayer: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkSubresourceLayout {
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
    pub rowPitch: VkDeviceSize,
    pub arrayPitch: VkDeviceSize,
    pub depthPitch: VkDeviceSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkImageDrmFormatModifierExplicitCreateInfoEXT {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub drmFormatModifier: u64,
    pub drmFormatModifierPlaneCount: u32,
    pub pPlaneLayouts: *const VkSubresourceLayout,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkBufferMemoryBarrier2 {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub srcStageMask: u64,
    pub srcAccessMask: u64,
    pub dstStageMask: u64,
    pub dstAccessMask: u64,
    pub srcQueueFamilyIndex: u32,
    pub dstQueueFamilyIndex: u32,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkShaderModuleCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: VkShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkComputePipelineCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: u32,
    pub pImmutableSamplers: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub bindingCount: u32,
    pub pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorPoolSize {
    pub type_: u32,
    pub descriptorCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorPoolCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorSetAllocateInfo {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub descriptorPool: VkDescriptorPool,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorImageInfo {
    pub sampler: VkObject,
    pub imageView: VkImageView,
    pub imageLayout: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkWriteDescriptorSet {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub dstSet: VkDescriptorSet,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const VkDescriptorImageInfo,
    pub pBufferInfo: *const VkDescriptorBufferInfo,
    pub pTexelBufferView: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoProfileInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub videoCodecOperation: u32,
    pub chromaSubsampling: u32,
    pub lumaBitDepth: u32,
    pub chromaBitDepth: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoProfileListInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub profileCount: u32,
    pub pProfiles: *const VkVideoProfileInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoCapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub minBitstreamBufferOffsetAlignment: VkDeviceSize,
    pub minBitstreamBufferSizeAlignment: VkDeviceSize,
    pub pictureAccessGranularity: VkExtent2D,
    pub minCodedExtent: VkExtent2D,
    pub maxCodedExtent: VkExtent2D,
    pub maxDpbSlots: u32,
    pub maxActiveReferencePictures: u32,
    pub stdHeaderVersion: VkExtensionProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkPhysicalDeviceVideoFormatInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub imageUsage: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoFormatPropertiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub format: u32,
    pub componentMapping: VkComponentMapping,
    pub imageCreateFlags: u32,
    pub imageType: u32,
    pub imageTiling: u32,
    pub imageUsageFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoSessionCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub queueFamilyIndex: u32,
    pub flags: u32,
    pub pVideoProfile: *const VkVideoProfileInfoKHR,
    pub pictureFormat: u32,
    pub maxCodedExtent: VkExtent2D,
    pub referencePictureFormat: u32,
    pub maxDpbSlots: u32,
    pub maxActiveReferencePictures: u32,
    pub pStdHeaderVersion: *const VkExtensionProperties,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoSessionMemoryRequirementsKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub memoryBindIndex: u32,
    pub memoryRequirements: VkMemoryRequirements,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkBindVideoSessionMemoryInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub memoryBindIndex: u32,
    pub memory: VkDeviceMemory,
    pub memoryOffset: VkDeviceSize,
    pub memorySize: VkDeviceSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoSessionParametersCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub videoSessionParametersTemplate: VkVideoSessionParametersKHR,
    pub videoSession: VkVideoSessionKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoPictureResourceInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub codedOffset: VkOffset2D,
    pub codedExtent: VkExtent2D,
    pub baseArrayLayer: u32,
    pub imageViewBinding: VkImageView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoReferenceSlotInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub slotIndex: i32,
    pub pPictureResource: *const VkVideoPictureResourceInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoBeginCodingInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub videoSession: VkVideoSessionKHR,
    pub videoSessionParameters: VkVideoSessionParametersKHR,
    pub referenceSlotCount: u32,
    pub pReferenceSlots: *const VkVideoReferenceSlotInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEndCodingInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoCodingControlInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeCapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub srcBuffer: VkBuffer,
    pub srcBufferOffset: VkDeviceSize,
    pub srcBufferRange: VkDeviceSize,
    pub dstPictureResource: VkVideoPictureResourceInfoKHR,
    pub pSetupReferenceSlot: *const VkVideoReferenceSlotInfoKHR,
    pub referenceSlotCount: u32,
    pub pReferenceSlots: *const VkVideoReferenceSlotInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264ProfileInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdProfileIdc: u32,
    pub pictureLayout: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264CapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub maxLevelIdc: u32,
    pub fieldOffsetGranularity: VkOffset2D,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264SessionParametersAddInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdSPSCount: u32,
    pub pStdSPSs: *const StdVideoH264SequenceParameterSet,
    pub stdPPSCount: u32,
    pub pStdPPSs: *const StdVideoH264PictureParameterSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264SessionParametersCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub maxStdSPSCount: u32,
    pub maxStdPPSCount: u32,
    pub pParametersAddInfo: *const VkVideoDecodeH264SessionParametersAddInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264PictureInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdPictureInfo: *const StdVideoDecodeH264PictureInfo,
    pub sliceCount: u32,
    pub pSliceOffsets: *const u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH264DpbSlotInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdReferenceInfo: *const StdVideoDecodeH264ReferenceInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265ProfileInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdProfileIdc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265CapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub maxLevelIdc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265SessionParametersAddInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdVPSCount: u32,
    pub pStdVPSs: *const StdVideoH265VideoParameterSet,
    pub stdSPSCount: u32,
    pub pStdSPSs: *const StdVideoH265SequenceParameterSet,
    pub stdPPSCount: u32,
    pub pStdPPSs: *const StdVideoH265PictureParameterSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265SessionParametersCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub maxStdVPSCount: u32,
    pub maxStdSPSCount: u32,
    pub maxStdPPSCount: u32,
    pub pParametersAddInfo: *const VkVideoDecodeH265SessionParametersAddInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265PictureInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdPictureInfo: *const StdVideoDecodeH265PictureInfo,
    pub sliceSegmentCount: u32,
    pub pSliceSegmentOffsets: *const u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoDecodeH265DpbSlotInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdReferenceInfo: *const StdVideoDecodeH265ReferenceInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeCapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub rateControlModes: u32,
    pub maxRateControlLayers: u32,
    pub maxBitrate: u64,
    pub maxQualityLevels: u32,
    pub encodeInputPictureGranularity: VkExtent2D,
    pub supportedEncodeFeedbackFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeUsageInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub videoUsageHints: u32,
    pub videoContentHints: u32,
    pub tuningMode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeQualityLevelInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub qualityLevel: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeRateControlLayerInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub averageBitrate: u64,
    pub maxBitrate: u64,
    pub frameRateNumerator: u32,
    pub frameRateDenominator: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeRateControlInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub rateControlMode: u32,
    pub layerCount: u32,
    pub pLayers: *const VkVideoEncodeRateControlLayerInfoKHR,
    pub virtualBufferSizeInMs: u32,
    pub initialVirtualBufferSizeInMs: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeSessionParametersGetInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub videoSessionParameters: VkVideoSessionParametersKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeSessionParametersFeedbackInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub hasOverrides: VkBool32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub dstBuffer: VkBuffer,
    pub dstBufferOffset: VkDeviceSize,
    pub dstBufferRange: VkDeviceSize,
    pub srcPictureResource: VkVideoPictureResourceInfoKHR,
    pub pSetupReferenceSlot: *const VkVideoReferenceSlotInfoKHR,
    pub referenceSlotCount: u32,
    pub pReferenceSlots: *const VkVideoReferenceSlotInfoKHR,
    pub precedingExternallyEncodedBytes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub encodeFeedbackFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264ProfileInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdProfileIdc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264CapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub maxLevelIdc: u32,
    pub maxSliceCount: u32,
    pub maxPPictureL0ReferenceCount: u32,
    pub maxBPictureL0ReferenceCount: u32,
    pub maxL1ReferenceCount: u32,
    pub maxTemporalLayerCount: u32,
    pub expectDyadicTemporalLayerPattern: VkBool32,
    pub minQp: i32,
    pub maxQp: i32,
    pub prefersGopRemainingFrames: VkBool32,
    pub requiresGopRemainingFrames: VkBool32,
    pub stdSyntaxFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264SessionParametersAddInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdSPSCount: u32,
    pub pStdSPSs: *const StdVideoH264SequenceParameterSet,
    pub stdPPSCount: u32,
    pub pStdPPSs: *const StdVideoH264PictureParameterSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264SessionParametersCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub maxStdSPSCount: u32,
    pub maxStdPPSCount: u32,
    pub pParametersAddInfo: *const VkVideoEncodeH264SessionParametersAddInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264SessionParametersGetInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub writeStdSPS: VkBool32,
    pub writeStdPPS: VkBool32,
    pub stdSPSId: u32,
    pub stdPPSId: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264RateControlInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub gopFrameCount: u32,
    pub idrPeriod: u32,
    pub consecutiveBFrameCount: u32,
    pub temporalLayerCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264RateControlLayerInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub useMinQp: VkBool32,
    /// For I, P, and B pictures.
    pub minQp: [i32; 3],
    pub useMaxQp: VkBool32,
    pub maxQp: [i32; 3],
    pub useMaxFrameSize: VkBool32,
    pub maxFrameSize: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264NaluSliceInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub constantQp: i32,
    pub pStdSliceHeader: *const StdVideoEncodeH264SliceHeader,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264PictureInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub naluSliceEntryCount: u32,
    pub pNaluSliceEntries: *const VkVideoEncodeH264NaluSliceInfoKHR,
    pub pStdPictureInfo: *const StdVideoEncodeH264PictureInfo,
    pub generatePrefixNalu: VkBool32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH264DpbSlotInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdReferenceInfo: *const StdVideoEncodeH264ReferenceInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265ProfileInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdProfileIdc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265CapabilitiesKHR {
    pub sType: VkStructureType,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub maxLevelIdc: u32,
    pub maxSliceSegmentCount: u32,
    pub maxTiles: VkExtent2D,
    pub ctbSizes: u32,
    pub transformBlockSizes: u32,
    pub maxPPictureL0ReferenceCount: u32,
    pub maxBPictureL0ReferenceCount: u32,
    pub maxL1ReferenceCount: u32,
    pub maxSubLayerCount: u32,
    pub expectDyadicTemporalSubLayerPattern: VkBool32,
    pub minQp: i32,
    pub maxQp: i32,
    pub prefersGopRemainingFrames: VkBool32,
    pub requiresGopRemainingFrames: VkBool32,
    pub stdSyntaxFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265SessionParametersAddInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub stdVPSCount: u32,
    pub pStdVPSs: *const StdVideoH265VideoParameterSet,
    pub stdSPSCount: u32,
    pub pStdSPSs: *const StdVideoH265SequenceParameterSet,
    pub stdPPSCount: u32,
    pub pStdPPSs: *const StdVideoH265PictureParameterSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265SessionParametersCreateInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub maxStdVPSCount: u32,
    pub maxStdSPSCount: u32,
    pub maxStdPPSCount: u32,
    pub pParametersAddInfo: *const VkVideoEncodeH265SessionParametersAddInfoKHR,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265SessionParametersGetInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub writeStdVPS: VkBool32,
    pub writeStdSPS: VkBool32,
    pub writeStdPPS: VkBool32,
    pub stdVPSId: u32,
    pub stdSPSId: u32,
    pub stdPPSId: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265RateControlInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub flags: u32,
    pub gopFrameCount: u32,
    pub idrPeriod: u32,
    pub consecutiveBFrameCount: u32,
    pub subLayerCount: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265RateControlLayerInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub useMinQp: VkBool32,
    /// For I, P, and B pictures.
    pub minQp: [i32; 3],
    pub useMaxQp: VkBool32,
    pub maxQp: [i32; 3],
    pub useMaxFrameSize: VkBool32,
    pub maxFrameSize: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265NaluSliceSegmentInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub constantQp: i32,
    pub pStdSliceSegmentHeader: *const StdVideoEncodeH265SliceSegmentHeader,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265PictureInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub naluSliceSegmentEntryCount: u32,
    pub pNaluSliceSegmentEntries: *const VkVideoEncodeH265NaluSliceSegmentInfoKHR,
    pub pStdPictureInfo: *const StdVideoEncodeH265PictureInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkVideoEncodeH265DpbSlotInfoKHR {
    pub sType: VkStructureType,
    pub pNext: *const c_void,
    pub pStdReferenceInfo: *const StdVideoEncodeH265ReferenceInfo,
}

bit_fields! {
    StdVideoH264SpsVuiFlags: u32 {
        aspect_ratio_info_present_flag: 1,
        overscan_info_present_flag: 1,
        overscan_appropriate_flag: 1,
        video_signal_type_present_flag: 1,
        video_full_range_flag: 1,
        color_description_present_flag: 1,
        chroma_loc_info_present_flag: 1,
        timing_info_present_flag: 1,
        fixed_frame_rate_flag: 1,
        bitstream_restriction_flag: 1,
        nal_hrd_parameters_present_flag: 1,
        vcl_hrd_parameters_present_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH264SequenceParameterSetVui {
    /// See [`StdVideoH264SpsVuiFlags`].
    pub flags: u32,
    pub aspect_ratio_idc: u32,
    pub sar_width: u16,
    pub sar_height: u16,
    pub video_format: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub max_num_reorder_frames: u8,
    pub max_dec_frame_buffering: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub reserved1: u32,
    pub pHrdParameters: *const c_void,
}

bit_fields! {
    StdVideoH264SpsFlags: u32 {
        constraint_set0_flag: 1,
        constraint_set1_flag: 1,
        constraint_set2_flag: 1,
        constraint_set3_flag: 1,
        constraint_set4_flag: 1,
        constraint_set5_flag: 1,
        direct_8x8_inference_flag: 1,
        mb_adaptive_frame_field_flag: 1,
        frame_mbs_only_flag: 1,
        delta_pic_order_always_zero_flag: 1,
        separate_colour_plane_flag: 1,
        gaps_in_frame_num_value_allowed_flag: 1,
        qpprime_y_zero_transform_bypass_flag: 1,
        frame_cropping_flag: 1,
        seq_scaling_matrix_present_flag: 1,
        vui_parameters_present_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH264ScalingLists {
    pub scaling_list_present_mask: u16,
    pub use_default_scaling_matrix_mask: u16,
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 6],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH264SequenceParameterSet {
    /// See [`StdVideoH264SpsFlags`].
    pub flags: u32,
    pub profile_idc: u32,
    pub level_idc: u32,
    pub chroma_format_idc: u32,
    pub seq_parameter_set_id: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u32,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    pub max_num_ref_frames: u8,
    pub reserved1: u8,
    pub pic_width_in_mbs_minus1: u32,
    pub pic_height_in_map_units_minus1: u32,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
    pub reserved2: u32,
    pub pOffsetForRefFrame: *const i32,
    pub pScalingLists: *const StdVideoH264ScalingLists,
    pub pSequenceParameterSetVui: *const StdVideoH264SequenceParameterSetVui,
}

bit_fields! {
    StdVideoH264PpsFlags: u32 {
        transform_8x8_mode_flag: 1,
        redundant_pic_cnt_present_flag: 1,
        constrained_intra_pred_flag: 1,
        deblocking_filter_control_present_flag: 1,
        weighted_pred_flag: 1,
        bottom_field_pic_order_in_frame_present_flag: 1,
        entropy_coding_mode_flag: 1,
        pic_scaling_matrix_present_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH264PictureParameterSet {
    /// See [`StdVideoH264PpsFlags`].
    pub flags: u32,
    pub seq_parameter_set_id: u8,
    pub pic_parameter_set_id: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub weighted_bipred_idc: u32,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub pScalingLists: *const StdVideoH264ScalingLists,
}

bit_fields! {
    StdVideoDecodeH264PictureInfoFlags: u32 {
        field_pic_flag: 1,
        is_intra: 1,
        IdrPicFlag: 1,
        bottom_field_flag: 1,
        is_reference: 1,
        complementary_field_pair: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoDecodeH264PictureInfo {
    /// See [`StdVideoDecodeH264PictureInfoFlags`].
    pub flags: u32,
    pub seq_parameter_set_id: u8,
    pub pic_parameter_set_id: u8,
    pub reserved1: u8,
    pub reserved2: u8,
    pub frame_num: u16,
    pub idr_pic_id: u16,
    pub PicOrderCnt: [i32; 2],
}

bit_fields! {
    StdVideoDecodeH264ReferenceInfoFlags: u32 {
        top_field_flag: 1,
        bottom_field_flag: 1,
        used_for_long_term_reference: 1,
        is_non_existing: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoDecodeH264ReferenceInfo {
    /// See [`StdVideoDecodeH264ReferenceInfoFlags`].
    pub flags: u32,
    pub FrameNum: u16,
    pub reserved: u16,
    pub PicOrderCnt: [i32; 2],
}

bit_fields! {
    StdVideoEncodeH264SliceHeaderFlags: u32 {
        direct_spatial_mv_pred_flag: 1,
        num_ref_idx_active_override_flag: 1,
    }
}

bit_fields! {
    StdVideoEncodeH264PictureInfoFlags: u32 {
        IdrPicFlag: 1,
        is_reference: 1,
        no_output_of_prior_pics_flag: 1,
        long_term_reference_flag: 1,
        adaptive_ref_pic_marking_mode_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH264ReferenceListsInfo {
    pub flags: u32,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub RefPicList0: [u8; 32],
    pub RefPicList1: [u8; 32],
    pub refList0ModOpCount: u8,
    pub refList1ModOpCount: u8,
    pub refPicMarkingOpCount: u8,
    pub reserved1: [u8; 7],
    pub pRefList0ModOperations: *const c_void,
    pub pRefList1ModOperations: *const c_void,
    pub pRefPicMarkingOperations: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH264PictureInfo {
    /// See [`StdVideoEncodeH264PictureInfoFlags`].
    pub flags: u32,
    pub seq_parameter_set_id: u8,
    pub pic_parameter_set_id: u8,
    pub idr_pic_id: u16,
    pub primary_pic_type: u32,
    pub frame_num: u32,
    pub PicOrderCnt: i32,
    pub temporal_id: u8,
    pub reserved1: [u8; 3],
    pub pRefLists: *const StdVideoEncodeH264ReferenceListsInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH264ReferenceInfo {
    pub flags: u32,
    pub primary_pic_type: u32,
    pub FrameNum: u32,
    pub PicOrderCnt: i32,
    pub long_term_pic_num: u16,
    pub long_term_frame_idx: u16,
    pub temporal_id: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH264SliceHeader {
    /// See [`StdVideoEncodeH264SliceHeaderFlags`].
    pub flags: u32,
    pub first_mb_in_slice: u32,
    pub slice_type: u32,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_qp_delta: i8,
    pub reserved1: u8,
    pub cabac_init_idc: u32,
    pub disable_deblocking_filter_idc: u32,
    pub pWeightTable: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265DecPicBufMgr {
    pub max_latency_increase_plus1: [u32; 7],
    pub max_dec_pic_buffering_minus1: [u8; 7],
    pub max_num_reorder_pics: [u8; 7],
}

bit_fields! {
    StdVideoH265VpsFlags: u32 {
        vps_temporal_id_nesting_flag: 1,
        vps_sub_layer_ordering_info_present_flag: 1,
        vps_timing_info_present_flag: 1,
        vps_poc_proportional_to_timing_flag: 1,
    }
}

bit_fields! {
    StdVideoH265ProfileTierLevelFlags: u32 {
        general_tier_flag: 1,
        general_progressive_source_flag: 1,
        general_interlaced_source_flag: 1,
        general_non_packed_constraint_flag: 1,
        general_frame_only_constraint_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265ProfileTierLevel {
    /// See [`StdVideoH265ProfileTierLevelFlags`].
    pub flags: u32,
    pub general_profile_idc: u32,
    pub general_level_idc: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265VideoParameterSet {
    /// See [`StdVideoH265VpsFlags`].
    pub flags: u32,
    pub vps_video_parameter_set_id: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub reserved1: u8,
    pub reserved2: u8,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub reserved3: u32,
    pub pDecPicBufMgr: *const StdVideoH265DecPicBufMgr,
    pub pHrdParameters: *const c_void,
    pub pProfileTierLevel: *const StdVideoH265ProfileTierLevel,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265ScalingLists {
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 6],
    pub ScalingList16x16: [[u8; 64]; 6],
    pub ScalingList32x32: [[u8; 64]; 2],
    pub ScalingListDCCoef16x16: [u8; 6],
    pub ScalingListDCCoef32x32: [u8; 2],
}

bit_fields! {
    StdVideoH265SpsVuiFlags: u32 {
        aspect_ratio_info_present_flag: 1,
        overscan_info_present_flag: 1,
        overscan_appropriate_flag: 1,
        video_signal_type_present_flag: 1,
        video_full_range_flag: 1,
        colour_description_present_flag: 1,
        chroma_loc_info_present_flag: 1,
        neutral_chroma_indication_flag: 1,
        field_seq_flag: 1,
        frame_field_info_present_flag: 1,
        default_display_window_flag: 1,
        vui_timing_info_present_flag: 1,
        vui_poc_proportional_to_timing_flag: 1,
        vui_hrd_parameters_present_flag: 1,
        bitstream_restriction_flag: 1,
        tiles_fixed_structure_flag: 1,
        motion_vectors_over_pic_boundaries_flag: 1,
        restricted_ref_pic_lists_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265SequenceParameterSetVui {
    /// See [`StdVideoH265SpsVuiFlags`].
    pub flags: u32,
    pub aspect_ratio_idc: u32,
    pub sar_width: u16,
    pub sar_height: u16,
    pub video_format: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coeffs: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub reserved1: u8,
    pub reserved2: u8,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub min_spatial_segmentation_idc: u16,
    pub reserved3: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub pHrdParameters: *const c_void,
}

bit_fields! {
    StdVideoH265SpsFlags: u32 {
        sps_temporal_id_nesting_flag: 1,
        separate_colour_plane_flag: 1,
        conformance_window_flag: 1,
        sps_sub_layer_ordering_info_present_flag: 1,
        scaling_list_enabled_flag: 1,
        sps_scaling_list_data_present_flag: 1,
        amp_enabled_flag: 1,
        sample_adaptive_offset_enabled_flag: 1,
        pcm_enabled_flag: 1,
        pcm_loop_filter_disabled_flag: 1,
        long_term_ref_pics_present_flag: 1,
        sps_temporal_mvp_enabled_flag: 1,
        strong_intra_smoothing_enabled_flag: 1,
        vui_parameters_present_flag: 1,
        sps_extension_present_flag: 1,
        sps_range_extension_flag: 1,
        transform_skip_rotation_enabled_flag: 1,
        transform_skip_context_enabled_flag: 1,
        implicit_rdpcm_enabled_flag: 1,
        explicit_rdpcm_enabled_flag: 1,
        extended_precision_processing_flag: 1,
        intra_smoothing_disabled_flag: 1,
        high_precision_offsets_enabled_flag: 1,
        persistent_rice_adaptation_enabled_flag: 1,
        cabac_bypass_alignment_enabled_flag: 1,
        sps_scc_extension_flag: 1,
        sps_curr_pic_ref_enabled_flag: 1,
        palette_mode_enabled_flag: 1,
        sps_palette_predictor_initializers_present_flag: 1,
        intra_boundary_filtering_disabled_flag: 1,
    }
}

bit_fields! {
    StdVideoH265ShortTermRefPicSetFlags: u32 {
        inter_ref_pic_set_prediction_flag: 1,
        delta_rps_sign: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265ShortTermRefPicSet {
    /// See [`StdVideoH265ShortTermRefPicSetFlags`].
    pub flags: u32,
    pub delta_idx_minus1: u32,
    pub use_delta_flag: u16,
    pub abs_delta_rps_minus1: u16,
    pub used_by_curr_pic_flag: u16,
    pub used_by_curr_pic_s0_flag: u16,
    pub used_by_curr_pic_s1_flag: u16,
    pub reserved1: u16,
    pub reserved2: u8,
    pub reserved3: u8,
    pub num_negative_pics: u8,
    pub num_positive_pics: u8,
    pub delta_poc_s0_minus1: [u16; 16],
    pub delta_poc_s1_minus1: [u16; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265LongTermRefPicsSps {
    pub used_by_curr_pic_lt_sps_flag: u32,
    pub lt_ref_pic_poc_lsb_sps: [u32; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265SequenceParameterSet {
    /// See [`StdVideoH265SpsFlags`].
    pub flags: u32,
    pub chroma_format_idc: u32,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_seq_parameter_set_id: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub reserved1: u8,
    pub reserved2: u8,
    pub palette_max_size: u8,
    pub delta_palette_max_predictor_size: u8,
    pub motion_vector_resolution_control_idc: u8,
    pub sps_num_palette_predictor_initializers_minus1: u8,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub pProfileTierLevel: *const StdVideoH265ProfileTierLevel,
    pub pDecPicBufMgr: *const StdVideoH265DecPicBufMgr,
    pub pScalingLists: *const StdVideoH265ScalingLists,
    pub pShortTermRefPicSet: *const StdVideoH265ShortTermRefPicSet,
    pub pLongTermRefPicsSps: *const StdVideoH265LongTermRefPicsSps,
    pub pSequenceParameterSetVui: *const StdVideoH265SequenceParameterSetVui,
    pub pPredictorPaletteEntries: *const c_void,
}

bit_fields! {
    StdVideoH265PpsFlags: u32 {
        dependent_slice_segments_enabled_flag: 1,
        output_flag_present_flag: 1,
        sign_data_hiding_enabled_flag: 1,
        cabac_init_present_flag: 1,
        constrained_intra_pred_flag: 1,
        transform_skip_enabled_flag: 1,
        cu_qp_delta_enabled_flag: 1,
        pps_slice_chroma_qp_offsets_present_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_flag: 1,
        transquant_bypass_enabled_flag: 1,
        tiles_enabled_flag: 1,
        entropy_coding_sync_enabled_flag: 1,
        uniform_spacing_flag: 1,
        loop_filter_across_tiles_enabled_flag: 1,
        pps_loop_filter_across_slices_enabled_flag: 1,
        deblocking_filter_control_present_flag: 1,
        deblocking_filter_override_enabled_flag: 1,
        pps_deblocking_filter_disabled_flag: 1,
        pps_scaling_list_data_present_flag: 1,
        lists_modification_present_flag: 1,
        slice_segment_header_extension_present_flag: 1,
        pps_extension_present_flag: 1,
        cross_component_prediction_enabled_flag: 1,
        chroma_qp_offset_list_enabled_flag: 1,
        pps_curr_pic_ref_enabled_flag: 1,
        residual_adaptive_colour_transform_enabled_flag: 1,
        pps_slice_act_qp_offsets_present_flag: 1,
        pps_palette_predictor_initializers_present_flag: 1,
        monochrome_palette_flag: 1,
        pps_range_extension_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoH265PictureParameterSet {
    /// See [`StdVideoH265PpsFlags`].
    pub flags: u32,
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub sps_video_parameter_set_id: u8,
    pub num_extra_slice_header_bits: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub log2_parallel_merge_level_minus2: u8,
    pub log2_max_transform_skip_block_size_minus2: u8,
    pub diff_cu_chroma_qp_offset_depth: u8,
    pub chroma_qp_offset_list_len_minus1: u8,
    pub cb_qp_offset_list: [i8; 6],
    pub cr_qp_offset_list: [i8; 6],
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
    pub pps_act_y_qp_offset_plus5: i8,
    pub pps_act_cb_qp_offset_plus5: i8,
    pub pps_act_cr_qp_offset_plus3: i8,
    pub pps_num_palette_predictor_initializers: u8,
    pub luma_bit_depth_entry_minus8: u8,
    pub chroma_bit_depth_entry_minus8: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub reserved1: u8,
    pub reserved2: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    pub reserved3: u32,
    pub pScalingLists: *const StdVideoH265ScalingLists,
    pub pPredictorPaletteEntries: *const c_void,
}

bit_fields! {
    StdVideoDecodeH265PictureInfoFlags: u32 {
        IrapPicFlag: 1,
        IdrPicFlag: 1,
        IsReference: 1,
        short_term_ref_pic_set_sps_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoDecodeH265PictureInfo {
    /// See [`StdVideoDecodeH265PictureInfoFlags`].
    pub flags: u32,
    pub sps_video_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub pps_pic_parameter_set_id: u8,
    pub NumDeltaPocsOfRefRpsIdx: u8,
    pub PicOrderCntVal: i32,
    pub NumBitsForSTRefPicSetInSlice: u16,
    pub reserved: u16,
    pub RefPicSetStCurrBefore: [u8; 8],
    pub RefPicSetStCurrAfter: [u8; 8],
    pub RefPicSetLtCurr: [u8; 8],
}

bit_fields! {
    StdVideoDecodeH265ReferenceInfoFlags: u32 {
        used_for_long_term_reference: 1,
        unused_for_reference: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoDecodeH265ReferenceInfo {
    /// See [`StdVideoDecodeH265ReferenceInfoFlags`].
    pub flags: u32,
    pub PicOrderCntVal: i32,
}

bit_fields! {
    StdVideoEncodeH265SliceSegmentHeaderFlags: u32 {
        first_slice_segment_in_pic_flag: 1,
        dependent_slice_segment_flag: 1,
        slice_sao_luma_flag: 1,
        slice_sao_chroma_flag: 1,
        num_ref_idx_active_override_flag: 1,
        mvd_l1_zero_flag: 1,
        cabac_init_flag: 1,
        cu_chroma_qp_offset_enabled_flag: 1,
        deblocking_filter_override_flag: 1,
        slice_deblocking_filter_disabled_flag: 1,
        collocated_from_l0_flag: 1,
        slice_loop_filter_across_slices_enabled_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH265SliceSegmentHeader {
    /// See [`StdVideoEncodeH265SliceSegmentHeaderFlags`].
    pub flags: u32,
    pub slice_type: u32,
    pub slice_segment_address: u32,
    pub collocated_ref_idx: u8,
    pub MaxNumMergeCand: u8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub slice_act_y_qp_offset: i8,
    pub slice_act_cb_qp_offset: i8,
    pub slice_act_cr_qp_offset: i8,
    pub slice_qp_delta: i8,
    pub reserved1: u16,
    pub pWeightTable: *const c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH265ReferenceListsInfo {
    pub flags: u32,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub RefPicList0: [u8; 15],
    pub RefPicList1: [u8; 15],
    pub list_entry_l0: [u8; 15],
    pub list_entry_l1: [u8; 15],
}

bit_fields! {
    StdVideoEncodeH265PictureInfoFlags: u32 {
        is_reference: 1,
        IrapPicFlag: 1,
        used_for_long_term_reference: 1,
        discardable_flag: 1,
        cross_layer_bla_flag: 1,
        pic_output_flag: 1,
        no_output_of_prior_pics_flag: 1,
        short_term_ref_pic_set_sps_flag: 1,
        slice_temporal_mvp_enabled_flag: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH265PictureInfo {
    /// See [`StdVideoEncodeH265PictureInfoFlags`].
    pub flags: u32,
    pub pic_type: u32,
    pub sps_video_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub pps_pic_parameter_set_id: u8,
    pub short_term_ref_pic_set_idx: u8,
    pub PicOrderCntVal: i32,
    pub TemporalId: u8,
    pub reserved1: [u8; 7],
    pub pRefLists: *const StdVideoEncodeH265ReferenceListsInfo,
    pub pShortTermRefPicSet: *const StdVideoH265ShortTermRefPicSet,
    pub pLongTermRefPics: *const c_void,
}

bit_fields! {
    StdVideoEncodeH265ReferenceInfoFlags: u32 {
        used_for_long_term_reference: 1,
        unused_for_reference: 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdVideoEncodeH265ReferenceInfo {
    /// See [`StdVideoEncodeH265ReferenceInfoFlags`].
    pub flags: u32,
    pub pic_type: u32,
    pub PicOrderCntVal: i32,
    pub TemporalId: u8,
}

structures! {
    VkApplicationInfo: 0,
    VkInstanceCreateInfo: 1,
    VkDeviceQueueCreateInfo: 2,
    VkDeviceCreateInfo: 3,
    VkPhysicalDeviceVulkan12Features: 51,
    VkPhysicalDeviceVulkan13Features: 53,
    VkPhysicalDeviceProperties2: 1000059001,
    VkPhysicalDeviceDriverProperties: 1000196000,
    VkQueueFamilyProperties2: 1000059005,
    VkQueueFamilyVideoPropertiesKHR: 1000023012,
    VkMemoryAllocateInfo: 5,
    VkMemoryDedicatedAllocateInfo: 1000127001,
    VkBufferCreateInfo: 12,
    VkImageCreateInfo: 14,
    VkImageViewCreateInfo: 15,
    VkCommandPoolCreateInfo: 39,
    VkCommandBufferAllocateInfo: 40,
    VkCommandBufferBeginInfo: 42,
    VkQueryPoolCreateInfo: 11,
    VkSemaphoreCreateInfo: 9,
    VkSemaphoreTypeCreateInfo: 1000207002,
    VkSemaphoreWaitInfo: 1000207004,
    VkMemoryBarrier2: 1000314000,
    VkImageMemoryBarrier2: 1000314002,
    VkDependencyInfo: 1000314003,
    VkSemaphoreSubmitInfo: 1000314005,
    VkCommandBufferSubmitInfo: 1000314006,
    VkSubmitInfo2: 1000314004,
    VkExternalMemoryBufferCreateInfo: 1000072000,
    VkExternalMemoryImageCreateInfo: 1000072001,
    VkExportMemoryAllocateInfo: 1000072002,
    VkImportMemoryFdInfoKHR: 1000074000,
    VkMemoryFdPropertiesKHR: 1000074001,
    VkMemoryGetFdInfoKHR: 1000074002,
    VkPhysicalDeviceExternalBufferInfo: 1000071002,
    VkExternalBufferProperties: 1000071003,
    VkFormatProperties2: 1000059002,
    VkDrmFormatModifierPropertiesListEXT: 1000158000,
    VkPhysicalDeviceImageFormatInfo2: 1000059004,
    VkPhysicalDeviceExternalImageFormatInfo: 1000071000,
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT: 1000158002,
    VkImageFormatProperties2: 1000059003,
    VkExternalImageFormatProperties: 1000071001,
    VkImageDrmFormatModifierExplicitCreateInfoEXT: 1000158004,
    VkBufferMemoryBarrier2: 1000314001,
    VkShaderModuleCreateInfo: 16,
    VkPipelineShaderStageCreateInfo: 18,
    VkComputePipelineCreateInfo: 29,
    VkDescriptorSetLayoutCreateInfo: 32,
    VkPipelineLayoutCreateInfo: 30,
    VkDescriptorPoolCreateInfo: 33,
    VkDescriptorSetAllocateInfo: 34,
    VkWriteDescriptorSet: 35,
    VkVideoProfileInfoKHR: 1000023000,
    VkVideoProfileListInfoKHR: 1000023013,
    VkVideoCapabilitiesKHR: 1000023001,
    VkPhysicalDeviceVideoFormatInfoKHR: 1000023014,
    VkVideoFormatPropertiesKHR: 1000023015,
    VkVideoSessionCreateInfoKHR: 1000023005,
    VkVideoSessionMemoryRequirementsKHR: 1000023003,
    VkBindVideoSessionMemoryInfoKHR: 1000023004,
    VkVideoSessionParametersCreateInfoKHR: 1000023006,
    VkVideoPictureResourceInfoKHR: 1000023002,
    VkVideoReferenceSlotInfoKHR: 1000023011,
    VkVideoBeginCodingInfoKHR: 1000023008,
    VkVideoEndCodingInfoKHR: 1000023009,
    VkVideoCodingControlInfoKHR: 1000023010,
    VkVideoDecodeCapabilitiesKHR: 1000024001,
    VkVideoDecodeInfoKHR: 1000024000,
    VkVideoDecodeH264ProfileInfoKHR: 1000040003,
    VkVideoDecodeH264CapabilitiesKHR: 1000040000,
    VkVideoDecodeH264SessionParametersAddInfoKHR: 1000040005,
    VkVideoDecodeH264SessionParametersCreateInfoKHR: 1000040004,
    VkVideoDecodeH264PictureInfoKHR: 1000040001,
    VkVideoDecodeH264DpbSlotInfoKHR: 1000040006,
    VkVideoDecodeH265ProfileInfoKHR: 1000187003,
    VkVideoDecodeH265CapabilitiesKHR: 1000187000,
    VkVideoDecodeH265SessionParametersAddInfoKHR: 1000187002,
    VkVideoDecodeH265SessionParametersCreateInfoKHR: 1000187001,
    VkVideoDecodeH265PictureInfoKHR: 1000187004,
    VkVideoDecodeH265DpbSlotInfoKHR: 1000187005,
    VkVideoEncodeCapabilitiesKHR: 1000299003,
    VkVideoEncodeUsageInfoKHR: 1000299004,
    VkVideoEncodeQualityLevelInfoKHR: 1000299008,
    VkVideoEncodeRateControlLayerInfoKHR: 1000299002,
    VkVideoEncodeRateControlInfoKHR: 1000299001,
    VkVideoEncodeSessionParametersGetInfoKHR: 1000299009,
    VkVideoEncodeSessionParametersFeedbackInfoKHR: 1000299010,
    VkVideoEncodeInfoKHR: 1000299000,
    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR: 1000299005,
    VkVideoEncodeH264ProfileInfoKHR: 1000038007,
    VkVideoEncodeH264CapabilitiesKHR: 1000038000,
    VkVideoEncodeH264SessionParametersAddInfoKHR: 1000038002,
    VkVideoEncodeH264SessionParametersCreateInfoKHR: 1000038001,
    VkVideoEncodeH264SessionParametersGetInfoKHR: 1000038012,
    VkVideoEncodeH264RateControlInfoKHR: 1000038008,
    VkVideoEncodeH264RateControlLayerInfoKHR: 1000038009,
    VkVideoEncodeH264NaluSliceInfoKHR: 1000038005,
    VkVideoEncodeH264PictureInfoKHR: 1000038003,
    VkVideoEncodeH264DpbSlotInfoKHR: 1000038004,
    VkVideoEncodeH265ProfileInfoKHR: 1000039007,
    VkVideoEncodeH265CapabilitiesKHR: 1000039000,
    VkVideoEncodeH265SessionParametersAddInfoKHR: 1000039002,
    VkVideoEncodeH265SessionParametersCreateInfoKHR: 1000039001,
    VkVideoEncodeH265SessionParametersGetInfoKHR: 1000039013,
    VkVideoEncodeH265RateControlInfoKHR: 1000039009,
    VkVideoEncodeH265RateControlLayerInfoKHR: 1000039010,
    VkVideoEncodeH265NaluSliceSegmentInfoKHR: 1000039005,
    VkVideoEncodeH265PictureInfoKHR: 1000039003,
    VkVideoEncodeH265DpbSlotInfoKHR: 1000039004,
}

zeroed_default!(
    VkExtent2D,
    VkExtent3D,
    VkOffset2D,
    VkOffset3D,
    VkExtensionProperties,
    VkConformanceVersion,
    VkPhysicalDeviceProperties,
    VkMemoryType,
    VkMemoryHeap,
    VkPhysicalDeviceMemoryProperties,
    VkQueueFamilyProperties,
    VkMemoryRequirements,
    VkComponentMapping,
    VkImageSubresourceRange,
    VkImageSubresourceLayers,
    VkBufferImageCopy,
    VkExternalMemoryProperties,
    VkFormatProperties,
    VkDrmFormatModifierPropertiesEXT,
    VkImageFormatProperties,
    VkImageSubresource,
    VkSubresourceLayout,
    VkDescriptorSetLayoutBinding,
    VkDescriptorPoolSize,
    VkDescriptorImageInfo,
    VkDescriptorBufferInfo,
    StdVideoH264SequenceParameterSetVui,
    StdVideoH264ScalingLists,
    StdVideoH264SequenceParameterSet,
    StdVideoH264PictureParameterSet,
    StdVideoDecodeH264PictureInfo,
    StdVideoDecodeH264ReferenceInfo,
    StdVideoEncodeH264ReferenceListsInfo,
    StdVideoEncodeH264PictureInfo,
    StdVideoEncodeH264ReferenceInfo,
    StdVideoEncodeH264SliceHeader,
    StdVideoH265DecPicBufMgr,
    StdVideoH265ProfileTierLevel,
    StdVideoH265VideoParameterSet,
    StdVideoH265ScalingLists,
    StdVideoH265SequenceParameterSetVui,
    StdVideoH265ShortTermRefPicSet,
    StdVideoH265LongTermRefPicsSps,
    StdVideoH265SequenceParameterSet,
    StdVideoH265PictureParameterSet,
    StdVideoDecodeH265PictureInfo,
    StdVideoDecodeH265ReferenceInfo,
    StdVideoEncodeH265SliceSegmentHeader,
    StdVideoEncodeH265ReferenceListsInfo,
    StdVideoEncodeH265PictureInfo,
    StdVideoEncodeH265ReferenceInfo,
);

/// Defines a table of functions and how to load it.
macro_rules! functions {
    ($(#[$doc:meta])* $table:ident {
        $($name:ident: ($($arg:ty),* $(,)?) $(-> $ret:ty)?;)*
    }) => {
        $(#[$doc])*
        pub struct $table {
            $(pub $name: unsafe extern "system" fn($($arg),*) $(-> $ret)?),*
        }

        impl $table {
            /// Looks up all functions with `find`, whose argument is a C string.
            ///
            /// # Safety
            ///
            /// `find` must return the address of the function with that name, or null.
            pub unsafe fn load(find: impl Fn(*const c_char) -> *const c_void) -> Result<Self> {
                Ok(Self {$(
                    $name: {
                        let symbol = find(concat!(stringify!($name), "\0").as_ptr().cast());
                        if symbol.is_null() {
                            return Err(Error::NotAvailable(concat!(
                                "the Vulkan function ",
                                stringify!($name),
                            )));
                        }
                        // SAFETY: this is the address of the function with this name, which has the
                        // declared signature.
                        unsafe {
                            std::mem::transmute::<
                                *const c_void,
                                unsafe extern "system" fn($($arg),*) $(-> $ret)?,
                            >(symbol)
                        }
                    }
                ),*})
            }
        }
    };
}

/// `vkGetInstanceProcAddr` and `vkGetDeviceProcAddr`, whose first argument is a [`VkInstance`] or
/// [`VkDevice`].
pub type GetProcAddr = unsafe extern "system" fn(*mut c_void, *const c_char) -> *const c_void;

functions! {
    /// Functions that work without an instance.
    GlobalFunctions {
        vkCreateInstance: (*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
        vkEnumerateInstanceVersion: (*mut u32) -> VkResult;
    }
}

functions! {
    /// Functions for instances and physical devices.
    InstanceFunctions {
        vkDestroyInstance: (VkInstance, *const c_void);
        vkEnumeratePhysicalDevices: (VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
        vkGetPhysicalDeviceProperties2: (VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
        vkGetPhysicalDeviceMemoryProperties: (VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
        vkGetPhysicalDeviceQueueFamilyProperties2: (VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties2);
        vkGetPhysicalDeviceFormatProperties2: (VkPhysicalDevice, u32, *mut VkFormatProperties2);
        vkGetPhysicalDeviceImageFormatProperties2: (VkPhysicalDevice, *const VkPhysicalDeviceImageFormatInfo2, *mut VkImageFormatProperties2) -> VkResult;
        vkGetPhysicalDeviceExternalBufferProperties: (VkPhysicalDevice, *const VkPhysicalDeviceExternalBufferInfo, *mut VkExternalBufferProperties);
        vkEnumerateDeviceExtensionProperties: (VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
        vkGetPhysicalDeviceVideoCapabilitiesKHR: (VkPhysicalDevice, *const VkVideoProfileInfoKHR, *mut VkVideoCapabilitiesKHR) -> VkResult;
        vkGetPhysicalDeviceVideoFormatPropertiesKHR: (VkPhysicalDevice, *const VkPhysicalDeviceVideoFormatInfoKHR, *mut u32, *mut VkVideoFormatPropertiesKHR) -> VkResult;
        vkCreateDevice: (VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
        vkGetDeviceProcAddr: (VkDevice, *const c_char) -> *const c_void;
    }
}

/// A function that destroys an object of a device.
pub type Destroy = unsafe extern "system" fn(VkDevice, VkObject, *const c_void);

functions! {
    /// Functions for devices that support everything that decoders need.
    DeviceFunctions {
        vkDestroyDevice: (VkDevice, *const c_void);
        vkDeviceWaitIdle: (VkDevice) -> VkResult;
        vkGetDeviceQueue: (VkDevice, u32, u32, *mut VkQueue);
        vkQueueSubmit2: (VkQueue, u32, *const VkSubmitInfo2, VkObject) -> VkResult;
        vkCreateSemaphore: (VkDevice, *const VkSemaphoreCreateInfo, *const c_void, *mut VkSemaphore) -> VkResult;
        vkDestroySemaphore: (VkDevice, VkSemaphore, *const c_void);
        vkWaitSemaphores: (VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult;
        vkAllocateMemory: (VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
        vkFreeMemory: (VkDevice, VkDeviceMemory, *const c_void);
        vkMapMemory: (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, u32, *mut *mut c_void) -> VkResult;
        vkCreateBuffer: (VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
        vkDestroyBuffer: (VkDevice, VkBuffer, *const c_void);
        vkGetBufferMemoryRequirements: (VkDevice, VkBuffer, *mut VkMemoryRequirements);
        vkBindBufferMemory: (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
        vkCreateImage: (VkDevice, *const VkImageCreateInfo, *const c_void, *mut VkImage) -> VkResult;
        vkDestroyImage: (VkDevice, VkImage, *const c_void);
        vkGetImageMemoryRequirements: (VkDevice, VkImage, *mut VkMemoryRequirements);
        vkBindImageMemory: (VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult;
        vkCreateImageView: (VkDevice, *const VkImageViewCreateInfo, *const c_void, *mut VkImageView) -> VkResult;
        vkDestroyImageView: (VkDevice, VkImageView, *const c_void);
        vkCreateCommandPool: (VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
        vkDestroyCommandPool: (VkDevice, VkCommandPool, *const c_void);
        vkAllocateCommandBuffers: (VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
        vkBeginCommandBuffer: (VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
        vkEndCommandBuffer: (VkCommandBuffer) -> VkResult;
        vkCmdPipelineBarrier2: (VkCommandBuffer, *const VkDependencyInfo);
        vkCmdCopyImageToBuffer: (VkCommandBuffer, VkImage, u32, VkBuffer, u32, *const VkBufferImageCopy);
        vkCreateVideoSessionKHR: (VkDevice, *const VkVideoSessionCreateInfoKHR, *const c_void, *mut VkVideoSessionKHR) -> VkResult;
        vkDestroyVideoSessionKHR: (VkDevice, VkVideoSessionKHR, *const c_void);
        vkGetVideoSessionMemoryRequirementsKHR: (VkDevice, VkVideoSessionKHR, *mut u32, *mut VkVideoSessionMemoryRequirementsKHR) -> VkResult;
        vkBindVideoSessionMemoryKHR: (VkDevice, VkVideoSessionKHR, u32, *const VkBindVideoSessionMemoryInfoKHR) -> VkResult;
        vkCreateVideoSessionParametersKHR: (VkDevice, *const VkVideoSessionParametersCreateInfoKHR, *const c_void, *mut VkVideoSessionParametersKHR) -> VkResult;
        vkDestroyVideoSessionParametersKHR: (VkDevice, VkVideoSessionParametersKHR, *const c_void);
        vkCmdBeginVideoCodingKHR: (VkCommandBuffer, *const VkVideoBeginCodingInfoKHR);
        vkCmdControlVideoCodingKHR: (VkCommandBuffer, *const VkVideoCodingControlInfoKHR);
        vkCmdEndVideoCodingKHR: (VkCommandBuffer, *const VkVideoEndCodingInfoKHR);
    }
}

functions! {
    /// Functions for devices that can decode.
    DecodeFunctions {
        vkCmdDecodeVideoKHR: (VkCommandBuffer, *const VkVideoDecodeInfoKHR);
    }
}

functions! {
    /// Functions for devices that can encode.
    EncodeFunctions {
        vkCmdEncodeVideoKHR: (VkCommandBuffer, *const VkVideoEncodeInfoKHR);
        vkGetEncodedVideoSessionParametersKHR: (VkDevice, *const VkVideoEncodeSessionParametersGetInfoKHR, *mut VkVideoEncodeSessionParametersFeedbackInfoKHR, *mut usize, *mut c_void) -> VkResult;
        vkCmdCopyBufferToImage: (VkCommandBuffer, VkBuffer, VkImage, u32, u32, *const VkBufferImageCopy);
        vkCreateQueryPool: (VkDevice, *const VkQueryPoolCreateInfo, *const c_void, *mut VkQueryPool) -> VkResult;
        vkDestroyQueryPool: (VkDevice, VkQueryPool, *const c_void);
        vkCmdResetQueryPool: (VkCommandBuffer, VkQueryPool, u32, u32);
        vkCmdBeginQuery: (VkCommandBuffer, VkQueryPool, u32, u32);
        vkCmdEndQuery: (VkCommandBuffer, VkQueryPool, u32);
        vkGetQueryPoolResults: (VkDevice, VkQueryPool, u32, u32, usize, *mut c_void, VkDeviceSize, u32) -> VkResult;
    }
}

functions! {
    /// Functions for devices that can share and convert pictures.
    DmaBufFunctions {
        vkGetMemoryFdKHR: (VkDevice, *const VkMemoryGetFdInfoKHR, *mut i32) -> VkResult;
        vkGetMemoryFdPropertiesKHR: (VkDevice, u32, i32, *mut VkMemoryFdPropertiesKHR) -> VkResult;
        vkGetImageSubresourceLayout: (VkDevice, VkImage, *const VkImageSubresource, *mut VkSubresourceLayout);
        vkCreateShaderModule: (VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
        vkDestroyShaderModule: (VkDevice, VkShaderModule, *const c_void);
        vkCreateDescriptorSetLayout: (VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
        vkDestroyDescriptorSetLayout: (VkDevice, VkDescriptorSetLayout, *const c_void);
        vkCreatePipelineLayout: (VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
        vkDestroyPipelineLayout: (VkDevice, VkPipelineLayout, *const c_void);
        vkCreateComputePipelines: (VkDevice, VkObject, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
        vkDestroyPipeline: (VkDevice, VkPipeline, *const c_void);
        vkCreateDescriptorPool: (VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
        vkDestroyDescriptorPool: (VkDevice, VkDescriptorPool, *const c_void);
        vkAllocateDescriptorSets: (VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
        vkUpdateDescriptorSets: (VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
        vkCmdBindPipeline: (VkCommandBuffer, u32, VkPipeline);
        vkCmdBindDescriptorSets: (VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
        vkCmdDispatch: (VkCommandBuffer, u32, u32, u32);
    }
}

#[cfg(all(test, feature = "ffmpeg-oracle"))]
functions! {
    /// Functions that only tests need.
    TestFunctions {
        vkCmdCopyBuffer: (VkCommandBuffer, VkBuffer, VkBuffer, u32, *const [VkDeviceSize; 3]);
    }
}

/// The Vulkan loader, which forwards calls to the drivers.
pub struct Loader {
    pub get_instance_proc_addr: GetProcAddr,
    pub functions: GlobalFunctions,
}

impl Loader {
    /// Loads the library on first use. It is never unloaded.
    pub fn get() -> Result<&'static Self> {
        static LOADER: OnceLock<Option<Loader>> = OnceLock::new();
        LOADER
            .get_or_init(|| {
                let symbol =
                    SharedLibrary::open(c"libvulkan.so.1")?.symbol("vkGetInstanceProcAddr\0")?;
                // SAFETY: this is the address of the function with this name, which has this
                // signature.
                let get_instance_proc_addr =
                    unsafe { std::mem::transmute::<*mut c_void, GetProcAddr>(symbol) };
                // SAFETY: the function returns the address of the function with that name. No
                // instance is needed for these functions.
                let functions = unsafe {
                    GlobalFunctions::load(|name| get_instance_proc_addr(std::ptr::null_mut(), name))
                };
                Some(Loader {
                    get_instance_proc_addr,
                    functions: functions.ok()?,
                })
            })
            .as_ref()
            .ok_or(Error::NotAvailable("Vulkan is not installed"))
    }
}

/// Returns an error if `result` says that `function` failed.
pub fn check(function: &'static str, result: VkResult) -> Result<()> {
    if result == VK_SUCCESS {
        return Ok(());
    }
    Err(Error::Driver {
        function,
        message: match result {
            2 => "timeout",
            VK_INCOMPLETE => "incomplete result",
            -1 => "out of memory",
            -2 => "out of GPU memory",
            -3 => "initialization failed",
            VK_ERROR_DEVICE_LOST => "device lost",
            -5 => "mapping memory failed",
            -7 => "extension not present",
            -8 => "feature not present",
            -9 => "incompatible driver",
            -10 => "too many objects",
            -11 => "format not supported",
            -1_000_023_000 => "image usage not supported",
            -1_000_023_001 => "picture layout not supported",
            -1_000_023_002 => "operation not supported for the video profile",
            -1_000_023_003 => "format not supported for the video profile",
            -1_000_023_004 => "codec not supported for the video profile",
            -1_000_023_005 => "version of the video headers not supported",
            -1_000_072_003 => "invalid external handle",
            -1_000_158_000 => "memory layout not supported",
            -1_000_299_000 => "invalid parameter sets",
            _ => "unknown error",
        },
    })
}

/// Converts a C string in an array, which may lack the zero byte at the end.
pub fn string(chars: &[c_char]) -> String {
    let bytes: Vec<u8> = chars.iter().map(|&c| c.cast_unsigned()).collect();
    let end = bytes.iter().position(|&byte| byte == 0);
    String::from_utf8_lossy(&bytes[..end.unwrap_or(bytes.len())]).into_owned()
}

/// Returns the name and version of the headers that describe a codec.
pub fn std_header(name: &CStr) -> VkExtensionProperties {
    let mut properties = VkExtensionProperties {
        extensionName: [0; 256],
        // `VK_MAKE_VIDEO_STD_VERSION(1, 0, 0)`
        specVersion: 1 << 22,
    };
    for (target, &byte) in properties.extensionName.iter_mut().zip(name.to_bytes()) {
        *target = byte.cast_signed();
    }
    properties
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    /// The expected sizes are those of the C types in the headers of Vulkan 1.4.312.
    #[test]
    fn types_have_the_same_size_as_in_c() {
        macro_rules! assert_sizes {
            ($($name:ty: $size:literal),* $(,)?) => {$(
                assert_eq!(size_of::<$name>(), $size, stringify!($name));
            )*};
        }
        assert_sizes!(
            VkExtent2D: 8,
            VkExtent3D: 12,
            VkOffset2D: 8,
            VkOffset3D: 12,
            VkExtensionProperties: 260,
            VkConformanceVersion: 4,
            VkApplicationInfo: 48,
            VkInstanceCreateInfo: 64,
            VkDeviceQueueCreateInfo: 40,
            VkDeviceCreateInfo: 72,
            VkPhysicalDeviceVulkan12Features: 208,
            VkPhysicalDeviceVulkan13Features: 80,
            VkPhysicalDeviceProperties: 824,
            VkPhysicalDeviceProperties2: 840,
            VkPhysicalDeviceDriverProperties: 536,
            VkMemoryType: 8,
            VkMemoryHeap: 16,
            VkPhysicalDeviceMemoryProperties: 520,
            VkQueueFamilyProperties: 24,
            VkQueueFamilyProperties2: 40,
            VkQueueFamilyVideoPropertiesKHR: 24,
            VkMemoryRequirements: 24,
            VkMemoryAllocateInfo: 32,
            VkMemoryDedicatedAllocateInfo: 32,
            VkBufferCreateInfo: 56,
            VkImageCreateInfo: 88,
            VkComponentMapping: 16,
            VkImageSubresourceRange: 20,
            VkImageSubresourceLayers: 16,
            VkImageViewCreateInfo: 80,
            VkCommandPoolCreateInfo: 24,
            VkCommandBufferAllocateInfo: 32,
            VkCommandBufferBeginInfo: 32,
            VkBufferImageCopy: 56,
            VkQueryPoolCreateInfo: 32,
            VkSemaphoreCreateInfo: 24,
            VkSemaphoreTypeCreateInfo: 32,
            VkSemaphoreWaitInfo: 40,
            VkMemoryBarrier2: 48,
            VkImageMemoryBarrier2: 96,
            VkDependencyInfo: 64,
            VkSemaphoreSubmitInfo: 48,
            VkCommandBufferSubmitInfo: 32,
            VkSubmitInfo2: 64,
            VkExternalMemoryBufferCreateInfo: 24,
            VkExternalMemoryImageCreateInfo: 24,
            VkExportMemoryAllocateInfo: 24,
            VkImportMemoryFdInfoKHR: 24,
            VkMemoryFdPropertiesKHR: 24,
            VkMemoryGetFdInfoKHR: 32,
            VkExternalMemoryProperties: 12,
            VkPhysicalDeviceExternalBufferInfo: 32,
            VkExternalBufferProperties: 32,
            VkFormatProperties: 12,
            VkFormatProperties2: 32,
            VkDrmFormatModifierPropertiesEXT: 16,
            VkDrmFormatModifierPropertiesListEXT: 32,
            VkPhysicalDeviceImageFormatInfo2: 40,
            VkPhysicalDeviceExternalImageFormatInfo: 24,
            VkPhysicalDeviceImageDrmFormatModifierInfoEXT: 40,
            VkImageFormatProperties: 32,
            VkImageFormatProperties2: 48,
            VkExternalImageFormatProperties: 32,
            VkImageSubresource: 12,
            VkSubresourceLayout: 40,
            VkImageDrmFormatModifierExplicitCreateInfoEXT: 40,
            VkBufferMemoryBarrier2: 80,
            VkShaderModuleCreateInfo: 40,
            VkPipelineShaderStageCreateInfo: 48,
            VkComputePipelineCreateInfo: 96,
            VkDescriptorSetLayoutBinding: 24,
            VkDescriptorSetLayoutCreateInfo: 32,
            VkPipelineLayoutCreateInfo: 48,
            VkDescriptorPoolSize: 8,
            VkDescriptorPoolCreateInfo: 40,
            VkDescriptorSetAllocateInfo: 40,
            VkDescriptorImageInfo: 24,
            VkDescriptorBufferInfo: 24,
            VkWriteDescriptorSet: 64,
            VkVideoProfileInfoKHR: 32,
            VkVideoProfileListInfoKHR: 32,
            VkVideoCapabilitiesKHR: 336,
            VkPhysicalDeviceVideoFormatInfoKHR: 24,
            VkVideoFormatPropertiesKHR: 56,
            VkVideoSessionCreateInfoKHR: 64,
            VkVideoSessionMemoryRequirementsKHR: 48,
            VkBindVideoSessionMemoryInfoKHR: 48,
            VkVideoSessionParametersCreateInfoKHR: 40,
            VkVideoPictureResourceInfoKHR: 48,
            VkVideoReferenceSlotInfoKHR: 32,
            VkVideoBeginCodingInfoKHR: 56,
            VkVideoEndCodingInfoKHR: 24,
            VkVideoCodingControlInfoKHR: 24,
            VkVideoDecodeCapabilitiesKHR: 24,
            VkVideoDecodeInfoKHR: 120,
            VkVideoDecodeH264ProfileInfoKHR: 24,
            VkVideoDecodeH264CapabilitiesKHR: 32,
            VkVideoDecodeH264SessionParametersAddInfoKHR: 48,
            VkVideoDecodeH264SessionParametersCreateInfoKHR: 32,
            VkVideoDecodeH264PictureInfoKHR: 40,
            VkVideoDecodeH264DpbSlotInfoKHR: 24,
            VkVideoDecodeH265ProfileInfoKHR: 24,
            VkVideoDecodeH265CapabilitiesKHR: 24,
            VkVideoDecodeH265SessionParametersAddInfoKHR: 64,
            VkVideoDecodeH265SessionParametersCreateInfoKHR: 40,
            VkVideoDecodeH265PictureInfoKHR: 40,
            VkVideoDecodeH265DpbSlotInfoKHR: 24,
            VkVideoEncodeCapabilitiesKHR: 56,
            VkVideoEncodeUsageInfoKHR: 32,
            VkVideoEncodeQualityLevelInfoKHR: 24,
            VkVideoEncodeRateControlLayerInfoKHR: 40,
            VkVideoEncodeRateControlInfoKHR: 48,
            VkVideoEncodeSessionParametersGetInfoKHR: 24,
            VkVideoEncodeSessionParametersFeedbackInfoKHR: 24,
            VkVideoEncodeInfoKHR: 128,
            VkQueryPoolVideoEncodeFeedbackCreateInfoKHR: 24,
            VkVideoEncodeH264ProfileInfoKHR: 24,
            VkVideoEncodeH264CapabilitiesKHR: 72,
            VkVideoEncodeH264SessionParametersAddInfoKHR: 48,
            VkVideoEncodeH264SessionParametersCreateInfoKHR: 32,
            VkVideoEncodeH264SessionParametersGetInfoKHR: 32,
            VkVideoEncodeH264RateControlInfoKHR: 40,
            VkVideoEncodeH264RateControlLayerInfoKHR: 64,
            VkVideoEncodeH264NaluSliceInfoKHR: 32,
            VkVideoEncodeH264PictureInfoKHR: 48,
            VkVideoEncodeH264DpbSlotInfoKHR: 24,
            VkVideoEncodeH265ProfileInfoKHR: 24,
            VkVideoEncodeH265CapabilitiesKHR: 88,
            VkVideoEncodeH265SessionParametersAddInfoKHR: 64,
            VkVideoEncodeH265SessionParametersCreateInfoKHR: 40,
            VkVideoEncodeH265SessionParametersGetInfoKHR: 40,
            VkVideoEncodeH265RateControlInfoKHR: 40,
            VkVideoEncodeH265RateControlLayerInfoKHR: 64,
            VkVideoEncodeH265NaluSliceSegmentInfoKHR: 32,
            VkVideoEncodeH265PictureInfoKHR: 40,
            VkVideoEncodeH265DpbSlotInfoKHR: 24,
            StdVideoH264SequenceParameterSetVui: 40,
            StdVideoH264ScalingLists: 484,
            StdVideoH264SequenceParameterSet: 88,
            StdVideoH264PictureParameterSet: 24,
            StdVideoDecodeH264PictureInfo: 20,
            StdVideoDecodeH264ReferenceInfo: 16,
            StdVideoEncodeH264ReferenceListsInfo: 104,
            StdVideoEncodeH264PictureInfo: 32,
            StdVideoEncodeH264ReferenceInfo: 24,
            StdVideoEncodeH264SliceHeader: 32,
            StdVideoH265DecPicBufMgr: 44,
            StdVideoH265ProfileTierLevel: 12,
            StdVideoH265VideoParameterSet: 48,
            StdVideoH265ScalingLists: 1000,
            StdVideoH265SequenceParameterSetVui: 56,
            StdVideoH265ShortTermRefPicSet: 88,
            StdVideoH265LongTermRefPicsSps: 132,
            StdVideoH265SequenceParameterSet: 112,
            StdVideoH265PictureParameterSet: 144,
            StdVideoDecodeH265PictureInfo: 40,
            StdVideoDecodeH265ReferenceInfo: 8,
            StdVideoEncodeH265SliceSegmentHeader: 32,
            StdVideoEncodeH265ReferenceListsInfo: 68,
            StdVideoEncodeH265PictureInfo: 48,
            StdVideoEncodeH265ReferenceInfo: 16,
        );
    }
}

//! GPUs, their capabilities, and their queues.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::ffi::*;
use super::profile::{Limits, Operation, Profile, VideoCodec};
use crate::common::Capability;
use crate::error::{Error, Result};

/// Calls a Vulkan function with a device as first argument, and checks its result.
macro_rules! vk {
    ($device:expr, $function:ident($($arg:expr),* $(,)?)) => {{
        let inner = &*$device.0;
        check(
            stringify!($function),
            (inner.functions.$function)(inner.handle, $($arg),*),
        )
    }};
}
pub(super) use vk;

/// How long operations of the GPU may take, in nanoseconds.
const TIMEOUT: u64 = 5_000_000_000;

/// A GPU that supports Vulkan Video.
///
/// All of them in a process are the same device. It stays open until the process ends, because
/// NVIDIA's driver can deadlock if a device is closed while another thread ends that has used it.
#[derive(Clone)]
pub struct Device(pub(super) Arc<Inner>);

pub(super) struct Inner {
    pub(super) functions: DeviceFunctions,
    pub(super) decode_functions: Option<DecodeFunctions>,
    pub(super) encode_functions: Option<EncodeFunctions>,
    pub(super) handle: VkDevice,
    _instance: Instance,
    driver: String,
    memory: VkPhysicalDeviceMemoryProperties,
    decode_queue: Option<Queue>,
    encode_queue: Option<Queue>,
    profiles: Vec<(Profile, Limits)>,
    /// Whether the driver has given up after an error.
    is_lost: AtomicBool,
}

/// The device of this process, after it was opened for the first time.
static SHARED: Mutex<Option<Device>> = Mutex::new(None);

// SAFETY: Vulkan devices can be used by several threads. Functions whose arguments need external
// synchronization are only called with exclusive access: queues are protected by a mutex, and other
// objects by not being cloned.
unsafe impl Send for Inner {}
// SAFETY: see above.
unsafe impl Sync for Inner {}

/// A queue that executes the commands of all encoders or decoders in order.
struct Queue {
    family: u32,
    handle: VkQueue,
    /// Counts the submissions that have finished.
    finished: VkSemaphore,
    /// Number of submissions. The queue may only be used while this is locked.
    submitted: Mutex<u64>,
}

struct Instance {
    functions: InstanceFunctions,
    handle: VkInstance,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: the instance exists, and its device was destroyed before.
        unsafe { (self.functions.vkDestroyInstance)(self.handle, ptr::null()) };
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: everything created from the device holds a reference to `self`, so only the
        // semaphores are left. They are not in use anymore when the device is idle.
        unsafe {
            (self.functions.vkDeviceWaitIdle)(self.handle);
            for queue in [&self.decode_queue, &self.encode_queue]
                .into_iter()
                .flatten()
            {
                (self.functions.vkDestroySemaphore)(self.handle, queue.finished, ptr::null());
            }
            (self.functions.vkDestroyDevice)(self.handle, ptr::null());
        }
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Device").field(&self.0.driver).finish()
    }
}

/// A GPU that was not opened yet.
struct Candidate<'a> {
    functions: &'a InstanceFunctions,
    handle: VkPhysicalDevice,
}

impl Instance {
    fn new() -> Result<Self> {
        let loader = Loader::get()?;
        let mut version = 0;
        // SAFETY: the version is written to a local variable.
        let result = unsafe { (loader.functions.vkEnumerateInstanceVersion)(&mut version) };
        check("vkEnumerateInstanceVersion", result)?;
        if version < API_VERSION {
            return Err(Error::NotAvailable("Vulkan 1.3 is not installed"));
        }
        let application = VkApplicationInfo {
            apiVersion: API_VERSION,
            ..Default::default()
        };
        let info = VkInstanceCreateInfo {
            pApplicationInfo: &application,
            ..Default::default()
        };
        let mut handle = ptr::null_mut();
        // SAFETY: the structures are valid, and the handle is written to a local variable.
        let result =
            unsafe { (loader.functions.vkCreateInstance)(&info, ptr::null(), &mut handle) };
        check("vkCreateInstance", result)?;
        // SAFETY: the instance exists, so this returns the addresses of its functions.
        let functions = unsafe {
            InstanceFunctions::load(|name| (loader.get_instance_proc_addr)(handle, name))
        };
        Ok(Self {
            // Every loader for Vulkan 1.3 has these functions, so the instance is not leaked.
            functions: functions?,
            handle,
        })
    }

    fn candidates(&self) -> Result<Vec<Candidate<'_>>> {
        let handles = list(ptr::null_mut(), |count, handles| {
            // SAFETY: the instance exists, and the list has space for `count` handles.
            unsafe { (self.functions.vkEnumeratePhysicalDevices)(self.handle, count, handles) }
        });
        let handles = handles.map_err(|result| {
            let error = check("vkEnumeratePhysicalDevices", result);
            error.expect_err("only called for errors")
        })?;
        let functions = &self.functions;
        let candidates = handles.into_iter();
        Ok(candidates
            .map(|handle| Candidate { functions, handle })
            .collect())
    }
}

/// Calls a function that returns a list: first to get the number of entries, then to get them.
fn list<T: Clone>(
    empty: T,
    get: impl Fn(&mut u32, *mut T) -> VkResult,
) -> std::result::Result<Vec<T>, VkResult> {
    let mut count = 0;
    let result = get(&mut count, ptr::null_mut());
    if result != VK_SUCCESS {
        return Err(result);
    }
    let mut entries = vec![empty; count as usize];
    let result = get(&mut count, entries.as_mut_ptr());
    if result != VK_SUCCESS && result != VK_INCOMPLETE {
        return Err(result);
    }
    entries.truncate(count as usize);
    Ok(entries)
}

impl Candidate<'_> {
    /// Returns the name of the GPU and its driver, or `None` if it only supports old versions of
    /// Vulkan.
    fn driver(&self) -> Option<String> {
        let mut driver = VkPhysicalDeviceDriverProperties::default();
        let mut properties = VkPhysicalDeviceProperties2 {
            pNext: ptr::from_mut(&mut driver).cast(),
            ..Default::default()
        };
        // SAFETY: the device exists, and the structures are valid.
        unsafe { (self.functions.vkGetPhysicalDeviceProperties2)(self.handle, &mut properties) };
        let properties = &properties.properties;
        (properties.apiVersion >= API_VERSION).then(|| {
            format!(
                "{} ({} {})",
                string(&properties.deviceName),
                string(&driver.driverName),
                string(&driver.driverInfo),
            )
        })
    }

    fn extensions(&self) -> Vec<String> {
        let empty = VkExtensionProperties::default();
        let extensions = list(empty, |count, properties| {
            // SAFETY: the device exists, and the list has space for `count` entries.
            unsafe {
                (self.functions.vkEnumerateDeviceExtensionProperties)(
                    self.handle,
                    ptr::null(),
                    count,
                    properties,
                )
            }
        });
        let extensions = extensions.unwrap_or_default();
        let names = extensions.iter().map(|e| string(&e.extensionName));
        names.collect()
    }

    /// Returns the queue family for an operation, and the codecs it supports.
    ///
    /// The queue has to support copies too, so that pictures don't have to change queues.
    fn queue_family(&self, operation: Operation) -> Option<(u32, u32)> {
        let mut count = 0;
        // SAFETY: the device exists. Without a list, only the number is written.
        unsafe {
            (self.functions.vkGetPhysicalDeviceQueueFamilyProperties2)(
                self.handle,
                &mut count,
                ptr::null_mut(),
            );
        }
        let mut codecs = vec![VkQueueFamilyVideoPropertiesKHR::default(); count as usize];
        let mut families: Vec<_> = codecs
            .iter_mut()
            .map(|codecs| VkQueueFamilyProperties2 {
                pNext: ptr::from_mut(codecs).cast(),
                ..Default::default()
            })
            .collect();
        // SAFETY: the list has space for `count` entries, whose pointers are valid.
        unsafe {
            (self.functions.vkGetPhysicalDeviceQueueFamilyProperties2)(
                self.handle,
                &mut count,
                families.as_mut_ptr(),
            );
        }
        let required = VK_QUEUE_TRANSFER_BIT
            | match operation {
                Operation::Decode => VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                Operation::Encode => VK_QUEUE_VIDEO_ENCODE_BIT_KHR,
            };
        let flags = families
            .iter()
            .map(|family| family.queueFamilyProperties.queueFlags);
        let index = flags.into_iter().position(|f| f & required == required)?;
        Some((index as u32, codecs[index].videoCodecOperations))
    }

    /// Returns what the GPU can do with `profile`, or `None` if it does not support it in the way
    /// this backend needs.
    fn limits(&self, profile: Profile) -> Option<Limits> {
        let mut codec: [CodecCapabilities; 1] = [match (profile.operation, profile.codec) {
            (Operation::Decode, VideoCodec::H264) => {
                CodecCapabilities::DecodeH264(Default::default())
            }
            (Operation::Decode, VideoCodec::Hevc) => {
                CodecCapabilities::DecodeHevc(Default::default())
            }
            (Operation::Encode, VideoCodec::H264) => {
                CodecCapabilities::EncodeH264(Default::default())
            }
            (Operation::Encode, VideoCodec::Hevc) => {
                CodecCapabilities::EncodeHevc(Default::default())
            }
        }];
        let codec = codec[0].as_mut_ptr();
        let mut decode = VkVideoDecodeCapabilitiesKHR {
            pNext: codec,
            ..Default::default()
        };
        let mut encode = VkVideoEncodeCapabilitiesKHR {
            pNext: codec,
            ..Default::default()
        };
        let mut capabilities = VkVideoCapabilitiesKHR {
            pNext: match profile.operation {
                Operation::Decode => ptr::from_mut(&mut decode).cast(),
                Operation::Encode => ptr::from_mut(&mut encode).cast(),
            },
            ..Default::default()
        };
        // SAFETY: the device exists and supports the extension of the profile. The structures form
        // the chain that belongs to the profile.
        let result = profile.with_info(|info| unsafe {
            (self.functions.vkGetPhysicalDeviceVideoCapabilitiesKHR)(
                self.handle,
                info,
                &mut capabilities,
            )
        });
        if result != VK_SUCCESS {
            return None;
        }
        let rate_control_mode = [
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR,
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR,
        ]
        .into_iter()
        .find(|mode| encode.rateControlModes & mode != 0)
        .unwrap_or(0);
        let (usages, is_suitable) = match profile.operation {
            Operation::Decode => (
                vec![DECODE_USAGE],
                decode.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR != 0,
            ),
            Operation::Encode => (
                vec![SOURCE_USAGE, RECONSTRUCTED_USAGE],
                rate_control_mode != 0,
            ),
        };
        let has_separate_images =
            capabilities.flags & VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR != 0;
        let is_suitable = is_suitable
            && has_separate_images
            && usages
                .iter()
                .all(|&usage| self.supports_nv12(profile, usage));
        let size = |extent: VkExtent2D| (extent.width, extent.height);
        let alignment = capabilities
            .minBitstreamBufferOffsetAlignment
            .max(capabilities.minBitstreamBufferSizeAlignment)
            .max(1);
        let granularity = size(capabilities.pictureAccessGranularity);
        is_suitable.then_some(Limits {
            min_size: size(capabilities.minCodedExtent),
            max_size: size(capabilities.maxCodedExtent),
            granularity: (
                granularity
                    .0
                    .max(encode.encodeInputPictureGranularity.width),
                granularity
                    .1
                    .max(encode.encodeInputPictureGranularity.height),
            ),
            bitstream_alignment: alignment as usize,
            max_slots: capabilities.maxDpbSlots,
            max_references: capabilities.maxActiveReferencePictures,
            max_bitrate: encode.maxBitrate,
            rate_control_mode,
            quality_level: MAX_QUALITY_LEVEL.min(encode.maxQualityLevels.saturating_sub(1)),
        })
    }

    /// Returns whether NV12 pictures can be used for everything in `usage`.
    fn supports_nv12(&self, profile: Profile, usage: u32) -> bool {
        let formats = profile.with_list(|profiles| {
            let info = VkPhysicalDeviceVideoFormatInfoKHR {
                pNext: ptr::from_ref(profiles).cast(),
                imageUsage: usage,
                ..Default::default()
            };
            list(VkVideoFormatPropertiesKHR::default(), |count, formats| {
                // SAFETY: the device exists, the structures are valid, and the list has space for
                // `count` entries.
                unsafe {
                    (self.functions.vkGetPhysicalDeviceVideoFormatPropertiesKHR)(
                        self.handle,
                        &info,
                        count,
                        formats,
                    )
                }
            })
        });
        formats.unwrap_or_default().iter().any(|format| {
            format.format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
                && format.imageTiling == VK_IMAGE_TILING_OPTIMAL
        })
    }

    /// Returns the profiles that the GPU supports.
    fn profiles(&self, extensions: &[String]) -> Vec<(Profile, Limits)> {
        let has = |name: &CStr| extensions.iter().any(|e| e.as_bytes() == name.to_bytes());
        let mut profiles = Vec::new();
        for operation in [Operation::Decode, Operation::Encode] {
            if !EXTENSIONS.iter().all(|name| has(name)) || !has(operation_extension(operation)) {
                continue;
            }
            let Some((_, codecs)) = self.queue_family(operation) else {
                continue;
            };
            for codec in VideoCodec::ALL {
                let profile = Profile { operation, codec };
                if has(profile.extension()) && codecs & profile.codec_operation() != 0 {
                    profiles.extend(self.limits(profile).map(|limits| (profile, limits)));
                }
            }
        }
        profiles
    }
}

/// How decoders use pictures. The output is also used as reference, and copied to CPU memory.
pub(super) const DECODE_USAGE: u32 = VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR
    | VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

/// How encoders use the pictures they encode.
pub(super) const SOURCE_USAGE: u32 =
    VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

/// How encoders use pictures as decoders see them.
pub(super) const RECONSTRUCTED_USAGE: u32 = VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;

/// Higher levels are slower. This one improves scrolling text by up to 4 dB compared to the lowest
/// one, and still encodes a 4K picture in 14 ms on a GeForce GTX 1070.
const MAX_QUALITY_LEVEL: u32 = 4;

/// Extensions for all operations.
const EXTENSIONS: [&CStr; 1] = [c"VK_KHR_video_queue"];

fn operation_extension(operation: Operation) -> &'static CStr {
    match operation {
        Operation::Decode => c"VK_KHR_video_decode_queue",
        Operation::Encode => c"VK_KHR_video_encode_queue",
    }
}

/// The end of the structure chain for capabilities. The contents are not used, but drivers may
/// require them.
enum CodecCapabilities {
    DecodeH264(VkVideoDecodeH264CapabilitiesKHR),
    DecodeHevc(VkVideoDecodeH265CapabilitiesKHR),
    EncodeH264(VkVideoEncodeH264CapabilitiesKHR),
    EncodeHevc(VkVideoEncodeH265CapabilitiesKHR),
}

impl CodecCapabilities {
    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::DecodeH264(capabilities) => ptr::from_mut(capabilities).cast(),
            Self::DecodeHevc(capabilities) => ptr::from_mut(capabilities).cast(),
            Self::EncodeH264(capabilities) => ptr::from_mut(capabilities).cast(),
            Self::EncodeHevc(capabilities) => ptr::from_mut(capabilities).cast(),
        }
    }
}

impl Device {
    /// Opens the first GPU that can encode or decode video with Vulkan. Later calls return the same
    /// device, unless the driver has given up after an error.
    ///
    /// Returns [`Error::NotAvailable`] if there is none, or if Vulkan is not installed.
    pub fn open() -> Result<Self> {
        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        match &*shared {
            Some(device) if !device.0.is_lost.load(Ordering::Relaxed) => Ok(device.clone()),
            _ => Ok(shared.insert(Self::open_new()?).clone()),
        }
    }

    fn open_new() -> Result<Self> {
        let instance = Instance::new()?;
        let mut found = None;
        for candidate in instance.candidates()? {
            let Some(driver) = candidate.driver() else {
                continue;
            };
            let profiles = candidate.profiles(&candidate.extensions());
            if !profiles.is_empty() {
                found = Some((candidate.handle, driver, profiles));
                break;
            }
        }
        let (physical, driver, profiles) =
            found.ok_or(Error::NotAvailable("no GPU with a Vulkan Video driver"))?;
        Self::create(instance, physical, driver, profiles)
    }

    fn create(
        instance: Instance,
        physical: VkPhysicalDevice,
        driver: String,
        profiles: Vec<(Profile, Limits)>,
    ) -> Result<Self> {
        let candidate = Candidate {
            functions: &instance.functions,
            handle: physical,
        };
        let family = |operation| {
            let is_used = profiles.iter().any(|(p, _)| p.operation == operation);
            is_used.then(|| candidate.queue_family(operation)).flatten()
        };
        let families = [Operation::Decode, Operation::Encode]
            .map(|operation| family(operation).map(|(index, _)| (operation, index)));
        let mut extensions: Vec<*const c_char> = EXTENSIONS.iter().map(|e| e.as_ptr()).collect();
        for &(operation, _) in families.iter().flatten() {
            extensions.push(operation_extension(operation).as_ptr());
        }
        extensions.extend(profiles.iter().map(|(p, _)| p.extension().as_ptr()));

        let mut indices: Vec<u32> = families.iter().flatten().map(|&(_, index)| index).collect();
        indices.dedup();
        let priority = 1.0;
        let queues: Vec<_> = indices
            .iter()
            .map(|&index| VkDeviceQueueCreateInfo {
                queueFamilyIndex: index,
                queueCount: 1,
                pQueuePriorities: &priority,
                ..Default::default()
            })
            .collect();
        // Vulkan 1.3 requires support for these features.
        let mut features13 = VkPhysicalDeviceVulkan13Features {
            synchronization2: VK_TRUE,
            ..Default::default()
        };
        let features12 = VkPhysicalDeviceVulkan12Features {
            pNext: ptr::from_mut(&mut features13).cast(),
            timelineSemaphore: VK_TRUE,
            ..Default::default()
        };
        let info = VkDeviceCreateInfo {
            pNext: ptr::from_ref(&features12).cast(),
            queueCreateInfoCount: queues.len() as u32,
            pQueueCreateInfos: queues.as_ptr(),
            enabledExtensionCount: extensions.len() as u32,
            ppEnabledExtensionNames: extensions.as_ptr(),
            ..Default::default()
        };
        let mut handle = ptr::null_mut();
        // SAFETY: the physical device exists, all pointers in the structures are valid, and the
        // handle is written to a local variable.
        let result = unsafe {
            (instance.functions.vkCreateDevice)(physical, &info, ptr::null(), &mut handle)
        };
        check("vkCreateDevice", result)?;
        let find = |name| {
            // SAFETY: the device exists, and the name is a C string.
            unsafe { (instance.functions.vkGetDeviceProcAddr)(handle, name) }
        };
        // SAFETY: `find` returns the address of the function with that name, or null. Drivers have
        // all functions of Vulkan 1.3 and of the enabled extensions, so the device is not leaked.
        let (functions, decode_functions, encode_functions) = unsafe {
            (
                DeviceFunctions::load(find)?,
                families[0]
                    .map(|_| DecodeFunctions::load(find))
                    .transpose()?,
                families[1]
                    .map(|_| EncodeFunctions::load(find))
                    .transpose()?,
            )
        };
        let mut memory = VkPhysicalDeviceMemoryProperties::default();
        // SAFETY: the physical device exists, and the structure is valid.
        unsafe {
            (instance.functions.vkGetPhysicalDeviceMemoryProperties)(physical, &mut memory);
        }
        // From here on, `inner` destroys the device if something fails.
        let mut inner = Inner {
            functions,
            decode_functions,
            encode_functions,
            handle,
            _instance: instance,
            driver,
            memory,
            decode_queue: None,
            encode_queue: None,
            profiles,
            is_lost: AtomicBool::new(false),
        };
        for &(operation, family) in families.iter().flatten() {
            let queue = Queue::new(&inner, family)?;
            match operation {
                Operation::Decode => inner.decode_queue = Some(queue),
                Operation::Encode => inner.encode_queue = Some(queue),
            }
        }
        Ok(Self(Arc::new(inner)))
    }

    /// Returns the name of the GPU, and the name and version of its driver.
    #[must_use]
    pub fn driver(&self) -> &str {
        &self.0.driver
    }

    /// Returns the codecs that this device can decode.
    #[must_use]
    pub fn decoders(&self) -> Vec<Capability> {
        self.capabilities(Operation::Decode)
    }

    /// Returns the codecs that this device can encode.
    #[must_use]
    pub fn encoders(&self) -> Vec<Capability> {
        self.capabilities(Operation::Encode)
    }

    fn capabilities(&self, operation: Operation) -> Vec<Capability> {
        let profiles = self.0.profiles.iter();
        let profiles = profiles.filter(|(profile, _)| profile.operation == operation);
        profiles
            .map(|(profile, limits)| Capability {
                codec: profile.codec.into(),
                max_width: limits.max_size.0,
                max_height: limits.max_size.1,
            })
            .collect()
    }

    /// Returns what the GPU can do with `profile`, or `None` if it doesn't support it.
    pub(super) fn limits(&self, profile: Profile) -> Option<Limits> {
        let mut profiles = self.0.profiles.iter();
        profiles
            .find(|(other, _)| *other == profile)
            .map(|&(_, limits)| limits)
    }

    /// Returns the index of the first memory type in `allowed` that has all of `properties`.
    pub(super) fn memory_type(&self, allowed: u32, properties: u32) -> Option<u32> {
        let types = &self.0.memory.memoryTypes[..self.0.memory.memoryTypeCount as usize];
        let index = types.iter().enumerate().position(|(i, memory_type)| {
            allowed >> i & 1 != 0 && memory_type.propertyFlags & properties == properties
        });
        index.map(|index| index as u32)
    }

    fn queue(&self, operation: Operation) -> Result<&Queue> {
        let queue = match operation {
            Operation::Decode => &self.0.decode_queue,
            Operation::Encode => &self.0.encode_queue,
        };
        queue.as_ref().ok_or(Error::NotAvailable(
            "the GPU has no queue for this operation",
        ))
    }

    pub(super) fn queue_family(&self, operation: Operation) -> Result<u32> {
        Ok(self.queue(operation)?.family)
    }

    /// Starts to execute commands, and returns the number to [`wait`](Self::wait) for.
    ///
    /// # Safety
    ///
    /// The commands must be completely recorded, and not in use. Everything they refer to must
    /// exist until they have finished.
    pub(super) unsafe fn submit(
        &self,
        operation: Operation,
        commands: VkCommandBuffer,
    ) -> Result<u64> {
        let queue = self.queue(operation)?;
        let mut submitted = queue
            .submitted
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let commands = VkCommandBufferSubmitInfo {
            commandBuffer: commands,
            ..Default::default()
        };
        let signal = VkSemaphoreSubmitInfo {
            semaphore: queue.finished,
            value: *submitted + 1,
            stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            ..Default::default()
        };
        let info = VkSubmitInfo2 {
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &commands,
            signalSemaphoreInfoCount: 1,
            pSignalSemaphoreInfos: &signal,
            ..Default::default()
        };
        // SAFETY: the queue exists and is locked, and the structures are valid. The caller
        // guarantees that the commands are.
        let result = unsafe { (self.0.functions.vkQueueSubmit2)(queue.handle, 1, &info, 0) };
        self.check("vkQueueSubmit2", result)?;
        *submitted += 1;
        Ok(*submitted)
    }

    /// Waits until the submission with this number and all earlier ones have finished.
    pub(super) fn wait(&self, operation: Operation, number: u64) -> Result<()> {
        self.wait_for(operation, number, TIMEOUT)
    }

    /// Like [`wait`](Self::wait), but without a time limit. Only returns an error if the GPU stopped
    /// to work, and doesn't use anything anymore.
    pub(super) fn wait_forever(&self, operation: Operation, number: u64) -> Result<()> {
        self.wait_for(operation, number, u64::MAX)
    }

    fn wait_for(&self, operation: Operation, number: u64, timeout: u64) -> Result<()> {
        let queue = self.queue(operation)?;
        let info = VkSemaphoreWaitInfo {
            semaphoreCount: 1,
            pSemaphores: &queue.finished,
            pValues: &number,
            ..Default::default()
        };
        let functions = &self.0.functions;
        // SAFETY: the semaphore exists, and the structure is valid.
        let result = unsafe { (functions.vkWaitSemaphores)(self.0.handle, &info, timeout) };
        self.check("vkWaitSemaphores", result)
    }

    /// Checks the result of a function that waits for the GPU or gives it work.
    fn check(&self, function: &'static str, result: VkResult) -> Result<()> {
        if result == VK_ERROR_DEVICE_LOST {
            self.0.is_lost.store(true, Ordering::Relaxed);
        }
        check(function, result)
    }
}

impl Queue {
    fn new(device: &Inner, family: u32) -> Result<Self> {
        let mut handle = ptr::null_mut();
        // SAFETY: the device was created with one queue of this family.
        unsafe { (device.functions.vkGetDeviceQueue)(device.handle, family, 0, &mut handle) };
        let kind = VkSemaphoreTypeCreateInfo {
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            ..Default::default()
        };
        let info = VkSemaphoreCreateInfo {
            pNext: ptr::from_ref(&kind).cast(),
            ..Default::default()
        };
        let mut finished = 0;
        // SAFETY: the device exists, the structures are valid, and the handle is written to a local
        // variable.
        let result = unsafe {
            (device.functions.vkCreateSemaphore)(device.handle, &info, ptr::null(), &mut finished)
        };
        check("vkCreateSemaphore", result)?;
        Ok(Self {
            family,
            handle,
            finished,
            submitted: Mutex::new(0),
        })
    }
}

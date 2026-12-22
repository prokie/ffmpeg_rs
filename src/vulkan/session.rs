//! Video sessions, which are the state of an encoder or decoder on the GPU.

use std::ffi::c_void;
use std::ptr;

use super::device::{Device, vk};
use super::ffi::*;
use super::memory::{Object, allocate_for_session};
use super::profile::Profile;
use crate::error::Result;

/// An encoder or decoder for pictures of one size.
pub(super) struct VideoSession {
    // Dropped before the memory.
    session: Object,
    _memory: Vec<Object>,
}

impl VideoSession {
    /// Creates a session that keeps up to `slots` pictures, including the current one, and that can
    /// refer to `references` of them.
    pub(super) fn new(
        device: &Device,
        profile: Profile,
        size: (u32, u32),
        slots: u32,
        references: u32,
    ) -> Result<Self> {
        let std_header = profile.std_header();
        let family = device.queue_family(profile.operation.into())?;
        let mut handle = 0;
        let session = profile.with_info(|profile| {
            let info = VkVideoSessionCreateInfoKHR {
                queueFamilyIndex: family,
                pVideoProfile: profile,
                pictureFormat: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                maxCodedExtent: VkExtent2D {
                    width: size.0,
                    height: size.1,
                },
                referencePictureFormat: VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                maxDpbSlots: slots,
                maxActiveReferencePictures: references,
                pStdHeaderVersion: &std_header,
                ..Default::default()
            };
            // SAFETY: the structures are valid, and the handle is written to a local variable. The
            // session is destroyed with the right function.
            unsafe {
                vk!(
                    device,
                    vkCreateVideoSessionKHR(&info, ptr::null(), &mut handle)
                )?;
                let destroy = device.0.functions.vkDestroyVideoSessionKHR;
                Ok(Object::new(device, handle, destroy))
            }
        })?;
        let mut count = 0;
        // SAFETY: the session exists. Without a list, only the number is written.
        unsafe {
            vk!(
                device,
                vkGetVideoSessionMemoryRequirementsKHR(handle, &mut count, ptr::null_mut())
            )
        }?;
        let mut requirements = vec![VkVideoSessionMemoryRequirementsKHR::default(); count as usize];
        // SAFETY: the session exists, and the list has space for `count` entries.
        unsafe {
            vk!(
                device,
                vkGetVideoSessionMemoryRequirementsKHR(
                    handle,
                    &mut count,
                    requirements.as_mut_ptr(),
                )
            )
        }?;
        let mut memory = Vec::new();
        let mut bindings = Vec::new();
        for requirements in &requirements[..count as usize] {
            let needed = &requirements.memoryRequirements;
            memory.push(allocate_for_session(device, needed)?);
            bindings.push(VkBindVideoSessionMemoryInfoKHR {
                memoryBindIndex: requirements.memoryBindIndex,
                memory: memory[memory.len() - 1].handle(),
                memorySize: needed.size,
                ..Default::default()
            });
        }
        // SAFETY: the session and the memory exist, and the memory was allocated for this purpose.
        unsafe {
            vk!(
                device,
                vkBindVideoSessionMemoryKHR(handle, bindings.len() as u32, bindings.as_ptr())
            )
        }?;
        Ok(Self {
            session,
            _memory: memory,
        })
    }

    pub(super) fn handle(&self) -> VkVideoSessionKHR {
        self.session.handle()
    }

    /// Creates an object with parameter sets. It has to be destroyed before the session.
    ///
    /// # Safety
    ///
    /// `codec_info` must point to a valid `VkVideo*SessionParametersCreateInfoKHR` for the profile
    /// of the session.
    pub(super) unsafe fn create_parameters(&self, codec_info: *const c_void) -> Result<Object> {
        let device = self.session.device();
        let info = VkVideoSessionParametersCreateInfoKHR {
            pNext: codec_info,
            videoSession: self.handle(),
            ..Default::default()
        };
        let mut handle = 0;
        // SAFETY: the caller guarantees that the structures are valid. The handle is written to a
        // local variable, and the object is destroyed with the right function.
        unsafe {
            vk!(
                device,
                vkCreateVideoSessionParametersKHR(&info, ptr::null(), &mut handle)
            )?;
            let destroy = device.0.functions.vkDestroyVideoSessionParametersKHR;
            Ok(Object::new(device, handle, destroy))
        }
    }
}

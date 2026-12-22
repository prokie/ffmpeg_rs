//! Recording and executing commands.

use std::ptr;

use super::device::{Device, QueueKind, SubmissionId, vk};
use super::ffi::*;
use super::memory::{Image, Object, WHOLE_IMAGE};
use crate::error::Result;

/// A list of commands for the GPU, which can be replaced when it was executed.
///
/// Dropping it waits for the GPU. Structures that contain it and objects that the commands use have
/// to contain it before those objects, because fields are dropped in order.
pub(super) struct Commands {
    device: Device,
    /// Owns the command buffer.
    _pool: Object,
    buffer: VkCommandBuffer,
    /// When the commands were executed the last time.
    submission: SubmissionId,
}

// SAFETY: command buffers are not bound to a thread, and only `&mut self` gives access to it.
unsafe impl Send for Commands {}

impl Commands {
    pub(super) fn new(device: &Device, queue: QueueKind) -> Result<Self> {
        let info = VkCommandPoolCreateInfo {
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: device.queue_family(queue)?,
            ..Default::default()
        };
        let mut handle = 0;
        // SAFETY: the structure is valid, and the handle is written to a local variable. The pool
        // is destroyed with the right function.
        let pool = unsafe {
            vk!(device, vkCreateCommandPool(&info, ptr::null(), &mut handle))?;
            Object::new(device, handle, device.0.functions.vkDestroyCommandPool)
        };
        let info = VkCommandBufferAllocateInfo {
            commandPool: pool.handle(),
            commandBufferCount: 1,
            ..Default::default()
        };
        let mut buffer = ptr::null_mut();
        // SAFETY: the structure is valid, and there is space for one handle.
        unsafe { vk!(device, vkAllocateCommandBuffers(&info, &mut buffer)) }?;
        Ok(Self {
            device: device.clone(),
            _pool: pool,
            buffer,
            submission: SubmissionId { queue, number: 0 },
        })
    }

    /// Waits until the GPU has executed the commands.
    pub(super) fn wait(&self) -> Result<()> {
        self.device.wait(self.submission)
    }

    /// Records new commands with `record`, and starts to execute them after the GPU has finished
    /// `earlier`. Waits for the previous commands first.
    ///
    /// # Safety
    ///
    /// `record` must only record valid commands, and everything they refer to must exist until they
    /// were executed.
    pub(super) unsafe fn run(
        &mut self,
        earlier: Option<SubmissionId>,
        record: impl FnOnce(&Recorder<'_>),
    ) -> Result<SubmissionId> {
        self.wait()?;
        let functions = &self.device.0.functions;
        let info = VkCommandBufferBeginInfo {
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            ..Default::default()
        };
        // SAFETY: the command buffer exists and is not in use anymore. Beginning resets it. The
        // caller guarantees that the commands are valid.
        unsafe {
            check(
                "vkBeginCommandBuffer",
                (functions.vkBeginCommandBuffer)(self.buffer, &info),
            )?;
            record(&Recorder {
                device: &self.device,
                buffer: self.buffer,
            });
            check(
                "vkEndCommandBuffer",
                (functions.vkEndCommandBuffer)(self.buffer),
            )?;
            let queue = self.submission.queue;
            self.submission = self.device.submit(queue, self.buffer, earlier)?;
        }
        Ok(self.submission)
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        // After an error, the GPU doesn't use anything anymore.
        let _ = self.device.wait_forever(self.submission);
    }
}

/// Adds commands to a list.
pub(super) struct Recorder<'a> {
    pub(super) device: &'a Device,
    pub(super) buffer: VkCommandBuffer,
}

/// What commands do with memory: the stage and the kind of access.
pub(super) type Access = (u64, u64);

pub(super) const NO_ACCESS: Access = (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
pub(super) const COPY_READ: Access = (
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT,
);
pub(super) const COPY_WRITE: Access = (
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT,
);
pub(super) const SHADER_READ: Access = (
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_ACCESS_2_SHADER_READ_BIT,
);
pub(super) const CPU_READ: Access = (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
pub(super) const DECODE: Access = (
    VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
    VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
);
pub(super) const ENCODE: Access = (
    VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
    VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR,
);

/// Changes how an image is stored. `from` is the last access before, and `to` the first one after
/// it.
pub(super) fn transition(
    image: &Image,
    (old_layout, from): (u32, Access),
    (new_layout, to): (u32, Access),
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2 {
        srcStageMask: from.0,
        srcAccessMask: from.1,
        dstStageMask: to.0,
        dstAccessMask: to.1,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image: image.handle(),
        subresourceRange: WHOLE_IMAGE,
        ..Default::default()
    }
}

impl Recorder<'_> {
    /// Makes accesses to memory wait for earlier ones, and changes layouts of images.
    ///
    /// # Safety
    ///
    /// The images must exist, and be stored in the old layouts.
    pub(super) unsafe fn barrier(
        &self,
        memory: Option<(Access, Access)>,
        images: &[VkImageMemoryBarrier2],
    ) {
        let memory = memory.map(|(from, to)| VkMemoryBarrier2 {
            srcStageMask: from.0,
            srcAccessMask: from.1,
            dstStageMask: to.0,
            dstAccessMask: to.1,
            ..Default::default()
        });
        let info = VkDependencyInfo {
            memoryBarrierCount: memory.is_some().into(),
            pMemoryBarriers: memory.as_ref().map_or(ptr::null(), ptr::from_ref),
            imageMemoryBarrierCount: images.len() as u32,
            pImageMemoryBarriers: images.as_ptr(),
            ..Default::default()
        };
        // SAFETY: the command buffer is being recorded, and the structures are valid.
        unsafe { (self.device.0.functions.vkCmdPipelineBarrier2)(self.buffer, &info) };
    }
}

//! Color conversion and scaling on the GPU.

use std::ptr;

use super::commands::Commands;
use super::device::{Device, QueueKind, SubmissionId};
use super::dma_buf::{IMPORTED_LAYOUT, Import, sharing};
use super::ffi::*;
use super::memory::{Buffer, BufferLayout, GpuBuffer, Object};
use crate::dma_buf::DmaBuf;
use crate::error::Result;
use crate::frame::PixelFormat;
use crate::scaler::{FilterTable, ScaleFilter};

/// The compiled form of `convert.wgsl`.
const SHADER: &[u8] = include_bytes!("convert.spv");

/// Width and height of the groups in which the shader is executed.
const GROUP_SIZE: u32 = 8;

/// The number of bindings of the shader: two images, followed by two buffers.
const BINDINGS: u32 = 4;

/// Converts pictures in shared memory to limited-range BT.709 NV12 like [`CpuScaler`].
///
/// [`CpuScaler`]: crate::scaler::CpuScaler
pub(super) struct Converter {
    // Dropped first, which waits for the GPU.
    commands: Commands,
    /// The picture that is being converted.
    import: Option<Import>,
    parameters: Option<(Conversion, Buffer)>,
    /// The result with its size.
    result: Option<((u32, u32), GpuBuffer)>,
    bindings: VkDescriptorSet,
    /// Owns the bindings.
    _pool: Object,
    pipeline: Object,
    pipeline_layout: Object,
    _bindings_layout: Object,
    device: Device,
}

/// Everything that the parameters of the shader depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Conversion {
    is_rgb: bool,
    /// The top left corner of the visible part of the source.
    origin: (u32, u32),
    source_size: (u32, u32),
    size: (u32, u32),
    padded_size: (u32, u32),
}

impl Conversion {
    /// Returns the content of `Parameters` in the shader.
    fn parameters(&self) -> Vec<u32> {
        let (source, size) = (self.source_size, self.size);
        // Chroma is filtered in the resolution of the source.
        let subsampling = if self.is_rgb { 1 } else { 2 };
        let table = |source: u32, size: u32, is_chroma: bool| {
            let ratio = f64::from(source) / f64::from(size);
            let (source, size, ratio) = if is_chroma {
                let ratio = ratio * f64::from(2 / subsampling);
                (source.div_ceil(subsampling), size.div_ceil(2), ratio)
            } else {
                (source, size, ratio)
            };
            FilterTable::new(
                source as usize,
                size as usize,
                ratio,
                ScaleFilter::default(),
            )
        };
        let tables = [
            table(source.0, size.0, false),
            table(source.1, size.1, false),
            table(source.0, size.0, true),
            table(source.1, size.1, true),
        ];
        let mut filters = Vec::new();
        let starts = tables.map(|table| {
            let start = filters.len() as u32;
            let weights = start + 3 * table.taps.len() as u32;
            let taps = table.taps.iter();
            filters.extend(taps.flat_map(|tap| [tap.start, tap.len.into(), weights + tap.offset]));
            filters.extend(table.weights.iter().map(|&w| i32::from(w).cast_unsigned()));
            start
        });
        let is_averaged = self.is_rgb && source == size;
        let mut parameters = vec![
            size.0,
            size.1,
            self.padded_size.0,
            self.padded_size.1,
            self.origin.0,
            self.origin.1,
            source.0,
            source.1,
            self.is_rgb.into(),
            is_averaged.into(),
        ];
        parameters.extend(starts);
        parameters.extend(filters);
        parameters
    }
}

impl Converter {
    pub(super) fn new(device: &Device) -> Result<Self> {
        let functions = &sharing(device)?.functions;
        let kinds = [
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        ];
        let mut binding = 0..BINDINGS;
        let bindings = kinds.map(|kind| VkDescriptorSetLayoutBinding {
            binding: binding.next().unwrap_or_default(),
            descriptorType: kind,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            ..Default::default()
        });
        let info = VkDescriptorSetLayoutCreateInfo {
            bindingCount: BINDINGS,
            pBindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut handle = 0;
        // SAFETY: the structure is valid, and the handle is written to a local variable. The object
        // is destroyed with the right function.
        let bindings_layout = unsafe {
            let create = functions.vkCreateDescriptorSetLayout;
            let result = create(device.0.handle, &info, ptr::null(), &mut handle);
            check("vkCreateDescriptorSetLayout", result)?;
            Object::new(device, handle, functions.vkDestroyDescriptorSetLayout)
        };
        let set_layout = bindings_layout.handle();
        let info = VkPipelineLayoutCreateInfo {
            setLayoutCount: 1,
            pSetLayouts: &set_layout,
            ..Default::default()
        };
        // SAFETY: see above.
        let pipeline_layout = unsafe {
            let create = functions.vkCreatePipelineLayout;
            let result = create(device.0.handle, &info, ptr::null(), &mut handle);
            check("vkCreatePipelineLayout", result)?;
            Object::new(device, handle, functions.vkDestroyPipelineLayout)
        };
        let pipeline = create_pipeline(device, functions, &pipeline_layout)?;

        let sizes = [
            VkDescriptorPoolSize {
                type_: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: 2,
            },
            VkDescriptorPoolSize {
                type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 2,
            },
        ];
        let info = VkDescriptorPoolCreateInfo {
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
            ..Default::default()
        };
        // SAFETY: see above.
        let pool = unsafe {
            let create = functions.vkCreateDescriptorPool;
            let result = create(device.0.handle, &info, ptr::null(), &mut handle);
            check("vkCreateDescriptorPool", result)?;
            Object::new(device, handle, functions.vkDestroyDescriptorPool)
        };
        let info = VkDescriptorSetAllocateInfo {
            descriptorPool: pool.handle(),
            descriptorSetCount: 1,
            pSetLayouts: &set_layout,
            ..Default::default()
        };
        let mut bindings = 0;
        // SAFETY: the structure is valid, and there is space for one handle.
        check("vkAllocateDescriptorSets", unsafe {
            (functions.vkAllocateDescriptorSets)(device.0.handle, &info, &mut bindings)
        })?;
        Ok(Self {
            commands: Commands::new(device, QueueKind::Convert)?,
            import: None,
            parameters: None,
            result: None,
            bindings,
            _pool: pool,
            pipeline,
            pipeline_layout,
            _bindings_layout: bindings_layout,
            device: device.clone(),
        })
    }

    /// Starts to convert the visible part of `picture` to `size`, and to repeat the pixels at the
    /// edges up to `padded_size`, which must be even and have a width that is a multiple of 4.
    ///
    /// Returns the buffer that will contain the result, without gaps between rows. It can be used in
    /// commands for encoding that wait for the submission, until this is called again.
    pub(super) fn convert(
        &mut self,
        picture: &DmaBuf,
        size: (u32, u32),
        padded_size: (u32, u32),
    ) -> Result<(VkBuffer, SubmissionId)> {
        let import = Import::new(&self.device, picture)?;
        let conversion = Conversion {
            is_rgb: import.format != PixelFormat::Nv12,
            origin: (picture.crop.left, picture.crop.top),
            source_size: picture.visible_size(),
            size,
            padded_size,
        };
        // The GPU must not use anything that is replaced from here on.
        self.commands.wait()?;
        let import = self.import.insert(import);
        let parameters = match &mut self.parameters {
            Some((current, buffer)) if *current == conversion => buffer,
            parameters => {
                let content = conversion.parameters();
                let mut buffer = Buffer::for_shaders(&self.device, size_of_val(&*content))?;
                // SAFETY: the GPU doesn't use the new buffer yet.
                let words = unsafe { buffer.bytes_mut() }.as_chunks_mut().0;
                for (target, word) in words.iter_mut().zip(content) {
                    *target = word.to_ne_bytes();
                }
                &mut parameters.insert((conversion, buffer)).1
            }
        };
        let result = match &mut self.result {
            Some((current, buffer)) if *current == padded_size => buffer,
            result => {
                let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                let len = BufferLayout::new(padded_size, 1).len;
                let queues = [QueueKind::Convert, QueueKind::Encode];
                let buffer = GpuBuffer::new(&self.device, usage, len, &queues)?;
                &mut result.insert((padded_size, buffer)).1
            }
        };
        let functions = &sharing(&self.device)?.functions;

        let mut views = import.views();
        let first = views.next().unwrap_or_default();
        let images = [first, views.next().unwrap_or(first)].map(|view| VkDescriptorImageInfo {
            imageView: view,
            imageLayout: IMPORTED_LAYOUT,
            ..Default::default()
        });
        let buffers = [parameters.handle(), result.handle()].map(|buffer| VkDescriptorBufferInfo {
            buffer,
            offset: 0,
            range: VK_WHOLE_SIZE,
        });
        let writes = [
            VkWriteDescriptorSet {
                dstSet: self.bindings,
                dstBinding: 0,
                descriptorCount: images.len() as u32,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                pImageInfo: images.as_ptr(),
                ..Default::default()
            },
            VkWriteDescriptorSet {
                dstSet: self.bindings,
                dstBinding: 2,
                descriptorCount: buffers.len() as u32,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo: buffers.as_ptr(),
                ..Default::default()
            },
        ];
        // SAFETY: the structures are valid, and the GPU doesn't use the bindings anymore.
        unsafe {
            let count = writes.len() as u32;
            let update = functions.vkUpdateDescriptorSets;
            update(self.device.0.handle, count, writes.as_ptr(), 0, ptr::null());
        }
        // Each invocation of the shader writes 4 bytes.
        let groups = (
            (padded_size.0 / 4).div_ceil(GROUP_SIZE),
            (padded_size.1 / 2 * 3).div_ceil(GROUP_SIZE),
        );
        let (pipeline, layout) = (self.pipeline.handle(), self.pipeline_layout.handle());
        // SAFETY: everything that the commands use is a part of `self`, and is not replaced before
        // the GPU has finished. The parameters only refer to pixels inside of the picture, and the
        // buffers have the sizes that the shader expects.
        let submission = unsafe {
            self.commands.run(None, |recorder| {
                let buffer = recorder.buffer;
                import.change_owner(recorder, QueueKind::Convert, false);
                (functions.vkCmdBindPipeline)(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                (functions.vkCmdBindDescriptorSets)(
                    buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    layout,
                    0,
                    1,
                    &self.bindings,
                    0,
                    ptr::null(),
                );
                (functions.vkCmdDispatch)(buffer, groups.0, groups.1, 1);
                import.change_owner(recorder, QueueKind::Convert, true);
            })
        }?;
        Ok((result.handle(), submission))
    }

    /// Waits until the picture is converted, and stops using its memory.
    pub(super) fn release(&mut self) -> Result<()> {
        self.commands.wait()?;
        self.import = None;
        Ok(())
    }
}

/// Compiles the shader for the GPU.
fn create_pipeline(
    device: &Device,
    functions: &DmaBufFunctions,
    layout: &Object,
) -> Result<Object> {
    let words = SHADER.as_chunks().0.iter();
    let code: Vec<u32> = words.map(|&word| u32::from_le_bytes(word)).collect();
    let info = VkShaderModuleCreateInfo {
        codeSize: size_of_val(&*code),
        pCode: code.as_ptr(),
        ..Default::default()
    };
    let mut handle = 0;
    // SAFETY: the structure is valid, and so is the shader, which was compiled from WGSL. The handle
    // is written to a local variable, and the object is destroyed with the right function.
    let shader = unsafe {
        let create = functions.vkCreateShaderModule;
        let result = create(device.0.handle, &info, ptr::null(), &mut handle);
        check("vkCreateShaderModule", result)?;
        Object::new(device, handle, functions.vkDestroyShaderModule)
    };
    let info = VkComputePipelineCreateInfo {
        stage: VkPipelineShaderStageCreateInfo {
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader.handle(),
            pName: c"main".as_ptr(),
            ..Default::default()
        },
        layout: layout.handle(),
        ..Default::default()
    };
    // SAFETY: the structures are valid and match the shader. There is space for one handle. The
    // pipeline is destroyed with the right function, and doesn't need the shader anymore.
    unsafe {
        let create = functions.vkCreateComputePipelines;
        let result = create(device.0.handle, 0, 1, &info, ptr::null(), &mut handle);
        check("vkCreateComputePipelines", result)?;
        Ok(Object::new(device, handle, functions.vkDestroyPipeline))
    }
}

#[cfg(all(test, feature = "ffmpeg-oracle"))]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::bitstream::CropRect;
    use crate::common::convert;
    use crate::dma_buf::DmaBufPlane;
    use crate::error::Error;
    use crate::ffmpeg_oracle::{Gbm, write_dma_buf_with_cpu};
    use crate::frame::{CpuFrame, CpuFrameRef};
    use crate::scaler::{CpuScaler, ScalerConfig};
    use crate::vulkan::dma_buf::export;

    /// Returns a picture with random samples.
    fn noise((width, height): (u32, u32), format: PixelFormat) -> CpuFrame {
        let mut frame = CpuFrame::new(width, height, format).unwrap();
        let mut state = 1u32;
        for p in 0..format.plane_count() {
            for sample in frame.plane_mut(p) {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                *sample = (state >> 16) as u8;
            }
        }
        frame
    }

    /// Returns a buffer whose content is a copy of `source`.
    fn download(device: &Device, source: VkBuffer, len: usize, after: SubmissionId) -> Buffer {
        let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let buffer = Buffer::new(device, None, usage, len).unwrap();
        // SAFETY: both buffers have this size and exist until the commands were executed. The
        // functions are those of the device.
        unsafe {
            let functions = TestFunctions::load(|name| device.function(name)).unwrap();
            let mut commands = Commands::new(device, QueueKind::Encode).unwrap();
            let submission = commands.run(Some(after), |recorder| {
                let region = [0, 0, len as VkDeviceSize];
                let target = buffer.handle();
                (functions.vkCmdCopyBuffer)(recorder.buffer, source, target, 1, &region);
            });
            submission.unwrap();
            commands.wait().unwrap();
        }
        buffer
    }

    /// Returns the visible part of a frame without copying it.
    fn visible(frame: &CpuFrame, crop: CropRect) -> CpuFrameRef<'_> {
        let (width, height) = crop.apply((frame.width(), frame.height()));
        let (left, top) = (crop.left as usize, crop.top as usize);
        let plane = |p: usize, top: usize, left: usize| {
            let stride = frame.stride(p);
            (&frame.plane(p)[top * stride + left..], stride)
        };
        let result = if frame.format() == PixelFormat::Nv12 {
            let ((y, y_stride), (uv, uv_stride)) = (plane(0, top, left), plane(1, top / 2, left));
            CpuFrameRef::from_nv12(width, height, y, y_stride, uv, uv_stride)
        } else {
            let (data, stride) = plane(0, top, left * 4);
            CpuFrameRef::from_packed(width, height, frame.format(), data, stride)
        };
        result.unwrap()
    }

    /// Converts `picture`, and compares the result with that of the CPU for `frame`.
    fn compare(
        converter: &mut Converter,
        picture: &DmaBuf,
        frame: &CpuFrameRef<'_>,
        size: (u32, u32),
        case: &str,
    ) {
        let padded = |len: u32| len.next_multiple_of(16);
        let padded_size = (padded(size.0), padded(size.1));
        let layout = BufferLayout::new(padded_size, 1);
        let result = converter.convert(picture, size, padded_size);
        let (buffer, submission) = result.unwrap_or_else(|error| panic!("{case}: {error}"));
        let device = converter.device.clone();
        let actual = download(&device, buffer, layout.len, submission);
        converter.release().unwrap();

        let mut expected = vec![0; layout.len];
        let (y, uv) = expected.split_at_mut(layout.chroma_offset);
        let planes = [(y, layout.stride as usize), (uv, layout.stride as usize)];
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        convert(&mut scaler, frame, size, planes).unwrap();
        // SAFETY: the GPU has finished writing.
        let actual = unsafe { actual.bytes() };
        let differences = actual.iter().zip(&expected).filter(|(a, b)| a != b);
        assert_eq!(differences.count(), 0, "{case}");
    }

    #[test]
    fn rows_can_have_gaps() {
        let (Ok(device), Ok(gbm)) = (Device::open(), Gbm::open()) else {
            eprintln!("skipped: no GPU for Vulkan and GBM");
            return;
        };
        let mut converter = Converter::new(&device).unwrap();
        let size = (322, 180);
        for (name, format) in [(b"NV12", PixelFormat::Nv12), (b"AR24", PixelFormat::Bgra)] {
            let frame = noise(size, format);
            for modifier in device.dma_buf_modifiers(u32::from_le_bytes(*name)) {
                if modifier != 0 {
                    let mut picture = gbm.allocate((640, 180), name, &[modifier]).unwrap();
                    picture.width = size.0;
                    write_dma_buf_with_cpu(&picture, &frame.as_ref()).unwrap();
                    let case = format!("{format:?} {modifier:#x}");
                    compare(&mut converter, &picture, &frame.as_ref(), size, &case);
                    continue;
                }
                for stride in [322, 352, 384, 400, 416, 1024] {
                    let (stride, count) = match format {
                        PixelFormat::Nv12 => (stride, 2),
                        _ => (stride * 4, 1),
                    };
                    let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    let len = stride as usize * 180 * 2;
                    let memory = GpuBuffer::exportable(&device, usage, len).unwrap();
                    let fd = Arc::new(export(&device, memory.memory()).unwrap());
                    let planes = [0, stride * 180].map(|offset| DmaBufPlane {
                        fd: Arc::clone(&fd),
                        offset,
                        stride,
                    });
                    let planes = planes[..count].to_vec();
                    let format_name = u32::from_le_bytes(*name);
                    let picture = DmaBuf::new(size.0, size.1, format_name, modifier, planes);
                    write_dma_buf_with_cpu(&picture, &frame.as_ref()).unwrap();
                    if !stride.is_multiple_of(32) {
                        let result = converter.convert(&picture, size, (336, 192));
                        assert!(matches!(result, Err(Error::Unsupported(_))));
                        continue;
                    }
                    let case = format!("{format:?} with a stride of {stride}");
                    compare(&mut converter, &picture, &frame.as_ref(), size, &case);
                }
            }
        }
    }

    #[test]
    fn results_are_the_same_as_on_the_cpu() {
        let (Ok(device), Ok(gbm)) = (Device::open(), Gbm::open()) else {
            eprintln!("skipped: no GPU for Vulkan and GBM");
            return;
        };
        let formats = [
            (b"NV12", PixelFormat::Nv12),
            (b"AR24", PixelFormat::Bgra),
            (b"XB24", PixelFormat::Rgba),
        ];
        let crop = CropRect {
            left: 100,
            right: 34,
            top: 22,
            bottom: 10,
        };
        let mut converter = Converter::new(&device).unwrap();
        for (name, format) in formats {
            let mut modifiers = device.dma_buf_modifiers(u32::from_le_bytes(*name));
            // Linear pictures are covered by the tests for decoders.
            modifiers.retain(|&modifier| modifier != 0);
            assert!(!modifiers.is_empty(), "{format:?}");
            // Each size has another layout, and planes at other positions.
            let mut modifiers = modifiers.iter().cycle();
            for (source_size, crop, size) in [
                ((1920, 1080), CropRect::default(), (1920, 1080)),
                ((1920, 1080), crop, (1280, 720)),
                ((1366, 768), CropRect::default(), (1920, 1080)),
                ((1366, 768), crop, (1232, 736)),
                ((321, 181), CropRect::default(), (321, 181)),
                ((321, 181), CropRect::default(), (175, 99)),
                ((320, 180), CropRect::default(), (640, 361)),
                ((3840, 2160), CropRect::default(), (3840, 2160)),
                ((3840, 2160), CropRect::default(), (320, 180)),
            ] {
                for _ in 0..2 {
                    let modifier = *modifiers.next().unwrap();
                    let case =
                        format!("{format:?} {source_size:?} {crop:?} {size:?} {modifier:#x}");
                    let frame = noise(source_size, format);
                    // GBM doesn't support NV12 with odd sizes.
                    let is_odd = !source_size.0.is_multiple_of(2);
                    let picture = if format == PixelFormat::Nv12 && is_odd {
                        gbm.allocate_planes(source_size, &[modifier])
                    } else {
                        gbm.allocate(source_size, name, &[modifier])
                    };
                    let mut picture = picture.unwrap();
                    write_dma_buf_with_cpu(&picture, &frame.as_ref()).unwrap();
                    picture.crop = crop;

                    compare(
                        &mut converter,
                        &picture,
                        &visible(&frame, crop),
                        size,
                        &case,
                    );
                }
            }
        }
    }
}

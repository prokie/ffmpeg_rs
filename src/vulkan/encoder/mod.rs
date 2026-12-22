//! Hardware encoders.

use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use super::commands::{COPY_WRITE, CPU_READ, Commands, ENCODE, NO_ACCESS, Recorder, transition};
use super::converter::Converter;
use super::device::{Device, QueueKind, RECONSTRUCTED_USAGE, SOURCE_USAGE, SubmissionId};
use super::ffi::*;
use super::memory::{Buffer, BufferLayout, Image, Object};
use super::profile::{Limits, Operation, Profile, VideoCodec};
use super::session::VideoSession;
use crate::codec::{Codec, EncodedPacket, VideoEncoder};
use crate::common::{BUFFER_DURATION, EncoderConfig, StageTimes, convert};
use crate::dma_buf::DmaBuf;
use crate::error::{Error, Result};
use crate::frame::CpuFrameRef;
use crate::scaler::{CpuScaler, ScalerConfig};

mod h264;
mod hevc;

/// A hardware encoder for 8-bit 4:2:0 BT.709 video at a constant bitrate.
///
/// Every frame only refers to the previous one, and is encoded before the next one is accepted.
pub struct Encoder {
    device: Device,
    config: EncoderConfig,
    scaler: CpuScaler,
    /// Not present after an error.
    session: Option<Session>,
    /// Used for pictures in shared memory. Dropped after the session, which uses the result.
    converter: Option<Converter>,
    /// Number of frames since the last keyframe, or `None` if a keyframe is needed.
    position: Option<u32>,
    times: StageTimes,
}

impl Encoder {
    /// Creates an encoder and allocates its hardware resources.
    pub fn new(device: &Device, config: EncoderConfig) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            config,
            scaler: CpuScaler::new(ScalerConfig::default()),
            session: Some(Session::new(device, &config)?),
            converter: None,
            position: None,
            times: StageTimes::default(),
        })
    }

    /// Returns the current settings.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Returns how long the steps of encoding the last frame took. Encoding includes the upload,
    /// and the time that the GPU needs for the conversion of pictures in shared memory.
    #[must_use]
    pub fn last_stage_times(&self) -> StageTimes {
        self.times
    }

    /// Encodes the visible part of a picture in GPU memory, which the GPU converts and scales with
    /// the same results as [`encode`](VideoEncoder::encode). RGB pictures must have full range, and
    /// NV12 pictures limited-range BT.709 colors.
    ///
    /// The layout must be one of those that [`Device::dma_buf_modifiers`] returns. The picture is
    /// not used anymore when this returns.
    ///
    /// Returns [`Error::NotAvailable`] if the driver can't share pictures, or if the user has no
    /// access to the GPU's device file (`/dev/dri/renderD*`).
    pub fn encode_dma_buf(&mut self, picture: &DmaBuf, pts_us: u64) -> Result<EncodedPacket> {
        let converter = match &mut self.converter {
            Some(converter) => converter,
            none => none.insert(Converter::new(&self.device)?),
        };
        let session = match &mut self.session {
            Some(session) => session,
            none => none.insert(Session::new(&self.device, &self.config)?),
        };
        let start = Instant::now();
        let size = (self.config.width, self.config.height);
        // Nothing has changed if this fails.
        let (buffer, submission) = converter.convert(picture, size, session.picture_size())?;
        self.times = StageTimes {
            convert: start.elapsed(),
            ..StageTimes::default()
        };
        let packet = self.encode_source(Some((buffer, submission)), pts_us);
        // Has finished before the encoder, unless that failed.
        let released = self.converter.as_mut().map(Converter::release);
        let packet = packet?;
        released.transpose()?;
        Ok(packet)
    }

    /// Encodes the result of a conversion, or the uploaded picture.
    fn encode_source(
        &mut self,
        converted: Option<(VkBuffer, SubmissionId)>,
        pts_us: u64,
    ) -> Result<EncodedPacket> {
        let session = self.session.as_mut().ok_or(Error::MissingReference)?;
        let index = self.config.next_index(self.position);
        let start = Instant::now();
        let result = session.encode(&self.config, index, converted);
        self.times.encode = start.elapsed();
        self.position = result.is_ok().then_some(index);
        if result.is_err() {
            // The state of the driver is unknown now.
            self.session = None;
        }
        Ok(EncodedPacket {
            data: result?,
            pts_us,
            is_keyframe: index == 0,
        })
    }
}

impl VideoEncoder for Encoder {
    fn codec(&self) -> Codec {
        self.config.codec
    }

    fn request_keyframe(&mut self) {
        self.position = None;
    }

    fn set_bitrate(&mut self, bits_per_second: u32) -> Result<()> {
        if bits_per_second == 0 {
            return Err(Error::InvalidSetting("the bitrate is zero"));
        }
        self.config.bitrate = bits_per_second;
        Ok(())
    }

    fn set_dimensions(&mut self, width: u32, height: u32) -> Result<()> {
        if (width, height) == (self.config.width, self.config.height) {
            return Ok(());
        }
        let config = EncoderConfig {
            width,
            height,
            ..self.config
        };
        self.session = Some(Session::new(&self.device, &config)?);
        self.config = config;
        self.position = None;
        Ok(())
    }

    fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket> {
        let session = match &mut self.session {
            Some(session) => session,
            none => none.insert(Session::new(&self.device, &self.config)?),
        };
        let start = Instant::now();
        let size = (self.config.width, self.config.height);
        // Nothing has changed if this fails.
        convert(&mut self.scaler, frame, size, session.upload_planes())?;
        self.times = StageTimes {
            convert: start.elapsed(),
            ..StageTimes::default()
        };
        self.encode_source(None, pts_us)
    }
}

/// A hardware encoder for pictures of one size.
struct Session {
    // Dropped first, which waits for the GPU.
    commands: Commands,
    codec: Box<dyn CodecEncoder>,
    resources: Resources,
    /// Index of the previous picture in `reconstructed`.
    previous: usize,
}

/// What the commands of an encoder use.
struct Resources {
    /// The parameter sets, and how they are transmitted.
    parameters: Option<(Object, Vec<u8>)>,
    video: VideoSession,
    /// Receives the position of the encoded data.
    query: Object,
    /// The picture to encode.
    source: Image,
    /// Used to upload the picture.
    upload: Buffer,
    /// The previous picture as decoders see it, and space for the current one. The indices are
    /// also the numbers of the slots.
    reconstructed: [Image; 2],
    coded: Buffer,
    /// The settings that the GPU knows, or `None` if it has not initialized the session.
    active: Option<EncoderConfig>,
    /// The size of the pictures in the bitstream.
    size: (u32, u32),
    device: Device,
    codec: VideoCodec,
    limits: Limits,
}

/// The part of an encoder that depends on the codec.
trait CodecEncoder: Send {
    /// Returns the size of the pictures in the bitstream, before they are cropped for display.
    fn coded_size(&self) -> (u32, u32);

    /// Prepares a sequence, which starts with the next picture. Returns whether the parameter sets
    /// have changed.
    fn begin_sequence(&mut self, config: &EncoderConfig) -> bool;

    /// Gives the parameter sets to the GPU. `quality` has to be added to the parameters.
    fn create_parameters(
        &self,
        session: &VideoSession,
        quality: &VkVideoEncodeQualityLevelInfoKHR,
    ) -> Result<Object>;

    /// Calls `access` with the structure that selects all parameter sets.
    fn select_parameters(
        &self,
        access: &mut dyn FnMut(*const c_void) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>>;

    /// Calls `access` with the structures for a picture.
    fn describe_picture(
        &self,
        picture: &Picture,
        access: &mut dyn FnMut(&CodecInfo) -> Result<()>,
    ) -> Result<()>;
}

/// A picture to encode.
struct Picture {
    /// Number of pictures since the last keyframe.
    index: u32,
    /// The slot of the previous picture, unless this is a keyframe.
    reference: Option<u8>,
    /// The buffer with the picture, and what writes it. `None` stands for the uploaded picture.
    converted: Option<(VkBuffer, SubmissionId)>,
}

/// Structures for a picture that depend on the codec.
///
/// All pointers must be valid, and point to the structures for the codec of the session.
struct CodecInfo {
    /// `VkVideoEncode*PictureInfoKHR`
    picture: *const c_void,
    /// `VkVideoEncode*DpbSlotInfoKHR` for the picture itself.
    setup: *const c_void,
    /// `VkVideoEncode*DpbSlotInfoKHR` for the previous picture. Only used if there is one.
    reference: *const c_void,
}

impl Session {
    fn new(device: &Device, config: &EncoderConfig) -> Result<Self> {
        config.check()?;
        let not_available = Error::NotAvailable("the GPU cannot encode this codec");
        let (profile, limits) = VideoCodec::new(config.codec)
            .and_then(|codec| {
                let operation = Operation::Encode;
                let profile = Profile { operation, codec };
                Some((profile, device.limits(profile)?))
            })
            .ok_or(not_available)?;
        let codec: Box<dyn CodecEncoder> = match profile.codec {
            VideoCodec::H264 => Box::new(h264::Encoder::new(config)?),
            VideoCodec::Hevc => Box::new(hevc::Encoder::new(config)?),
        };
        let size = codec.coded_size();
        let invalid_size = |reason| Error::InvalidDimensions {
            width: config.width,
            height: config.height,
            reason,
        };
        if size.0 > limits.max_size.0 || size.1 > limits.max_size.1 {
            return Err(invalid_size("larger than the GPU can encode"));
        }
        if size.0 < limits.min_size.0 || size.1 < limits.min_size.1 {
            return Err(invalid_size("smaller than the GPU can encode"));
        }

        let picture_size = (
            size.0.next_multiple_of(limits.granularity.0),
            size.1.next_multiple_of(limits.granularity.1),
        );
        let reconstructed = || Image::new(device, profile, RECONSTRUCTED_USAGE, picture_size);
        let upload_size = BufferLayout::new(picture_size, 1).len;
        // Twice as large as a picture without compression, because encoders may not check in time
        // if there is enough space.
        let coded_size = (picture_size.0 * picture_size.1 * 3) as usize + 0x10000;
        let coded_size = coded_size.next_multiple_of(limits.bitstream_alignment);
        let coded_usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR;
        Ok(Self {
            commands: Commands::new(device, QueueKind::Encode)?,
            codec,
            resources: Resources {
                parameters: None,
                video: VideoSession::new(device, profile, size, 2, 1)?,
                query: create_query(device, profile)?,
                source: Image::new(device, profile, SOURCE_USAGE, picture_size)?,
                upload: Buffer::new(device, None, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload_size)?,
                reconstructed: [reconstructed()?, reconstructed()?],
                coded: Buffer::new(device, Some(profile), coded_usage, coded_size)?,
                active: None,
                size,
                device: device.clone(),
                codec: profile.codec,
                limits,
            },
            previous: 0,
        })
    }

    /// Returns the size of the picture to encode, including padding.
    fn picture_size(&self) -> (u32, u32) {
        self.resources.source.size()
    }

    /// Returns the planes of the picture to encode, and their strides.
    fn upload_planes(&mut self) -> [(&mut [u8], usize); 2] {
        let layout = BufferLayout::new(self.picture_size(), 1);
        let stride = layout.stride as usize;
        // SAFETY: `encode` waits until the GPU has finished. If it fails, the session is not used
        // anymore.
        let data = unsafe { self.resources.upload.bytes_mut() };
        let (y, uv) = data.split_at_mut(layout.chroma_offset);
        [(y, stride), (uv, stride)]
    }

    /// Encodes the result of a conversion or the uploaded picture, as a keyframe if `index` is 0.
    fn encode(
        &mut self,
        config: &EncoderConfig,
        index: u32,
        converted: Option<(VkBuffer, SubmissionId)>,
    ) -> Result<Vec<u8>> {
        let is_keyframe = index == 0;
        let (codec, resources) = (&mut self.codec, &mut self.resources);
        if is_keyframe && (codec.begin_sequence(config) || resources.parameters.is_none()) {
            resources.create_parameters(&**codec)?;
        }
        let picture = Picture {
            index,
            reference: (!is_keyframe).then_some(self.previous as u8),
            converted,
        };
        let target = 1 - self.previous;
        codec.describe_picture(&picture, &mut |info| {
            // SAFETY: the structures exist until this returns. If this fails, the session is not
            // used anymore, and waits for the GPU before anything is destroyed.
            unsafe { resources.submit(&mut self.commands, config, &picture, target, info) }
        })?;
        self.commands.wait()?;
        resources.active = Some(*config);
        self.previous = target;

        let data = resources.coded_data()?;
        let headers = match &resources.parameters {
            Some((_, headers)) if is_keyframe => &headers[..],
            _ => &[],
        };
        Ok([headers, data].concat())
    }
}

impl Resources {
    /// Starts to encode a picture, and to write what decoders will see to the slot `target`.
    ///
    /// # Safety
    ///
    /// The pointers in `info` must be valid as described there. The GPU must have finished the
    /// previous picture. `self` and the converted picture must not be changed before it has finished
    /// this one.
    unsafe fn submit(
        &self,
        commands: &mut Commands,
        config: &EncoderConfig,
        picture: &Picture,
        target: usize,
        info: &CodecInfo,
    ) -> Result<()> {
        let parameters = self.parameters.as_ref().ok_or(Error::MissingReference)?;
        let resources = [0, 1].map(|slot| self.reconstructed[slot].resource(self.size));
        let slot = |index: usize, info| VkVideoReferenceSlotInfoKHR {
            pNext: info,
            slotIndex: index as i32,
            pPictureResource: &resources[index],
            ..Default::default()
        };
        let setup = slot(target, info.setup);
        let reference = slot(1 - target, info.reference);
        let reference_count = usize::from(picture.reference.is_some());
        let slots = [
            // The slot of this picture is not associated with it yet.
            VkVideoReferenceSlotInfoKHR {
                slotIndex: -1,
                ..setup
            },
            reference,
        ];
        let encode = VkVideoEncodeInfoKHR {
            pNext: info.picture,
            dstBuffer: self.coded.handle(),
            dstBufferOffset: 0,
            dstBufferRange: self.coded.size() as VkDeviceSize,
            srcPictureResource: self.source.resource(self.size),
            pSetupReferenceSlot: &setup,
            referenceSlotCount: reference_count as u32,
            pReferenceSlots: &slots[1],
            ..Default::default()
        };
        let (source, converted) = match picture.converted {
            Some((buffer, submission)) => (buffer, Some(submission)),
            None => (self.upload.handle(), None),
        };
        // The driver has to be told the current settings each time.
        let active = self.active.as_ref();
        with_rate_control(self, active, |active| {
            with_rate_control(self, Some(config), |rate_control| {
                let begin = VkVideoBeginCodingInfoKHR {
                    pNext: active,
                    videoSession: self.video.handle(),
                    videoSessionParameters: parameters.0.handle(),
                    referenceSlotCount: 1 + reference_count as u32,
                    pReferenceSlots: slots.as_ptr(),
                    ..Default::default()
                };
                let quality = VkVideoEncodeQualityLevelInfoKHR {
                    pNext: rate_control,
                    qualityLevel: self.limits.quality_level,
                    ..Default::default()
                };
                let control = match &self.active {
                    None => Some(VkVideoCodingControlInfoKHR {
                        pNext: ptr::from_ref(&quality).cast(),
                        flags: VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR
                            | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR
                            | VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR,
                        ..Default::default()
                    }),
                    Some(active) if active.bitrate != config.bitrate => {
                        Some(VkVideoCodingControlInfoKHR {
                            pNext: rate_control,
                            flags: VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR,
                            ..Default::default()
                        })
                    }
                    Some(_) => None,
                };
                // SAFETY: the structures are valid, and the caller guarantees it for those in
                // `info`. Everything they refer to is a part of `self`.
                unsafe {
                    commands.run(converted, |recorder| {
                        self.record(recorder, source, &begin, control, &encode, target);
                    })
                }
            })
        })?;
        Ok(())
    }

    /// Records the commands for the picture in the buffer `source`.
    ///
    /// # Safety
    ///
    /// The structures must be valid, and belong to `self`. The buffer must have the layout and size
    /// of `upload`.
    unsafe fn record(
        &self,
        recorder: &Recorder<'_>,
        source: VkBuffer,
        begin: &VkVideoBeginCodingInfoKHR,
        control: Option<VkVideoCodingControlInfoKHR>,
        encode: &VkVideoEncodeInfoKHR,
        target: usize,
    ) {
        let functions = &self.device.0.functions;
        let Some(encode_functions) = self.device.0.encode_functions.as_ref() else {
            return;
        };
        let buffer = recorder.buffer;
        let (unknown, copied) = (
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        let source_layout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR;
        let layout = BufferLayout::new(self.source.size(), 1);
        let regions = self.source.copy_regions(&layout);
        // SAFETY: the caller guarantees that the structures are valid. The previous contents of
        // the source and of the target are not needed. The previous picture and the state of the
        // session were written by earlier commands. The buffer contains the complete picture.
        unsafe {
            let prepare = [
                transition(&self.source, (unknown, NO_ACCESS), (copied, COPY_WRITE)),
                transition(
                    &self.reconstructed[target],
                    (unknown, NO_ACCESS),
                    (VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR, ENCODE),
                ),
            ];
            recorder.barrier(Some((ENCODE, ENCODE)), &prepare);
            (encode_functions.vkCmdCopyBufferToImage)(
                buffer,
                source,
                self.source.handle(),
                copied,
                regions.len() as u32,
                regions.as_ptr(),
            );
            let copied = transition(&self.source, (copied, COPY_WRITE), (source_layout, ENCODE));
            recorder.barrier(None, &[copied]);

            (encode_functions.vkCmdResetQueryPool)(buffer, self.query.handle(), 0, 1);
            (functions.vkCmdBeginVideoCodingKHR)(buffer, begin);
            if let Some(control) = &control {
                (functions.vkCmdControlVideoCodingKHR)(buffer, control);
            }
            (encode_functions.vkCmdBeginQuery)(buffer, self.query.handle(), 0, 0);
            (encode_functions.vkCmdEncodeVideoKHR)(buffer, encode);
            (encode_functions.vkCmdEndQuery)(buffer, self.query.handle(), 0);
            let end = VkVideoEndCodingInfoKHR::default();
            (functions.vkCmdEndVideoCodingKHR)(buffer, &end);
            recorder.barrier(Some((ENCODE, CPU_READ)), &[]);
        }
    }

    /// Creates the object with the parameter sets, and gets their transmitted form from the driver,
    /// which may have changed something.
    fn create_parameters(&mut self, codec: &dyn CodecEncoder) -> Result<()> {
        let quality = VkVideoEncodeQualityLevelInfoKHR {
            qualityLevel: self.limits.quality_level,
            ..Default::default()
        };
        let parameters = codec.create_parameters(&self.video, &quality)?;
        let functions = encode_functions(&self.device)?;
        let headers = codec.select_parameters(&mut |codec_info| {
            let info = VkVideoEncodeSessionParametersGetInfoKHR {
                pNext: codec_info,
                videoSessionParameters: parameters.handle(),
                ..Default::default()
            };
            let get = |size: &mut usize, data: *mut c_void| {
                // SAFETY: the object exists, the structures are valid, and `data` is null or has
                // space for `size` bytes.
                check("vkGetEncodedVideoSessionParametersKHR", unsafe {
                    (functions.vkGetEncodedVideoSessionParametersKHR)(
                        self.device.0.handle,
                        &info,
                        ptr::null_mut(),
                        size,
                        data,
                    )
                })
            };
            let mut size = 0;
            get(&mut size, ptr::null_mut())?;
            let mut data = vec![0u8; size];
            get(&mut size, data.as_mut_ptr().cast())?;
            data.truncate(size);
            Ok(data)
        })?;
        self.parameters = Some((parameters, headers));
        Ok(())
    }

    /// Returns the data of the last picture, which the GPU must have finished.
    fn coded_data(&self) -> Result<&[u8]> {
        let functions = encode_functions(&self.device)?;
        // Contains the offset, the size, and the status.
        let mut result = [0u32; 3];
        let size = size_of_val(&result);
        // SAFETY: the query exists, and there is space for its results.
        check("vkGetQueryPoolResults", unsafe {
            (functions.vkGetQueryPoolResults)(
                self.device.0.handle,
                self.query.handle(),
                0,
                1,
                size,
                result.as_mut_ptr().cast(),
                size as VkDeviceSize,
                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR,
            )
        })?;
        let [offset, size, status] = result;
        // SAFETY: the GPU has finished writing.
        let data = unsafe { self.coded.bytes() };
        let data = data
            .get(offset as usize..)
            .and_then(|data| data.get(..size as usize));
        data.filter(|data| {
            status.cast_signed() == VK_QUERY_RESULT_STATUS_COMPLETE_KHR && !data.is_empty()
        })
        .ok_or(Error::Driver {
            function: "vkCmdEncodeVideoKHR",
            message: "no encoded data",
        })
    }
}

fn encode_functions(device: &Device) -> Result<&EncodeFunctions> {
    let functions = device.0.encode_functions.as_ref();
    functions.ok_or(Error::NotAvailable("the GPU cannot encode"))
}

/// Creates a query for the position of encoded data in its buffer.
fn create_query(device: &Device, profile: Profile) -> Result<Object> {
    let functions = encode_functions(device)?;
    profile.with_info(|profile| {
        let feedback = VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
            pNext: ptr::from_ref(profile).cast(),
            encodeFeedbackFlags: VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR
                | VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
            ..Default::default()
        };
        let info = VkQueryPoolCreateInfo {
            pNext: ptr::from_ref(&feedback).cast(),
            queryType: VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
            queryCount: 1,
            ..Default::default()
        };
        let mut handle = 0;
        // SAFETY: the structures are valid, and the handle is written to a local variable. The
        // query is destroyed with the right function.
        unsafe {
            let handle_ptr = &mut handle;
            check(
                "vkCreateQueryPool",
                (functions.vkCreateQueryPool)(device.0.handle, &info, ptr::null(), handle_ptr),
            )?;
            Ok(Object::new(device, handle, functions.vkDestroyQueryPool))
        }
    })
}

/// Calls `access` with the rate control settings for `config`, or with null if there is none.
fn with_rate_control<R>(
    resources: &Resources,
    config: Option<&EncoderConfig>,
    access: impl FnOnce(*const c_void) -> R,
) -> R {
    let Some(config) = config else {
        return access(ptr::null());
    };
    let limits = &resources.limits;
    let bitrate = u64::from(config.bitrate).min(limits.max_bitrate);
    // These set no limits, but NVIDIA's driver returns an error without them.
    let h264_layer = VkVideoEncodeH264RateControlLayerInfoKHR::default();
    let hevc_layer = VkVideoEncodeH265RateControlLayerInfoKHR::default();
    let layer = VkVideoEncodeRateControlLayerInfoKHR {
        pNext: match resources.codec {
            VideoCodec::H264 => ptr::from_ref(&h264_layer).cast(),
            VideoCodec::Hevc => ptr::from_ref(&hevc_layer).cast(),
        },
        averageBitrate: bitrate,
        maxBitrate: bitrate,
        frameRateNumerator: config.frame_rate,
        frameRateDenominator: 1,
        ..Default::default()
    };
    // `u32::MAX` stands for infinity.
    let interval = config.keyframe_interval.unwrap_or(u32::MAX);
    let h264 = VkVideoEncodeH264RateControlInfoKHR {
        flags: VK_VIDEO_ENCODE_H264_RATE_CONTROL_REGULAR_GOP_BIT_KHR
            | VK_VIDEO_ENCODE_H264_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR,
        gopFrameCount: interval,
        idrPeriod: interval,
        temporalLayerCount: 1,
        ..Default::default()
    };
    let hevc = VkVideoEncodeH265RateControlInfoKHR {
        flags: VK_VIDEO_ENCODE_H265_RATE_CONTROL_REGULAR_GOP_BIT_KHR
            | VK_VIDEO_ENCODE_H265_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR,
        gopFrameCount: interval,
        idrPeriod: interval,
        subLayerCount: 1,
        ..Default::default()
    };
    let info = VkVideoEncodeRateControlInfoKHR {
        pNext: match resources.codec {
            VideoCodec::H264 => ptr::from_ref(&h264).cast(),
            VideoCodec::Hevc => ptr::from_ref(&hevc).cast(),
        },
        rateControlMode: limits.rate_control_mode,
        layerCount: 1,
        pLayers: &layer,
        virtualBufferSizeInMs: BUFFER_DURATION,
        initialVirtualBufferSizeInMs: BUFFER_DURATION / 4 * 3,
        ..Default::default()
    };
    access(ptr::from_ref(&info).cast())
}

//! Hardware decoders.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use super::commands::{Commands, DECODE, NO_ACCESS, transition};
use super::device::{Device, QueueKind};
use super::ffi::*;
use super::image::{DECODED_LAYOUT, ImageFrame, ImagePool, PooledImage};
use super::memory::{Buffer, Object};
use super::profile::{Limits, Operation, Profile, VideoCodec};
use super::session::VideoSession;
use crate::codec::{Codec, DecodedFrame, VideoDecoder};
use crate::common::DecoderConfig;
use crate::error::{Error, Result};

mod h264;
mod hevc;

/// A decoded picture in GPU memory.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    /// The picture.
    pub frame: ImageFrame,
    /// Presentation timestamp in microseconds, taken from the packet that contained the picture.
    pub pts_us: u64,
}

/// A hardware decoder for 8-bit 4:2:0 video.
///
/// The size of the video is taken from the stream and can change at every keyframe. Pictures are
/// output as NV12.
pub struct Decoder {
    codec: Codec,
    decoder: Box<dyn CodecDecoder>,
    /// Pictures that were not returned yet because of an error.
    output: Vec<StoredPicture>,
}

/// The part of a decoder that depends on the codec.
trait CodecDecoder: Send {
    /// Decodes one packet, and appends the pictures that are ready to `output`.
    fn decode(&mut self, packet: &[u8], pts_us: u64, output: &mut Vec<StoredPicture>)
    -> Result<()>;

    /// Appends the pictures that were not output yet, and waits for the next keyframe.
    fn flush(&mut self, output: &mut Vec<StoredPicture>);
}

/// A picture in the decoded picture buffer.
#[derive(Clone)]
struct StoredPicture {
    decoded: DecodedImage,
    /// How the GPU identifies the picture as long as it is a reference.
    slot: u32,
}

impl Decoder {
    /// Creates a decoder. Hardware resources are allocated when the first packet arrives.
    pub fn new(device: &Device, config: DecoderConfig) -> Result<Self> {
        let decoder: Option<Box<dyn CodecDecoder>> = match VideoCodec::new(config.codec) {
            Some(codec) => {
                let operation = Operation::Decode;
                let profile = Profile { operation, codec };
                device.limits(profile).map(|limits| {
                    let source = Source {
                        device: device.clone(),
                        profile,
                        limits,
                    };
                    let decoder: Box<dyn CodecDecoder> = match codec {
                        VideoCodec::H264 => Box::new(h264::Decoder::new(source, config.low_delay)),
                        VideoCodec::Hevc => Box::new(hevc::Decoder::new(source, config.low_delay)),
                    };
                    decoder
                })
            }
            None => None,
        };
        Ok(Self {
            codec: config.codec,
            decoder: decoder.ok_or(Error::NotAvailable("the GPU cannot decode this codec"))?,
            output: Vec::new(),
        })
    }

    /// Like [`VideoDecoder::decode`], but leaves the pictures in GPU memory and does not wait for
    /// the GPU to finish them.
    pub fn decode_to_images(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedImage>> {
        let result = self.decoder.decode(data, pts_us, &mut self.output);
        if result.is_err() {
            // Later pictures refer to the one that is missing now.
            self.decoder.flush(&mut self.output);
        }
        result.map(|()| self.take_output())
    }

    /// Like [`VideoDecoder::flush`], but leaves the pictures in GPU memory.
    pub fn flush_to_images(&mut self) -> Vec<DecodedImage> {
        self.decoder.flush(&mut self.output);
        self.take_output()
    }

    fn take_output(&mut self) -> Vec<DecodedImage> {
        self.output.drain(..).map(|stored| stored.decoded).collect()
    }
}

impl VideoDecoder for Decoder {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.decode_to_images(data, pts_us)?)
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>> {
        copy_to_cpu(self.flush_to_images())
    }
}

fn copy_to_cpu(images: Vec<DecodedImage>) -> Result<Vec<DecodedFrame>> {
    let copy = |image: DecodedImage| {
        Ok(DecodedFrame {
            frame: image.frame.to_cpu()?,
            pts_us: image.pts_us,
        })
    };
    images.into_iter().map(copy).collect()
}

/// What sessions are created from.
struct Source {
    device: Device,
    profile: Profile,
    limits: Limits,
}

/// How many pictures the GPU can have in its queue before the decoder waits.
const MAX_SUBMISSIONS: usize = 4;

/// A hardware decoder for pictures of one size.
///
/// `P` are the parameter sets that pictures refer to.
struct Session<P> {
    // Dropped first, which waits for the GPU.
    submissions: Vec<Submission>,
    /// Index of the oldest submission.
    next: usize,
    parameters: Option<(P, Arc<Object>)>,
    video: VideoSession,
    images: ImagePool,
    size: (u32, u32),
    limits: Limits,
    profile: Profile,
    device: Device,
    /// Whether the GPU has initialized the session.
    is_initialized: bool,
}

/// The commands that decode a picture, and what they use.
struct Submission {
    // Dropped before the rest.
    commands: Commands,
    bitstream: Option<Buffer>,
    images: Vec<Arc<PooledImage>>,
    parameters: Option<Arc<Object>>,
}

/// A picture whose slices are being collected.
struct Job<'a> {
    target: Arc<PooledImage>,
    slot: u32,
    /// Pictures that have to stay in their slots.
    references: Vec<(Arc<PooledImage>, u32)>,
    slices: Vec<&'a [u8]>,
}

/// Structures for a picture that depend on the codec.
///
/// All pointers must be valid, and point to the structures for the codec of the session.
struct CodecInfo<'a> {
    /// The parameter sets of the picture.
    parameters: &'a Arc<Object>,
    /// `VkVideoDecode*PictureInfoKHR`
    picture: *const c_void,
    /// `VkVideoDecode*DpbSlotInfoKHR` for the picture itself.
    setup: *const c_void,
    /// `VkVideoDecode*DpbSlotInfoKHR` for each reference.
    references: Vec<*const c_void>,
}

/// Stands before every slice.
const START_CODE: [u8; 3] = [0, 0, 1];

impl Job<'_> {
    /// Returns the start of each slice in the buffer, and the total size.
    fn slice_offsets(&self) -> Result<(Vec<u32>, usize)> {
        let mut size = 0;
        let mut offsets = Vec::with_capacity(self.slices.len());
        for slice in &self.slices {
            let offset = u32::try_from(size);
            offsets.push(offset.map_err(|_| Error::Unsupported("pictures above 4 GiB"))?);
            size += START_CODE.len() + slice.len();
        }
        Ok((offsets, size))
    }
}

impl<P: PartialEq> Session<P> {
    fn new(source: &Source, size: (u32, u32)) -> Result<Self> {
        let (device, limits) = (&source.device, source.limits);
        let ((min_width, min_height), (max_width, max_height)) = (limits.min_size, limits.max_size);
        let (width, height) = size;
        let reason = if width > max_width || height > max_height {
            Some("larger than the GPU can decode")
        } else if width < min_width || height < min_height {
            Some("smaller than the GPU can decode")
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason,
            });
        }
        let submissions = (0..MAX_SUBMISSIONS).map(|_| {
            Ok(Submission {
                commands: Commands::new(device, QueueKind::Decode)?,
                bitstream: None,
                images: Vec::new(),
                parameters: None,
            })
        });
        let image_size = (
            width.next_multiple_of(limits.granularity.0),
            height.next_multiple_of(limits.granularity.1),
        );
        let (slots, references) = (limits.max_slots, limits.max_references);
        Ok(Self {
            submissions: submissions.collect::<Result<_>>()?,
            next: 0,
            parameters: None,
            video: VideoSession::new(device, source.profile, size, slots, references)?,
            images: ImagePool::new(device, source.profile, image_size),
            size,
            limits,
            profile: source.profile,
            device: device.clone(),
            is_initialized: false,
        })
    }

    /// Returns the decoder in `session`, which is replaced if `size` has changed.
    fn prepare<'a>(
        session: &'a mut Option<Self>,
        source: &Source,
        size: (u32, u32),
    ) -> Result<&'a Self> {
        session.take_if(|session| session.size != size);
        match session {
            Some(session) => Ok(session),
            none => Ok(none.insert(Self::new(source, size)?)),
        }
    }

    /// Starts a picture. `references` are all pictures that this one or later ones can refer to.
    fn begin_picture<'b>(
        &self,
        references: impl Iterator<Item = StoredPicture>,
    ) -> Result<Job<'b>> {
        let references: Vec<_> = references
            .map(|picture| (Arc::clone(picture.decoded.frame.image()), picture.slot))
            .collect();
        let is_free = |slot: &u32| references.iter().all(|(_, used)| used != slot);
        let slot = (0..self.limits.max_slots).find(is_free);
        if references.len() > self.limits.max_references as usize {
            return Err(Error::Unsupported("more references than the GPU supports"));
        }
        Ok(Job {
            target: Arc::new(self.images.acquire()?),
            slot: slot.ok_or(Error::Unsupported("more references than the GPU supports"))?,
            references,
            slices: Vec::new(),
        })
    }

    /// Returns the object for `sets`, which `create` creates if they have changed.
    fn parameters(
        &mut self,
        sets: P,
        create: impl FnOnce(&P, &VideoSession) -> Result<Object>,
    ) -> Result<Arc<Object>> {
        match &self.parameters {
            Some((current, object)) if *current == sets => Ok(Arc::clone(object)),
            _ => {
                let object = Arc::new(create(&sets, &self.video)?);
                self.parameters = Some((sets, Arc::clone(&object)));
                Ok(object)
            }
        }
    }

    /// Starts to decode a picture.
    ///
    /// # Safety
    ///
    /// The pointers in `info` must be valid as described there.
    unsafe fn decode(&mut self, job: &Job<'_>, info: &CodecInfo<'_>) -> Result<()> {
        let submission = &mut self.submissions[self.next];
        submission.commands.wait()?;
        submission.images.clear();

        let (_, len) = job.slice_offsets()?;
        let range = len.next_multiple_of(self.limits.bitstream_alignment);
        let bitstream = match &mut submission.bitstream {
            Some(buffer) if buffer.size() >= range => buffer,
            bitstream => bitstream.insert(Buffer::new(
                &self.device,
                Some(self.profile),
                VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
                // Avoids new buffers when pictures only become a bit larger.
                range.next_power_of_two().max(1 << 18),
            )?),
        };
        // SAFETY: the GPU has executed the commands that used the buffer.
        let mut rest = unsafe { &mut bitstream.bytes_mut()[..range] };
        for part in job.slices.iter().flat_map(|slice| [&START_CODE, *slice]) {
            let (target, remaining) = rest.split_at_mut(part.len());
            target.copy_from_slice(part);
            rest = remaining;
        }
        rest.fill(0);

        // These exist until the commands were executed.
        let references = job.references.iter().map(|(image, _)| image);
        submission.images.extend(references.cloned());
        submission.images.push(Arc::clone(&job.target));
        submission.parameters = Some(Arc::clone(info.parameters));

        let target = job.target.resource(self.size);
        let resources: Vec<_> = job
            .references
            .iter()
            .map(|(image, _)| image.resource(self.size))
            .collect();
        let slot = |slot: u32, resource, info| VkVideoReferenceSlotInfoKHR {
            pNext: info,
            slotIndex: slot as i32,
            pPictureResource: resource,
            ..Default::default()
        };
        let setup = slot(job.slot, &target, info.setup);
        let mut slots: Vec<_> = (job.references.iter())
            .zip(&resources)
            .zip(&info.references)
            .map(|(((_, index), resource), &info)| slot(*index, resource, info))
            .collect();
        let reference_count = slots.len();
        // The slot of this picture is not associated with it yet.
        slots.push(VkVideoReferenceSlotInfoKHR {
            slotIndex: -1,
            ..setup
        });
        let decode = VkVideoDecodeInfoKHR {
            pNext: info.picture,
            srcBuffer: bitstream.handle(),
            srcBufferOffset: 0,
            srcBufferRange: range as VkDeviceSize,
            dstPictureResource: target,
            pSetupReferenceSlot: &setup,
            referenceSlotCount: reference_count as u32,
            pReferenceSlots: slots.as_ptr(),
            ..Default::default()
        };
        let begin = VkVideoBeginCodingInfoKHR {
            videoSession: self.video.handle(),
            videoSessionParameters: info.parameters.handle(),
            referenceSlotCount: slots.len() as u32,
            pReferenceSlots: slots.as_ptr(),
            ..Default::default()
        };
        let reset = (!self.is_initialized).then(|| VkVideoCodingControlInfoKHR {
            flags: VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR,
            ..Default::default()
        });
        let functions = &self.device.0.functions;
        let decode_functions = self.device.0.decode_functions.as_ref();
        let decode_functions =
            decode_functions.ok_or(Error::NotAvailable("the GPU cannot decode"))?;
        // SAFETY: the structures are valid, and the caller guarantees it for those in `info`. All
        // references were decoded by earlier commands into the slots that are listed, and are
        // stored in `DECODED_LAYOUT`. The contents of the target are not needed. Everything is
        // kept until the commands were executed, by `submission` and `self`.
        unsafe {
            submission.commands.run(None, |recorder| {
                // References and the state of the session are written by earlier commands.
                let prepare = transition(
                    &job.target,
                    (VK_IMAGE_LAYOUT_UNDEFINED, NO_ACCESS),
                    (DECODED_LAYOUT, DECODE),
                );
                recorder.barrier(Some((DECODE, DECODE)), &[prepare]);
                (functions.vkCmdBeginVideoCodingKHR)(recorder.buffer, &begin);
                if let Some(reset) = &reset {
                    (functions.vkCmdControlVideoCodingKHR)(recorder.buffer, reset);
                }
                (decode_functions.vkCmdDecodeVideoKHR)(recorder.buffer, &decode);
                let end = VkVideoEndCodingInfoKHR::default();
                (functions.vkCmdEndVideoCodingKHR)(recorder.buffer, &end);
            })?;
        }
        self.is_initialized = true;
        self.next = (self.next + 1) % self.submissions.len();
        Ok(())
    }
}

/// Returns pointers to the entries of `list`, for structure chains.
fn pointers<T>(list: &[T]) -> Vec<*const c_void> {
    list.iter()
        .map(|entry| ptr::from_ref(entry).cast())
        .collect()
}

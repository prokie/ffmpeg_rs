//! The encoders of GPU drivers, which are asynchronous Media Foundation transforms.

use std::ptr;
use std::time::{Duration, Instant};

use crate::codec::Codec;
use crate::common::{EncoderConfig, MAX_KEYFRAME_INTERVAL};
use crate::d3d11::device::Device;
use crate::d3d11::ffi::*;
use crate::d3d11::texture::Texture;
use crate::error::{Error, Result};

/// How long an encoder may take for one frame.
const TIMEOUT: Duration = Duration::from_secs(5);

/// Media Foundation counts time in units of 100 nanoseconds.
const TICKS_PER_SECOND: u64 = 10_000_000;

/// An encoder for one codec.
pub(super) struct Transform {
    transform: Com<IMFTransform>,
    events: Com<IMFMediaEventGenerator>,
    settings: Com<ICodecAPI>,
    activate: Com<IMFActivate>,
    input_stream: u32,
    output_stream: u32,
    /// How many frames the encoder has asked for.
    requests: u32,
    /// How many packets are ready.
    outputs: u32,
    /// Number of frames so far.
    frames: u64,
}

impl Transform {
    /// Creates an encoder with the given settings, and makes it ask for the first frame.
    pub(super) fn new(device: &Device, config: &EncoderConfig) -> Result<Self> {
        let transform = Self::open(device, config.codec)?;
        transform.start(config)?;
        Ok(transform)
    }

    /// Loads the encoder of the driver of `device`, without starting it.
    pub(super) fn open(device: &Device, codec: Codec) -> Result<Self> {
        let mut error = Error::NotAvailable("the GPU cannot encode this codec");
        for activate in find(device, codec)? {
            match Self::activate(device, activate) {
                Ok(transform) => return Ok(transform),
                Err(e) => error = e,
            }
        }
        Err(error)
    }

    fn activate(device: &Device, activate: Com<IMFActivate>) -> Result<Self> {
        let manager = device.manager()?;
        // SAFETY: all objects are written to local variables, and have the interfaces that are
        // requested. The device manager is valid while the transform uses it, because the
        // transform adds a reference.
        unsafe {
            let transform = Com::<IMFTransform>::create("ActivateObject", |object| {
                com!(activate, ActivateObject(&IMFTransform::IID, object))
            })?;
            let attributes = Com::<IMFAttributes>::create("GetAttributes", |attributes| {
                com!(transform, GetAttributes(attributes))
            })?;
            let result = com!(attributes, SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1));
            check("SetUINT32", result)?;
            let result = com!(
                transform,
                ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, manager.as_raw() as usize)
            );
            check("MFT_MESSAGE_SET_D3D_MANAGER", result)?;
            let (mut input_stream, mut output_stream) = (0, 0);
            // Transforms with fixed streams don't implement this, and use zeros.
            let result = com!(
                transform,
                GetStreamIDs(1, &mut input_stream, 1, &mut output_stream)
            );
            if result != E_NOTIMPL {
                check("GetStreamIDs", result)?;
            }
            Ok(Self {
                events: transform.cast()?,
                settings: transform.cast()?,
                transform,
                activate,
                input_stream,
                output_stream,
                requests: 0,
                outputs: 0,
                frames: 0,
            })
        }
    }

    fn start(&self, config: &EncoderConfig) -> Result<()> {
        for (setting, value) in [
            (
                CODECAPI_AVEncCommonRateControlMode,
                VARIANT::u32(eAVEncCommonRateControlMode_CBR),
            ),
            // Keyframes are requested when they are needed.
            (
                CODECAPI_AVEncMPVGOPSize,
                VARIANT::u32(MAX_KEYFRAME_INTERVAL),
            ),
        ] {
            self.set(&setting, value)?;
        }
        self.set_bitrate(config)?;
        for (setting, value) in [
            (CODECAPI_AVLowLatencyMode, VARIANT::boolean(true)),
            (CODECAPI_AVEncMPVDefaultBPictureCount, VARIANT::u32(0)),
            (CODECAPI_AVEncVideoMaxNumRefFrame, VARIANT::u32(1)),
        ] {
            // These are the default of some encoders, which then don't have the setting.
            let _ = self.set(&setting, value);
        }
        if config.codec == Codec::Av1 {
            // The fastest setting. By default, AMD's encoder takes twice as long for at most 0.2 dB,
            // which is too slow for 60 frames per second. Other codecs lose more quality, and are
            // hardly faster.
            let _ = self.set(&CODECAPI_AVEncCommonQualityVsSpeed, VARIANT::u32(0));
        } else {
            // Without a limit, static pictures at high bitrates are refined forever. Better values
            // than this make no visible difference. AV1 has a different scale.
            let _ = self.set(&CODECAPI_AVEncVideoMinQP, VARIANT::u32(12));
        }
        // The settings have no effect if the types are set first.
        self.set_types(config)
            .map_err(|_| Error::InvalidDimensions {
                width: config.width,
                height: config.height,
                reason: "not supported by the hardware encoder",
            })?;
        // Some drivers crash if this is sent without valid types.
        self.send(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING)?;
        self.send(MFT_MESSAGE_NOTIFY_START_OF_STREAM)
    }

    /// Changes the target bitrate.
    pub(super) fn set_bitrate(&self, config: &EncoderConfig) -> Result<()> {
        self.set(
            &CODECAPI_AVEncCommonMeanBitRate,
            VARIANT::u32(config.bitrate),
        )?;
        // Not all encoders let applications choose the size of the buffer.
        let _ = self.set(
            &CODECAPI_AVEncCommonBufferSize,
            VARIANT::u32(config.buffer_size()),
        );
        Ok(())
    }

    /// Makes the next frame a keyframe.
    pub(super) fn request_keyframe(&self) -> Result<()> {
        self.set(&CODECAPI_AVEncVideoForceKeyFrame, VARIANT::u32(1))
    }

    fn set(&self, setting: &GUID, value: VARIANT) -> Result<()> {
        // SAFETY: both pointers are valid. The value contains no pointers.
        check("ICodecAPI::SetValue", unsafe {
            com!(self.settings, SetValue(setting, &value))
        })
    }

    /// Sets the formats of the packets and frames. This fails if the encoder does not support the
    /// size of the video.
    pub(super) fn set_types(&self, config: &EncoderConfig) -> Result<()> {
        let pair = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
        let create = |subtype: GUID| -> Result<Com<IMFMediaType>> {
            let library = MediaFoundation::get()?;
            // SAFETY: the type is written to a local variable, and all attributes are valid.
            unsafe {
                let media_type = Com::<IMFMediaType>::create("MFCreateMediaType", |media_type| {
                    (library.MFCreateMediaType)(media_type)
                })?;
                for (key, value) in [
                    (MF_MT_MAJOR_TYPE, MFMediaType_Video),
                    (MF_MT_SUBTYPE, subtype),
                ] {
                    check("SetGUID", com!(media_type, SetGUID(&key, &value)))?;
                }
                for (key, value) in [
                    (MF_MT_FRAME_SIZE, pair(config.width, config.height)),
                    (MF_MT_FRAME_RATE, pair(config.frame_rate, 1)),
                    (MF_MT_PIXEL_ASPECT_RATIO, pair(1, 1)),
                ] {
                    check("SetUINT64", com!(media_type, SetUINT64(&key, value)))?;
                }
                for (key, value) in [
                    (MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive),
                    (MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235),
                    (MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709),
                    (MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709),
                    (MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709),
                ] {
                    check("SetUINT32", com!(media_type, SetUINT32(&key, value)))?;
                }
                Ok(media_type)
            }
        };
        let (subtype, profile) = match config.codec {
            Codec::H264 => (MFVideoFormat_H264, eAVEncH264VProfile_High),
            Codec::Hevc => (MFVideoFormat_HEVC, eAVEncH265VProfile_Main_420_8),
            Codec::Av1 => (MFVideoFormat_AV1, eAVEncAV1VProfile_Main_420_8),
        };
        let output = create(subtype)?;
        let input = create(MFVideoFormat_NV12)?;
        // SAFETY: the types are valid, and the transform adds references to them.
        unsafe {
            for (key, value) in [
                (MF_MT_AVG_BITRATE, config.bitrate),
                (MF_MT_MPEG2_PROFILE, profile),
            ] {
                check("SetUINT32", com!(output, SetUINT32(&key, value)))?;
            }
            // Encoders want the output type first.
            let result = com!(
                self.transform,
                SetOutputType(self.output_stream, output.as_raw(), 0)
            );
            check("SetOutputType", result)?;
            let result = com!(
                self.transform,
                SetInputType(self.input_stream, input.as_raw(), 0)
            );
            check("SetInputType", result)
        }
    }

    fn send(&self, message: u32) -> Result<()> {
        // SAFETY: the messages that are sent with this function have no parameter.
        check("ProcessMessage", unsafe {
            com!(self.transform, ProcessMessage(message, 0))
        })
    }

    /// Encodes a picture, and waits for the packet.
    pub(super) fn encode(&mut self, picture: &Texture, frame_rate: u32) -> Result<Packet> {
        let sample = self.sample(picture, frame_rate)?;
        self.wait_until(|transform| transform.requests > 0)?;
        // SAFETY: the sample is valid, and the transform adds a reference to it.
        let result = unsafe {
            com!(
                self.transform,
                ProcessInput(self.input_stream, sample.as_raw(), 0)
            )
        };
        check("ProcessInput", result)?;
        self.requests -= 1;
        self.frames += 1;
        self.wait_until(|transform| transform.outputs > 0)?;
        self.outputs -= 1;
        self.output()
    }

    /// Wraps a picture for Media Foundation.
    fn sample(&self, picture: &Texture, frame_rate: u32) -> Result<Com<IMFSample>> {
        let library = MediaFoundation::get()?;
        let (width, height) = picture.size();
        let time = |frame: u64| (frame * TICKS_PER_SECOND / u64::from(frame_rate)) as i64;
        let start = time(self.frames);
        // SAFETY: the objects are written to local variables. The buffer adds a reference to the
        // texture, and the sample one to the buffer.
        unsafe {
            let buffer = Com::<IMFMediaBuffer>::create("MFCreateDXGISurfaceBuffer", |buffer| {
                (library.MFCreateDXGISurfaceBuffer)(
                    &ID3D11Texture2D::IID,
                    picture.com().as_raw(),
                    0,
                    0,
                    buffer,
                )
            })?;
            let result = com!(buffer, SetCurrentLength(width * height * 3 / 2));
            check("SetCurrentLength", result)?;
            let sample = Com::<IMFSample>::create("MFCreateSample", |sample| {
                (library.MFCreateSample)(sample)
            })?;
            check("AddBuffer", com!(sample, AddBuffer(buffer.as_raw())))?;
            check("SetSampleTime", com!(sample, SetSampleTime(start)))?;
            let duration = time(self.frames + 1) - start;
            check(
                "SetSampleDuration",
                com!(sample, SetSampleDuration(duration)),
            )?;
            Ok(sample)
        }
    }

    /// Handles events until `condition` is true.
    fn wait_until(&mut self, condition: impl Fn(&Self) -> bool) -> Result<()> {
        let start = Instant::now();
        while !condition(self) {
            let mut event = ptr::null_mut();
            // SAFETY: the event is written to a local variable, which takes it over.
            let event = unsafe {
                let result = com!(self.events, GetEvent(MF_EVENT_FLAG_NO_WAIT, &mut event));
                if result != MF_E_NO_EVENTS_AVAILABLE {
                    check("GetEvent", result)?;
                }
                Com::<IMFMediaEvent>::from_raw(event)
            };
            let Some(event) = event else {
                if start.elapsed() > TIMEOUT {
                    return Err(Error::Driver {
                        function: "GetEvent",
                        message: "the encoder does not respond",
                    });
                }
                std::thread::sleep(Duration::from_micros(100));
                continue;
            };
            let (mut event_type, mut status) = (0, S_OK);
            // SAFETY: the results are written to local variables.
            unsafe {
                check("GetType", com!(event, GetType(&mut event_type)))?;
                check("GetStatus", com!(event, GetStatus(&mut status)))?;
            }
            check("encoder", status)?;
            if event_type == METransformNeedInput {
                self.requests += 1;
            } else if event_type == METransformHaveOutput {
                self.outputs += 1;
            }
        }
        Ok(())
    }

    /// Returns the packet that is ready.
    fn output(&self) -> Result<Packet> {
        // SAFETY: the results are written to local variables, which take over the references. The
        // memory of the buffer is valid until it is unlocked.
        unsafe {
            let mut output = MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: self.output_stream,
                ..Default::default()
            };
            let mut status = 0;
            let result = com!(
                self.transform,
                ProcessOutput(0, 1, &mut output, &mut status)
            );
            let sample = Com::<IMFSample>::from_raw(output.pSample);
            drop(Com::<IUnknown>::from_raw(output.pEvents));
            check("ProcessOutput", result)?;
            let sample = sample.ok_or(Error::Driver {
                function: "ProcessOutput",
                message: "no encoded data",
            })?;
            let mut is_keyframe = 0;
            let result = com!(
                sample,
                GetUINT32(&MFSampleExtension_CleanPoint, &mut is_keyframe)
            );
            let is_keyframe = result == S_OK && is_keyframe != 0;

            let buffer = Com::<IMFMediaBuffer>::create("ConvertToContiguousBuffer", |buffer| {
                com!(sample, ConvertToContiguousBuffer(buffer))
            })?;
            let (mut data, mut length) = (ptr::null_mut(), 0);
            let result = com!(buffer, Lock(&mut data, ptr::null_mut(), &mut length));
            check("IMFMediaBuffer::Lock", result)?;
            let data = if data.is_null() {
                Vec::new()
            } else {
                std::slice::from_raw_parts(data, length as usize).to_vec()
            };
            check("IMFMediaBuffer::Unlock", com!(buffer, Unlock()))?;
            Ok(Packet { data, is_keyframe })
        }
    }

    /// Returns the parameter sets of the stream.
    pub(super) fn sequence_header(&self) -> Result<Vec<u8>> {
        // SAFETY: the type and the data are written to local variables of sufficient size.
        unsafe {
            let media_type = Com::<IMFMediaType>::create("GetOutputCurrentType", |media_type| {
                com!(
                    self.transform,
                    GetOutputCurrentType(self.output_stream, media_type)
                )
            })?;
            let key = &MF_MT_MPEG_SEQUENCE_HEADER;
            let mut size = 0;
            check("GetBlobSize", com!(media_type, GetBlobSize(key, &mut size)))?;
            let mut data = vec![0; size as usize];
            let result = com!(
                media_type,
                GetBlob(key, data.as_mut_ptr(), size, ptr::null_mut())
            );
            check("GetBlob", result)?;
            Ok(data)
        }
    }
}

impl Drop for Transform {
    fn drop(&mut self) {
        let _ = self.send(MFT_MESSAGE_COMMAND_FLUSH);
        let _ = self.send(MFT_MESSAGE_NOTIFY_END_STREAMING);
        // SAFETY: the transform is not used anymore, only released.
        unsafe { com!(self.activate, ShutdownObject()) };
    }
}

/// An encoded picture.
pub(super) struct Packet {
    pub(super) data: Vec<u8>,
    pub(super) is_keyframe: bool,
}

/// Lists the encoders of the driver of `device`, starting with the preferred one.
fn find(device: &Device, codec: Codec) -> Result<Vec<Com<IMFActivate>>> {
    let library = MediaFoundation::get()?;
    let video = |subtype| MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: subtype,
    };
    let input = video(MFVideoFormat_NV12);
    let output = video(match codec {
        Codec::H264 => MFVideoFormat_H264,
        Codec::Hevc => MFVideoFormat_HEVC,
        Codec::Av1 => MFVideoFormat_AV1,
    });
    let (mut array, mut count) = (ptr::null_mut(), 0);
    // SAFETY: the array and its length are written to local variables, which take over the array
    // and the references in it.
    let found = unsafe {
        let result = (library.MFTEnumEx)(
            MFT_CATEGORY_VIDEO_ENCODER,
            MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
            &input,
            &output,
            &mut array,
            &mut count,
        );
        check("MFTEnumEx", result)?;
        if array.is_null() {
            return Ok(Vec::new());
        }
        let objects = std::slice::from_raw_parts(array, count as usize);
        let found: Vec<_> = objects
            .iter()
            .filter_map(|&object| Com::<IMFActivate>::from_raw(object))
            .collect();
        (library.CoTaskMemFree)(array.cast());
        found
    };
    let vendor = format!("VEN_{:04X}", device.0.vendor_id);
    let is_same_vendor = |activate: &Com<IMFActivate>| {
        let id = string_attribute(activate, &MFT_ENUM_HARDWARE_VENDOR_ID_Attribute);
        id.is_some_and(|id| id.eq_ignore_ascii_case(&vendor))
    };
    Ok(found.into_iter().filter(is_same_vendor).collect())
}

fn string_attribute(activate: &Com<IMFActivate>, key: &GUID) -> Option<String> {
    let library = MediaFoundation::get().ok()?;
    let (mut string, mut length) = (ptr::null_mut(), 0);
    // SAFETY: the string and its length are written to local variables, which take it over.
    unsafe {
        let result = com!(activate, GetAllocatedString(key, &mut string, &mut length));
        if result < 0 || string.is_null() {
            return None;
        }
        let value = String::from_utf16_lossy(std::slice::from_raw_parts(string, length as usize));
        (library.CoTaskMemFree)(string.cast());
        Some(value)
    }
}

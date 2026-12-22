//! H.264 encoding with OpenH264.

use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use openh264_sys2::source::APILoader;
use openh264_sys2::{
    API, CAMERA_VIDEO_REAL_TIME, CM_BT709, CONSTANT_ID, CP_BT709, ENCODER_OPTION,
    ENCODER_OPTION_BITRATE, ENCODER_OPTION_TRACE_LEVEL, ISVCEncoder, LOW_COMPLEXITY, PRO_HIGH,
    RC_BITRATE_MODE, SBitrateInfo, SEncParamExt, SFrameBSInfo, SLayerBSInfo, SM_FIXEDSLCNUM_SLICE,
    SM_SINGLE_SLICE, SPATIAL_LAYER_ALL, SSourcePicture, TRC_BT709, VF_UNDEF, WELS_LOG_QUIET,
    videoFormatI420, videoFrameTypeIDR,
};

use super::ENCODER;
use crate::codec::{Codec, EncodedPacket, VideoEncoder};
use crate::common::{EncoderConfig, StageTimes};
use crate::error::{Error, Result};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};
use crate::scaler::{CpuScaler, VideoScaler};

/// A software encoder for 8-bit 4:2:0 BT.709 video with an average bitrate.
///
/// Every frame only refers to the previous one, and is encoded before the next one is accepted. The
/// width and height of the video can be at most 3840 and 2160 pixels, or the other way around.
///
/// Encoding uses several threads and slices for larger pictures.
pub struct Encoder {
    config: EncoderConfig,
    scaler: CpuScaler,
    /// Not present after an error.
    session: Option<Session>,
    /// Number of frames since the last keyframe, or `None` if a keyframe is needed.
    position: Option<u32>,
    times: StageTimes,
}

impl Encoder {
    /// Creates an encoder.
    pub fn new(config: EncoderConfig) -> Result<Self> {
        Ok(Self {
            config,
            scaler: CpuScaler::default(),
            session: Some(Session::new(&config)?),
            position: None,
            times: StageTimes::default(),
        })
    }

    /// Returns the current settings.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Returns how long the steps of encoding the last frame took.
    #[must_use]
    pub fn last_stage_times(&self) -> StageTimes {
        self.times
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
        self.session = Some(Session::new(&config)?);
        self.config = config;
        self.position = None;
        Ok(())
    }

    fn encode(&mut self, frame: &CpuFrameRef<'_>, pts_us: u64) -> Result<EncodedPacket> {
        let session = match &mut self.session {
            Some(session) => session,
            none => none.insert(Session::new(&self.config)?),
        };
        let index = self.config.next_index(self.position);
        let start = Instant::now();
        self.scaler.scale(frame, &mut session.source.as_mut())?;
        let converted = Instant::now();
        let result = session.encode(&self.config, index == 0, pts_us);
        self.times = StageTimes {
            convert: converted - start,
            encode: converted.elapsed(),
            ..StageTimes::default()
        };
        match result {
            Ok(data) => {
                self.position = Some(index);
                Ok(EncodedPacket {
                    data,
                    pts_us,
                    is_keyframe: index == 0,
                })
            }
            Err(error) => {
                // The state of the encoder is unknown now.
                self.session = None;
                self.position = None;
                Err(error)
            }
        }
    }
}

/// An OpenH264 encoder for pictures of one size.
struct Session {
    encoder: *mut ISVCEncoder,
    /// Whether `InitializeExt` was successful.
    is_initialized: bool,
    /// The bitrate that the encoder knows.
    bitrate: u32,
    /// The picture to encode.
    source: CpuFrame,
}

// SAFETY: OpenH264 has no thread-local state, and the encoder is only used through `&mut self`.
unsafe impl Send for Session {}

impl Session {
    fn new(config: &EncoderConfig) -> Result<Self> {
        if config.codec != Codec::H264 {
            return Err(Error::NotAvailable(
                "there is no software encoder for this codec",
            ));
        }
        config.check()?;
        let EncoderConfig { width, height, .. } = *config;
        ENCODER.check_size(width, height)?;
        if width < 16 || height < 16 {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "smaller than a macroblock",
            });
        }
        let source = CpuFrame::new(width, height, PixelFormat::Yuv420p)?;

        let mut encoder = ptr::null_mut();
        // SAFETY: `encoder` is valid for writing.
        let result = unsafe { APILoader::new().WelsCreateSVCEncoder(&mut encoder) };
        if result != 0 || encoder.is_null() {
            return Err(Error::NotAvailable("OpenH264 cannot create an encoder"));
        }
        let mut session = Self {
            encoder,
            is_initialized: false,
            bitrate: config.bitrate,
            source,
        };
        // SAFETY: the option is a 32-bit integer.
        unsafe { session.set_option(ENCODER_OPTION_TRACE_LEVEL, &mut { WELS_LOG_QUIET })? };
        let parameters = session.parameters(config)?;
        // SAFETY: the encoder and the parameters are valid.
        unsafe {
            let initialize = (**encoder).InitializeExt.ok_or(MISSING)?;
            check("InitializeExt", initialize(encoder, &parameters))?;
        }
        session.is_initialized = true;
        Ok(session)
    }

    fn parameters(&self, config: &EncoderConfig) -> Result<SEncParamExt> {
        let mut parameters = SEncParamExt::default();
        // SAFETY: the encoder is valid, and `parameters` is valid for writing.
        unsafe {
            let defaults = (**self.encoder).GetDefaultParams.ok_or(MISSING)?;
            check("GetDefaultParams", defaults(self.encoder, &mut parameters))?;
        }
        let (width, height) = (config.width as i32, config.height as i32);
        let threads = thread_count(config.width, config.height);
        let bitrate = effective_bitrate(config);
        let frame_rate = config.frame_rate.min(MAX_FRAME_RATE) as f32;

        parameters.iUsageType = CAMERA_VIDEO_REAL_TIME;
        parameters.iPicWidth = width;
        parameters.iPicHeight = height;
        parameters.fMaxFrameRate = frame_rate;
        parameters.iTargetBitrate = bitrate;
        parameters.iRCMode = RC_BITRATE_MODE;
        // Without a minimum, the maximum is only 42, which exceeds the bitrate for noisy pictures.
        parameters.iMinQp = 12;
        parameters.iMaxQp = 51;
        // Every frame has to result in a packet.
        parameters.bEnableFrameSkip = false;
        parameters.iComplexityMode = LOW_COMPLEXITY;
        parameters.iEntropyCodingModeFlag = 1;
        parameters.iNumRefFrame = 1;
        parameters.iMultipleThreadIdc = threads as u16;
        // Keyframes are only encoded on request.
        parameters.uiIntraPeriod = 0;
        parameters.bEnableSceneChangeDetect = false;
        parameters.eSpsPpsIdStrategy = CONSTANT_ID;

        let layer = &mut parameters.sSpatialLayers[0];
        layer.iVideoWidth = width;
        layer.iVideoHeight = height;
        layer.fFrameRate = frame_rate;
        layer.iSpatialBitrate = bitrate;
        layer.uiProfileIdc = PRO_HIGH;
        layer.sSliceArgument.uiSliceMode = if threads > 1 {
            SM_FIXEDSLCNUM_SLICE
        } else {
            SM_SINGLE_SLICE
        };
        layer.sSliceArgument.uiSliceNum = threads;
        layer.bVideoSignalTypePresent = true;
        layer.uiVideoFormat = VF_UNDEF as u8;
        layer.bFullRange = false;
        layer.bColorDescriptionPresent = true;
        layer.uiColorPrimaries = CP_BT709 as u8;
        layer.uiTransferCharacteristics = TRC_BT709 as u8;
        layer.uiColorMatrix = CM_BT709 as u8;
        Ok(parameters)
    }

    /// Changes a setting.
    ///
    /// # Safety
    ///
    /// `T` must be the type of the option.
    unsafe fn set_option<T>(&mut self, option: ENCODER_OPTION, value: &mut T) -> Result<()> {
        let value = ptr::from_mut(value).cast::<c_void>();
        // SAFETY: the encoder is valid, and the caller guarantees that the value is too.
        let result = unsafe {
            let set_option = (**self.encoder).SetOption.ok_or(MISSING)?;
            set_option(self.encoder, option, value)
        };
        check("SetOption", result)
    }

    /// Encodes the picture in `source`.
    fn encode(
        &mut self,
        config: &EncoderConfig,
        is_keyframe: bool,
        pts_us: u64,
    ) -> Result<Vec<u8>> {
        if self.bitrate != config.bitrate {
            let mut info = SBitrateInfo {
                iLayer: SPATIAL_LAYER_ALL,
                iBitrate: effective_bitrate(config),
            };
            // SAFETY: this is the type of the option.
            unsafe { self.set_option(ENCODER_OPTION_BITRATE, &mut info)? };
            self.bitrate = config.bitrate;
        }
        if is_keyframe {
            // SAFETY: the encoder is initialized.
            unsafe {
                let force = (**self.encoder).ForceIntraFrame.ok_or(MISSING)?;
                check("ForceIntraFrame", force(self.encoder, true))?;
            }
        }

        let source = &self.source;
        let plane = |p: usize| source.plane(p).as_ptr().cast_mut();
        let stride = |p: usize| source.stride(p) as i32;
        let picture = SSourcePicture {
            iColorFormat: videoFormatI420,
            iStride: [stride(0), stride(1), stride(2), 0],
            pData: [plane(0), plane(1), plane(2), ptr::null_mut()],
            iPicWidth: source.width() as i32,
            iPicHeight: source.height() as i32,
            uiTimeStamp: (pts_us / 1000) as i64,
            ..Default::default()
        };
        let mut info = SFrameBSInfo::default();
        // SAFETY: the encoder is initialized. The planes have the size of the picture, and the
        // encoder only reads them.
        unsafe {
            let encode = (**self.encoder).EncodeFrame.ok_or(MISSING)?;
            check("EncodeFrame", encode(self.encoder, &picture, &mut info))?;
        }
        let layers = info.sLayerInfo.iter().take(info.iLayerNum.max(0) as usize);
        let mut data = Vec::with_capacity(info.iFrameSizeInBytes.max(0) as usize);
        for layer in layers {
            // SAFETY: the encoder filled the first `iLayerNum` layers, and nothing has changed them
            // since then.
            data.extend(unsafe { layer_data(layer) });
        }
        if data.is_empty() || is_keyframe != (info.eFrameType == videoFrameTypeIDR) {
            return Err(Error::Driver {
                function: "EncodeFrame",
                message: "not the requested kind of frame",
            });
        }
        Ok(data)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the encoder is valid, and is not used anymore.
        unsafe {
            if self.is_initialized
                && let Some(uninitialize) = (**self.encoder).Uninitialize
            {
                uninitialize(self.encoder);
            }
            APILoader::new().WelsDestroySVCEncoder(self.encoder);
        }
    }
}

/// Returns the NAL units of a layer.
///
/// # Safety
///
/// The encoder must have filled the layer, and must not be used while the result exists.
unsafe fn layer_data(layer: &SLayerBSInfo) -> &[u8] {
    let count = layer.iNalCount.max(0) as usize;
    if count == 0 || layer.pBsBuf.is_null() || layer.pNalLengthInByte.is_null() {
        return &[];
    }
    // SAFETY: there is a length for each NAL unit, and the units are stored one after another.
    unsafe {
        let lengths = std::slice::from_raw_parts(layer.pNalLengthInByte, count);
        let len = lengths.iter().map(|&len| len.max(0) as usize).sum();
        std::slice::from_raw_parts(layer.pBsBuf, len)
    }
}

/// OpenH264 encodes videos with more frames per second as if they had this many.
const MAX_FRAME_RATE: u32 = 60;

/// Returns the bitrate to set, so that the real one is correct.
fn effective_bitrate(config: &EncoderConfig) -> i32 {
    let EncoderConfig {
        bitrate,
        frame_rate,
        ..
    } = *config;
    let known_rate = frame_rate.min(MAX_FRAME_RATE);
    let bitrate = u64::from(bitrate) * u64::from(known_rate) / u64::from(frame_rate);
    // There has to be at least one bit per frame.
    bitrate.clamp(known_rate.into(), i32::MAX as u64) as i32
}

/// Returns how many threads encode a picture. Each one encodes a slice, which costs some quality.
fn thread_count(width: u32, height: u32) -> u32 {
    let wanted = match width * height {
        // 640x360
        ..=230_400 => 1,
        // 1280x720
        230_401..=921_600 => 2,
        _ => 4,
    };
    let available = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    wanted.min(available)
}

/// The library always has all functions.
const MISSING: Error = Error::NotAvailable("a function of OpenH264 is missing");

fn check(function: &'static str, result: i32) -> Result<()> {
    if result == 0 {
        return Ok(());
    }
    Err(Error::Driver {
        function,
        message: "OpenH264 reported an error",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitrate_is_adjusted_to_supported_frame_rates() {
        let bitrate = |bitrate, frame_rate| {
            effective_bitrate(&EncoderConfig {
                codec: Codec::H264,
                width: 320,
                height: 180,
                frame_rate,
                bitrate,
                keyframe_interval: None,
            })
        };
        assert_eq!(bitrate(1_000_000, 30), 1_000_000);
        assert_eq!(bitrate(1_000_000, 60), 1_000_000);
        assert_eq!(bitrate(1_200_000, 144), 500_000);
        assert_eq!(bitrate(1, 144), 60);
        assert_eq!(bitrate(u32::MAX, 30), i32::MAX);
    }
}

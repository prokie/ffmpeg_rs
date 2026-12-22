//! H.264 decoding with OpenH264, which only decodes the samples. Everything else works like in the
//! hardware decoders: our parser and picture buffer find missing pictures, and put the pictures in
//! output order.

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use openh264_sys2::source::APILoader;
use openh264_sys2::{
    API, DECODER_OPTION_TRACE_LEVEL, ERROR_CON_DISABLE, ISVCDecoder, SBufferInfo, SDecodingParam,
    SVideoProperty, VIDEO_BITSTREAM_AVC, WELS_LOG_QUIET, dsErrorFree,
};

use super::DECODER;
use crate::bitstream::h264::{Dpb, Parser, Pps, ResolvedScalingLists, Slice, Sps, Unit};
use crate::bitstream::{SliceKind, nal_units};
use crate::codec::DecodedFrame;
use crate::common::check_h264;
use crate::error::{Error, Result};
use crate::scaler::CpuScaler;
use crate::software::{CodecDecoder, Picture};

/// A picture that is taken when it is output. The picture buffer keeps it longer as reference, but
/// OpenH264 has its own copy for that.
type SharedFrame = Arc<Mutex<Option<DecodedFrame>>>;

pub(in crate::software) struct Decoder {
    parser: Parser,
    dpb: Dpb<SharedFrame>,
    /// Not present after an error.
    library: Option<Library>,
    scaler: CpuScaler,
}

impl Decoder {
    pub(in crate::software) fn new(low_delay: bool) -> Self {
        Self {
            parser: Parser::new(),
            dpb: Dpb::new(low_delay),
            library: None,
            scaler: CpuScaler::default(),
        }
    }

    /// Prepares decoding the picture that starts with `slice`.
    fn begin_picture(&mut self, slice: &Slice, output: &mut Vec<SharedFrame>) -> Result<()> {
        let sps = &*slice.sps;
        check_h264(sps)?;
        if slice.header.first_mb_in_slice != 0 {
            // The start of the picture was lost.
            return Err(Error::MissingReference);
        }
        let (width, height) = sps.coded_size();
        DECODER.check_size(width, height)?;
        self.dpb.begin_picture(slice, output)?;
        if slice.header.idr_pic_flag {
            // Nothing refers to older pictures, so a new decoder can take over.
            self.library.take_if(|library| library.is_outdated(slice));
        }
        Ok(())
    }

    fn add_slice(&mut self, slice: &Slice, nal: &[u8]) -> Result<()> {
        if slice.header.kind() == SliceKind::B {
            // OpenH264 2.7 decodes them without an error, but the results are wrong if they use
            // temporal direct prediction, or the deblocking filter together with 8x8 transforms.
            return Err(Error::Unsupported("H.264 B-frames in the software decoder"));
        }
        // OpenH264 may not notice that pictures are missing.
        self.dpb.ref_pic_lists(slice)?;
        let library = match &mut self.library {
            Some(library) => library,
            none => none.insert(Library::new()?),
        };
        library.add_slice(slice, nal)
    }

    fn end_picture(
        &mut self,
        slice: &Slice,
        pts_us: u64,
        output: &mut Vec<SharedFrame>,
    ) -> Result<()> {
        let library = self.library.as_mut().ok_or(Error::MissingReference)?;
        let picture = library.decode()?;
        if picture.size != slice.sps.display_size() {
            return Err(Error::Driver {
                function: "DecodeFrameNoDelay",
                message: "the picture has the wrong size",
            });
        }
        let decoded = DecodedFrame {
            // SAFETY: the planes have the size of the picture. The decoder is not used until the
            // picture is copied.
            frame: unsafe { picture.to_nv12(&mut self.scaler)? },
            pts_us,
        };
        let decoded = Arc::new(Mutex::new(Some(decoded)));
        self.dpb.end_picture(decoded, output)
    }

    fn decode_packet(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<SharedFrame>,
    ) -> Result<()> {
        // The last slice of the picture that is not complete yet.
        let mut current: Option<Box<Slice>> = None;
        for nal in nal_units(packet) {
            let Unit::Slice(slice) = self.parser.parse(nal)? else {
                continue;
            };
            if slice.header.redundant_pic_cnt > 0 {
                continue;
            }
            match current.take() {
                Some(previous) if !slice.header.starts_new_picture(&previous.header) => {}
                previous => {
                    if let Some(previous) = previous {
                        self.end_picture(&previous, pts_us, output)?;
                    }
                    self.begin_picture(&slice, output)?;
                }
            }
            self.add_slice(&slice, nal)?;
            current = Some(slice);
        }
        match current {
            Some(slice) => self.end_picture(&slice, pts_us, output),
            None => Ok(()),
        }
    }
}

impl CodecDecoder for Decoder {
    fn decode(&mut self, packet: &[u8], pts_us: u64, output: &mut Vec<DecodedFrame>) -> Result<()> {
        let mut frames = Vec::new();
        let result = self.decode_packet(packet, pts_us, &mut frames);
        take_frames(frames, output);
        result
    }

    fn flush(&mut self, output: &mut Vec<DecodedFrame>) {
        let mut frames = Vec::new();
        self.dpb.flush(&mut frames);
        take_frames(frames, output);
        self.library = None;
    }
}

fn take_frames(frames: Vec<SharedFrame>, output: &mut Vec<DecodedFrame>) {
    let take = |frame: SharedFrame| frame.lock().unwrap_or_else(PoisonError::into_inner).take();
    output.extend(frames.into_iter().filter_map(take));
}

/// An OpenH264 decoder.
struct Library {
    decoder: *mut ISVCDecoder,
    /// Whether `Initialize` was successful.
    is_initialized: bool,
    /// The parameter sets that the decoder knows. The PPSs all belong to this SPS.
    sps: Option<Arc<Sps>>,
    pps: Vec<Arc<Pps>>,
    /// The slices of the current picture, and the parameter sets that they need.
    data: Vec<u8>,
}

// SAFETY: OpenH264 has no thread-local state, and the decoder is only used through `&mut self`.
unsafe impl Send for Library {}

impl Library {
    fn new() -> Result<Self> {
        let mut decoder = ptr::null_mut();
        // SAFETY: `decoder` is valid for writing.
        let result = unsafe { APILoader::new().WelsCreateDecoder(&mut decoder) };
        if result != 0 || decoder.is_null() {
            return Err(Error::NotAvailable("OpenH264 cannot create a decoder"));
        }
        let mut library = Self {
            decoder,
            is_initialized: false,
            sps: None,
            pps: Vec::new(),
            data: Vec::new(),
        };
        let mut level = WELS_LOG_QUIET;
        let parameters = SDecodingParam {
            eEcActiveIdc: ERROR_CON_DISABLE,
            sVideoProperty: SVideoProperty {
                size: size_of::<SVideoProperty>() as u32,
                eVideoBsType: VIDEO_BITSTREAM_AVC,
            },
            ..Default::default()
        };
        // SAFETY: the decoder is valid, and the option is a 32-bit integer.
        unsafe {
            let set_option = (**library.decoder).SetOption.ok_or(MISSING)?;
            let level = ptr::from_mut(&mut level).cast::<c_void>();
            check(
                "SetOption",
                set_option(decoder, DECODER_OPTION_TRACE_LEVEL, level) as i32,
            )?;
        }
        // SAFETY: the decoder and the parameters are valid.
        unsafe {
            let initialize = (**library.decoder).Initialize.ok_or(MISSING)?;
            check("Initialize", initialize(decoder, &parameters) as i32)?;
        }
        library.is_initialized = true;
        Ok(library)
    }

    /// Returns whether a parameter set of this slice replaces one that the decoder knows. OpenH264
    /// would continue to use the old scaling lists.
    fn is_outdated(&self, slice: &Slice) -> bool {
        self.sps.as_ref().is_some_and(|sps| *sps != slice.sps) || self.replaced_pps(slice).is_some()
    }

    /// Returns the PPS with the same identifier as that of the slice, if it has another content.
    fn replaced_pps(&self, slice: &Slice) -> Option<&Arc<Pps>> {
        let id = slice.pps.pic_parameter_set_id;
        self.pps
            .iter()
            .find(|pps| pps.pic_parameter_set_id == id && **pps != slice.pps)
    }

    /// Adds a slice to the current picture.
    fn add_slice(&mut self, slice: &Slice, nal: &[u8]) -> Result<()> {
        if self.sps.as_ref() != Some(&slice.sps) {
            // OpenH264 delays pictures if the SPS allows another output order, except in the
            // Scalable Baseline profile. Its SPS has the same syntax as that of the High profile,
            // and the decoder supports the same features.
            let sps = Sps {
                profile_idc: 83,
                ..Sps::clone(&slice.sps)
            };
            sps.write(&mut self.data)?;
            self.sps = Some(Arc::clone(&slice.sps));
            self.pps.clear();
        }
        if let Some(replaced) = self.replaced_pps(slice) {
            let lists = |pps: &Pps| ResolvedScalingLists::new(&slice.sps, pps);
            if lists(replaced) != lists(&slice.pps) {
                return Err(Error::Unsupported(
                    "H.264 scaling lists that change between keyframes in the software decoder",
                ));
            }
        }
        if !self.pps.contains(&slice.pps) {
            slice.pps.write(&slice.sps, &mut self.data)?;
            let id = slice.pps.pic_parameter_set_id;
            self.pps.retain(|pps| pps.pic_parameter_set_id != id);
            self.pps.push(Arc::clone(&slice.pps));
        }
        self.data.extend([0, 0, 0, 1]);
        self.data.extend(nal);
        Ok(())
    }

    /// Decodes the current picture. The result is valid until the decoder is used again.
    fn decode(&mut self) -> Result<Picture> {
        let data = std::mem::take(&mut self.data);
        let len = i32::try_from(data.len()).map_err(|_| Error::Unsupported("huge packets"))?;
        let mut planes = [ptr::null_mut(); 3];
        let mut info = SBufferInfo::default();
        // SAFETY: the decoder is initialized, `data` has `len` bytes, and the other pointers are
        // valid for writing.
        let result = unsafe {
            let decode = (**self.decoder).DecodeFrameNoDelay.ok_or(MISSING)?;
            decode(
                self.decoder,
                data.as_ptr(),
                len,
                planes.as_mut_ptr(),
                &mut info,
            )
        };
        // Use the memory again.
        self.data = data;
        self.data.clear();
        if result != dsErrorFree || info.iBufferStatus != 1 || planes.contains(&ptr::null_mut()) {
            return Err(Error::Driver {
                function: "DecodeFrameNoDelay",
                message: "the picture is incomplete or invalid",
            });
        }
        // SAFETY: the union has only one field.
        let buffer = unsafe { info.UsrData.sSystemBuffer };
        Ok(Picture {
            size: (buffer.iWidth as u32, buffer.iHeight as u32),
            planes: planes.map(<*mut u8>::cast_const),
            strides: buffer.iStride.map(|stride| stride as usize),
        })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the decoder is valid, and is not used anymore.
        unsafe {
            if self.is_initialized
                && let Some(uninitialize) = (**self.decoder).Uninitialize
            {
                uninitialize(self.decoder);
            }
            APILoader::new().WelsDestroyDecoder(self.decoder);
        }
    }
}

/// The library always has all functions.
const MISSING: Error = Error::NotAvailable("a function of OpenH264 is missing");

fn check(function: &'static str, result: i32) -> Result<()> {
    if result == 0 {
        return Ok(());
    }
    Err(Error::Driver {
        function,
        message: "OpenH264 rejected the settings",
    })
}

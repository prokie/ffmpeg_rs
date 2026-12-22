//! HEVC decoding.

use std::ptr;
use std::sync::Arc;

use super::{CodecDecoder, CodecInfo, DecodedImage, Job, Session, Source, StoredPicture, pointers};
use crate::bitstream::hevc::{Dpb, Parser, Pps, Slice, Sps, Unit};
use crate::bitstream::nal_units;
use crate::common::check_hevc;
use crate::error::{Error, Result};
use crate::vulkan::ffi::*;
use crate::vulkan::hevc::with_parameter_sets;
use crate::vulkan::image::ImageFrame;
use crate::vulkan::memory::Object;
use crate::vulkan::session::VideoSession;

/// Marks unused entries of reference picture sets.
const NO_REFERENCE: u8 = 0xff;

type ParameterSets = (Arc<Sps>, Arc<Pps>);

pub(super) struct Decoder {
    source: Source,
    parser: Parser,
    dpb: Dpb<StoredPicture>,
    session: Option<Session<ParameterSets>>,
}

/// A picture whose slices are being collected.
struct Picture<'a> {
    job: Job<'a>,
    /// The first slice.
    slice: Box<Slice>,
    info: StdVideoDecodeH265PictureInfo,
    references: Vec<StdVideoDecodeH265ReferenceInfo>,
}

impl Decoder {
    pub(super) fn new(source: Source, low_delay: bool) -> Self {
        Self {
            source,
            parser: Parser::new(),
            dpb: Dpb::new(low_delay),
            session: None,
        }
    }

    /// Returns `None` if the picture has to be skipped.
    fn begin_picture<'a>(
        &mut self,
        slice: &Slice,
        output: &mut Vec<StoredPicture>,
    ) -> Result<Option<Picture<'a>>> {
        check_hevc(&slice.sps, &slice.pps)?;
        let Some(poc) = self.dpb.begin_picture(slice, output)? else {
            return Ok(None);
        };
        let size = slice.sps.coded_size();
        let session = Session::prepare(&mut self.session, &self.source, size)?;
        let references = self.dpb.references();
        let job = session.begin_picture(references.map(|reference| reference.picture.clone()))?;

        let mut info = picture_info(slice, poc);
        let sets = self.dpb.reference_sets();
        let targets = [
            &mut info.RefPicSetStCurrBefore,
            &mut info.RefPicSetStCurrAfter,
            &mut info.RefPicSetLtCurr,
        ];
        for (target, set) in targets.into_iter().zip(sets) {
            if set.len() > target.len() {
                return Err(Error::Unsupported("more than 8 HEVC references"));
            }
            target.fill(NO_REFERENCE);
            for (target, reference) in target.iter_mut().zip(set) {
                *target = reference.picture.slot as u8;
            }
        }
        let references = self.dpb.references();
        Ok(Some(Picture {
            job,
            slice: Box::new(slice.clone()),
            info,
            references: references
                .map(|reference| reference_info(reference.poc, reference.is_long_term))
                .collect(),
        }))
    }

    fn end_picture(
        &mut self,
        picture: &Picture<'_>,
        pts_us: u64,
        output: &mut Vec<StoredPicture>,
    ) -> Result<()> {
        let session = self.session.as_mut().ok_or(Error::MissingReference)?;
        let (job, slice) = (&picture.job, &*picture.slice);
        let sets = (Arc::clone(&slice.sps), Arc::clone(&slice.pps));
        let parameters = session.parameters(sets, create_parameters)?;

        let (offsets, _) = job.slice_offsets()?;
        let info = VkVideoDecodeH265PictureInfoKHR {
            pStdPictureInfo: &picture.info,
            sliceSegmentCount: offsets.len() as u32,
            pSliceSegmentOffsets: offsets.as_ptr(),
            ..Default::default()
        };
        let slot = |info| VkVideoDecodeH265DpbSlotInfoKHR {
            pStdReferenceInfo: info,
            ..Default::default()
        };
        let setup_info = reference_info(picture.info.PicOrderCntVal, false);
        let setup = slot(&setup_info);
        let references: Vec<_> = picture.references.iter().map(|info| slot(info)).collect();
        let info = CodecInfo {
            parameters: &parameters,
            picture: ptr::from_ref(&info).cast(),
            setup: ptr::from_ref(&setup).cast(),
            references: pointers(&references),
        };
        // SAFETY: the structures for HEVC decoders are used, and all of them still exist.
        unsafe { session.decode(job, &info) }?;

        let crop = slice.sps.crop_in_pixels();
        let decoded = DecodedImage {
            frame: ImageFrame::new(Arc::clone(&job.target), slice.sps.coded_size(), crop),
            pts_us,
        };
        let slot = job.slot;
        self.dpb
            .end_picture(StoredPicture { decoded, slot }, output)
    }
}

impl CodecDecoder for Decoder {
    fn decode(
        &mut self,
        packet: &[u8],
        pts_us: u64,
        output: &mut Vec<StoredPicture>,
    ) -> Result<()> {
        let mut current: Option<Picture<'_>> = None;
        let mut is_skipping = false;
        for nal in nal_units(packet) {
            let Unit::Slice(slice) = self.parser.parse(nal)? else {
                continue;
            };
            if slice.header.first_slice_segment_in_pic_flag {
                if let Some(previous) = current.take() {
                    self.end_picture(&previous, pts_us, output)?;
                }
                current = self.begin_picture(&slice, output)?;
                is_skipping = current.is_none();
            }
            match &mut current {
                Some(picture) => {
                    if picture.slice.pps != slice.pps {
                        return Err(Error::Unsupported("HEVC pictures with several PPSs"));
                    }
                    // Returns an error for invalid lists, which must not get to the GPU.
                    self.dpb.ref_pic_lists(&slice)?;
                    picture.job.slices.push(nal);
                }
                None if is_skipping => {}
                // The start of the picture was lost.
                None => return Err(Error::MissingReference),
            }
        }
        match current {
            Some(picture) => self.end_picture(&picture, pts_us, output),
            None => Ok(()),
        }
    }

    fn flush(&mut self, output: &mut Vec<StoredPicture>) {
        self.dpb.flush(output);
    }
}

fn create_parameters((sps, pps): &ParameterSets, session: &VideoSession) -> Result<Object> {
    with_parameter_sets(sps, pps, |sets| {
        let sets = VkVideoDecodeH265SessionParametersAddInfoKHR {
            stdVPSCount: 1,
            pStdVPSs: sets.vps,
            stdSPSCount: 1,
            pStdSPSs: sets.sps,
            stdPPSCount: 1,
            pStdPPSs: sets.pps,
            ..Default::default()
        };
        let info = VkVideoDecodeH265SessionParametersCreateInfoKHR {
            maxStdVPSCount: 1,
            maxStdSPSCount: 1,
            maxStdPPSCount: 1,
            pParametersAddInfo: &sets,
            ..Default::default()
        };
        // SAFETY: the session decodes HEVC, and all pointers are valid.
        unsafe { session.create_parameters(ptr::from_ref(&info).cast()) }
    })
}

/// Returns the information about a picture except its references.
fn picture_info(slice: &Slice, poc: i32) -> StdVideoDecodeH265PictureInfo {
    let (header, sps, pps) = (&slice.header, &*slice.sps, &*slice.pps);
    let is_in_sps = header.short_term_ref_pic_set_idx.is_some();
    let prediction = header.short_term_ref_pic_set.prediction.as_ref();
    let prediction = prediction.filter(|_| !is_in_sps);
    StdVideoDecodeH265PictureInfo {
        flags: StdVideoDecodeH265PictureInfoFlags {
            IrapPicFlag: header.nal_type.is_irap().into(),
            IdrPicFlag: header.nal_type.is_idr().into(),
            // Every picture can be a reference until a later one says otherwise.
            IsReference: 1,
            short_term_ref_pic_set_sps_flag: is_in_sps.into(),
        }
        .pack(),
        sps_video_parameter_set_id: sps.sps_video_parameter_set_id,
        pps_seq_parameter_set_id: pps.pps_seq_parameter_set_id,
        pps_pic_parameter_set_id: pps.pps_pic_parameter_set_id,
        // The size of the set that the one in the slice header is derived from.
        NumDeltaPocsOfRefRpsIdx: prediction.map_or(0, |p| p.flags.len().saturating_sub(1) as u8),
        PicOrderCntVal: poc,
        NumBitsForSTRefPicSetInSlice: slice.short_term_ref_pic_set_bits as u16,
        ..Default::default()
    }
}

fn reference_info(poc: i32, is_long_term: bool) -> StdVideoDecodeH265ReferenceInfo {
    StdVideoDecodeH265ReferenceInfo {
        flags: StdVideoDecodeH265ReferenceInfoFlags {
            used_for_long_term_reference: is_long_term.into(),
            unused_for_reference: 0,
        }
        .pack(),
        PicOrderCntVal: poc,
    }
}

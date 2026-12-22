//! H.264 decoding.

use std::ptr;
use std::sync::Arc;

use super::{CodecDecoder, CodecInfo, DecodedImage, Job, Session, Source, StoredPicture, pointers};
use crate::bitstream::h264::{
    Dpb, Parser, PicOrderCnt, Pps, ReferenceKind, Slice, SliceHeader, Sps, Unit,
};
use crate::bitstream::{SliceKind, nal_units};
use crate::common::check_h264;
use crate::error::{Error, Result};
use crate::vulkan::ffi::*;
use crate::vulkan::h264::with_parameter_sets;
use crate::vulkan::image::ImageFrame;
use crate::vulkan::memory::Object;
use crate::vulkan::session::VideoSession;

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
    /// The last slice.
    slice: Box<Slice>,
    poc: PicOrderCnt,
    references: Vec<StdVideoDecodeH264ReferenceInfo>,
    is_intra: bool,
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

    fn begin_picture<'a>(
        &mut self,
        slice: Box<Slice>,
        output: &mut Vec<StoredPicture>,
    ) -> Result<Picture<'a>> {
        check_h264(&slice.sps)?;
        if slice.header.first_mb_in_slice != 0 {
            // The start of the picture was lost.
            return Err(Error::MissingReference);
        }
        let poc = self.dpb.begin_picture(&slice, output)?;
        if self.dpb.has_inferred_references() {
            // Reference lists are created by the GPU, which doesn't know about these pictures.
            return Err(Error::Unsupported("H.264 with gaps in frame_num"));
        }
        let size = slice.sps.coded_size();
        let session = Session::prepare(&mut self.session, &self.source, size)?;
        let references = self.dpb.references();
        let job = session.begin_picture(references.map(|reference| reference.picture.clone()))?;
        let references = self.dpb.references();
        Ok(Picture {
            job,
            slice,
            poc,
            references: references
                .map(|reference| reference_info(reference.kind, reference.frame_num, reference.poc))
                .collect(),
            is_intra: true,
        })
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
        let std_info = picture_info(slice, picture.poc, picture.is_intra);
        let info = VkVideoDecodeH264PictureInfoKHR {
            pStdPictureInfo: &std_info,
            sliceCount: offsets.len() as u32,
            pSliceOffsets: offsets.as_ptr(),
            ..Default::default()
        };
        let slot = |info| VkVideoDecodeH264DpbSlotInfoKHR {
            pStdReferenceInfo: info,
            ..Default::default()
        };
        let frame_num = slice.header.frame_num;
        let setup_info = reference_info(ReferenceKind::ShortTerm, frame_num, picture.poc);
        let setup = slot(&setup_info);
        let references: Vec<_> = picture.references.iter().map(|info| slot(info)).collect();
        let info = CodecInfo {
            parameters: &parameters,
            picture: ptr::from_ref(&info).cast(),
            setup: ptr::from_ref(&setup).cast(),
            references: pointers(&references),
        };
        // SAFETY: the structures for H.264 decoders are used, and all of them still exist.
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
        for nal in nal_units(packet) {
            let Unit::Slice(slice) = self.parser.parse(nal)? else {
                continue;
            };
            if slice.header.redundant_pic_cnt > 0 {
                continue;
            }
            let is_intra = slice.header.kind() == SliceKind::I;
            let is_same_picture =
                |picture: &Picture<'_>| !slice.header.starts_new_picture(&picture.slice.header);
            let mut picture = match current.take() {
                Some(mut picture) if is_same_picture(&picture) => {
                    if picture.slice.pps != slice.pps {
                        return Err(Error::Unsupported("H.264 pictures with several PPSs"));
                    }
                    picture.slice = slice;
                    picture
                }
                previous => {
                    if let Some(previous) = previous {
                        self.end_picture(&previous, pts_us, output)?;
                    }
                    self.begin_picture(slice, output)?
                }
            };
            // Returns an error for invalid lists, which must not get to the GPU.
            self.dpb.ref_pic_lists(&picture.slice)?;
            picture.job.slices.push(nal);
            picture.is_intra &= is_intra;
            current = Some(picture);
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
    with_parameter_sets(sps, pps, |sps, pps| {
        let sets = VkVideoDecodeH264SessionParametersAddInfoKHR {
            stdSPSCount: 1,
            pStdSPSs: sps,
            stdPPSCount: 1,
            pStdPPSs: pps,
            ..Default::default()
        };
        let info = VkVideoDecodeH264SessionParametersCreateInfoKHR {
            maxStdSPSCount: 1,
            maxStdPPSCount: 1,
            pParametersAddInfo: &sets,
            ..Default::default()
        };
        // SAFETY: the session decodes H.264, and all pointers are valid.
        unsafe { session.create_parameters(ptr::from_ref(&info).cast()) }
    })
}

fn picture_info(slice: &Slice, poc: PicOrderCnt, is_intra: bool) -> StdVideoDecodeH264PictureInfo {
    let header: &SliceHeader = &slice.header;
    StdVideoDecodeH264PictureInfo {
        flags: StdVideoDecodeH264PictureInfoFlags {
            is_intra: is_intra.into(),
            IdrPicFlag: header.idr_pic_flag.into(),
            is_reference: (header.nal_ref_idc != 0).into(),
            // Only for interlaced video.
            field_pic_flag: 0,
            bottom_field_flag: 0,
            complementary_field_pair: 0,
        }
        .pack(),
        seq_parameter_set_id: slice.sps.seq_parameter_set_id,
        pic_parameter_set_id: slice.pps.pic_parameter_set_id,
        frame_num: header.frame_num,
        idr_pic_id: header.idr_pic_id,
        PicOrderCnt: [poc.top, poc.bottom],
        ..Default::default()
    }
}

fn reference_info(
    kind: ReferenceKind,
    frame_num: u16,
    poc: PicOrderCnt,
) -> StdVideoDecodeH264ReferenceInfo {
    // Long-term references are identified by their index instead of `frame_num`.
    let long_term_idx = match kind {
        ReferenceKind::ShortTerm => None,
        ReferenceKind::LongTerm(idx) => Some(idx),
    };
    StdVideoDecodeH264ReferenceInfo {
        flags: StdVideoDecodeH264ReferenceInfoFlags {
            used_for_long_term_reference: long_term_idx.is_some().into(),
            ..Default::default()
        }
        .pack(),
        FrameNum: long_term_idx.map_or(frame_num, u16::from),
        PicOrderCnt: [poc.top, poc.bottom],
        ..Default::default()
    }
}

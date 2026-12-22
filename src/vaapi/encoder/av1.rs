//! AV1 encoder.

use std::sync::Arc;

use super::{CodecEncoder, EncoderConfig, Hardware, Job, Picture};
use crate::bitstream::av1::{
    Dpb, Frame, FrameHeader, FrameSize, FrameType, PRIMARY_REF_NONE, PackedFrameHeader,
    QuantizationParams, SequenceHeader, TileInfo,
};
use crate::bitstream::levels;
use crate::error::{Error, Result};
use crate::vaapi::ffi::*;

/// An empty temporal delimiter OBU, which has to be at the start of every packet.
const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0];

pub(super) struct Encoder {
    sequence: Arc<SequenceHeader>,
    size: FrameSize,
    tile_size_bytes_minus_1: u8,
    tx_mode_select: bool,
    /// The headers that the next header can refer to.
    references: Dpb<Arc<Frame>>,
}

impl Encoder {
    pub(super) fn new(hardware: &Hardware<'_>, config: &EncoderConfig) -> Result<Self> {
        // The attribute has two bits for each coding tool, which are 0 if the tool is unsupported,
        // 1 if it is optional, and 2 if it is required.
        let tools = hardware.attribute(VAConfigAttribEncAV1).unwrap_or(0);
        if tools & 0xaaaa_aaaa != 0 {
            return Err(Error::NotAvailable("the GPU requires unknown AV1 tools"));
        }
        let limits = hardware.attribute(VAConfigAttribEncAV1Ext2).unwrap_or(0);
        let limits = Av1EncFeaturesExt2::unpack(limits);
        let (width, height) = (config.width, config.height);
        let size = FrameSize {
            upscaled_width: width.next_multiple_of(hardware.alignment.0.max(8)),
            frame_width: width.next_multiple_of(hardware.alignment.0.max(8)),
            frame_height: height.next_multiple_of(hardware.alignment.1.max(8)),
            render_width: width,
            render_height: height,
            ..FrameSize::default()
        };
        let size = FrameSize {
            // AV1 has no cropping. Decoders that ignore the intended size show the padding.
            render_and_frame_size_different: (width, height)
                != (size.frame_width, size.frame_height),
            ..size
        };
        let sequence = SequenceHeader::new(0, size.frame_width, size.frame_height)?;
        Ok(Self {
            sequence: Arc::new(sequence),
            size,
            tile_size_bytes_minus_1: limits.tile_size_bytes_minus1 as u8,
            tx_mode_select: limits.tx_mode_support & 4 != 0,
            references: Dpb::new(),
        })
    }

    /// Returns the header of a frame. The encoder changes the quantizer and the filters.
    fn header(&self, index: u32) -> FrameHeader {
        let is_keyframe = index == 0;
        // Frames alternate between two slots.
        let slot = (index % 2) as u8;
        FrameHeader {
            frame_type: if is_keyframe {
                FrameType::Key
            } else {
                FrameType::Inter
            },
            show_frame: true,
            showable_frame: !is_keyframe,
            error_resilient_mode: is_keyframe,
            order_hint: index as u8,
            primary_ref_frame: if is_keyframe { PRIMARY_REF_NONE } else { 0 },
            refresh_frame_flags: if is_keyframe { 0xff } else { 1 << slot },
            ref_frame_idx: [1 - slot; 7],
            size: self.size,
            tile_info: TileInfo {
                tile_size_bytes_minus_1: self.tile_size_bytes_minus_1,
                ..TileInfo::default()
            },
            quantization_params: QuantizationParams {
                base_q_idx: 128,
                ..QuantizationParams::default()
            },
            tx_mode_select: self.tx_mode_select,
            ..FrameHeader::default()
        }
    }

    /// Returns the parameters of a picture. Its header follows `headers_size` bytes of other
    /// headers.
    fn picture_parameters(
        &self,
        packed: &PackedFrameHeader,
        headers_size: usize,
        picture: &Picture,
    ) -> VAEncPictureParameterBufferAV1 {
        let header = &packed.frame.header;
        let positions = &packed.positions;
        let tiles = &header.tile_info;
        let mut reference_frames = [VA_INVALID_ID; 8];
        if let Some(reference) = picture.reference {
            reference_frames[usize::from(header.ref_frame_idx[0])] = reference;
        }
        let sizes_minus_1 = |sizes: &[u16]| {
            let mut sizes = sizes.iter();
            std::array::from_fn(|_| sizes.next().map_or(0, |size| size - 1))
        };
        VAEncPictureParameterBufferAV1 {
            frame_width_minus_1: (header.size.frame_width - 1) as u16,
            frame_height_minus_1: (header.size.frame_height - 1) as u16,
            reconstructed_frame: picture.reconstructed,
            coded_buf: picture.coded,
            reference_frames,
            ref_frame_idx: header.ref_frame_idx,
            primary_ref_frame: header.primary_ref_frame,
            order_hint: header.order_hint,
            refresh_frame_flags: header.refresh_frame_flags,
            // Only the first reference is searched, because all of them are the same.
            ref_frame_ctrl_l0: picture.reference.is_some().into(),
            picture_flags: Av1EncPictureFlags {
                frame_type: header.frame_type as u32,
                error_resilient_mode: header.error_resilient_mode.into(),
                ..Default::default()
            }
            .pack(),
            ref_deltas: header.loop_filter_params.loop_filter_ref_deltas,
            interpolation_filter: header.interpolation_filter,
            base_qindex: header.quantization_params.base_q_idx,
            min_base_qindex: 1,
            max_base_qindex: 255,
            mode_control_flags: Av1EncModeControlFlags {
                tx_mode: if header.tx_mode_select { 2 } else { 1 },
                ..Default::default()
            }
            .pack(),
            tile_cols: tiles.widths_in_sbs.len() as u8,
            tile_rows: tiles.heights_in_sbs.len() as u8,
            width_in_sbs_minus_1: sizes_minus_1(&tiles.widths_in_sbs),
            height_in_sbs_minus_1: sizes_minus_1(&tiles.heights_in_sbs),
            bit_offset_qindex: positions.base_q_idx as u32,
            bit_offset_loopfilter_params: positions.loop_filter_params as u32,
            bit_offset_cdef_params: positions.cdef_params as u32,
            size_in_bits_cdef_params: (positions.cdef_params_end - positions.cdef_params) as u32,
            byte_offset_frame_hdr_obu_size: (headers_size + packed.obu_size_position) as u32,
            // This includes the first trailing bit.
            size_in_bits_frame_hdr_obu: packed.bit_length as u32 + 1,
            tile_group_obu_hdr_info: Av1TileGroupObuHeader {
                obu_has_size_field: 1,
                ..Default::default()
            }
            .pack(),
            ..Default::default()
        }
    }
}

impl CodecEncoder for Encoder {
    fn coded_size(&self) -> (u32, u32) {
        (self.size.frame_width, self.size.frame_height)
    }

    fn add_sequence(&mut self, job: &mut Job<'_>, config: &EncoderConfig) -> Result<()> {
        let (level, tier) = levels::av1(self.coded_size(), config.frame_rate, config.bitrate);
        let sequence = Arc::make_mut(&mut self.sequence);
        sequence.operating_points[0].seq_level_idx = level;
        sequence.operating_points[0].seq_tier = tier;
        let order_hints = sequence.order_hint_info.unwrap_or_default();
        job.add(&VAEncSequenceParameterBufferAV1 {
            seq_profile: sequence.seq_profile,
            seq_level_idx: level,
            seq_tier: tier.into(),
            intra_period: config.keyframe_interval_hint(),
            ip_period: 1,
            bits_per_second: config.bitrate,
            seq_fields: Av1EncSeqFields {
                enable_order_hint: 1,
                enable_cdef: sequence.enable_cdef.into(),
                subsampling_x: 1,
                subsampling_y: 1,
                ..Default::default()
            }
            .pack(),
            order_hint_bits_minus_1: order_hints.order_hint_bits_minus_1,
            ..Default::default()
        })
    }

    fn add_picture(&mut self, job: &mut Job<'_>, picture: &Picture) -> Result<()> {
        let mut sequence_header = Vec::new();
        if picture.reference.is_none() {
            self.sequence.write(&mut sequence_header)?;
        }
        let packed = self
            .header(picture.index)
            .write(&self.sequence, &self.references)?;
        job.add(&self.picture_parameters(&packed, sequence_header.len(), picture))?;
        if !sequence_header.is_empty() {
            let bit_length = sequence_header.len() * 8;
            job.add_header(VAEncPackedHeaderSequence, &sequence_header, bit_length)?;
        }
        let bit_length = packed.data.len() * 8;
        job.add_header(VAEncPackedHeaderPicture, &packed.data, bit_length)?;
        let tile_count = packed.frame.header.tile_info.tile_count();
        job.add(&VAEncTileGroupBufferAV1 {
            tg_start: 0,
            tg_end: (tile_count - 1) as u8,
            ..Default::default()
        })?;

        let mut output = Vec::new();
        self.references
            .begin_picture(&packed.frame.header, &mut output)?;
        self.references.end_picture(packed.frame, &mut output)
    }

    fn finish(&mut self, mut packet: Vec<u8>) -> Result<Vec<u8>> {
        if !packet.starts_with(&TEMPORAL_DELIMITER) {
            packet.splice(..0, TEMPORAL_DELIMITER);
        }
        Ok(packet)
    }
}

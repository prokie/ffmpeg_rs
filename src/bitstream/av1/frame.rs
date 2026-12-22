//! Frame header.

use std::sync::Arc;

use super::obu::{Layer, ObuType, write_obu};
use super::params::{
    CdefParams, DeltaQParams, FilmGrainParams, GlobalMotion, LoopFilterParams,
    LoopRestorationParams, QuantizationParams, SegmentationParams, TileInfo, cdef_params,
    delta_q_lf_params, film_grain_params, global_motion_params, loop_filter_params, lr_params,
    quantization_params, segmentation_params, tile_info,
};
use super::{Dpb, NUM_REF_FRAMES, REFS_PER_FRAME, SequenceHeader};
use crate::bitstream::syntax::{BitReader, BitWriter, Syntax, check};
use crate::error::{Error, Result};

/// Value of [`FrameHeader::primary_ref_frame`] for frames that don't depend on the state of another
/// frame.
pub const PRIMARY_REF_NONE: u8 = 7;

/// Index of the reference called `GOLDEN_FRAME`.
const GOLDEN: usize = 3;

/// `frame_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FrameType {
    /// Intra frame where decoding can start.
    #[default]
    Key,
    /// Frame that is predicted from other frames.
    Inter,
    /// Intra frame that keeps some reference frames.
    IntraOnly,
    /// Inter frame that replaces all reference frames, where decoders can switch between streams of
    /// different size.
    Switch,
}

impl FrameType {
    /// Returns whether frames of this type are coded without reference frames (`FrameIsIntra`).
    #[must_use]
    pub const fn is_intra(self) -> bool {
        matches!(self, Self::Key | Self::IntraOnly)
    }
}

/// A frame header with the sequence header that was active when it was parsed or written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Frame header.
    pub header: FrameHeader,
    /// Active sequence header.
    pub sequence: Arc<SequenceHeader>,
}

/// Request to show a frame that has already been decoded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShowExistingFrame {
    pub frame_to_show_map_idx: u8,
    pub display_frame_id: u16,
}

/// Frame header (`uncompressed_header`).
///
/// Fields that depend on the primary reference frame, such as the global motion, are resolved, so
/// hardware decoders don't need anything else to decode the frame than this and its reference
/// frames.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameHeader {
    /// `temporal_id` from the OBU header.
    pub temporal_id: u8,
    /// `spatial_id` from the OBU header.
    pub spatial_id: u8,
    /// Present if `show_existing_frame` is set. The fields below are copied from the shown frame
    /// then, except for the presentation time and `refresh_frame_flags`.
    pub show_existing_frame: Option<ShowExistingFrame>,
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub frame_presentation_time: u32,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    /// Has no effect on intra frames, which only use integer motion vectors.
    pub force_integer_mv: bool,
    pub current_frame_id: u16,
    pub frame_size_override_flag: bool,
    pub order_hint: u8,
    /// Index into `ref_frame_idx`, or [`PRIMARY_REF_NONE`].
    pub primary_ref_frame: u8,
    /// One entry for each operating point if `buffer_removal_time_present_flag` is set. Entries that
    /// are not transmitted are 0.
    pub buffer_removal_time: Option<Vec<u32>>,
    /// Bit `i` is set if the frame is stored in slot `i`.
    pub refresh_frame_flags: u8,
    /// Expected order hint of each slot, for error-resilient frames.
    pub ref_order_hint: [u8; NUM_REF_FRAMES],
    pub size: FrameSize,
    pub allow_intrabc: bool,
    /// Whether only the first and fourth entry of `ref_frame_idx` are transmitted.
    pub frame_refs_short_signaling: bool,
    /// Slot of each reference frame.
    pub ref_frame_idx: [u8; REFS_PER_FRAME],
    /// `OrderHints`: order hint of each reference frame.
    pub order_hints: [u8; REFS_PER_FRAME],
    pub allow_high_precision_mv: bool,
    /// 0 to 3 for a fixed filter, or 4 if blocks select it.
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub tile_info: TileInfo,
    pub quantization_params: QuantizationParams,
    pub segmentation_params: SegmentationParams,
    /// Present if `delta_q_present` is set.
    pub delta_q_params: Option<DeltaQParams>,
    pub loop_filter_params: LoopFilterParams,
    pub cdef_params: CdefParams,
    pub lr_params: LoopRestorationParams,
    pub tx_mode_select: bool,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    /// `SkipModeFrame`: names of the two references for blocks in skip mode, where 1 is the first
    /// entry of `ref_frame_idx`. `None` if the references don't allow this mode.
    pub skip_mode_frames: Option<[u8; 2]>,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,
    /// Global motion relative to each reference frame.
    pub global_motion_params: [GlobalMotion; REFS_PER_FRAME],
    /// Present if `apply_grain` is set.
    pub film_grain_params: Option<FilmGrainParams>,
}

/// Size of a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameSize {
    /// Index of the reference that has the same size, if the frame refers to it instead of
    /// transmitting the size.
    pub found_ref: Option<u8>,
    /// `UpscaledWidth`: width of the output.
    pub upscaled_width: u32,
    /// `FrameWidth`: width of the coded picture, which is smaller with super-resolution.
    pub frame_width: u32,
    /// `FrameHeight`.
    pub frame_height: u32,
    /// Present if `use_superres` is set.
    pub coded_denom: Option<u8>,
    pub render_and_frame_size_different: bool,
    /// `RenderWidth`: intended display width.
    pub render_width: u32,
    /// `RenderHeight`: intended display height.
    pub render_height: u32,
}

/// Bit positions in [`PackedFrameHeader::data`] of fields that hardware encoders may change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldPositions {
    /// `base_q_idx`.
    pub base_q_idx: usize,
    /// `segmentation_enabled`.
    pub segmentation_params: usize,
    /// `loop_filter_level[0]`.
    pub loop_filter_params: usize,
    /// `cdef_damping_minus_3`.
    pub cdef_params: usize,
    /// End of the CDEF parameters.
    pub cdef_params_end: usize,
}

/// A frame header OBU written for hardware encoders that append the tiles themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedFrameHeader {
    /// The complete OBU, including trailing bits.
    pub data: Vec<u8>,
    /// Number of bits used in [`data`](Self::data), without trailing bits.
    pub bit_length: usize,
    /// Index of the four bytes in [`data`](Self::data) that contain `obu_size`.
    pub obu_size_position: usize,
    /// Positions of fields that depend on the rate control.
    pub positions: FieldPositions,
    /// The written header, with all fields that are inferred. It has to be stored in the buffer of
    /// reference frames for the next header.
    pub frame: Arc<Frame>,
}

impl FrameHeader {
    pub(super) fn parse(
        reader: &mut BitReader<'_>,
        layer: Layer,
        sequence: &SequenceHeader,
        references: &Dpb<Arc<Frame>>,
    ) -> Result<Self> {
        let mut header = Self {
            temporal_id: layer.temporal_id,
            spatial_id: layer.spatial_id,
            ..Self::default()
        };
        uncompressed_header(reader, &mut header, sequence, references)?;
        Ok(header)
    }

    /// Writes a frame header OBU.
    ///
    /// `references` contains the headers of the frames that were written before. Fields that the
    /// syntax infers are ignored, for example the frame size unless `frame_size_override_flag` is
    /// set.
    pub fn write(
        &self,
        sequence: &Arc<SequenceHeader>,
        references: &Dpb<Arc<Frame>>,
    ) -> Result<PackedFrameHeader> {
        let mut header = self.clone();
        let mut writer = BitWriter::new();
        let mut positions = uncompressed_header(&mut writer, &mut header, sequence, references)?;
        let payload_bits = writer.position();
        writer.trailing_bits();
        let mut data = Vec::new();
        let obu_type = ObuType::FRAME_HEADER;
        let payload = writer.into_bytes();
        let layer = header.layer(sequence);
        let obu_size_position = write_obu(obu_type, layer, &payload, &mut data);
        let start = (data.len() - payload.len()) * 8;
        for position in [
            &mut positions.base_q_idx,
            &mut positions.segmentation_params,
            &mut positions.loop_filter_params,
            &mut positions.cdef_params,
            &mut positions.cdef_params_end,
        ] {
            *position += start;
        }
        Ok(PackedFrameHeader {
            data,
            bit_length: start + payload_bits,
            obu_size_position,
            positions,
            frame: Arc::new(Frame {
                header,
                sequence: Arc::clone(sequence),
            }),
        })
    }

    /// Returns the layer to write into OBU headers, which streams without layers don't have.
    pub(super) fn layer(&self, sequence: &SequenceHeader) -> Option<Layer> {
        let has_layers = sequence
            .operating_points
            .iter()
            .any(|op| op.operating_point_idc != 0);
        has_layers.then_some(Layer {
            temporal_id: self.temporal_id,
            spatial_id: self.spatial_id,
        })
    }

    /// Returns whether `ref_order_hint` is transmitted.
    pub(super) fn has_ref_order_hints(&self, sequence: &SequenceHeader) -> bool {
        self.show_existing_frame.is_none()
            && self.error_resilient_mode
            && sequence.order_hint_info.is_some()
            && (!self.frame_type.is_intra() || self.refresh_frame_flags != 0xff)
    }

    /// Returns whether decoding can start at this frame.
    #[must_use]
    pub fn is_keyframe(&self) -> bool {
        self.frame_type == FrameType::Key && self.show_frame && self.show_existing_frame.is_none()
    }
}

/// Codes a frame header and returns the positions of some fields.
fn uncompressed_header<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
    references: &Dpb<Arc<Frame>>,
) -> Result<FieldPositions> {
    let id_lengths = sequence.frame_id_lengths;
    let id_bits = id_lengths.map_or(0, |lengths| lengths.id_bits());
    let decoder_model = sequence
        .timing_info
        .and_then(|timing| timing.decoder_model_info);
    // The time is only transmitted if it isn't given by the constant frame rate.
    let time_bits = sequence
        .timing_info
        .filter(|timing| timing.num_ticks_per_picture_minus_1.is_none())
        .and(decoder_model)
        .map(|model| u32::from(model.frame_presentation_time_length_minus_1) + 1);

    if sequence.reduced_still_picture_header {
        h.show_existing_frame = None;
        h.frame_type = FrameType::Key;
        (h.show_frame, h.showable_frame) = (true, false);
        h.error_resilient_mode = true;
    } else {
        if let Some(existing) = s.option("show_existing_frame", &mut h.show_existing_frame)? {
            s.u(
                "frame_to_show_map_idx",
                3,
                &mut existing.frame_to_show_map_idx,
            )?;
            if let Some(bits) = time_bits {
                s.u(
                    "frame_presentation_time",
                    bits,
                    &mut h.frame_presentation_time,
                )?;
            }
            if id_lengths.is_some() {
                s.u("display_frame_id", id_bits, &mut existing.display_frame_id)?;
            }
            let existing = *existing;
            show_existing_frame(h, existing, references)?;
            return Ok(FieldPositions::default());
        }
        frame_type(s, h, time_bits)?;
    }
    let is_intra = h.frame_type.is_intra();
    let is_shown_key = h.frame_type == FrameType::Key && h.show_frame;

    s.flag("disable_cdf_update", &mut h.disable_cdf_update)?;
    match sequence.seq_force_screen_content_tools {
        None => s.flag(
            "allow_screen_content_tools",
            &mut h.allow_screen_content_tools,
        )?,
        Some(value) => h.allow_screen_content_tools = value,
    }
    if h.allow_screen_content_tools {
        match sequence.seq_force_integer_mv {
            None => s.flag("force_integer_mv", &mut h.force_integer_mv)?,
            Some(value) => h.force_integer_mv = value,
        }
    } else {
        h.force_integer_mv = false;
    }
    if id_lengths.is_some() {
        s.u("current_frame_id", id_bits, &mut h.current_frame_id)?;
    } else {
        h.current_frame_id = 0;
    }
    if h.frame_type == FrameType::Switch {
        h.frame_size_override_flag = true;
    } else if sequence.reduced_still_picture_header {
        h.frame_size_override_flag = false;
    } else {
        s.flag("frame_size_override_flag", &mut h.frame_size_override_flag)?;
    }
    s.u("order_hint", sequence.order_hint_bits(), &mut h.order_hint)?;
    if is_intra || h.error_resilient_mode {
        h.primary_ref_frame = PRIMARY_REF_NONE;
    } else {
        s.u("primary_ref_frame", 3, &mut h.primary_ref_frame)?;
    }
    if let Some(model) = decoder_model {
        let bits = u32::from(model.buffer_removal_time_length_minus_1) + 1;
        buffer_removal_times(s, h, sequence, bits)?;
    } else {
        h.buffer_removal_time = None;
    }

    if is_shown_key || h.frame_type == FrameType::Switch {
        h.refresh_frame_flags = 0xff;
    } else {
        s.u("refresh_frame_flags", 8, &mut h.refresh_frame_flags)?;
        if h.frame_type == FrameType::IntraOnly {
            check(
                "refresh_frame_flags",
                h.refresh_frame_flags.into(),
                0..=0xfe,
            )?;
        }
    }
    // Order hint of each slot, if it is known.
    let mut slot_hints = references
        .slots()
        .each_ref()
        .map(|slot| slot.as_ref().map(|frame| frame.header.order_hint));
    if h.has_ref_order_hints(sequence) {
        for (hint, slot_hint) in h.ref_order_hint.iter_mut().zip(&mut slot_hints) {
            s.u("ref_order_hint", sequence.order_hint_bits(), hint)?;
            *slot_hint = Some(*hint);
        }
    } else {
        h.ref_order_hint = [0; NUM_REF_FRAMES];
    }

    h.allow_intrabc &= is_intra;
    // The reference frame that some of the state is copied from.
    let mut primary = None;
    if is_intra {
        frame_size(s, h, sequence)?;
        render_size(s, &mut h.size)?;
        if h.allow_screen_content_tools && h.size.upscaled_width == h.size.frame_width {
            s.flag("allow_intrabc", &mut h.allow_intrabc)?;
        } else {
            h.allow_intrabc = false;
        }
        h.frame_refs_short_signaling = false;
        h.ref_frame_idx = [0; REFS_PER_FRAME];
        h.order_hints = [0; REFS_PER_FRAME];
        h.allow_high_precision_mv = false;
        h.interpolation_filter = 0;
        h.is_motion_mode_switchable = false;
        h.use_ref_frame_mvs = false;
    } else {
        reference_frames(s, h, sequence, references, &slot_hints)?;
        let frames = references.references(h)?;
        inter_frame_size(s, h, sequence, &frames)?;
        motion_vectors(s, h, sequence)?;
        primary = frames.get(usize::from(h.primary_ref_frame)).copied();
    }
    if sequence.reduced_still_picture_header || h.disable_cdf_update {
        h.disable_frame_end_update_cdf = true;
    } else {
        s.flag(
            "disable_frame_end_update_cdf",
            &mut h.disable_frame_end_update_cdf,
        )?;
    }
    let size = (h.size.frame_width, h.size.frame_height);
    tile_info(s, &mut h.tile_info, size, sequence.use_128x128_superblock)?;
    coding_tools(s, h, sequence, primary, references)
}

/// Copies the fields of the frame to show.
fn show_existing_frame(
    h: &mut FrameHeader,
    existing: ShowExistingFrame,
    references: &Dpb<Arc<Frame>>,
) -> Result<()> {
    let shown = &references.slot(existing.frame_to_show_map_idx)?.header;
    if shown.current_frame_id != existing.display_frame_id {
        return Err(Error::MissingReference);
    }
    check("showable_frame", shown.showable_frame.into(), 1..=1)?;
    *h = FrameHeader {
        temporal_id: h.temporal_id,
        spatial_id: h.spatial_id,
        show_existing_frame: Some(existing),
        frame_presentation_time: h.frame_presentation_time,
        // A keyframe resets the decoder when it is shown.
        refresh_frame_flags: if shown.frame_type == FrameType::Key {
            0xff
        } else {
            0
        },
        ..shown.clone()
    };
    Ok(())
}

/// Codes the frame type and the flags that directly depend on it.
fn frame_type<S: Syntax>(s: &mut S, h: &mut FrameHeader, time_bits: Option<u32>) -> Result<()> {
    let mut value = h.frame_type as u8;
    s.u("frame_type", 2, &mut value)?;
    h.frame_type = match value {
        0 => FrameType::Key,
        1 => FrameType::Inter,
        2 => FrameType::IntraOnly,
        _ => FrameType::Switch,
    };
    s.flag("show_frame", &mut h.show_frame)?;
    if h.show_frame {
        if let Some(bits) = time_bits {
            s.u(
                "frame_presentation_time",
                bits,
                &mut h.frame_presentation_time,
            )?;
        }
        h.showable_frame = h.frame_type != FrameType::Key;
    } else {
        s.flag("showable_frame", &mut h.showable_frame)?;
    }
    if h.frame_type == FrameType::Switch || (h.frame_type == FrameType::Key && h.show_frame) {
        h.error_resilient_mode = true;
        Ok(())
    } else {
        s.flag("error_resilient_mode", &mut h.error_resilient_mode)
    }
}

fn buffer_removal_times<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
    bits: u32,
) -> Result<()> {
    let name = "buffer_removal_time_present_flag";
    let Some(times) = s.option(name, &mut h.buffer_removal_time)? else {
        return Ok(());
    };
    times.resize(sequence.operating_points.len(), 0);
    for (op, time) in sequence.operating_points.iter().zip(times) {
        if op.parameters.is_some() && op.contains(h.temporal_id, h.spatial_id) {
            s.u("buffer_removal_time", bits, time)?;
        } else {
            *time = 0;
        }
    }
    Ok(())
}

/// Codes the slots of the reference frames.
fn reference_frames<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
    references: &Dpb<Arc<Frame>>,
    slot_hints: &[Option<u8>; NUM_REF_FRAMES],
) -> Result<()> {
    if sequence.order_hint_info.is_some() {
        s.flag(
            "frame_refs_short_signaling",
            &mut h.frame_refs_short_signaling,
        )?;
    } else {
        h.frame_refs_short_signaling = false;
    }
    if h.frame_refs_short_signaling {
        s.u("last_frame_idx", 3, &mut h.ref_frame_idx[0])?;
        s.u("gold_frame_idx", 3, &mut h.ref_frame_idx[GOLDEN])?;
        let mut distances = [0; NUM_REF_FRAMES];
        for (distance, hint) in distances.iter_mut().zip(slot_hints) {
            let hint = hint.ok_or(Error::MissingReference)?;
            *distance = sequence.relative_distance(hint, h.order_hint);
        }
        h.ref_frame_idx =
            infer_references(h.ref_frame_idx[0], h.ref_frame_idx[GOLDEN], &distances)?;
    }
    for i in 0..REFS_PER_FRAME {
        if !h.frame_refs_short_signaling {
            s.u("ref_frame_idx", 3, &mut h.ref_frame_idx[i])?;
        }
        let index = h.ref_frame_idx[i];
        let frame = references.slot(index)?;
        if let Some(lengths) = sequence.frame_id_lengths {
            let bits = u32::from(lengths.delta_frame_id_length_minus_2) + 2;
            let mask = (1 << lengths.id_bits()) - 1;
            let ids = [h.current_frame_id, frame.header.current_frame_id].map(i32::from);
            let expected = (ids[0] - ids[1] - 1) & mask;
            let mut delta_frame_id_minus_1 = expected;
            s.u("delta_frame_id_minus_1", bits, &mut delta_frame_id_minus_1)?;
            if delta_frame_id_minus_1 != expected {
                return Err(Error::MissingReference);
            }
        }
        h.order_hints[i] = frame.header.order_hint;
        if slot_hints[usize::from(index)] != Some(frame.header.order_hint) {
            return Err(Error::MissingReference);
        }
        if !sequence.is_same_sequence(&frame.sequence) {
            return Err(Error::MissingReference);
        }
    }
    Ok(())
}

/// Chooses the other references of a frame from the first and fourth one (`set_frame_refs`).
///
/// `distances` contains the difference between the order hints of each slot and the frame.
fn infer_references(
    last: u8,
    golden: u8,
    distances: &[i32; NUM_REF_FRAMES],
) -> Result<[u8; REFS_PER_FRAME]> {
    /// References that are later in output order: `BWDREF_FRAME`, `ALTREF2_FRAME`, `ALTREF_FRAME`.
    const BACKWARD: [usize; 3] = [4, 5, 6];
    let mut references = [None; REFS_PER_FRAME];
    let mut is_used = [false; NUM_REF_FRAMES];
    for (index, slot, name) in [
        (0, last, "last_frame_idx"),
        (GOLDEN, golden, "gold_frame_idx"),
    ] {
        if distances[usize::from(slot)] >= 0 {
            return Err(Error::InvalidSyntax {
                element: name,
                value: slot.into(),
            });
        }
        references[index] = Some(slot);
        is_used[usize::from(slot)] = true;
    }
    let mut take = |is_backward: bool, is_latest: bool| {
        let distance = |slot: &u8| distances[usize::from(*slot)];
        let candidates = (0..NUM_REF_FRAMES as u8)
            .filter(|slot| !is_used[usize::from(*slot)] && (distance(slot) >= 0) == is_backward);
        // These return the last maximum and the first minimum, as the specification requires.
        let slot = if is_latest {
            candidates.max_by_key(distance)
        } else {
            candidates.min_by_key(distance)
        }?;
        is_used[usize::from(slot)] = true;
        Some(slot)
    };
    references[BACKWARD[2]] = take(true, true);
    references[BACKWARD[0]] = take(true, false);
    references[BACKWARD[1]] = take(true, false);
    for index in [1, 2].into_iter().chain(BACKWARD) {
        if references[index].is_none() {
            references[index] = take(false, true);
        }
    }
    let earliest = (0..NUM_REF_FRAMES as u8).min_by_key(|slot| distances[usize::from(*slot)]);
    Ok(references.map(|slot| slot.or(earliest).unwrap_or_default()))
}

/// Codes the size of a frame, except for the render size.
fn frame_size<S: Syntax>(s: &mut S, h: &mut FrameHeader, sequence: &SequenceHeader) -> Result<()> {
    let max = sequence.max_size();
    let size = &mut h.size;
    size.found_ref = None;
    if h.frame_size_override_flag {
        for (name, bits_minus_1, value, max) in [
            (
                "frame_width_minus_1",
                sequence.frame_width_bits_minus_1,
                &mut size.upscaled_width,
                max.0,
            ),
            (
                "frame_height_minus_1",
                sequence.frame_height_bits_minus_1,
                &mut size.frame_height,
                max.1,
            ),
        ] {
            let mut minus_1 = i64::from(*value) - 1;
            s.u(name, u32::from(bits_minus_1) + 1, &mut minus_1)?;
            check(name, minus_1, 0..=i64::from(max) - 1)?;
            *value = minus_1 as u32 + 1;
        }
    } else {
        (size.upscaled_width, size.frame_height) = max;
    }
    superres_params(s, size, sequence)
}

fn superres_params<S: Syntax>(
    s: &mut S,
    size: &mut FrameSize,
    sequence: &SequenceHeader,
) -> Result<()> {
    if !sequence.enable_superres {
        size.coded_denom = None;
    } else if let Some(coded_denom) = s.option("use_superres", &mut size.coded_denom)? {
        s.u("coded_denom", 3, coded_denom)?;
    }
    size.frame_width = match size.coded_denom {
        Some(coded_denom) => {
            let denominator = u32::from(coded_denom) + 9;
            (size.upscaled_width * 8 + denominator / 2) / denominator
        }
        None => size.upscaled_width,
    };
    Ok(())
}

fn render_size<S: Syntax>(s: &mut S, size: &mut FrameSize) -> Result<()> {
    let name = "render_and_frame_size_different";
    s.flag(name, &mut size.render_and_frame_size_different)?;
    if size.render_and_frame_size_different {
        for (name, value) in [
            ("render_width_minus_1", &mut size.render_width),
            ("render_height_minus_1", &mut size.render_height),
        ] {
            let mut minus_1 = i64::from(*value) - 1;
            s.u(name, 16, &mut minus_1)?;
            *value = minus_1 as u32 + 1;
        }
    } else {
        (size.render_width, size.render_height) = (size.upscaled_width, size.frame_height);
    }
    Ok(())
}

/// Codes the size of an inter frame, which can be copied from one of its references.
fn inter_frame_size<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
    references: &[&Arc<Frame>; REFS_PER_FRAME],
) -> Result<()> {
    let mut found = None;
    if h.frame_size_override_flag && !h.error_resilient_mode {
        for (i, reference) in (0..).zip(references) {
            let mut is_found = h.size.found_ref == Some(i);
            s.flag("found_ref", &mut is_found)?;
            if is_found {
                found = Some((i, reference.header.size));
                break;
            }
        }
    }
    if let Some((i, reference)) = found {
        h.size = FrameSize {
            found_ref: Some(i),
            coded_denom: h.size.coded_denom,
            render_and_frame_size_different: false,
            ..reference
        };
        superres_params(s, &mut h.size, sequence)?;
    } else {
        frame_size(s, h, sequence)?;
        render_size(s, &mut h.size)?;
    }
    let (width, height) = (h.size.frame_width, h.size.frame_height);
    let can_scale = |size: u32, reference: u32| 2 * size >= reference && size <= 16 * reference;
    if references.iter().map(|r| &r.header.size).all(|reference| {
        can_scale(width, reference.upscaled_width) && can_scale(height, reference.frame_height)
    }) {
        Ok(())
    } else {
        Err(Error::InvalidDimensions {
            width,
            height,
            reason: "size differs too much from a reference frame",
        })
    }
}

/// Codes how motion vectors of an inter frame are transmitted and used.
fn motion_vectors<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
) -> Result<()> {
    const SWITCHABLE: u8 = 4;
    if h.force_integer_mv {
        h.allow_high_precision_mv = false;
    } else {
        s.flag("allow_high_precision_mv", &mut h.allow_high_precision_mv)?;
    }
    let mut is_filter_switchable = h.interpolation_filter == SWITCHABLE;
    s.flag("is_filter_switchable", &mut is_filter_switchable)?;
    if is_filter_switchable {
        h.interpolation_filter = SWITCHABLE;
    } else {
        s.u("interpolation_filter", 2, &mut h.interpolation_filter)?;
    }
    s.flag(
        "is_motion_mode_switchable",
        &mut h.is_motion_mode_switchable,
    )?;
    let is_enabled = sequence
        .order_hint_info
        .is_some_and(|info| info.enable_ref_frame_mvs);
    if h.error_resilient_mode || !is_enabled {
        h.use_ref_frame_mvs = false;
        Ok(())
    } else {
        s.flag("use_ref_frame_mvs", &mut h.use_ref_frame_mvs)
    }
}

/// Codes everything after the tile sizes.
fn coding_tools<S: Syntax>(
    s: &mut S,
    h: &mut FrameHeader,
    sequence: &SequenceHeader,
    primary: Option<&Arc<Frame>>,
    references: &Dpb<Arc<Frame>>,
) -> Result<FieldPositions> {
    let color = &sequence.color_config;
    let is_intra = h.frame_type.is_intra();
    let previous = primary.map(|frame| &frame.header);
    let mut positions = FieldPositions {
        base_q_idx: s.position(),
        ..FieldPositions::default()
    };
    quantization_params(s, &mut h.quantization_params, color)?;
    positions.segmentation_params = s.position();
    let previous_segmentation = previous.map(|header| &header.segmentation_params);
    segmentation_params(s, &mut h.segmentation_params, previous_segmentation)?;
    let base_q_idx = h.quantization_params.base_q_idx;
    delta_q_lf_params(s, &mut h.delta_q_params, base_q_idx, h.allow_intrabc)?;
    let is_lossless = h.coded_lossless();
    if is_lossless {
        check("delta_q_present", h.delta_q_params.is_some().into(), 0..=0)?;
    }

    positions.loop_filter_params = s.position();
    if is_lossless || h.allow_intrabc {
        h.loop_filter_params = LoopFilterParams::default();
    } else {
        let previous = previous.map_or_else(Default::default, |header| header.loop_filter_params);
        loop_filter_params(s, &mut h.loop_filter_params, &previous, color)?;
    }
    positions.cdef_params = s.position();
    if is_lossless || h.allow_intrabc || !sequence.enable_cdef {
        h.cdef_params = CdefParams::default();
    } else {
        cdef_params(s, &mut h.cdef_params, color)?;
    }
    positions.cdef_params_end = s.position();
    let is_upscaled = h.size.upscaled_width != h.size.frame_width;
    if (is_lossless && !is_upscaled) || h.allow_intrabc || !sequence.enable_restoration {
        h.lr_params = LoopRestorationParams::default();
    } else {
        lr_params(s, &mut h.lr_params, sequence)?;
    }
    if is_lossless {
        h.tx_mode_select = false;
    } else {
        s.flag("tx_mode_select", &mut h.tx_mode_select)?;
    }

    if is_intra {
        h.reference_select = false;
    } else {
        s.flag("reference_select", &mut h.reference_select)?;
    }
    h.skip_mode_frames = if h.reference_select {
        skip_mode_frames(h, sequence)
    } else {
        None
    };
    if h.skip_mode_frames.is_some() {
        s.flag("skip_mode_present", &mut h.skip_mode_present)?;
    } else {
        h.skip_mode_present = false;
    }
    if is_intra || h.error_resilient_mode || !sequence.enable_warped_motion {
        h.allow_warped_motion = false;
    } else {
        s.flag("allow_warped_motion", &mut h.allow_warped_motion)?;
    }
    s.flag("reduced_tx_set", &mut h.reduced_tx_set)?;
    if is_intra {
        h.global_motion_params = Default::default();
    } else {
        let previous = previous.map_or_else(Default::default, |header| header.global_motion_params);
        let motions = &mut h.global_motion_params;
        global_motion_params(s, motions, &previous, h.allow_high_precision_mv)?;
    }
    if sequence.film_grain_params_present && (h.show_frame || h.showable_frame) {
        let ref_frame_idx = h.ref_frame_idx;
        let is_inter_frame = h.frame_type == FrameType::Inter;
        let grain = &mut h.film_grain_params;
        film_grain_params(s, grain, color, is_inter_frame, |index| {
            if !ref_frame_idx.contains(&index) {
                return Err(Error::InvalidSyntax {
                    element: "film_grain_params_ref_idx",
                    value: index.into(),
                });
            }
            Ok(references.slot(index)?.header.film_grain_params.clone())
        })?;
    } else {
        h.film_grain_params = None;
    }
    Ok(positions)
}

/// Returns the two references for skip mode: the closest ones before and after the frame in output
/// order, or the two closest ones before it if there are none after it.
fn skip_mode_frames(h: &FrameHeader, sequence: &SequenceHeader) -> Option<[u8; 2]> {
    sequence.order_hint_info?;
    // The first of the references with the latest order hint before `limit`.
    let latest_before = |limit: u8| {
        let distance = |i: &usize| sequence.relative_distance(h.order_hints[*i], limit);
        let candidates = (0..REFS_PER_FRAME).rev().filter(|i| distance(i) < 0);
        candidates.max_by_key(distance)
    };
    let forward = latest_before(h.order_hint)?;
    let distance = |i: &usize| sequence.relative_distance(h.order_hints[*i], h.order_hint);
    let backward = (0..REFS_PER_FRAME)
        .filter(|i| distance(i) > 0)
        .min_by_key(distance);
    let other = backward.or_else(|| latest_before(h.order_hints[forward]))?;
    Some([forward.min(other) as u8 + 1, forward.max(other) as u8 + 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_are_inferred_by_distance() {
        // Two later frames and six earlier ones.
        let distances = [-8, -1, 4, -2, 2, -3, -16, -4];
        assert_eq!(
            infer_references(1, 0, &distances),
            Ok([1, 3, 5, 0, 4, 7, 2])
        );
        // Without later frames, all references are earlier ones. Slots with the same distance are
        // used from the last to the first, and the earliest one replaces missing frames.
        let distances = [-1, -1, -1, -5, -1, -1, -1, -1];
        assert_eq!(
            infer_references(0, 0, &distances),
            Ok([0, 7, 6, 0, 5, 4, 2])
        );
        assert_eq!(infer_references(3, 3, &[-1; 8]), Ok([3, 7, 6, 3, 5, 4, 2]));
        assert!(infer_references(0, 1, &[-1, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }
}

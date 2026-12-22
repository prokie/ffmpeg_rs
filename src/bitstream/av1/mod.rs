//! AV1 headers and decoded picture buffer.
//!
//! Spatial layers and large-scale tile coding are not supported.

use std::ops::Range;
use std::sync::Arc;

use super::syntax::{BitReader, BitWriter, Syntax, check};
use crate::error::{Error, Result};

mod dpb;
mod frame;
mod obu;
mod params;
mod sequence;

pub use dpb::Dpb;
pub use frame::{
    FieldPositions, Frame, FrameHeader, FrameSize, FrameType, PRIMARY_REF_NONE, PackedFrameHeader,
    ShowExistingFrame,
};
use obu::{Layer, ObuHeader, write_obu};
pub use obu::{ObuType, Obus, obus};
pub use params::{
    CdefParams, CdefStrength, DeltaLfParams, DeltaQParams, FilmGrainParams, GlobalMotion,
    GlobalMotionType, LoopFilterParams, LoopRestorationParams, MAX_SEGMENTS, QuantizationParams,
    SegmentationParams, TileInfo,
};
pub use sequence::{
    ColorConfig, DecoderModelInfo, FrameIdLengths, OperatingParameters, OperatingPoint,
    OrderHintInfo, SequenceHeader, TimingInfo,
};

/// Number of slots for reference frames.
pub const NUM_REF_FRAMES: usize = 8;

/// Number of references of an inter frame. Several can be in the same slot.
pub const REFS_PER_FRAME: usize = 7;

/// A parsed OBU.
#[derive(Debug, Clone)]
pub enum Unit {
    /// Sequence header.
    Sequence(Arc<SequenceHeader>),
    /// Frame header, together with tiles if they are in the same OBU.
    Frame(Arc<Frame>, Option<TileGroup>),
    /// Tiles of the last frame.
    TileGroup(TileGroup),
    /// OBU that is not needed for decoding.
    Other(ObuType),
}

/// Tiles of a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileGroup {
    /// Index of the first tile.
    pub tg_start: u16,
    /// Index of the last tile.
    pub tg_end: u16,
    /// Position of the data of each tile in the OBU.
    pub tiles: Vec<Range<usize>>,
    /// Whether these are the last tiles of the frame.
    pub is_last: bool,
}

/// Parses OBUs and stores the headers that later ones refer to.
///
/// Most AV1 streams contain nothing that shows if a packet is missing. Unless
/// [`forget_references`](Self::forget_references) is called after a loss, frames up to the next
/// keyframe may be parsed without error although their references are wrong.
#[derive(Debug, Clone, Default)]
pub struct Parser {
    sequence: Option<Arc<SequenceHeader>>,
    /// Headers of the reference frames.
    references: Dpb<Arc<Frame>>,
    /// Frame that is missing some tiles, and the index of the next one.
    current: Option<(Arc<Frame>, u16)>,
}

impl Parser {
    /// Creates a parser without sequence header.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses one OBU, as returned by [`obus`].
    pub fn parse(&mut self, obu: &[u8]) -> Result<Unit> {
        let mut reader = BitReader::new(obu);
        let ObuHeader {
            obu_type,
            layer,
            payload,
        } = ObuHeader::parse(&mut reader, obu)?;
        let obu = &obu[..payload.end];
        reader.truncate(payload.end);
        // The first operating point has the best quality.
        let operating_point = self
            .sequence
            .as_ref()
            .map(|sequence| sequence.operating_points[0]);
        let is_dropped = layer.is_some_and(|layer| {
            operating_point.is_some_and(|op| !op.contains(layer.temporal_id, layer.spatial_id))
        });
        let layer = layer.unwrap_or_default();
        match obu_type {
            ObuType::SEQUENCE_HEADER => {
                // Frames must not use an older header if this one is invalid.
                let previous = self.sequence.take();
                let sequence = Arc::new(SequenceHeader::parse(&mut reader)?);
                if (sequence.operating_points[0].operating_point_idc >> 8).count_ones() > 1 {
                    return Err(Error::Unsupported("spatial layers"));
                }
                if !previous.is_some_and(|previous| sequence.is_same_sequence(&previous)) {
                    // A new sequence can't refer to frames of the last one.
                    self.forget_references();
                }
                self.sequence = Some(Arc::clone(&sequence));
                Ok(Unit::Sequence(sequence))
            }
            _ if obu_type.is_frame_data() && is_dropped => Ok(Unit::Other(obu_type)),
            ObuType::FRAME_HEADER => Ok(Unit::Frame(self.frame_header(&mut reader, layer)?, None)),
            ObuType::FRAME => {
                let frame = self.frame_header(&mut reader, layer)?;
                let is_existing = frame.header.show_existing_frame.is_some();
                check("show_existing_frame", is_existing.into(), 0..=0)?;
                reader.align();
                let tiles = self.tile_group(reader, obu)?;
                Ok(Unit::Frame(frame, Some(tiles)))
            }
            ObuType::TILE_GROUP => Ok(Unit::TileGroup(self.tile_group(reader, obu)?)),
            _ => Ok(Unit::Other(obu_type)),
        }
    }

    /// Rejects frames that refer to earlier ones with [`Error::MissingReference`] until the next
    /// keyframe. Call this if a packet was lost.
    pub fn forget_references(&mut self) {
        self.references = Dpb::new();
        self.current = None;
    }

    fn frame_header(&mut self, reader: &mut BitReader<'_>, layer: Layer) -> Result<Arc<Frame>> {
        // If the last frame is incomplete, others must not refer to it.
        self.references.abandon_picture();
        self.current = None;
        let sequence = self.sequence.as_ref().ok_or(Error::MissingParameterSet {
            kind: "sequence header",
            id: 0,
        })?;
        let parsed = FrameHeader::parse(reader, layer, sequence, &self.references);
        let header = parsed.inspect_err(|_| {
            // It is unknown which slots this frame would have replaced.
            self.references = Dpb::new();
        })?;
        if header.has_ref_order_hints(sequence) {
            for (i, &hint) in header.ref_order_hint.iter().enumerate() {
                let frame = &self.references.slots()[i];
                if frame
                    .as_ref()
                    .is_some_and(|frame| frame.header.order_hint != hint)
                {
                    // The frame that is supposed to be in this slot was lost.
                    self.references.refresh(1 << i, None);
                }
            }
        }
        let frame = Arc::new(Frame {
            header,
            sequence: Arc::clone(sequence),
        });
        if self
            .references
            .begin_picture(&frame.header, &mut Vec::new())?
        {
            self.current = Some((Arc::clone(&frame), 0));
        }
        Ok(frame)
    }

    /// Parses tiles, which start at the position of `reader` and end at the end of `obu`.
    fn tile_group(&mut self, mut reader: BitReader<'_>, obu: &[u8]) -> Result<TileGroup> {
        // The frame stays incomplete if there is an error.
        let current = self.current.take();
        let (frame, next_tile) = current.ok_or(Error::MissingParameterSet {
            kind: "frame header",
            id: 0,
        })?;
        let tile_info = &frame.header.tile_info;
        let last_tile = tile_info.tile_count() as u16 - 1;
        let (mut tg_start, mut tg_end) = (0, last_tile);
        tile_group_header(&mut reader, tile_info, &mut tg_start, &mut tg_end)?;
        check(
            "tg_start",
            tg_start.into(),
            next_tile.into()..=next_tile.into(),
        )?;
        check("tg_end", tg_end.into(), tg_start.into()..=last_tile.into())?;
        reader.align();

        let truncated = Error::Truncated {
            element: "tile_size_minus_1",
        };
        let mut position = reader.position() / 8;
        let mut tiles = Vec::with_capacity(usize::from(tg_end - tg_start) + 1);
        for _ in tg_start..tg_end {
            let size_length = usize::from(tile_info.tile_size_bytes_minus_1) + 1;
            let bytes = obu
                .get(position..position + size_length)
                .ok_or(truncated.clone())?;
            let size = bytes
                .iter()
                .rev()
                .fold(0, |size, &byte| size << 8 | usize::from(byte))
                + 1;
            position += size_length;
            if size > obu.len() - position {
                return Err(truncated);
            }
            tiles.push(position..position + size);
            position += size;
        }
        if position >= obu.len() {
            return Err(truncated);
        }
        tiles.push(position..obu.len());

        let is_last = tg_end == last_tile;
        if is_last {
            self.references.end_picture(frame, &mut Vec::new())?;
        } else {
            self.current = Some((frame, tg_end + 1));
        }
        Ok(TileGroup {
            tg_start,
            tg_end,
            tiles,
            is_last,
        })
    }
}

/// Codes which tiles are in a tile group.
fn tile_group_header<S: Syntax>(
    s: &mut S,
    tile_info: &TileInfo,
    tg_start: &mut u16,
    tg_end: &mut u16,
) -> Result<()> {
    let tile_count = tile_info.tile_count();
    if tile_count > 1 {
        let mut is_partial = (*tg_start, usize::from(*tg_end) + 1) != (0, tile_count);
        s.flag("tile_start_and_end_present_flag", &mut is_partial)?;
        if is_partial {
            let bits = u32::from(tile_info.tile_cols_log2 + tile_info.tile_rows_log2);
            s.u("tg_start", bits, tg_start)?;
            s.u("tg_end", bits, tg_end)?;
        }
    }
    Ok(())
}

impl Frame {
    /// Appends a tile group OBU with all tiles of the frame to `out`.
    pub fn write_tile_group(&self, tiles: &[&[u8]], out: &mut Vec<u8>) -> Result<()> {
        let tile_info = &self.header.tile_info;
        let count = tile_info.tile_count() as i64;
        check("NumTiles", tiles.len() as i64, count..=count)?;
        let mut writer = BitWriter::new();
        tile_group_header(&mut writer, tile_info, &mut 0, &mut (count as u16 - 1))?;
        writer.align();
        let mut payload = writer.into_bytes();
        let size_bits = 8 * (u32::from(tile_info.tile_size_bytes_minus_1) + 1);
        for (i, tile) in tiles.iter().enumerate() {
            let size_minus_1 = tile.len() as i64 - 1;
            let is_last = i + 1 == tiles.len();
            // The size of the last tile is not transmitted.
            let max = if is_last {
                i64::MAX
            } else {
                (1 << size_bits) - 1
            };
            check("tile_size_minus_1", size_minus_1, 0..=max)?;
            if !is_last {
                payload.extend(&size_minus_1.to_le_bytes()[..size_bits as usize / 8]);
            }
            payload.extend(*tile);
        }
        let layer = self.header.layer(&self.sequence);
        write_obu(ObuType::TILE_GROUP, layer, &payload, out);
        Ok(())
    }
}

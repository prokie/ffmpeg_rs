//! H.264 (ITU-T H.264) headers and decoded picture buffer.
//!
//! Interlaced streams can be parsed, but [`Dpb`] rejects them. The Extended profile and slice
//! groups are not supported.

use std::sync::Arc;

use super::nal::SliceDataPosition;
use super::syntax::{BitReader, Syntax};
use crate::error::Result;

mod dpb;
mod params;
mod slice;

pub use dpb::{Dpb, PicOrderCnt, Reference, ReferenceKind};
pub use params::{
    BitstreamRestriction, CpbEntry, FrameCropping, Hrd, Pps, PpsHigh, ResolvedScalingLists,
    ScalingList, ScalingMatrix, Sps, TimingInfo, Vui,
};
pub use slice::{
    MemoryManagement, PredWeight, PredWeightTable, RefPicListModification, SliceHeader,
    WeightAndOffset,
};

/// `nal_unit_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalType(pub u8);

impl NalType {
    /// Slice of a picture that is not an IDR picture.
    pub const SLICE: Self = Self(1);
    /// Slice of an IDR picture, where decoding can start.
    pub const IDR_SLICE: Self = Self(5);
    /// Sequence parameter set.
    pub const SPS: Self = Self(7);
    /// Picture parameter set.
    pub const PPS: Self = Self(8);
}

/// A parsed NAL unit.
#[derive(Debug, Clone)]
pub enum Unit {
    /// Sequence parameter set.
    Sps(Arc<Sps>),
    /// Picture parameter set.
    Pps(Arc<Pps>),
    /// Slice of a picture.
    Slice(Box<Slice>),
    /// NAL unit that is not needed for decoding.
    Other(NalType),
}

/// A slice header with the parameter sets that were active when it was parsed.
#[derive(Debug, Clone)]
pub struct Slice {
    /// Slice header.
    pub header: SliceHeader,
    /// Active sequence parameter set.
    pub sps: Arc<Sps>,
    /// Active picture parameter set.
    pub pps: Arc<Pps>,
    /// Where the slice data starts in the NAL unit.
    pub data_position: SliceDataPosition,
}

/// Parses NAL units and stores the parameter sets that later ones refer to.
#[derive(Debug, Clone, Default)]
pub struct Parser {
    /// Indexed by `seq_parameter_set_id`.
    sps: Vec<Option<Arc<Sps>>>,
    /// Indexed by `pic_parameter_set_id`.
    pps: Vec<Option<Arc<Pps>>>,
}

impl Parser {
    /// Creates a parser without parameter sets.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses one NAL unit, as returned by [`nal_units`](super::nal_units).
    pub fn parse(&mut self, nal: &[u8]) -> Result<Unit> {
        let mut reader = BitReader::new_nal(nal);
        let mut nal_ref_idc = 0u8;
        let mut nal_type = 0u8;
        reader.fixed("forbidden_zero_bit", 1, 0)?;
        reader.u("nal_ref_idc", 2, &mut nal_ref_idc)?;
        reader.u("nal_unit_type", 5, &mut nal_type)?;
        let nal_type = NalType(nal_type);
        match nal_type {
            NalType::SPS => {
                let sps = Arc::new(Sps::parse(&mut reader)?);
                super::store(&mut self.sps, sps.seq_parameter_set_id, &sps);
                Ok(Unit::Sps(sps))
            }
            NalType::PPS => {
                let pps = Arc::new(Pps::parse(&mut reader, self)?);
                super::store(&mut self.pps, pps.pic_parameter_set_id, &pps);
                Ok(Unit::Pps(pps))
            }
            NalType::SLICE | NalType::IDR_SLICE => {
                let is_idr = nal_type == NalType::IDR_SLICE;
                let (header, sps, pps) =
                    SliceHeader::parse(&mut reader, nal_ref_idc, is_idr, self)?;
                Ok(Unit::Slice(Box::new(Slice {
                    header,
                    sps,
                    pps,
                    data_position: SliceDataPosition::of(&reader),
                })))
            }
            _ => Ok(Unit::Other(nal_type)),
        }
    }

    fn find_sps(&self, id: u8) -> Result<&Arc<Sps>> {
        super::find("SPS", &self.sps, id)
    }

    fn find_pps(&self, id: u8) -> Result<&Arc<Pps>> {
        super::find("PPS", &self.pps, id)
    }
}

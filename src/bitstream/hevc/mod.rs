//! HEVC (ITU-T H.265) headers and decoded picture buffer.
//!
//! Multi-layer, 3D, and screen content coding extensions are not supported.

use std::sync::Arc;

use super::nal::SliceDataPosition;
use super::syntax::{BitReader, BitWriter, Syntax};
use crate::error::Result;

mod dpb;
mod params;
mod rps;
mod scaling;
mod slice;

pub use dpb::{Dpb, Reference, ReferenceUse};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) use params::fill_tile_sizes;
pub use params::{
    BitstreamRestriction, ChromaQpOffsetList, CpbEntry, DeblockingFilterControl, Hrd, HrdCommon,
    HrdSubLayer, HrdSubPic, LongTermRefPic, Pcm, Pps, PpsRangeExtension, Profile, ProfileTierLevel,
    Sps, SpsRangeExtension, SubLayerOrdering, SubLayerOrderingEntry, SubLayerProfile, TileSizes,
    Tiles, TimingInfo, Vps, VpsHrd, Vui, Window,
};
pub use rps::{RefPicSetPrediction, ShortTermRef, ShortTermRefPicSet};
pub use scaling::{ResolvedScalingLists, ScalingList, ScalingListData};
pub use slice::{
    ChromaWeight, LumaWeight, PredWeight, PredWeightTable, SliceHeader, SliceLongTermRef,
};

/// `nal_unit_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NalType(pub u8);

impl NalType {
    /// Ordinary picture that no picture in the same temporal sub-layer refers to.
    pub const TRAIL_N: Self = Self(0);
    /// Ordinary picture.
    pub const TRAIL_R: Self = Self(1);
    /// IDR picture that may be followed by decodable leading pictures.
    pub const IDR_W_RADL: Self = Self(19);
    /// IDR picture without leading pictures.
    pub const IDR_N_LP: Self = Self(20);
    /// Intra picture where decoding can start, although later pictures may precede it in output
    /// order and refer to pictures before it.
    pub const CRA: Self = Self(21);
    /// Video parameter set.
    pub const VPS: Self = Self(32);
    /// Sequence parameter set.
    pub const SPS: Self = Self(33);
    /// Picture parameter set.
    pub const PPS: Self = Self(34);

    /// Returns whether this is a slice of a picture.
    #[must_use]
    pub const fn is_slice(self) -> bool {
        matches!(self.0, 0..=9 | 16..=21)
    }

    /// Returns whether this is an intra random access point, where decoding can start.
    #[must_use]
    pub const fn is_irap(self) -> bool {
        matches!(self.0, 16..=23)
    }

    /// Returns whether this is an IDR picture.
    #[must_use]
    pub const fn is_idr(self) -> bool {
        matches!(self.0, 19 | 20)
    }

    /// Returns whether this is a leading picture that may refer to pictures before the associated
    /// random access point.
    const fn is_rasl(self) -> bool {
        matches!(self.0, 8 | 9)
    }

    /// Returns whether the picture order count of later pictures is relative to this one, if it is
    /// in the lowest temporal sub-layer.
    const fn is_poc_anchor(self) -> bool {
        let is_radl = matches!(self.0, 6 | 7);
        let is_sub_layer_non_reference = self.0 < 16 && self.0.is_multiple_of(2);
        !is_radl && !self.is_rasl() && !is_sub_layer_non_reference
    }

    fn write_header(self, writer: &mut BitWriter, temporal_id: u8) -> Result<()> {
        writer.fixed("forbidden_zero_bit", 1, 0)?;
        writer.u("nal_unit_type", 6, &mut { self.0 })?;
        writer.fixed("nuh_layer_id", 6, 0)?;
        writer.u("nuh_temporal_id_plus1", 3, &mut (temporal_id + 1))
    }
}

/// A parsed NAL unit.
#[derive(Debug, Clone)]
pub enum Unit {
    /// Video parameter set.
    Vps(Box<Vps>),
    /// Sequence parameter set.
    Sps(Arc<Sps>),
    /// Picture parameter set.
    Pps(Arc<Pps>),
    /// Slice segment of a picture.
    Slice(Box<Slice>),
    /// NAL unit that is not needed for decoding.
    Other(NalType),
}

/// A slice segment header with the parameter sets that were active when it was parsed.
#[derive(Debug, Clone)]
pub struct Slice {
    /// Slice segment header.
    pub header: SliceHeader,
    /// Active sequence parameter set.
    pub sps: Arc<Sps>,
    /// Active picture parameter set.
    pub pps: Arc<Pps>,
    /// Where the slice data starts in the NAL unit.
    pub data_position: SliceDataPosition,
    /// Size of the short-term reference picture set in the header, or 0 if it is in the SPS.
    pub short_term_ref_pic_set_bits: usize,
}

/// Parses NAL units and stores the headers that later ones refer to.
#[derive(Debug, Clone, Default)]
pub struct Parser {
    /// Indexed by `sps_seq_parameter_set_id`.
    sps: Vec<Option<Arc<Sps>>>,
    /// Indexed by `pps_pic_parameter_set_id`.
    pps: Vec<Option<Arc<Pps>>>,
    /// Last slice segment, which dependent slice segments copy most fields from.
    previous_slice: Option<SliceHeader>,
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
        let (mut nal_type, mut layer_id, mut temporal_id_plus1) = (0u8, 0u8, 0u8);
        reader.fixed("forbidden_zero_bit", 1, 0)?;
        reader.u("nal_unit_type", 6, &mut nal_type)?;
        reader.u("nuh_layer_id", 6, &mut layer_id)?;
        reader.u("nuh_temporal_id_plus1", 3, &mut temporal_id_plus1)?;
        let nal_type = NalType(nal_type);
        match nal_type {
            // Only the base layer is decoded.
            _ if layer_id != 0 => Ok(Unit::Other(nal_type)),
            NalType::VPS => Ok(Unit::Vps(Box::new(Vps::parse(&mut reader)?))),
            NalType::SPS => {
                let sps = Arc::new(Sps::parse(&mut reader)?);
                super::store(&mut self.sps, sps.sps_seq_parameter_set_id, &sps);
                Ok(Unit::Sps(sps))
            }
            NalType::PPS => {
                let pps = Arc::new(Pps::parse(&mut reader)?);
                super::store(&mut self.pps, pps.pps_pic_parameter_set_id, &pps);
                Ok(Unit::Pps(pps))
            }
            _ if nal_type.is_slice() => {
                let temporal_id = temporal_id_plus1.saturating_sub(1);
                let parsed = SliceHeader::parse(&mut reader, nal_type, temporal_id, self);
                // Dependent slice segments must not use an older header if this one is invalid.
                self.previous_slice = None;
                let (header, sps, pps, short_term_ref_pic_set_bits) = parsed?;
                self.previous_slice = Some(header.clone());
                Ok(Unit::Slice(Box::new(Slice {
                    header,
                    sps,
                    pps,
                    data_position: SliceDataPosition::of(&reader),
                    short_term_ref_pic_set_bits,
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

//! Framing of open bitstream units (OBUs).

use crate::bitstream::syntax::{BitReader, BitWriter, Syntax};
use crate::error::{Error, Result};

/// `obu_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObuType(pub u8);

impl ObuType {
    /// Sequence header.
    pub const SEQUENCE_HEADER: Self = Self(1);
    /// Start of the frames that belong to the same time.
    pub const TEMPORAL_DELIMITER: Self = Self(2);
    /// Frame header without tiles.
    pub const FRAME_HEADER: Self = Self(3);
    /// Tiles of a frame.
    pub const TILE_GROUP: Self = Self(4);
    /// Metadata, such as HDR parameters.
    pub const METADATA: Self = Self(5);
    /// Frame header and tiles.
    pub const FRAME: Self = Self(6);
    /// Copy of the last frame header.
    pub const REDUNDANT_FRAME_HEADER: Self = Self(7);
    /// Padding.
    pub const PADDING: Self = Self(15);

    /// Returns whether OBUs of this type are part of a frame, and thus of a layer.
    pub(super) fn is_frame_data(self) -> bool {
        matches!(
            self,
            Self::FRAME_HEADER | Self::TILE_GROUP | Self::FRAME | Self::REDUNDANT_FRAME_HEADER
        )
    }
}

/// Temporal and spatial layer of an OBU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Layer {
    pub(super) temporal_id: u8,
    pub(super) spatial_id: u8,
}

/// OBU header.
pub(super) struct ObuHeader {
    pub(super) obu_type: ObuType,
    /// Present if `obu_extension_flag` is set.
    pub(super) layer: Option<Layer>,
    /// Range of the payload in the OBU.
    pub(super) payload: std::ops::Range<usize>,
}

impl ObuHeader {
    /// Parses the header of the OBU that starts at `data` and extends at most to its end.
    pub(super) fn parse(reader: &mut BitReader<'_>, data: &[u8]) -> Result<Self> {
        let (mut obu_type, mut layer, mut has_size) = (ObuType::default(), None, false);
        obu_header(reader, &mut obu_type, &mut layer, &mut has_size)?;
        let available = data.len() - reader.position() / 8;
        let size = if has_size {
            let size = usize::try_from(reader.leb128("obu_size")?);
            size.map_err(|_| Error::Truncated {
                element: "obu_size",
            })?
        } else {
            available
        };
        let start = reader.position() / 8;
        if size > data.len() - start {
            return Err(Error::Truncated {
                element: "obu_size",
            });
        }
        Ok(Self {
            obu_type,
            layer,
            payload: start..start + size,
        })
    }
}

fn obu_header<S: Syntax>(
    s: &mut S,
    obu_type: &mut ObuType,
    layer: &mut Option<Layer>,
    has_size: &mut bool,
) -> Result<()> {
    s.fixed("obu_forbidden_bit", 1, 0)?;
    s.u("obu_type", 4, &mut obu_type.0)?;
    let mut has_extension = layer.is_some();
    s.flag("obu_extension_flag", &mut has_extension)?;
    s.flag("obu_has_size_field", has_size)?;
    s.reserved("obu_reserved_1bit", 1)?;
    if has_extension {
        let layer = layer.get_or_insert_default();
        s.u("temporal_id", 3, &mut layer.temporal_id)?;
        s.u("spatial_id", 2, &mut layer.spatial_id)?;
        s.reserved("extension_header_reserved_3bits", 3)?;
    }
    Ok(())
}

/// Number of bytes that [`write_obu`] uses for the size. Hardware encoders that append the tiles
/// to a frame header can only update the size in place if it has a fixed length.
const SIZE_LENGTH: usize = 4;

/// Appends an OBU to `out` and returns the index of its size field.
pub(super) fn write_obu(
    mut obu_type: ObuType,
    mut layer: Option<Layer>,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> usize {
    let mut writer = BitWriter::new();
    let result = obu_header(&mut writer, &mut obu_type, &mut layer, &mut true);
    debug_assert_eq!(result, Ok(()), "type and layer are always in range");
    out.extend(writer.into_bytes());
    let size_position = out.len();
    debug_assert!(payload.len() < 1 << (7 * SIZE_LENGTH));
    out.extend((0..SIZE_LENGTH).map(|i| {
        let has_more = i + 1 < SIZE_LENGTH;
        (payload.len() >> (7 * i)) as u8 & 0x7f | u8::from(has_more) << 7
    }));
    out.extend(payload);
    size_position
}

/// Iterator over the OBUs of a packet. See [`obus`].
#[derive(Debug, Clone)]
pub struct Obus<'a> {
    rest: &'a [u8],
}

/// Splits a packet into OBUs, including their headers.
///
/// The iterator ends after the first OBU whose size is invalid, for which it returns an error.
#[must_use]
pub fn obus(packet: &[u8]) -> Obus<'_> {
    Obus { rest: packet }
}

impl<'a> Iterator for Obus<'a> {
    type Item = Result<&'a [u8]>;

    fn next(&mut self) -> Option<Self::Item> {
        let data = std::mem::take(&mut self.rest);
        if data.is_empty() {
            return None;
        }
        Some(
            ObuHeader::parse(&mut BitReader::new(data), data).map(|header| {
                let (obu, rest) = data.split_at(header.payload.end);
                self.rest = rest;
                obu
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_are_split_into_obus() {
        let mut packet = Vec::new();
        write_obu(ObuType::TEMPORAL_DELIMITER, None, &[], &mut packet);
        let first = packet.len();
        let layer = Layer {
            temporal_id: 2,
            spatial_id: 1,
        };
        assert_eq!(
            write_obu(ObuType::FRAME, Some(layer), &[7; 200], &mut packet),
            first + 2
        );
        let second = packet.len();
        // An OBU without size field extends to the end.
        packet.extend([0b0010_1000, 1, 2, 3]);
        let parts: Vec<_> = obus(&packet).map(Result::unwrap).collect();
        assert_eq!(
            parts,
            [&packet[..first], &packet[first..second], &packet[second..]]
        );
        let header = ObuHeader::parse(&mut BitReader::new(parts[1]), parts[1]).unwrap();
        assert_eq!(
            (header.obu_type, header.layer),
            (ObuType::FRAME, Some(layer))
        );
        assert_eq!(parts[1][header.payload], [7; 200]);

        let truncated = &packet[..second - 1];
        let last = obus(truncated).last().unwrap();
        assert_eq!(
            last,
            Err(Error::Truncated {
                element: "obu_size"
            })
        );
        assert_eq!(obus(truncated).count(), 2);
        // The largest possible size does not overflow.
        assert!(obus(&[0x12, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]).any(|o| o.is_err()));
    }
}

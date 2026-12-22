//! NAL unit framing shared by H.264 and HEVC: Annex-B start codes and emulation prevention.

use super::syntax::{BitReader, BitWriter};

/// Start code written before every NAL unit.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// Iterator over the NAL units of an Annex-B byte stream. See [`nal_units`].
#[derive(Debug, Clone)]
pub struct NalUnits<'a> {
    /// The stream from directly after the current start code, or `None` at the end.
    rest: Option<&'a [u8]>,
}

/// Splits an Annex-B byte stream into NAL units, without start codes and zero padding.
///
/// Bytes before the first start code are ignored. NAL units still contain their emulation
/// prevention bytes.
#[must_use]
pub fn nal_units(stream: &[u8]) -> NalUnits<'_> {
    NalUnits {
        rest: find_start_code(stream).map(|start| &stream[start + 3..]),
    }
}

impl<'a> Iterator for NalUnits<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            let rest = self.rest?;
            let end = find_start_code(rest);
            self.rest = end.map(|end| &rest[end + 3..]);
            let nal = &rest[..end.unwrap_or(rest.len())];
            // The last byte of a NAL unit is never zero, so these zeros are padding or belong to
            // a four-byte start code.
            let len = nal.iter().rposition(|&b| b != 0).map_or(0, |last| last + 1);
            if len > 0 {
                return Some(&nal[..len]);
            }
        }
    }
}

/// Returns the index of the first `00 00 01` in `data`.
fn find_start_code(data: &[u8]) -> Option<usize> {
    let mut i = 2;
    while let Some(&byte) = data.get(i) {
        match byte {
            1 if data[i - 1] == 0 && data[i - 2] == 0 => return Some(i - 2),
            // This zero could be the first or second byte of a start code.
            0 => i += 1,
            // No start code includes this byte.
            _ => i += 3,
        }
    }
    None
}

/// Appends a start code and `rbsp` with emulation prevention bytes to `out`.
///
/// `rbsp` includes the NAL unit header.
pub(crate) fn write_nal(rbsp: &[u8], out: &mut Vec<u8>) {
    out.reserve(START_CODE.len() + rbsp.len() + rbsp.len() / 64);
    out.extend(START_CODE);
    let mut zeros = 0;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
}

/// A slice header written for hardware encoders that append the slice data themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSliceHeader {
    /// Start code, NAL unit header, and slice header, including emulation prevention bytes. The
    /// unused low bits of the last byte are zero.
    pub data: Vec<u8>,
    /// Number of bits used in [`data`](Self::data). The slice data starts at this bit.
    pub bit_length: usize,
}

impl PackedSliceHeader {
    pub(crate) fn new(writer: BitWriter) -> Self {
        use super::syntax::Syntax;
        let unused_bits = writer.position().wrapping_neg() % 8;
        let mut data = Vec::new();
        write_nal(&writer.into_bytes(), &mut data);
        Self {
            bit_length: data.len() * 8 - unused_bits,
            data,
        }
    }
}

/// Location of the slice data in a NAL unit, which hardware decoders need.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SliceDataPosition {
    /// Bits before the slice data, including the NAL unit header but not counting emulation
    /// prevention bytes.
    pub header_bits: usize,
    /// Number of emulation prevention bytes within those bits.
    pub emulation_prevention_bytes: usize,
}

impl SliceDataPosition {
    pub(crate) fn of(reader: &BitReader<'_>) -> Self {
        use super::syntax::Syntax;
        Self {
            header_bits: reader.position(),
            emulation_prevention_bytes: reader.skipped_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::syntax::Syntax;
    use super::*;

    #[test]
    fn splits_annex_b_streams() {
        let stream = [
            9, 0, 0, 0, 1, 0x67, 1, 0, 0, 1, 0x68, 0, 2, 0, 0, 0, 0, 1, 0, 0, 1, 0x65, 0, 0, 3,
        ];
        let nals: Vec<_> = nal_units(&stream).collect();
        assert_eq!(nals, [&[0x67, 1][..], &[0x68, 0, 2], &[0x65, 0, 0, 3]]);
        assert_eq!(nal_units(&[]).count(), 0);
        assert_eq!(nal_units(&[0, 0, 1]).count(), 0);
        assert_eq!(nal_units(&[1, 2, 3, 4]).count(), 0);
    }

    #[test]
    fn emulation_prevention_round_trips() {
        let mut rbsp = vec![0x65];
        for tail in 0..=4 {
            rbsp.extend([0, 0, tail, 0, 0, 0, 0, tail, 7]);
        }
        let mut stream = Vec::new();
        write_nal(&rbsp, &mut stream);
        let nals: Vec<_> = nal_units(&stream).collect();
        assert_eq!(nals.len(), 1);
        assert!(
            nals[0]
                .windows(3)
                .all(|w| w[0] != 0 || w[1] != 0 || w[2] > 2)
        );

        let mut reader = BitReader::new_nal(nals[0]);
        for &expected in &rbsp {
            assert_eq!(reader.bits("byte", 8, 0), Ok(expected.into()));
        }
        assert!(reader.bits("end", 1, 0).is_err());
        assert_eq!(reader.skipped_bytes(), nals[0].len() - rbsp.len());
    }
}

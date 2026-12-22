//! Bit-level reading and writing of header syntax.
//!
//! Each header is described by one function that is generic over [`Syntax`]. Run with a
//! [`BitReader`] it parses the header into a struct, and run with a [`BitWriter`] it writes the
//! struct, so the two directions cannot disagree about the format.

use std::ops::RangeInclusive;

use crate::error::{Error, Result};

/// Integers that can hold a syntax element.
pub(crate) trait Int: Copy + TryFrom<i64> + Into<i64> {}
impl<T: Copy + TryFrom<i64> + Into<i64>> Int for T {}

/// Converts a value that was read to the type of its field.
fn convert<T: Int>(name: &'static str, value: i64) -> Result<T> {
    T::try_from(value).map_err(|_| Error::InvalidSyntax {
        element: name,
        value,
    })
}

/// Returns an error unless `value` is in `range`.
pub(crate) fn check(name: &'static str, value: i64, range: RangeInclusive<i64>) -> Result<()> {
    if range.contains(&value) {
        Ok(())
    } else {
        Err(Error::InvalidSyntax {
            element: name,
            value,
        })
    }
}

/// Returns the number of bits needed for values below `count`: `Ceil(Log2(count))`.
pub(crate) fn ceil_log2(count: u32) -> u32 {
    count.max(1).next_power_of_two().trailing_zeros()
}

/// A bitstream that syntax elements are read from or written to.
///
/// All methods take the value to write. Readers replace it with the value they read.
pub(crate) trait Syntax {
    /// Codes an unsigned value of `bits` (at most 32) bits.
    fn bits(&mut self, name: &'static str, bits: u32, value: i64) -> Result<i64>;

    /// Codes an unsigned Exp-Golomb value (`ue(v)`, called `uvlc()` in AV1).
    fn exp_golomb(&mut self, name: &'static str, value: i64) -> Result<i64>;

    /// Codes a signed Exp-Golomb value (`se(v)`).
    fn signed_exp_golomb(&mut self, name: &'static str, value: i64) -> Result<i64>;

    /// Codes a two's complement value of `bits` (at most 32) bits.
    fn signed_bits(&mut self, name: &'static str, bits: u32, value: i64) -> Result<i64>;

    /// Codes a non-symmetric unsigned value below `count` (`ns(n)` in AV1).
    fn non_symmetric(&mut self, name: &'static str, count: u32, value: u32) -> Result<u32>;

    /// Returns the number of bits coded so far, not counting emulation prevention bytes.
    fn position(&self) -> usize;

    /// Returns whether an optional tail of an H.264 or HEVC header follows. Writers return
    /// `present`.
    fn more_rbsp_data(&self, present: bool) -> bool;

    /// Codes an unsigned value of `bits` bits.
    fn u<T: Int>(&mut self, name: &'static str, bits: u32, value: &mut T) -> Result<()> {
        *value = convert(name, self.bits(name, bits, (*value).into())?)?;
        Ok(())
    }

    /// Codes a single-bit flag.
    fn flag(&mut self, name: &'static str, value: &mut bool) -> Result<()> {
        *value = self.bits(name, 1, (*value).into())? != 0;
        Ok(())
    }

    /// Codes an unsigned Exp-Golomb value of at most `max`.
    fn ue<T: Int>(&mut self, name: &'static str, value: &mut T, max: u32) -> Result<()> {
        let coded = self.exp_golomb(name, (*value).into())?;
        check(name, coded, 0..=i64::from(max))?;
        *value = convert(name, coded)?;
        Ok(())
    }

    /// Codes a signed Exp-Golomb value within `range`.
    fn se<T: Int>(
        &mut self,
        name: &'static str,
        value: &mut T,
        range: RangeInclusive<i32>,
    ) -> Result<()> {
        let coded = self.signed_exp_golomb(name, (*value).into())?;
        check(
            name,
            coded,
            i64::from(*range.start())..=i64::from(*range.end()),
        )?;
        *value = convert(name, coded)?;
        Ok(())
    }

    /// Codes a two's complement value of `bits` bits.
    fn i<T: Int>(&mut self, name: &'static str, bits: u32, value: &mut T) -> Result<()> {
        *value = convert(name, self.signed_bits(name, bits, (*value).into())?)?;
        Ok(())
    }

    /// Codes bits that must have a fixed value.
    fn fixed(&mut self, name: &'static str, bits: u32, expected: u32) -> Result<()> {
        let expected = expected.into();
        let value = self.bits(name, bits, expected)?;
        check(name, value, expected..=expected)
    }

    /// Codes reserved bits, which are written as zero and ignored when reading.
    fn reserved(&mut self, name: &'static str, bits: u32) -> Result<()> {
        self.bits(name, bits, 0).map(drop)
    }

    /// Codes the flag that tells if an optional structure is present, and creates or removes
    /// `value` to match it. Returns the structure, whose syntax the caller has to code next.
    fn option<'a, T: Default>(
        &mut self,
        name: &'static str,
        value: &'a mut Option<T>,
    ) -> Result<Option<&'a mut T>> {
        let mut present = value.is_some();
        self.flag(name, &mut present)?;
        if !present {
            *value = None;
        } else if value.is_none() {
            *value = Some(T::default());
        }
        Ok(value.as_mut())
    }
}

/// Reads syntax elements from a NAL unit or an OBU.
#[derive(Clone, Copy)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Index of the next byte to load from `data`.
    next: usize,
    /// The loaded byte, of which the lowest `bits_left` bits have not been read.
    current: u8,
    bits_left: u32,
    position: usize,
    /// Whether `data` contains emulation prevention bytes, which are skipped.
    escaped: bool,
    /// Number of zero bytes directly before `next`.
    zeros: u32,
    skipped: usize,
}

impl<'a> BitReader<'a> {
    /// Reads plain bytes (AV1).
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            next: 0,
            current: 0,
            bits_left: 0,
            position: 0,
            escaped: false,
            zeros: 0,
            skipped: 0,
        }
    }

    /// Reads a NAL unit and skips its emulation prevention bytes (H.264 and HEVC).
    pub(crate) fn new_nal(nal: &'a [u8]) -> Self {
        Self {
            escaped: true,
            ..Self::new(nal)
        }
    }

    /// Returns the number of emulation prevention bytes skipped so far.
    pub(crate) fn skipped_bytes(&self) -> usize {
        self.skipped
    }

    /// Makes the data end at byte `end`.
    pub(crate) fn truncate(&mut self, end: usize) {
        self.data = &self.data[..end];
    }

    /// Skips the bits up to the next byte boundary.
    pub(crate) fn align(&mut self) {
        self.position += std::mem::take(&mut self.bits_left) as usize;
    }

    /// Reads an integer of up to eight bytes with seven bits each (`leb128()` in AV1).
    pub(crate) fn leb128(&mut self, name: &'static str) -> Result<u32> {
        let start = self.position;
        let mut value = 0;
        for i in 0..8 {
            let byte = u64::from(self.take(name, 8)?);
            value |= (byte & 0x7f) << (7 * i);
            if byte & 0x80 == 0 {
                self.record(name, start, value as i64);
                return convert(name, value as i64);
            }
        }
        Err(Error::InvalidSyntax {
            element: name,
            value: value as i64,
        })
    }

    fn load_byte(&mut self) -> Option<()> {
        let mut byte = *self.data.get(self.next)?;
        if self.escaped && self.zeros >= 2 && byte == 3 {
            self.next += 1;
            self.skipped += 1;
            self.zeros = 0;
            byte = *self.data.get(self.next)?;
        }
        self.next += 1;
        self.zeros = if byte == 0 { self.zeros + 1 } else { 0 };
        self.current = byte;
        self.bits_left = 8;
        Some(())
    }

    fn take(&mut self, name: &'static str, bits: u32) -> Result<u32> {
        debug_assert!(bits <= 32);
        let mut value = 0u64;
        let mut missing = bits;
        while missing > 0 {
            if self.bits_left == 0 {
                self.load_byte().ok_or(Error::Truncated { element: name })?;
            }
            let count = missing.min(self.bits_left);
            self.bits_left -= count;
            let chunk = (u32::from(self.current) >> self.bits_left) & ((1 << count) - 1);
            value = (value << count) | u64::from(chunk);
            missing -= count;
        }
        self.position += bits as usize;
        Ok(value as u32)
    }

    fn take_exp_golomb(&mut self, name: &'static str) -> Result<u32> {
        let mut zeros = 0;
        while self.take(name, 1)? == 0 {
            zeros += 1;
            if zeros == 32 {
                // The largest value that fits, 2^32 - 2, has 31 leading zeros.
                return Err(Error::InvalidSyntax {
                    element: name,
                    value: i64::from(u32::MAX),
                });
            }
        }
        Ok(((1u32 << zeros) - 1) + self.take(name, zeros)?)
    }

    /// Reports an element that started at bit `start` to the oracle tests.
    fn record(&self, name: &'static str, start: usize, value: i64) {
        #[cfg(all(
            feature = "ffmpeg-oracle",
            any(target_os = "linux", target_os = "windows")
        ))]
        crate::ffmpeg_oracle::record_element(name, start, self.position - start, value);
        #[cfg(not(all(
            feature = "ffmpeg-oracle",
            any(target_os = "linux", target_os = "windows")
        )))]
        let _ = (name, start, value);
    }
}

impl Syntax for BitReader<'_> {
    fn bits(&mut self, name: &'static str, bits: u32, _: i64) -> Result<i64> {
        let start = self.position;
        let value = self.take(name, bits)?.into();
        self.record(name, start, value);
        Ok(value)
    }

    fn exp_golomb(&mut self, name: &'static str, _: i64) -> Result<i64> {
        let start = self.position;
        let value = self.take_exp_golomb(name)?.into();
        self.record(name, start, value);
        Ok(value)
    }

    fn signed_exp_golomb(&mut self, name: &'static str, _: i64) -> Result<i64> {
        let start = self.position;
        let code = i64::from(self.take_exp_golomb(name)?);
        let value = if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -(code / 2)
        };
        self.record(name, start, value);
        Ok(value)
    }

    fn signed_bits(&mut self, name: &'static str, bits: u32, _: i64) -> Result<i64> {
        let start = self.position;
        let raw = i64::from(self.take(name, bits)?);
        let value = if bits > 0 && raw >> (bits - 1) != 0 {
            raw - (1 << bits)
        } else {
            raw
        };
        self.record(name, start, value);
        Ok(value)
    }

    fn non_symmetric(&mut self, name: &'static str, count: u32, _: u32) -> Result<u32> {
        let start = self.position;
        let width = u32::BITS - count.leading_zeros();
        let short_codes = ((1u64 << width) - u64::from(count)) as u32;
        let mut value = self.take(name, width.saturating_sub(1))?;
        if value >= short_codes {
            value = (value << 1) + self.take(name, 1)? - short_codes;
        }
        self.record(name, start, value.into());
        Ok(value)
    }

    fn position(&self) -> usize {
        self.position
    }

    fn more_rbsp_data(&self, _: bool) -> bool {
        // The last one bit is the stop bit, so there is data before it unless it comes next.
        let mut rest = *self;
        rest.take("", 1).is_ok() && std::iter::from_fn(|| rest.take("", 1).ok()).any(|bit| bit != 0)
    }
}

/// Writes syntax elements into a byte buffer, without emulation prevention bytes.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    position: usize,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns the written bytes. Unwritten bits of the last byte are zero.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn put(&mut self, bits: u32, value: u32) {
        for bit in (0..bits).rev() {
            if self.position.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (value >> bit) & 1 != 0
                && let Some(last) = self.bytes.last_mut()
            {
                *last |= 0x80 >> (self.position % 8);
            }
            self.position += 1;
        }
    }

    fn put_exp_golomb(&mut self, name: &'static str, value: i64) -> Result<()> {
        check(name, value, 0..=i64::from(u32::MAX) - 1)?;
        let code = value as u32 + 1;
        self.put(code.ilog2(), 0);
        self.put(code.ilog2() + 1, code);
        Ok(())
    }

    /// Writes a one bit and then zeros up to the next byte boundary, which ends a header.
    pub(crate) fn trailing_bits(&mut self) {
        self.put(1, 1);
        self.align();
    }

    /// Writes zeros up to the next byte boundary.
    pub(crate) fn align(&mut self) {
        self.position = self.position.next_multiple_of(8);
    }
}

impl Syntax for BitWriter {
    fn bits(&mut self, name: &'static str, bits: u32, value: i64) -> Result<i64> {
        check(name, value, 0..=(1 << bits) - 1)?;
        self.put(bits, value as u32);
        Ok(value)
    }

    fn exp_golomb(&mut self, name: &'static str, value: i64) -> Result<i64> {
        self.put_exp_golomb(name, value)?;
        Ok(value)
    }

    fn signed_exp_golomb(&mut self, name: &'static str, value: i64) -> Result<i64> {
        let code = if value > 0 { 2 * value - 1 } else { -2 * value };
        self.put_exp_golomb(name, code)?;
        Ok(value)
    }

    fn signed_bits(&mut self, name: &'static str, bits: u32, value: i64) -> Result<i64> {
        let half = (1i64 << bits) / 2;
        check(name, value, -half..=half - 1)?;
        self.put(bits, value as u32 & (((1u64 << bits) - 1) as u32));
        Ok(value)
    }

    fn non_symmetric(&mut self, name: &'static str, count: u32, value: u32) -> Result<u32> {
        check(name, value.into(), 0..=i64::from(count) - 1)?;
        let width = u32::BITS - count.leading_zeros();
        let short_codes = ((1u64 << width) - u64::from(count)) as u32;
        if value < short_codes {
            self.put(width - 1, value);
        } else {
            self.put(width, value + short_codes);
        }
        Ok(value)
    }

    fn position(&self) -> usize {
        self.position
    }

    fn more_rbsp_data(&self, present: bool) -> bool {
        present
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_codes_round_trip() {
        let unsigned = [0, 1, 2, 7, 8, 254, 255, 65_535, i64::from(u32::MAX) - 1];
        let signed = [
            0,
            1,
            -1,
            2,
            -2,
            127,
            -128,
            i64::from(i32::MAX),
            -i64::from(i32::MAX),
        ];
        let mut writer = BitWriter::new();
        writer.bits("bits", 3, 5).unwrap();
        for value in unsigned {
            writer.exp_golomb("ue", value).unwrap();
            writer.bits("bits", 32, value).unwrap();
        }
        for value in signed {
            writer.signed_exp_golomb("se", value).unwrap();
            writer.signed_bits("i", 32, value).unwrap();
        }
        for count in 1..20 {
            for value in 0..count {
                writer.non_symmetric("ns", count, value).unwrap();
            }
        }
        let bytes = writer.into_bytes();
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.bits("bits", 3, 0), Ok(5));
        for value in unsigned {
            assert_eq!(reader.exp_golomb("ue", 0), Ok(value));
            assert_eq!(reader.bits("bits", 32, 0), Ok(value));
        }
        for value in signed {
            assert_eq!(reader.signed_exp_golomb("se", 0), Ok(value));
            assert_eq!(reader.signed_bits("i", 32, 0), Ok(value));
        }
        for count in 1..20 {
            for value in 0..count {
                assert_eq!(reader.non_symmetric("ns", count, 0), Ok(value));
            }
        }
    }

    #[test]
    fn invalid_codes_are_rejected() {
        // 32 or more leading zeros don't fit into 32 bits.
        assert!(BitReader::new(&[0; 16]).exp_golomb("ue", 0).is_err());
        assert_eq!(
            BitReader::new(&[1]).exp_golomb("ue", 0),
            Err(Error::Truncated { element: "ue" })
        );
        assert!(
            BitReader::new(&[0b0010_0000])
                .ue("ue", &mut 0u8, 2)
                .is_err()
        );
        assert!(BitWriter::new().ue("ue", &mut 3u8, 2).is_err());
        assert!(BitWriter::new().u("u", 2, &mut 4u8).is_err());
        assert!(BitWriter::new().signed_bits("i", 4, 8).is_err());
        assert!(BitWriter::new().exp_golomb("ue", u32::MAX.into()).is_err());
        assert!(BitWriter::new().exp_golomb("ue", -1).is_err());
    }

    #[test]
    fn more_rbsp_data_ignores_trailing_bits() {
        let more = |data: &[u8], read| {
            let mut reader = BitReader::new_nal(data);
            reader.bits("", read, 0).unwrap();
            reader.more_rbsp_data(false)
        };
        assert!(!more(&[0b1010_1000], 4));
        assert!(more(&[0b1010_1000], 2));
        assert!(more(&[0b1010_0100], 4));
        assert!(!more(&[0xff, 0x80], 8));
        assert!(!more(&[0xff, 0x80, 0, 0, 3], 8));
        assert!(more(&[0xff, 0x80, 1], 8));
        assert!(!more(&[0xff], 8));
    }
}

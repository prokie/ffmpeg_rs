//! Test streams and comparisons shared by all codecs.

use std::fs::File;

use ffmpeg_rs::bitstream::PackedSliceHeader;
use ffmpeg_rs::ffmpeg_oracle::{
    EncoderOptions, OracleEncoder, SyntaxElement, capture_log, record_syntax, trace_headers,
};
use ffmpeg_rs::{Codec, CpuFrame, DecodedFrame, EncodedPacket, PixelFormat};

/// Returns the file that is locked while the video hardware is used.
pub fn lock_file() -> File {
    File::create(concat!(env!("CARGO_TARGET_TMPDIR"), "/hardware.lock")).unwrap()
}

/// Waits until no other test uses the video hardware, also in other processes, and keeps it reserved
/// until the result is dropped. Video drivers can hang if several encoders run at the same time.
pub fn lock_hardware() -> File {
    let file = lock_file();
    file.lock().unwrap();
    file
}

/// Encoder defaults for tests: keyframes every 12 frames and no B-frames.
pub const DEFAULTS: EncoderOptions<'static> = EncoderOptions {
    name: "",
    width: 320,
    height: 180,
    format: PixelFormat::Yuv420p,
    gop_size: 12,
    max_b_frames: 0,
    private: &[],
};

/// An encoded [`clip`].
pub struct Stream {
    /// Encoder settings, for error messages.
    pub name: String,
    pub size: (u32, u32),
    /// Packets in decoding order.
    pub packets: Vec<EncodedPacket>,
}

/// Encodes a clip of `count` frames with each of the `configs` that this machine supports.
pub fn encode_streams(configs: &[EncoderOptions<'_>], count: usize) -> Vec<Stream> {
    std::thread::scope(|scope| {
        let threads: Vec<_> = configs
            .iter()
            .map(|options| scope.spawn(move || encode(options, count)))
            .collect();
        let streams = threads.into_iter().zip(configs);
        streams
            .filter_map(|(thread, options)| {
                Some(Stream {
                    name: format!("{options:?}"),
                    size: (options.width, options.height),
                    packets: thread.join().unwrap()?,
                })
            })
            .collect()
    })
}

/// Returns a clip with a moving pattern that fades in, so that encoders use motion, several
/// references, and weighted prediction.
pub fn clip(width: u32, height: u32, format: PixelFormat, count: usize) -> Vec<CpuFrame> {
    let frame = |index: usize| {
        let mut frame = CpuFrame::new(width, height, format).unwrap();
        for p in 0..frame.plane_count() {
            let stride = frame.stride(p);
            for (i, sample) in frame.plane_mut(p).iter_mut().enumerate() {
                let (x, y) = (i % stride + index * 3, i / stride + index);
                let pattern = ((x / 8 * 37) ^ (y / 8 * 59)) % 160 + x % 8;
                *sample = if p == 0 {
                    16 + (pattern * (index % 16 + 8) / 24) as u8
                } else {
                    64 + (pattern / 2) as u8
                };
            }
        }
        frame
    };
    (0..count).map(frame).collect()
}

/// Encodes a [`clip`] and returns the packets in decoding order.
///
/// Returns `None` for hardware encoders that are not available on this machine.
pub fn encode(options: &EncoderOptions<'_>, count: usize) -> Option<Vec<EncodedPacket>> {
    encode_frames(
        options,
        &clip(options.width, options.height, options.format, count),
    )
}

/// Like [`encode`], but with other frames.
pub fn encode_frames(
    options: &EncoderOptions<'_>,
    frames: &[CpuFrame],
) -> Option<Vec<EncodedPacket>> {
    let is_hardware = ["_vaapi", "_amf", "_mf", "_nvenc"]
        .iter()
        .any(|suffix| options.name.ends_with(suffix));
    let _guard = is_hardware.then(lock_hardware);
    let (encoder, log) = capture_log(|| OracleEncoder::new(options));
    let mut encoder = match encoder {
        Ok(encoder) => encoder,
        Err(error) if is_hardware => {
            eprintln!("skipped {}: {error}", options.name);
            return None;
        }
        Err(error) => panic!("{options:?}: {error}, {log:?}"),
    };
    let packets = encoder.encode_all(frames).unwrap();
    assert_eq!(packets.len(), frames.len(), "{options:?}");
    Some(packets)
}

/// Joins streams into one that changes its resolution and format at keyframes.
pub fn join(streams: &[Stream]) -> Vec<EncodedPacket> {
    let mut packets = Vec::new();
    for (i, stream) in streams.iter().enumerate() {
        packets.extend(stream.packets.iter().cloned().map(|mut packet| {
            // Every stream is shorter than one second.
            packet.pts_us += i as u64 * 1_000_000;
            packet
        }));
    }
    packets
}

/// Returns the timestamp and size of a frame.
pub fn time_and_size(frame: &DecodedFrame) -> (u64, (u32, u32)) {
    (frame.pts_us, (frame.frame.width(), frame.frame.height()))
}

/// Checks that parsing `units` reads exactly the syntax elements that FFmpeg finds in `packets`.
///
/// `parse` parses one unit and returns whether all of its headers are supposed to be parsed. For
/// other units, only the elements that were read are compared.
pub fn assert_same_syntax(
    codec: Codec,
    packets: &[EncodedPacket],
    units: &[&[u8]],
    mut parse: impl FnMut(&[u8]) -> bool,
) {
    let packets: Vec<&[u8]> = packets.iter().map(|p| &*p.data).collect();
    let expected = trace_headers(codec, &packets).unwrap();
    assert_eq!(units.len(), expected.len(), "number of units");
    for (i, (unit, expected)) in units.iter().zip(&expected).enumerate() {
        let (is_complete, actual) = record_syntax(|| parse(unit));
        assert_same_elements(i, &actual, expected, is_complete);
    }
}

fn assert_same_elements(
    unit: usize,
    actual: &[SyntaxElement],
    expected: &[SyntaxElement],
    is_complete: bool,
) {
    let is_padding = |e: &SyntaxElement| {
        e.len == 0
            || matches!(
                &*e.name,
                "rbsp_stop_one_bit"
                    | "rbsp_alignment_zero_bit"
                    | "alignment_bit_equal_to_one"
                    | "alignment_bit_equal_to_zero"
                    | "trailing_one_bit"
                    | "trailing_zero_bit"
                    | "zero_bit"
                    | "cabac_alignment_one_bit"
            )
    };
    let mut expected = expected.iter().filter(|e| !is_padding(e)).peekable();
    let mut previous = "start";
    let mut actual = actual.iter().filter(|e| !is_padding(e));
    while let Some(element) = actual.next() {
        let context = format!("unit {unit}, after {previous}: read {element:?}");
        let first = expected
            .next()
            .unwrap_or_else(|| panic!("{context}, but FFmpeg reads nothing more"));
        assert_eq!(first.position, element.position, "{context} not {first:?}");
        let sum_of = match &*first.name {
            "tile_cols_log2" => Some("increment_tile_cols_log2"),
            "tile_rows_log2" => Some("increment_tile_rows_log2"),
            "tx_mode" => Some("tx_mode_select"),
            "lr_unit_shift" => Some("lr_unit_shift"),
            "subexp_more_bits" => Some("subexp_more_bits"),
            _ => None,
        };
        if let Some(name) = sum_of {
            // FFmpeg shows the sum of these flags as one element.
            assert_eq!(element.name, name);
            let mut len = element.len;
            while len < first.len {
                len += actual.next().unwrap_or_else(|| panic!("{context}")).len;
            }
            assert_eq!(len, first.len, "{context}");
            previous = &element.name;
            continue;
        }
        if first.len == element.len {
            // FFmpeg names these elements differently.
            let name = match &*first.name {
                "scaling_list_delta_coeff" => "scaling_list_delta_coef",
                "golden_frame_idx" => "gold_frame_idx",
                "delta_frame_id_minus1" => "delta_frame_id_minus_1",
                "tile_size_bytes_minus1" => "tile_size_bytes_minus_1",
                "chroma_offset_l0" if element.name.starts_with("delta_") => {
                    "delta_chroma_offset_l0"
                }
                "chroma_offset_l1" if element.name.starts_with("delta_") => {
                    "delta_chroma_offset_l1"
                }
                name => name,
            };
            assert_eq!(
                (&*element.name, element.value),
                (name, first.value),
                "{context} not {first:?}"
            );
        } else {
            // Reserved bits and constraint flags, which are grouped differently.
            let (mut ours, mut our_len) = (i128::from(element.value), element.len);
            let (mut theirs, mut their_len) = (i128::from(first.value), first.len);
            while our_len != their_len {
                let (value, len, next) = if our_len < their_len {
                    (&mut ours, &mut our_len, actual.next())
                } else {
                    (&mut theirs, &mut their_len, expected.next())
                };
                let next = next.unwrap_or_else(|| panic!("{context}"));
                *value = *value << next.len | i128::from(next.value);
                *len += next.len;
            }
            assert_eq!(ours, theirs, "{context}");
        }
        previous = &element.name;
    }
    if is_complete {
        assert_eq!(expected.next(), None, "unit {unit}, after {previous}");
    }
}

/// Deterministic pseudo-random numbers.
pub struct Random(u64);

impl Random {
    pub fn new() -> Self {
        Self(0x9E37_79B9_7F4A_7C15)
    }

    /// Returns a number below `limit`.
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as usize % limit
    }

    /// Returns true once in `n` times.
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// Calls `parse` with corrupted copies of `packets`, which must not make it panic.
pub fn corrupt(packets: &[EncodedPacket], mut parse: impl FnMut(&[u8])) {
    let mut random = Random::new();
    for _ in 0..400 {
        for packet in packets {
            // Most of the headers are at the start of the packet.
            let mut data = packet.data.clone();
            data.truncate(400);
            for _ in 0..random.below(4) {
                let i = random.below(data.len());
                data[i] = if random.one_in(2) {
                    data[i] ^ (1 << random.below(8))
                } else {
                    [0, 0xff, random.below(256) as u8][random.below(3)]
                };
            }
            if random.one_in(4) {
                data.truncate(random.below(data.len()));
            }
            parse(&data);
        }
    }
}

/// Appends slice data to a slice header, like a hardware encoder does.
pub struct SliceWriter {
    /// Unescaped bytes of the NAL unit.
    bytes: Vec<u8>,
    bit_length: usize,
}

impl SliceWriter {
    pub fn new(header: &PackedSliceHeader) -> Self {
        let mut bytes = Vec::new();
        let mut zeros = 0;
        for &byte in &header.data[4..] {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            bytes.push(byte);
        }
        let unused_bits = header.data.len() * 8 - header.bit_length;
        Self {
            bit_length: bytes.len() * 8 - unused_bits,
            bytes,
        }
    }

    pub fn bits(&mut self, count: u32, value: u32) {
        for bit in (0..count).rev() {
            self.bytes.resize(self.bit_length / 8 + 1, 0);
            self.bytes[self.bit_length / 8] |=
                ((value >> bit & 1) as u8) << (7 - self.bit_length % 8);
            self.bit_length += 1;
        }
    }

    pub fn ue(&mut self, value: u32) {
        let len = (value + 1).ilog2();
        self.bits(2 * len + 1, value + 1);
    }

    /// Writes zeros up to the next byte boundary.
    pub fn align(&mut self) {
        self.bit_length = self.bit_length.next_multiple_of(8);
    }

    /// Writes bytes at a byte boundary.
    pub fn bytes(&mut self, data: &[u8]) {
        assert_eq!(self.bit_length, self.bytes.len() * 8);
        self.bytes.extend(data);
        self.bit_length += data.len() * 8;
    }

    /// Writes a block of samples with the same value at a byte boundary.
    pub fn solid(&mut self, value: u8, count: usize) {
        self.bytes(&vec![value; count]);
    }

    /// Writes the trailing bits and returns the NAL unit with start code and emulation prevention.
    pub fn finish(mut self) -> Vec<u8> {
        self.bits(1, 1);
        let mut out = vec![0, 0, 0, 1];
        let mut zeros = 0;
        for byte in self.bytes {
            if zeros == 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        out
    }
}

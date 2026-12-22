//! AV1 streams with generated headers, which use the reference frames in ways that encoders don't.

use std::sync::Arc;

use ffmpeg_rs::bitstream::av1::{
    Dpb, Frame, FrameHeader, FrameIdLengths, FrameSize, FrameType, GlobalMotion, GlobalMotionType,
    ObuType, PRIMARY_REF_NONE, Parser, QuantizationParams, SequenceHeader, ShowExistingFrame,
    TileInfo, Unit, obus,
};
use ffmpeg_rs::ffmpeg_oracle::{EncoderOptions, OracleDecoder, OracleEncoder};
use ffmpeg_rs::{Codec, CpuFrame, EncodedPacket, Error, PixelFormat};

use crate::common::{DEFAULTS, Random, clip};

/// Largest size in the generated streams. A frame is one block if it's larger than half of that.
const MAX_SIZE: u32 = 64;

/// Temporal delimiter with size field.
const TEMPORAL_DELIMITER: [u8; 2] = [ObuType::TEMPORAL_DELIMITER.0 << 3 | 2, 0];

/// An encoded intra frame.
struct IntraFrame {
    frame: Arc<Frame>,
    tile: Vec<u8>,
    /// Decoded luma of the first pixel.
    luma: u8,
}

/// Encodes every picture as a keyframe with one tile.
fn encode_intra_frames(pictures: &[CpuFrame]) -> Vec<IntraFrame> {
    let options = EncoderOptions {
        name: "libaom-av1",
        width: pictures[0].width(),
        height: pictures[0].height(),
        private: &[
            ("cpu-used", "8"),
            ("lag-in-frames", "0"),
            ("aom-params", "sb-size=64"),
        ],
        ..DEFAULTS
    };
    let mut encoder = OracleEncoder::new(&options).unwrap();
    let mut decoder = OracleDecoder::new(Codec::Av1).unwrap();
    let mut packets = Vec::new();
    for (i, picture) in pictures.iter().enumerate() {
        packets.extend(encoder.encode(&picture.as_ref(), i as u64, true).unwrap());
    }
    packets.extend(encoder.flush().unwrap());
    let mut parser = Parser::new();
    let convert = |packet: &EncodedPacket| {
        let decoded = decoder.decode(&packet.data, 0).unwrap();
        for obu in obus(&packet.data).map(Result::unwrap) {
            if let Unit::Frame(frame, Some(tiles)) = parser.parse(obu).unwrap() {
                assert!(frame.header.is_keyframe());
                return IntraFrame {
                    frame,
                    tile: obu[tiles.tiles[0].clone()].to_vec(),
                    luma: decoded[0].frame.plane(0)[0],
                };
            }
        }
        panic!("packet without frame");
    };
    packets.iter().map(convert).collect()
}

/// Encoder for the few symbols of a tile (section 8.2). The code is a number in the interval from
/// `low` to `low + range`, which every symbol makes smaller.
struct SymbolWriter {
    low: u128,
    range: u32,
    /// Number of bits after the first 15.
    shift: u32,
}

impl SymbolWriter {
    fn new() -> Self {
        Self {
            low: 0,
            range: 1 << 15,
            shift: 0,
        }
    }

    /// Encodes `symbol` with the given cumulative probabilities, which end with 32768.
    fn symbol(&mut self, cdf: &[u32], symbol: usize) {
        // Lower end of the part of the range that belongs to a symbol, counted from the top.
        let end = |symbol: usize| {
            let probability = (32_768 - cdf[symbol]) >> 6;
            (((self.range >> 8) * probability) >> 1) + 4 * (cdf.len() - symbol - 1) as u32
        };
        let previous = symbol.checked_sub(1).map_or(self.range, end);
        self.low += u128::from(self.range - previous);
        self.range = previous - end(symbol);
        let shift = 15 - self.range.ilog2();
        self.low <<= shift;
        self.range <<= shift;
        self.shift += shift;
    }

    /// Encodes a symbol with two values, of which the first has the given probability.
    fn bit(&mut self, probability: u32, value: bool) {
        self.symbol(&[probability, 32_768], value.into());
    }

    fn finish(self) -> Vec<u8> {
        // The last 15 bits that the decoder reads have to be a one and zeros.
        let (trailing, unit) = (1 << 14, 1 << 15);
        let code = (self.low - trailing.min(self.low)).next_multiple_of(unit) + trailing;
        assert!((self.low..self.low + u128::from(self.range)).contains(&code));
        let bits = 15 + self.shift;
        let len = bits.div_ceil(8);
        let bytes = (code << (8 * len - bits)).to_be_bytes();
        bytes[16 - len as usize..].to_vec()
    }
}

/// References that a generated inter frame copies.
#[derive(Debug, Clone, Copy)]
enum Prediction {
    /// Entry of `ref_frame_idx`.
    Single(usize),
    /// Average of the frames for skip mode.
    SkipMode,
}

/// Returns a tile with one block of 64x64 pixels that has no motion except for the global motion.
///
/// The numbers are the default probabilities for blocks without neighbors (section 9.3). Every
/// symbol is coded once, so adapting the probabilities would have no effect.
fn copy_tile(header: &FrameHeader, prediction: Prediction) -> Vec<u8> {
    const PARTITION: [u32; 10] = [
        20_137, 21_547, 23_078, 29_566, 29_837, 30_261, 30_524, 30_892, 31_724, 32_768,
    ];
    const SINGLE_REF: [u32; 6] = [16_973, 16_751, 19_647, 24_773, 11_014, 15_087];
    let mut writer = SymbolWriter::new();
    writer.symbol(&PARTITION, 0);
    let is_skip_mode = matches!(prediction, Prediction::SkipMode);
    if header.skip_mode_present {
        writer.bit(32_621, is_skip_mode);
    }
    let Prediction::Single(reference) = prediction else {
        assert!(header.skip_mode_present);
        return writer.finish();
    };
    writer.bit(31_671, true); // skip
    writer.bit(806, true); // is_inter
    if header.reference_select {
        writer.bit(24_035, false); // comp_mode
    }
    // Number and value of each `single_ref_p` element.
    let path: &[(usize, bool)] = match reference {
        0 => &[(1, false), (3, false), (4, false)],
        1 => &[(1, false), (3, false), (4, true)],
        2 => &[(1, false), (3, true), (5, false)],
        3 => &[(1, false), (3, true), (5, true)],
        4 => &[(1, true), (2, false), (6, false)],
        5 => &[(1, true), (2, false), (6, true)],
        _ => &[(1, true), (2, true)],
    };
    for &(number, value) in path {
        writer.bit(SINGLE_REF[number - 1], value);
    }
    writer.bit(24_035, true); // new_mv, which is zero for new motion vectors
    writer.bit(2_175, false); // zero_mv, which is zero for global motion
    writer.finish()
}

/// Writes frames like an encoder and keeps the headers of the reference frames.
struct Writer {
    sequence: Arc<SequenceHeader>,
    references: Dpb<Arc<Frame>>,
}

impl Writer {
    /// Returns the frame header with all inferred fields.
    fn resolve(&self, header: &FrameHeader) -> Result<Arc<Frame>, Error> {
        Ok(header.write(&self.sequence, &self.references)?.frame)
    }

    fn write(&mut self, header: &FrameHeader, tile: &[u8]) -> Vec<u8> {
        let mut data = TEMPORAL_DELIMITER.to_vec();
        if header.frame_type == FrameType::Key {
            self.sequence.write(&mut data).unwrap();
        }
        let packed = header.write(&self.sequence, &self.references).unwrap();
        data.extend(packed.data);
        let is_decoded = self
            .references
            .begin_picture(&packed.frame.header, &mut Vec::new());
        if is_decoded.unwrap() {
            packed.frame.write_tile_group(&[tile], &mut data).unwrap();
            self.references
                .end_picture(packed.frame, &mut Vec::new())
                .unwrap();
        }
        data
    }
}

/// Returns an inter frame that stores nothing for later frames that depend on its symbols.
fn inter_frame() -> FrameHeader {
    FrameHeader {
        frame_type: FrameType::Inter,
        show_frame: true,
        primary_ref_frame: PRIMARY_REF_NONE,
        disable_frame_end_update_cdf: true,
        tile_info: TileInfo {
            uniform_tile_spacing_flag: true,
            ..TileInfo::default()
        },
        quantization_params: QuantizationParams {
            base_q_idx: 100,
            ..QuantizationParams::default()
        },
        ..FrameHeader::default()
    }
}

/// Generates a stream of `count` frames in random order with random references.
fn generate_headers(
    random: &mut Random,
    writer: &Writer,
    intra_frames: &[IntraFrame],
    index: usize,
) -> (FrameHeader, Vec<u8>, Option<Prediction>) {
    let sequence = &writer.sequence;
    let slots = writer.references.slots();
    let hint_bits = sequence.order_hint_info.unwrap().order_hint_bits_minus_1 + 1;
    let hint_mask = (1u32 << hint_bits) - 1;
    let common = |mut header: FrameHeader, random: &mut Random| {
        header.show_frame = !random.one_in(3);
        header.showable_frame = !random.one_in(3);
        // Up to three frames later or earlier in output order than in decoding order.
        header.order_hint = ((index + random.below(7)) as u32 & hint_mask) as u8;
        header.error_resilient_mode = random.one_in(4);
        if sequence.frame_id_lengths.is_some() {
            header.current_frame_id = index as u16 % (1 << 12);
        }
        for (hint, slot) in header.ref_order_hint.iter_mut().zip(slots) {
            *hint = slot.as_ref().map_or(0, |frame| frame.header.order_hint);
        }
        header
    };

    if index == 0 || random.one_in(5) {
        let intra = &intra_frames[random.below(intra_frames.len())];
        let mut header = common(intra.frame.header.clone(), random);
        header.disable_frame_end_update_cdf = true;
        header.refresh_frame_flags = random.below(256) as u8;
        if index == 0 || random.one_in(4) {
            header.frame_type = FrameType::Key;
            header.show_frame |= index == 0;
        } else {
            header.frame_type = FrameType::IntraOnly;
            header.refresh_frame_flags &= !(1 << random.below(8));
        }
        header.frame_size_override_flag = true;
        return (header, intra.tile.clone(), None);
    }

    let showable: Vec<usize> = (0..8)
        .filter(|&i| {
            let header = &slots[i].as_ref().unwrap().header;
            // A keyframe must only be shown once.
            header.showable_frame && (header.frame_type != FrameType::Key || !header.show_frame)
        })
        .collect();
    if !showable.is_empty() && random.one_in(8) {
        let slot = showable[random.below(showable.len())];
        let shown = &slots[slot].as_ref().unwrap().header;
        let header = FrameHeader {
            show_existing_frame: Some(ShowExistingFrame {
                frame_to_show_map_idx: slot as u8,
                display_frame_id: shown.current_frame_id,
            }),
            ..FrameHeader::default()
        };
        return (header, Vec::new(), None);
    }

    let mut header = common(inter_frame(), random);
    header.refresh_frame_flags = random.below(256) as u8;
    header.ref_frame_idx = [(); 7].map(|()| random.below(8) as u8);
    if random.one_in(12) {
        header.frame_type = FrameType::Switch;
    } else if !header.error_resilient_mode {
        header.primary_ref_frame = random.below(8) as u8;
    }
    header.interpolation_filter = random.below(5) as u8;
    header.is_motion_mode_switchable = random.one_in(2) && header.interpolation_filter != 4;
    if header.interpolation_filter == 4 {
        // Blocks would have to select a filter.
        header.interpolation_filter = 0;
    }
    header.disable_cdf_update = random.one_in(2);
    header.allow_high_precision_mv = random.one_in(2);
    header.allow_warped_motion = random.one_in(2);
    header.reduced_tx_set = random.one_in(2);
    header.tx_mode_select = random.one_in(2);

    // Even sizes above half of the maximum.
    let mut size = || MAX_SIZE - 2 * random.below(MAX_SIZE as usize / 4) as u32;
    header.size = FrameSize {
        upscaled_width: size(),
        frame_height: size(),
        render_width: size(),
        render_height: size(),
        ..FrameSize::default()
    };
    header.frame_size_override_flag = !random.one_in(3);
    header.size.render_and_frame_size_different = random.one_in(3);
    header.size.found_ref = random.one_in(2).then(|| random.below(7) as u8);
    if random.one_in(3) {
        header.size.coded_denom = Some(random.below(8) as u8);
    }
    header.frame_refs_short_signaling = random.one_in(2);
    header.reference_select = random.one_in(2);
    header.skip_mode_present = random.one_in(2);
    // Requirements that depend on the references.
    let resolved = loop {
        match writer.resolve(&header) {
            Ok(frame) if frame.header.size.frame_width > MAX_SIZE / 2 => break frame,
            // The transmitted references have to be earlier in output order to infer the others.
            Err(Error::InvalidSyntax { .. }) => header.frame_refs_short_signaling = false,
            // Too small with super-resolution.
            Ok(_) | Err(Error::InvalidDimensions { .. }) => header.size.coded_denom = None,
            Err(error) => panic!("{error}: {header:?}"),
        }
    };
    let prediction = if resolved.header.skip_mode_present && !random.one_in(4) {
        Prediction::SkipMode
    } else {
        Prediction::Single(random.below(7))
    };
    let tile = copy_tile(&resolved.header, prediction);
    (header, tile, Some(prediction))
}

/// Creates frames with several sizes and brightnesses.
fn solid_intra_frames() -> Vec<IntraFrame> {
    let mut frames = Vec::new();
    for (width, height) in [(64, 64), (34, 64), (48, 38), (62, 50)] {
        let picture = |luma| {
            let mut picture = CpuFrame::new(width, height, PixelFormat::Yuv420p).unwrap();
            for (plane, value) in [(0, luma), (1, 128), (2, 128)] {
                picture.plane_mut(plane).fill(value);
            }
            picture
        };
        frames.extend(encode_intra_frames(&[25, 60, 110, 170, 220].map(picture)));
    }
    frames
}

/// Returns the sequence header of the generated streams.
fn generated_sequence(intra_frames: &[IntraFrame]) -> SequenceHeader {
    // The tiles of the intra frames depend on the tools that the encoder enabled.
    let mut sequence = SequenceHeader::clone(&intra_frames[0].frame.sequence);
    assert_eq!(sequence.max_size(), (MAX_SIZE, MAX_SIZE));
    assert!(!sequence.use_128x128_superblock);
    sequence.enable_superres = true;
    sequence.enable_warped_motion = true;
    sequence
}

/// Predicted frames are solid too, so the decoded pixels show which references FFmpeg used.
#[test]
fn random_reference_structures_match_ffmpeg() {
    let intra_frames = solid_intra_frames();
    let mut random = Random::new();
    let mut single = [[0; 7]; 2];
    let (mut skip_modes, mut shown_existing, mut found_sizes) = (0, 0, 0);
    for stream in 0..120 {
        let mut sequence = generated_sequence(&intra_frames);
        let info = sequence.order_hint_info.as_mut().unwrap();
        info.order_hint_bits_minus_1 = 3 + random.below(5) as u8;
        if random.one_in(2) {
            sequence.frame_id_lengths = Some(FrameIdLengths {
                delta_frame_id_length_minus_2: 8,
                additional_frame_id_length_minus_1: 1,
            });
        }
        let mut writer = Writer {
            sequence: Arc::new(sequence),
            references: Dpb::new(),
        };
        let mut decoder = OracleDecoder::new(Codec::Av1).unwrap();
        let mut parser = Parser::new();
        let mut dpb: Dpb<(u8, (u32, u32))> = Dpb::new();
        for index in 0..60 {
            let (header, tile, prediction) =
                generate_headers(&mut random, &writer, &intra_frames, index);
            let context = format!("stream {stream}, frame {index}, {prediction:?}, {header:?}");
            let expected_frame = writer.resolve(&header);
            let expected_frame = expected_frame.unwrap_or_else(|e| panic!("{context}: {e}"));
            let packet = writer.write(&header, &tile);

            let mut output = Vec::new();
            for obu in obus(&packet).map(Result::unwrap) {
                let frame = match parser.parse(obu) {
                    Ok(Unit::Frame(frame, _)) => frame,
                    Ok(_) => continue,
                    Err(error) => panic!("{context}: {error}"),
                };
                assert_eq!(frame, expected_frame);
                let header = &frame.header;
                if !dpb.begin_picture(header, &mut output).unwrap() {
                    shown_existing += 1;
                    continue;
                }
                let luma = match prediction {
                    None => {
                        let same = intra_frames.iter().find(|intra| intra.tile == tile);
                        same.unwrap().luma
                    }
                    Some(Prediction::Single(i)) => {
                        single[usize::from(header.frame_refs_short_signaling)][i] += 1;
                        dpb.references(header).unwrap()[i].0
                    }
                    Some(Prediction::SkipMode) => {
                        skip_modes += 1;
                        let references = dpb.references(header).unwrap();
                        let [a, b] = header.skip_mode_frames.unwrap();
                        let [a, b] =
                            [a, b].map(|name| u16::from(references[usize::from(name) - 1].0));
                        (a + b).div_ceil(2) as u8
                    }
                };
                found_sizes += usize::from(header.size.found_ref.is_some());
                let size = (header.size.upscaled_width, header.size.frame_height);
                dpb.end_picture((luma, size), &mut output).unwrap();
            }

            let decoded = decoder.decode(&packet, index as u64);
            let decoded = decoded.unwrap_or_else(|e| panic!("{context}: {e}"));
            assert_eq!(decoded.len(), output.len(), "{context}");
            for (decoded, (luma, size)) in decoded.iter().zip(output) {
                let frame = &decoded.frame;
                assert_eq!((frame.width(), frame.height()), size, "{context}");
                assert_eq!(frame.plane(0)[0], luma, "{context}");
                assert!(
                    frame.plane(0).iter().all(|&sample| sample == luma),
                    "{context}"
                );
            }
        }
    }
    println!(
        "explicit and inferred references: {single:?}, skip mode: {skip_modes}, shown existing: \
         {shown_existing}, sizes of references: {found_sizes}"
    );
    assert!(single.iter().flatten().all(|&count| count > 50));
    assert!(skip_modes > 100 && shown_existing > 100 && found_sizes > 100);
}

/// Checks that frame ids show which references are missing: after a loss, frames are either parsed
/// like without the loss, or rejected.
#[test]
fn missing_packets_are_detected() {
    let intra_frames = solid_intra_frames();
    let mut random = Random::new();
    let mut rejected = 0;
    for _ in 0..40 {
        let mut sequence = generated_sequence(&intra_frames);
        sequence.frame_id_lengths = Some(FrameIdLengths {
            delta_frame_id_length_minus_2: 8,
            additional_frame_id_length_minus_1: 1,
        });
        let mut writer = Writer {
            sequence: Arc::new(sequence),
            references: Dpb::new(),
        };
        let packets: Vec<_> = (0..60)
            .map(|index| {
                let (header, tile, _) =
                    generate_headers(&mut random, &writer, &intra_frames, index);
                writer.write(&header, &tile)
            })
            .collect();
        let lost = 1 + random.below(20);
        let parse = |parser: &mut Parser, packet: &[u8]| {
            let mut result = None;
            for obu in obus(packet) {
                match parser.parse(obu.unwrap()) {
                    Ok(Unit::Frame(frame, _)) => result = Some(Ok(frame)),
                    Ok(_) => {}
                    // The tiles of a rejected frame are rejected too.
                    Err(error) => return Err(error),
                }
            }
            result.unwrap()
        };
        let mut parsers = [Parser::new(), Parser::new()];
        for (index, packet) in packets.iter().enumerate() {
            let expected = parse(&mut parsers[0], packet).unwrap();
            if index == lost {
                continue;
            }
            match parse(&mut parsers[1], packet) {
                Ok(frame) => assert_eq!(frame, expected),
                Err(error) => {
                    assert!(index > lost);
                    // Short signaling gives the order of the references before their ids, and an
                    // outdated reference can be in the wrong order.
                    let is_order_wrong = matches!(
                        error,
                        Error::InvalidSyntax {
                            element: "last_frame_idx" | "gold_frame_idx",
                            ..
                        }
                    );
                    assert!(is_order_wrong || error == Error::MissingReference);
                    rejected += 1;
                }
            }
        }
    }
    assert!(rejected > 100);
}

/// Global motion is coded relative to the primary reference frame. Checks that FFmpeg decodes the
/// same pixels with and without such a frame.
#[test]
fn global_motion_matches_ffmpeg() {
    let pictures = clip(MAX_SIZE, MAX_SIZE, PixelFormat::Yuv420p, 1);
    let intra = &encode_intra_frames(&pictures)[0];
    let sequence = Arc::new(generated_sequence(std::slice::from_ref(intra)));
    let mut random = Random::new();
    let mut moved_frames = 0;
    for _ in 0..30 {
        let mut writers = [(); 2].map(|()| Writer {
            sequence: Arc::clone(&sequence),
            references: Dpb::new(),
        });
        let mut decoders = [(); 2].map(|()| OracleDecoder::new(Codec::Av1).unwrap());
        let mut key = intra.frame.header.clone();
        key.disable_frame_end_update_cdf = true;
        let mut decoded_key = None;
        for (writer, decoder) in writers.iter_mut().zip(&mut decoders) {
            let packet = writer.write(&key, &intra.tile);
            let decoded = decoder.decode(&packet, 0).unwrap().remove(0);
            decoded_key = Some(decoded.frame.plane(0).to_vec());
        }
        let key_plane = decoded_key.unwrap();
        for index in 1..20 {
            let mut header = inter_frame();
            // Slot 0 keeps the keyframe, which all frames are predicted from.
            header.refresh_frame_flags = 1 << (1 + random.below(7));
            header.ref_frame_idx = [0, 1, 2, 3, 4, 5, 6 + random.below(2) as u8];
            header.order_hint = index;
            header.allow_high_precision_mv = random.one_in(2);
            header.global_motion_params = [(); 7].map(|()| random_motion(&mut random));
            let tile = copy_tile(&header, Prediction::Single(0));
            let mut primary = header.clone();
            primary.primary_ref_frame = random.below(7) as u8;
            let packets = [
                writers[0].write(&header, &tile),
                writers[1].write(&primary, &tile),
            ];
            let decoded = [0, 1].map(|i| decoders[i].decode(&packets[i], index.into()).unwrap());
            let planes = decoded.each_ref().map(|frames| frames[0].frame.plane(0));
            assert!(planes[0] == planes[1], "frame {index}: {header:?}");
            moved_frames += usize::from(planes[0] != key_plane);
        }
    }
    assert!(moved_frames > 300, "{moved_frames}");
}

fn random_motion(random: &mut Random) -> GlobalMotion {
    // Rounded to the precision of each parameter, and up to 1/16 for all except the translation.
    let mut small = || (random.below(4096) as i32 - 2048) << 1;
    let mut params = [0, 0, 65_536 + small(), small(), small(), 65_536 + small()];
    let mut translation = || (random.below(32) as i32 - 16) << 14;
    (params[0], params[1]) = (translation(), translation());
    let kind = match random.below(4) {
        0 => GlobalMotionType::Identity,
        1 => GlobalMotionType::Translation,
        2 => GlobalMotionType::RotZoom,
        _ => GlobalMotionType::Affine,
    };
    GlobalMotion { kind, params }
}

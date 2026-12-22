//! AV1 streams whose pictures are larger than the video.
//!
//! AV1 has no cropping, and some encoders only support multiples of a block size. The size of the
//! video is stored as render size then. Encoders of Media Foundation can't be told to do this, so
//! their frame headers are replaced.

use std::sync::Arc;

use crate::bitstream::av1::{Dpb, Frame, ObuType, Parser, Unit, obus};
use crate::error::{Error, Result};

/// Sets the render size of all frames of a stream.
pub(super) struct RenderSize {
    size: (u32, u32),
    parser: Parser,
    /// The headers that the next header can refer to.
    references: Dpb<Arc<Frame>>,
}

impl RenderSize {
    pub(super) fn new(size: (u32, u32)) -> Self {
        Self {
            size,
            parser: Parser::new(),
            references: Dpb::new(),
        }
    }

    /// Returns the next packet of the stream with the new render size, and without padding.
    pub(super) fn apply(&mut self, packet: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(packet.len() + 32);
        for obu in obus(packet) {
            let obu = obu?;
            match self.parser.parse(obu)? {
                Unit::Frame(frame, tiles) => {
                    let mut header = frame.header.clone();
                    let size = &mut header.size;
                    let is_different = (size.render_width, size.render_height) != self.size;
                    let frame = if is_different && header.show_existing_frame.is_none() {
                        size.render_and_frame_size_different = true;
                        (size.render_width, size.render_height) = self.size;
                        let packed = header.write(&frame.sequence, &self.references)?;
                        out.extend(&packed.data);
                        if let Some(group) = tiles {
                            if !group.is_last || group.tg_start != 0 {
                                return Err(Error::Unsupported("several AV1 tile groups"));
                            }
                            let tiles: Vec<_> =
                                group.tiles.into_iter().map(|range| &obu[range]).collect();
                            packed.frame.write_tile_group(&tiles, &mut out)?;
                        }
                        packed.frame
                    } else {
                        out.extend(obu);
                        frame
                    };
                    let mut shown = Vec::new();
                    if self.references.begin_picture(&frame.header, &mut shown)? {
                        self.references.end_picture(frame, &mut shown)?;
                    }
                }
                Unit::Other(ObuType::PADDING) => {}
                Unit::Sequence(_) | Unit::TileGroup(_) | Unit::Other(_) => out.extend(obu),
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::av1::{
        FrameHeader, FrameSize, FrameType, PRIMARY_REF_NONE, SequenceHeader,
    };

    /// Returns a keyframe and an inter frame of 320x192 pixels, whose tiles are not valid.
    fn stream() -> Vec<Vec<u8>> {
        let sequence = Arc::new(SequenceHeader::new(0, 320, 192).unwrap());
        let mut references = Dpb::new();
        let mut packets = Vec::new();
        for index in 0..2 {
            let is_keyframe = index == 0;
            let header = FrameHeader {
                frame_type: if is_keyframe {
                    FrameType::Key
                } else {
                    FrameType::Inter
                },
                show_frame: true,
                showable_frame: !is_keyframe,
                error_resilient_mode: is_keyframe,
                order_hint: index,
                primary_ref_frame: if is_keyframe { PRIMARY_REF_NONE } else { 0 },
                refresh_frame_flags: if is_keyframe { 0xff } else { 1 },
                size: FrameSize {
                    upscaled_width: 320,
                    frame_width: 320,
                    frame_height: 192,
                    render_width: 320,
                    render_height: 192,
                    ..FrameSize::default()
                },
                ..FrameHeader::default()
            };
            let mut packet = Vec::new();
            if is_keyframe {
                sequence.write(&mut packet).unwrap();
            }
            let packed = header.write(&sequence, &references).unwrap();
            packet.extend(&packed.data);
            packed
                .frame
                .write_tile_group(&[&[index, 7, 9]], &mut packet)
                .unwrap();
            // An OBU with type 15 and one byte of padding.
            packet.extend([15 << 3 | 2, 1, 0x80]);
            references
                .begin_picture(&packed.frame.header, &mut Vec::new())
                .unwrap();
            references
                .end_picture(packed.frame, &mut Vec::new())
                .unwrap();
            packets.push(packet);
        }
        packets
    }

    #[test]
    fn render_size_is_replaced() {
        let mut filter = RenderSize::new((318, 180));
        let mut parser = Parser::new();
        for (index, packet) in stream().into_iter().enumerate() {
            let packet = filter.apply(&packet).unwrap();
            let mut frames = 0;
            for obu in obus(&packet) {
                let obu = obu.unwrap();
                match parser.parse(obu).unwrap() {
                    Unit::Frame(frame, None) => {
                        let size = &frame.header.size;
                        assert_eq!((size.upscaled_width, size.frame_height), (320, 192));
                        assert_eq!((size.render_width, size.render_height), (318, 180));
                        assert_eq!(usize::from(frame.header.order_hint), index);
                        frames += 1;
                    }
                    Unit::TileGroup(group) => {
                        assert_eq!(obu[group.tiles[0].clone()], [index as u8, 7, 9]);
                    }
                    Unit::Sequence(_) => {}
                    unit => panic!("unexpected {unit:?}"),
                }
            }
            assert_eq!(frames, 1);
        }
    }

    #[test]
    fn frames_with_the_right_size_are_kept() {
        let mut filter = RenderSize::new((320, 192));
        for packet in stream() {
            let without_padding = &packet[..packet.len() - 3];
            assert_eq!(filter.apply(&packet).unwrap(), without_padding);
        }
    }
}

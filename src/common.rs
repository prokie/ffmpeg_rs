//! What the encoders and decoders of all operating systems and libraries have in common.

use std::time::Duration;

use crate::bitstream::av1::{FrameHeader, SequenceHeader};
use crate::bitstream::{CropRect, check_even_dimensions, h264, hevc};
use crate::codec::Codec;
use crate::error::{Error, Result};
use crate::frame::{CpuFrameMut, CpuFrameRef, PixelFormat};
use crate::scaler::{CpuScaler, VideoScaler};

/// Picture order counts have 32 bits, so there has to be a keyframe at some point. This takes three
/// days at 60 frames per second.
pub(crate) const MAX_KEYFRAME_INTERVAL: u32 = 1 << 24;

/// How much of the video receivers have to buffer because pictures have different sizes, in
/// milliseconds. Larger values allow larger pictures, which take longer to transmit. AMD's encoders
/// miss the bitrate by up to 50 % for values between 150 and 500.
pub(crate) const BUFFER_DURATION: u32 = 100;

/// A codec that can be encoded or decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capability {
    /// The codec.
    pub codec: Codec,
    /// Width of the largest supported picture.
    pub max_width: u32,
    /// Height of the largest supported picture.
    pub max_height: u32,
}

#[cfg(any(feature = "software-av1", feature = "software-h264"))]
impl Capability {
    /// Returns an error for pictures that are too large. Pictures in portrait format can have the
    /// same number of pixels.
    pub(crate) fn check_size(&self, width: u32, height: u32) -> Result<()> {
        if width.max(height) > self.max_width || width.min(height) > self.max_height {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "larger than the software encoder or decoder supports",
            });
        }
        Ok(())
    }
}

/// Settings of a decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderConfig {
    /// The codec of the packets.
    pub codec: Codec,
    /// Output every picture as soon as it is decoded. This avoids delays for streams that have no
    /// B-frames but don't say so. Streams with B-frames are output in the wrong order.
    pub low_delay: bool,
}

/// Settings of an encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConfig {
    /// The codec of the packets.
    pub codec: Codec,
    /// Width of the video in pixels. It must be even.
    pub width: u32,
    /// Height of the video in pixels. It must be even.
    pub height: u32,
    /// Expected number of frames per second. The encoder uses it to distribute the bitrate.
    pub frame_rate: u32,
    /// Number of bits per second.
    pub bitrate: u32,
    /// Maximum number of frames from one keyframe to the next, or `None` to encode keyframes only
    /// when they are needed. Keyframes are much larger than other frames.
    pub keyframe_interval: Option<u32>,
}

impl EncoderConfig {
    /// Returns the number of bits that receivers have to buffer.
    pub(crate) fn buffer_size(&self) -> u32 {
        self.bitrate.div_ceil(1000 / BUFFER_DURATION)
    }

    /// Returns a value for VA-API drivers, some of which only support 16 bits.
    #[cfg(target_os = "linux")]
    pub(crate) fn keyframe_interval_hint(&self) -> u32 {
        self.keyframe_interval.map_or(0xffff, |n| n.min(0xffff))
    }

    /// Returns an error if a setting makes no sense for any encoder.
    pub(crate) fn check(&self) -> Result<()> {
        check_even_dimensions(self.width, self.height)?;
        if self.bitrate == 0 {
            return Err(Error::InvalidSetting("the bitrate is zero"));
        }
        // Drivers use the upper 16 bits for a denominator.
        if self.frame_rate == 0 || self.frame_rate > 0xffff {
            return Err(Error::InvalidSetting("the frame rate is not supported"));
        }
        if self.keyframe_interval == Some(0) {
            return Err(Error::InvalidSetting("the keyframe interval is zero"));
        }
        Ok(())
    }

    /// Returns the number of frames from the last keyframe to the next frame, which is a keyframe
    /// if this is 0. `position` is the number of the previous frame, or `None` if a keyframe is
    /// needed.
    pub(crate) fn next_index(&self, position: Option<u32>) -> u32 {
        let interval = self.keyframe_interval.unwrap_or(u32::MAX);
        position
            .map(|position| position + 1)
            .filter(|&index| index < interval.min(MAX_KEYFRAME_INTERVAL))
            .unwrap_or(0)
    }
}

/// How long the steps of encoding one frame took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageTimes {
    /// Color conversion and scaling.
    pub convert: Duration,
    /// Copying the frame to the GPU.
    pub upload: Duration,
    /// Encoding, including all work that the GPU had not finished before.
    pub encode: Duration,
}

/// Converts `frame` to NV12 with the given size. The planes can be larger, in which case the pixels
/// at the edges are repeated.
pub(crate) fn convert(
    scaler: &mut CpuScaler,
    frame: &CpuFrameRef<'_>,
    (width, height): (u32, u32),
    planes: [(&mut [u8], usize); 2],
) -> Result<()> {
    let [(y, y_stride), (uv, uv_stride)] = planes;
    let mut target = CpuFrameMut::from_nv12(width, height, y, y_stride, uv, uv_stride)?;
    scaler.scale(frame, &mut target)?;

    let (layouts, _) = PixelFormat::Nv12.plane_layouts(width, height)?;
    for (i, (plane, stride)) in [(y, y_stride), (uv, uv_stride)].into_iter().enumerate() {
        let (width, height) = (layouts[i].width_bytes, layouts[i].height);
        let sample_size = i + 1;
        for row in plane.chunks_exact_mut(stride).take(height) {
            let (visible, padding) = row.split_at_mut(width);
            for sample in padding.chunks_exact_mut(sample_size) {
                sample.copy_from_slice(&visible[width - sample_size..]);
            }
        }
        let (visible, padding) = plane.split_at_mut(height * stride);
        for row in padding.chunks_exact_mut(stride) {
            row.copy_from_slice(&visible[(height - 1) * stride..]);
        }
    }
    Ok(())
}

/// Returns an error for H.264 streams that the decoders do not support.
pub(crate) fn check_h264(sps: &h264::Sps) -> Result<()> {
    if sps.chroma_format_idc != 1 {
        return Err(Error::Unsupported("H.264 chroma formats except 4:2:0"));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(Error::Unsupported("H.264 with more than 8 bits per sample"));
    }
    if sps.qpprime_y_zero_transform_bypass_flag {
        return Err(Error::Unsupported("lossless H.264"));
    }
    Ok(())
}

/// Returns an error for HEVC streams that the decoders do not support.
pub(crate) fn check_hevc(sps: &hevc::Sps, pps: &hevc::Pps) -> Result<()> {
    if sps.chroma_format_idc != 1 {
        return Err(Error::Unsupported("HEVC chroma formats except 4:2:0"));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(Error::Unsupported("HEVC with more than 8 bits per sample"));
    }
    // Streams may contain the extensions without using them.
    let has_extension = sps.range_extension.unwrap_or_default() != Default::default()
        || pps
            .range_extension
            .as_ref()
            .is_some_and(|e| *e != Default::default());
    if has_extension {
        return Err(Error::Unsupported("HEVC range extensions"));
    }
    Ok(())
}

/// Returns an error for AV1 streams that the decoders do not support.
pub(crate) fn check_av1(sequence: &SequenceHeader) -> Result<()> {
    let color = &sequence.color_config;
    if color.mono_chrome || !color.subsampling_x || !color.subsampling_y {
        return Err(Error::Unsupported("AV1 chroma formats except 4:2:0"));
    }
    if color.bit_depth() != 8 {
        return Err(Error::Unsupported("AV1 with more than 8 bits per sample"));
    }
    Ok(())
}

/// Returns the size of the pictures in GPU memory that all frames of a sequence fit into.
pub(crate) fn av1_picture_size(sequence: &SequenceHeader) -> (u32, u32) {
    let (width, height) = sequence.max_size();
    (width.next_multiple_of(8), height.next_multiple_of(8))
}

/// Returns the size of the visible part of a frame, which starts at the top left.
///
/// Encoders that can only code multiples of a block size pad the picture, and store its real size
/// as render size. If the difference is larger, the render size is meant for scaling.
pub(crate) fn av1_visible_size(frame: (u32, u32), render: (u32, u32)) -> (u32, u32) {
    /// Size of a superblock.
    const MAX_PADDING: u32 = 64;
    let is_padded = |frame: u32, render: u32| render <= frame && frame - render < MAX_PADDING;
    if is_padded(frame.0, render.0) && is_padded(frame.1, render.1) {
        render
    } else {
        frame
    }
}

/// Returns the part of a picture in GPU memory to remove, so that the visible picture is left.
pub(crate) fn av1_crop(header: &FrameHeader, surface: (u32, u32)) -> CropRect {
    let size = &header.size;
    let visible = av1_visible_size(
        (size.upscaled_width, size.frame_height),
        (size.render_width, size.render_height),
    );
    CropRect {
        right: surface.0.saturating_sub(visible.0),
        bottom: surface.1.saturating_sub(visible.1),
        ..CropRect::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::av1::FrameSize;
    use crate::frame::CpuFrame;
    use crate::scaler::ScalerConfig;

    #[test]
    fn edges_are_repeated() {
        let mut frame = CpuFrame::new(4, 2, PixelFormat::Nv12).unwrap();
        for (x, sample) in frame.plane_mut(0).iter_mut().enumerate() {
            *sample = x as u8;
        }
        let stride = frame.stride(1);
        frame.plane_mut(1)[..stride][..4].copy_from_slice(&[50, 60, 70, 80]);
        let (mut y, mut uv) = (vec![0; 8 * 4], vec![0; 8 * 2]);
        let mut scaler = CpuScaler::new(ScalerConfig::default());
        let planes = [(&mut *y, 8), (&mut *uv, 8)];
        convert(&mut scaler, &frame.as_ref(), (4, 2), planes).unwrap();

        let row = |y: usize| -> Vec<u8> {
            let start = (y * frame.stride(0)) as u8;
            let last = start + 3;
            vec![start, start + 1, start + 2, last, last, last, last, last]
        };
        assert_eq!(y, [row(0), row(1), row(1), row(1)].concat());
        assert_eq!(uv, [[50, 60, 70, 80, 70, 80, 70, 80]; 2].concat());
    }

    #[test]
    fn padding_is_cropped() {
        let visible = |frame: (u32, u32), render: (u32, u32)| {
            let header = FrameHeader {
                size: FrameSize {
                    upscaled_width: frame.0,
                    frame_height: frame.1,
                    render_width: render.0,
                    render_height: render.1,
                    ..FrameSize::default()
                },
                ..FrameHeader::default()
            };
            let surface = (1920, 1088);
            av1_crop(&header, surface).apply(surface)
        };
        assert_eq!(visible((1920, 1088), (1920, 1080)), (1920, 1080));
        assert_eq!(visible((1920, 1088), (1920, 1088)), (1920, 1088));
        // Smaller frames that are supposed to be scaled.
        assert_eq!(visible((960, 540), (1920, 1080)), (960, 540));
        assert_eq!(visible((1920, 1080), (960, 540)), (1920, 1080));
    }
}

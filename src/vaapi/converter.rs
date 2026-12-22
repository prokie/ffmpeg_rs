//! Color conversion and scaling on the GPU.

use std::ptr;

use super::display::{Config, Context, Display};
use super::ffi::*;
use super::surface::{NV12, Surface};
use crate::bitstream::CropRect;
use crate::error::{Error, Result};

/// Converts pictures to limited-range BT.709 NV12.
pub(super) struct Converter {
    context: Context,
}

impl Converter {
    /// Creates a converter whose results have at most the given size.
    pub(super) fn new(display: &Display, (width, height): (u32, u32)) -> Result<Self> {
        if !display
            .entrypoints(VAProfileNone)
            .contains(&VAEntrypointVideoProc)
        {
            return Err(Error::NotAvailable("the GPU cannot convert pictures"));
        }
        let config = Config::new(display, VAProfileNone, VAEntrypointVideoProc, &[])?;
        Ok(Self {
            context: Context::new(config, width, height)?,
        })
    }

    /// Scales the visible part of `source` to the given size, and writes it to the top left corner
    /// of `target`. The rest of `target` becomes black, or is not modified by some drivers.
    ///
    /// RGB pictures have full range, and NV12 pictures limited-range BT.709 colors. This doesn't
    /// wait for the GPU.
    pub(super) fn convert(
        &self,
        source: &Surface,
        crop: CropRect,
        target: &Surface,
        size: (u32, u32),
    ) -> Result<()> {
        let rectangle = |x: u32, y: u32, (width, height): (u32, u32)| VARectangle {
            x: x as i16,
            y: y as i16,
            width: width as u16,
            height: height as u16,
        };
        let source_region = rectangle(crop.left, crop.top, crop.apply(source.size()));
        let target_region = rectangle(0, 0, size);
        // The transfer characteristics are the same on both sides, so only the matrix is applied.
        let bt709 = VAProcColorProperties {
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            color_range: VA_SOURCE_RANGE_REDUCED,
            chroma_sample_location: VA_CHROMA_SITING_VERTICAL_CENTER
                | VA_CHROMA_SITING_HORIZONTAL_CENTER,
            ..Default::default()
        };
        let parameters = VAProcPipelineParameterBuffer {
            surface: source.id(),
            surface_region: &raw const source_region,
            surface_color_standard: VAProcColorStandardExplicit,
            input_color_properties: if source.format() == NV12 {
                bt709
            } else {
                VAProcColorProperties {
                    matrix_coefficients: 0,
                    color_range: VA_SOURCE_RANGE_FULL,
                    chroma_sample_location: 0,
                    ..bt709
                }
            },
            output_region: &raw const target_region,
            output_background_color: 0xff00_0000,
            output_color_standard: VAProcColorStandardExplicit,
            output_color_properties: bt709,
            ..Default::default()
        };
        // SAFETY: the type of the buffer matches its content. The regions exist until the operation
        // was submitted, after which the driver doesn't read them anymore.
        let buffer = unsafe {
            self.context.create_buffer(
                VAProcPipelineParameterBufferType,
                size_of_val(&parameters),
                1,
                ptr::from_ref(&parameters).cast_mut().cast(),
            )?
        };
        self.context.render(target, &[buffer])
    }
}

#[cfg(all(test, feature = "ffmpeg-oracle"))]
mod tests {
    use super::*;
    use crate::ffmpeg_oracle::export_dma_buf;
    use crate::frame::{CpuFrame, PixelFormat};
    use crate::scaler::{CpuScaler, ScalerConfig, VideoScaler};
    use crate::vaapi::surface::Image;

    /// Returns a picture with smooth gradients in all channels.
    fn picture(width: u32, height: u32, format: PixelFormat) -> CpuFrame {
        let mut frame = CpuFrame::new(width, height, format).unwrap();
        let stride = frame.stride(0);
        for (y, row) in frame.plane_mut(0).chunks_mut(stride).enumerate() {
            for (x, pixel) in row.as_chunks_mut().0.iter_mut().enumerate() {
                let wave = |x: usize| (127.5 + 127.5 * (x as f64 / 40.0).sin()) as u8;
                *pixel = [wave(x), wave(y + 50), wave(x + y), 255];
            }
        }
        frame
    }

    #[test]
    fn colors_are_the_same_as_on_the_cpu() {
        let Ok(display) = Display::open() else {
            return;
        };
        let (width, height) = (1366, 768);
        for format in [PixelFormat::Bgra, PixelFormat::Rgba] {
            let frame = picture(width, height, format);
            let Ok(shared) = export_dma_buf(&frame.as_ref()) else {
                return;
            };
            for size in [(1366, 768), (640, 360), (1920, 1080)] {
                let coded_size = (size.0 + 10, size.1 + 8);
                let target = Surface::new(&display, coded_size.0, coded_size.1).unwrap();
                let source = Surface::import(&display, &shared).unwrap();
                let converter = Converter::new(&display, coded_size).unwrap();
                converter
                    .convert(&source, CropRect::default(), &target, size)
                    .unwrap();
                let mut image = Image::new(&display, coded_size.0, coded_size.1).unwrap();
                image.download(&target).unwrap();

                let mut expected = CpuFrame::new(size.0, size.1, PixelFormat::Nv12).unwrap();
                CpuScaler::new(ScalerConfig::default())
                    .scale(&frame.as_ref(), &mut expected.as_mut())
                    .unwrap();
                let check = |(plane, stride): (&mut [u8], usize), p: usize| {
                    let rows = expected.plane(p).chunks(expected.stride(p));
                    for (row, expected) in plane.chunks(stride).zip(rows) {
                        let samples = row[..size.0 as usize].iter().zip(expected);
                        let difference = samples.map(|(a, b)| a.abs_diff(*b)).max();
                        assert!(difference <= Some(2), "{format:?} {size:?}: {difference:?}");
                    }
                };
                image
                    .with_planes(|[y, uv]| {
                        check(y, 0);
                        check(uv, 1);
                    })
                    .unwrap();
            }
        }
    }
}

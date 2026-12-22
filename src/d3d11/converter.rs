//! Color conversion and scaling on the GPU.

use super::device::Device;
use super::ffi::*;
use super::shared::SharedTexture;
use super::texture::Texture;
use crate::error::{Error, Result};

/// Converts pictures of one size to limited-range BT.709 NV12.
pub(super) struct Converter {
    device: Device,
    enumerator: Com<ID3D11VideoProcessorEnumerator>,
    processor: Com<ID3D11VideoProcessor>,
    /// The texture that results are written to.
    output: Com<ID3D11VideoProcessorOutputView>,
    source_size: (u32, u32),
}

/// Limited-range BT.709 for NV12, and full range for RGB.
const COLOR_SPACE: D3D11_VIDEO_PROCESSOR_COLOR_SPACE_FIELDS =
    D3D11_VIDEO_PROCESSOR_COLOR_SPACE_FIELDS {
        // The output is processed further, so accuracy matters more than appearance.
        Usage: 1,
        RGB_Range: 0,
        YCbCr_Matrix: 1,
        YCbCr_xvYCC: 0,
        Nominal_Range: 1,
    };

impl Converter {
    /// Creates a converter that writes pictures with the given size to the top left corner of
    /// `target`. The rest of `target` becomes black.
    pub(super) fn new(
        device: &Device,
        source_size: (u32, u32),
        target: &Texture,
        size: (u32, u32),
    ) -> Result<Self> {
        let rate = DXGI_RATIONAL {
            Numerator: 60,
            Denominator: 1,
        };
        let desc = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
            InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            InputFrameRate: rate,
            InputWidth: source_size.0,
            InputHeight: source_size.1,
            OutputFrameRate: rate,
            OutputWidth: target.size().0,
            OutputHeight: target.size().1,
            Usage: D3D11_VIDEO_USAGE_OPTIMAL_QUALITY,
        };
        let video = &device.0.video_device;
        // SAFETY: the descriptions are valid, all objects belong to this device, and they are
        // written to local variables.
        let (enumerator, processor, output) = unsafe {
            let enumerator = Com::<ID3D11VideoProcessorEnumerator>::create(
                "CreateVideoProcessorEnumerator",
                |enumerator| com!(video, CreateVideoProcessorEnumerator(&desc, enumerator)),
            )?;
            let processor =
                Com::<ID3D11VideoProcessor>::create("CreateVideoProcessor", |processor| {
                    com!(
                        video,
                        CreateVideoProcessor(enumerator.as_raw(), 0, processor)
                    )
                })?;
            let desc = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
                ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            let output = Com::create("CreateVideoProcessorOutputView", |view| {
                com!(
                    video,
                    CreateVideoProcessorOutputView(
                        target.com().as_raw(),
                        enumerator.as_raw(),
                        &desc,
                        view
                    )
                )
            })?;
            (enumerator, processor, output)
        };

        let context = &device.0.video_context;
        let raw = processor.as_raw();
        // SAFETY: the processor is valid and has at least one stream. The values are copied.
        unsafe {
            let target_region = rectangle((0, 0), target.size());
            com!(
                context,
                VideoProcessorSetOutputTargetRect(raw, 1, &target_region)
            );
            let black = [16.0 / 255.0, 0.5, 0.5, 1.0];
            com!(
                context,
                VideoProcessorSetOutputBackgroundColor(raw, 1, &black)
            );
            let color_space = COLOR_SPACE.pack();
            com!(
                context,
                VideoProcessorSetOutputColorSpace(raw, &color_space)
            );
            com!(
                context,
                VideoProcessorSetStreamColorSpace(raw, 0, &color_space)
            );
            com!(
                context,
                VideoProcessorSetStreamFrameFormat(raw, 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE)
            );
            // Drivers must not "improve" the picture.
            com!(
                context,
                VideoProcessorSetStreamAutoProcessingMode(raw, 0, 0)
            );
            let region = rectangle((0, 0), size);
            com!(context, VideoProcessorSetStreamDestRect(raw, 0, 1, &region));
        }
        Ok(Self {
            device: device.clone(),
            enumerator,
            processor,
            output,
            source_size,
        })
    }

    /// Returns the size of the pictures, including cropped parts.
    pub(super) fn source_size(&self) -> (u32, u32) {
        self.source_size
    }

    /// Converts and scales the visible part of `source`.
    ///
    /// RGB pictures have full range, and NV12 pictures limited-range BT.709 colors. This doesn't
    /// wait for the GPU.
    pub(super) fn convert(&self, source: &SharedTexture) -> Result<()> {
        let format = source.texture().desc().Format;
        let mut support = 0;
        // SAFETY: the result is written to a local variable.
        let result = unsafe {
            com!(
                self.enumerator,
                CheckVideoProcessorFormat(format, &mut support)
            )
        };
        check("CheckVideoProcessorFormat", result)?;
        if support & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT == 0 {
            return Err(Error::NotAvailable("the GPU cannot convert this format"));
        }
        let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
            FourCC: 0,
            ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
            MipSlice: 0,
            ArraySlice: source.index(),
        };
        let (video, context) = (&self.device.0.video_device, &self.device.0.video_context);
        // SAFETY: the view is written to a local variable. It and the output belong to this device
        // and processor, and the driver keeps references to them while it needs them.
        let result = unsafe {
            let input = Com::<ID3D11VideoProcessorInputView>::create(
                "CreateVideoProcessorInputView",
                |view| {
                    com!(
                        video,
                        CreateVideoProcessorInputView(
                            source.as_raw(),
                            self.enumerator.as_raw(),
                            &desc,
                            view
                        )
                    )
                },
            )?;
            let position = (source.crop.left, source.crop.top);
            let region = rectangle(position, source.visible_size());
            let processor = self.processor.as_raw();
            com!(
                context,
                VideoProcessorSetStreamSourceRect(processor, 0, 1, &region)
            );
            let stream = D3D11_VIDEO_PROCESSOR_STREAM {
                Enable: 1,
                pInputSurface: input.as_raw(),
                ..Default::default()
            };
            com!(
                context,
                VideoProcessorBlt(processor, self.output.as_raw(), 0, 1, &stream)
            )
        };
        check("VideoProcessorBlt", result)
    }
}

fn rectangle((left, top): (u32, u32), (width, height): (u32, u32)) -> RECT {
    RECT {
        left: left as i32,
        top: top as i32,
        right: (left + width) as i32,
        bottom: (top + height) as i32,
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr;

    use super::*;
    use crate::d3d11::texture::Staging;
    use crate::frame::{CpuFrame, PixelFormat};
    use crate::scaler::{CpuScaler, ScalerConfig, VideoScaler};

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

    fn upload(device: &Device, frame: &CpuFrame) -> SharedTexture {
        let size = (frame.width(), frame.height());
        if frame.format() == PixelFormat::Nv12 {
            let shared = SharedTexture::new(device, size.0, size.1).unwrap();
            let mut staging = Staging::new(device, size).unwrap();
            staging
                .write(|planes| {
                    for (p, (plane, stride)) in planes.into_iter().enumerate() {
                        let rows = frame.plane(p).chunks(frame.stride(p));
                        for (target, row) in plane.chunks_mut(stride).zip(rows) {
                            target[..size.0 as usize].copy_from_slice(&row[..size.0 as usize]);
                        }
                    }
                })
                .unwrap();
            shared.texture().copy_from(staging.texture(), 0);
            return shared;
        }

        /// `D3D11_SUBRESOURCE_DATA`.
        #[repr(C)]
        struct Data {
            memory: *const c_void,
            stride: u32,
            slice_stride: u32,
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.0,
            Height: size.1,
            MipLevels: 1,
            ArraySize: 1,
            Format: match frame.format() {
                PixelFormat::Bgra => DXGI_FORMAT_B8G8R8A8_UNORM,
                _ => DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
            ..Default::default()
        };
        let data = Data {
            memory: frame.plane(0).as_ptr().cast(),
            stride: frame.stride(0) as u32,
            slice_stride: 0,
        };
        // SAFETY: the description matches the data, and the texture is written to a local variable.
        // It is valid when it is wrapped.
        unsafe {
            let texture = Com::<ID3D11Texture2D>::create("CreateTexture2D", |texture| {
                let data = ptr::from_ref(&data).cast();
                com!(device.0.device, CreateTexture2D(&desc, data, texture))
            });
            SharedTexture::from_raw(device, texture.unwrap().as_raw(), 0).unwrap()
        }
    }

    #[test]
    fn colors_are_the_same_as_on_the_cpu() {
        let Ok(device) = Device::open() else {
            return;
        };
        let (width, height) = (1366, 768);
        for format in [PixelFormat::Bgra, PixelFormat::Rgba, PixelFormat::Nv12] {
            let mut frame = picture(width, height, PixelFormat::Bgra);
            if format == PixelFormat::Rgba {
                frame = picture(width, height, format);
            } else if format == PixelFormat::Nv12 {
                let mut converted = CpuFrame::new(width, height, format).unwrap();
                CpuScaler::new(ScalerConfig::default())
                    .scale(&frame.as_ref(), &mut converted.as_mut())
                    .unwrap();
                frame = converted;
            }
            let source = upload(&device, &frame);
            for size in [(1366, 768), (640, 360), (1920, 1080)] {
                let coded_size = (size.0 + 10, size.1 + 8);
                let bind_flags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
                let target = Texture::nv12(&device, coded_size, bind_flags).unwrap();
                let converter = Converter::new(&device, (width, height), &target, size).unwrap();
                converter.convert(&source).unwrap();
                let mut staging = Staging::new(&device, coded_size).unwrap();
                staging.texture().copy_from(&target, 0);

                let mut expected = CpuFrame::new(size.0, size.1, PixelFormat::Nv12).unwrap();
                CpuScaler::new(ScalerConfig::default())
                    .scale(&frame.as_ref(), &mut expected.as_mut())
                    .unwrap();
                // Video processors compute chroma samples for the left side of each pair of pixels,
                // and `CpuScaler` for the center, which is a difference in these gradients.
                let check = |(plane, stride): (&[u8], usize), p: usize, limit: u8| {
                    let rows = expected.plane(p).chunks(expected.stride(p));
                    for (row, expected) in plane.chunks(stride).zip(rows) {
                        let samples = row[..size.0 as usize].iter().zip(expected);
                        let difference = samples.map(|(a, b)| a.abs_diff(*b)).max();
                        assert!(
                            difference <= Some(limit),
                            "{format:?} {size:?}: {difference:?}"
                        );
                    }
                };
                staging
                    .read(|[y, uv]| {
                        check(y, 0, 3);
                        check(uv, 1, 8);
                    })
                    .unwrap();
            }
        }
    }
}

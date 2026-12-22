//! Pictures in GPU memory, and copies between GPU and CPU memory.

use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::device::Device;
use super::ffi::*;
use crate::bitstream::CropRect;
use crate::error::{Error, Result};
use crate::frame::{CpuFrame, PixelFormat};

/// A picture, or several ones of the same size, in GPU memory.
#[derive(Clone)]
pub(super) struct Texture {
    device: Device,
    texture: Com<ID3D11Texture2D>,
    desc: D3D11_TEXTURE2D_DESC,
}

impl Texture {
    /// Allocates a texture. The number of mipmaps and samples is always 1.
    pub(super) fn new(device: &Device, desc: D3D11_TEXTURE2D_DESC) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..desc
        };
        // SAFETY: the description is valid, there is no initial data, and the texture is written
        // to a local variable.
        let texture = unsafe {
            Com::create("CreateTexture2D", |texture| {
                com!(
                    device.0.device,
                    CreateTexture2D(&desc, ptr::null(), texture)
                )
            })
        }?;
        Ok(Self {
            device: device.clone(),
            texture,
            desc,
        })
    }

    /// Allocates an NV12 picture that the GPU can use for the purposes in `bind_flags`.
    pub(super) fn nv12(
        device: &Device,
        (width, height): (u32, u32),
        bind_flags: u32,
    ) -> Result<Self> {
        Self::new(
            device,
            D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind_flags,
                ..Default::default()
            },
        )
    }

    /// Wraps an existing texture of `device`.
    pub(super) fn from_com(device: &Device, texture: Com<ID3D11Texture2D>) -> Self {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: the description is written to a local variable.
        unsafe { com!(texture, GetDesc(&mut desc)) };
        Self {
            device: device.clone(),
            texture,
            desc,
        }
    }

    pub(super) fn com(&self) -> &Com<ID3D11Texture2D> {
        &self.texture
    }

    pub(super) fn desc(&self) -> &D3D11_TEXTURE2D_DESC {
        &self.desc
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.desc.Width, self.desc.Height)
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    /// Copies the part of an NV12 picture with the given position and size to another one, which is
    /// given with its index and the even position of the copy. The GPU does this later.
    pub(super) fn copy_region(
        &self,
        index: u32,
        (left, top): (u32, u32),
        (width, height): (u32, u32),
        (target, target_index, (x, y)): (&Self, u32, (u32, u32)),
    ) {
        // Only complete chroma samples can be copied.
        let (left, top) = (left & !1, top & !1);
        let region = D3D11_BOX {
            left,
            top,
            front: 0,
            right: left + width.next_multiple_of(2),
            bottom: top + height.next_multiple_of(2),
            back: 1,
        };
        // SAFETY: both textures belong to this device. The runtime ignores the call if a region is
        // out of bounds, or if there is no picture with one of the indices. If the pictures are the
        // same and the regions overlap, only the copied pixels are undefined.
        unsafe {
            com!(
                self.device.0.context,
                CopySubresourceRegion(
                    target.texture.as_raw(),
                    target_index * target.desc.MipLevels,
                    x,
                    y,
                    0,
                    self.texture.as_raw(),
                    index * self.desc.MipLevels,
                    &region,
                )
            );
        }
    }

    /// Fills the right and bottom part of an NV12 picture, whose visible part has the given even
    /// size, by repeating the last two columns and rows. The GPU does this later.
    pub(super) fn repeat_edges(&self, (width, height): (u32, u32)) {
        let size = self.size();
        for x in (width..size.0).step_by(2) {
            self.copy_region(0, (width - 2, 0), (2, height), (self, 0, (x, 0)));
        }
        for y in (height..size.1).step_by(2) {
            self.copy_region(0, (0, height - 2), (size.0, 2), (self, 0, (0, y)));
        }
    }

    /// Copies a picture of the same size and format. The GPU does this later.
    pub(super) fn copy_from(&self, source: &Self, source_index: u32) {
        // SAFETY: both textures belong to this device. The runtime ignores the call if their sizes
        // or formats don't match, or if there is no picture with this index.
        unsafe {
            com!(
                self.device.0.context,
                CopySubresourceRegion(
                    self.texture.as_raw(),
                    0,
                    0,
                    0,
                    0,
                    source.texture.as_raw(),
                    source_index,
                    ptr::null(),
                )
            );
        }
    }
}

/// An NV12 picture that both the CPU and the GPU can access.
pub(super) struct Staging(Texture);

/// The Y and UV planes of a picture, and the distances between their rows.
type Planes<'a> = [(&'a [u8], usize); 2];
/// Like [`Planes`], but writable.
type PlanesMut<'a> = [(&'a mut [u8], usize); 2];

impl Staging {
    pub(super) fn new(device: &Device, (width, height): (u32, u32)) -> Result<Self> {
        Texture::new(
            device,
            D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE,
                ..Default::default()
            },
        )
        .map(Self)
    }

    pub(super) fn texture(&self) -> &Texture {
        &self.0
    }

    /// Waits until the GPU has written the picture, and calls `access` with its planes.
    pub(super) fn read<R>(&mut self, access: impl FnOnce(Planes<'_>) -> R) -> Result<R> {
        let mapping = Mapping::new(&self.0, D3D11_MAP_READ)?;
        let ([y, uv], stride) = mapping.planes();
        // SAFETY: the planes are readable while the texture is mapped, and `&mut self` prevents
        // other uses until this function returns.
        let planes = unsafe {
            [
                (std::slice::from_raw_parts(y.0, y.1), stride),
                (std::slice::from_raw_parts(uv.0, uv.1), stride),
            ]
        };
        Ok(access(planes))
    }

    /// Waits until the GPU doesn't use the picture anymore, and calls `access` with its planes.
    pub(super) fn write<R>(&mut self, access: impl FnOnce(PlanesMut<'_>) -> R) -> Result<R> {
        let mapping = Mapping::new(&self.0, D3D11_MAP_WRITE)?;
        let ([y, uv], stride) = mapping.planes();
        // SAFETY: the planes don't overlap. They are writable while the texture is mapped, and
        // `&mut self` prevents other uses until this function returns.
        let planes = unsafe {
            [
                (std::slice::from_raw_parts_mut(y.0, y.1), stride),
                (std::slice::from_raw_parts_mut(uv.0, uv.1), stride),
            ]
        };
        Ok(access(planes))
    }
}

/// Makes the content of a staging texture accessible until it is dropped.
struct Mapping<'a> {
    texture: &'a Texture,
    data: *mut u8,
    stride: usize,
}

impl<'a> Mapping<'a> {
    fn new(texture: &'a Texture, map_type: u32) -> Result<Self> {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE {
            pData: ptr::null_mut(),
            RowPitch: 0,
            DepthPitch: 0,
        };
        let context = &texture.device.0.context;
        // SAFETY: the texture belongs to the device, and the result is written to a local variable.
        let result = unsafe {
            com!(
                context,
                Map(texture.texture.as_raw(), 0, map_type, 0, &mut mapped)
            )
        };
        check("Map", result)?;
        let mapping = Self {
            texture,
            data: mapped.pData.cast(),
            stride: mapped.RowPitch as usize,
        };
        if mapped.pData.is_null() || mapping.stride < texture.desc.Width as usize {
            return Err(Error::Driver {
                function: "Map",
                message: "unexpected memory layout",
            });
        }
        Ok(mapping)
    }

    /// Returns the addresses and lengths of the Y and UV planes, and the distance between rows.
    fn planes(&self) -> ([(*mut u8, usize); 2], usize) {
        let height = self.texture.desc.Height as usize;
        let y_len = self.stride * height;
        // The UV plane directly follows the Y plane.
        let uv = self.data.wrapping_add(y_len);
        ([(self.data, y_len), (uv, y_len / 2)], self.stride)
    }
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        let context = &self.texture.device.0.context;
        // SAFETY: the texture is mapped, and its content is not used anymore.
        unsafe { com!(context, Unmap(self.texture.texture.as_raw(), 0)) };
    }
}

/// The pictures of a decoder. They are the elements of one texture array, because Direct3D
/// decoders identify reference pictures by their index.
#[derive(Clone)]
pub(super) struct TexturePool(Arc<PoolState>);

struct PoolState {
    textures: Texture,
    /// The pictures as targets of the decoder.
    views: Vec<Com<ID3D11VideoDecoderOutputView>>,
    /// Indices of pictures that nothing uses.
    free: Mutex<Vec<u32>>,
    /// Used for all copies to CPU memory.
    staging: Mutex<Option<Staging>>,
}

impl TexturePool {
    /// Allocates `count` pictures for a decoder with the given profile.
    pub(super) fn new(
        device: &Device,
        profile: GUID,
        (width, height): (u32, u32),
        count: u32,
    ) -> Result<Self> {
        let textures = Texture::new(
            device,
            D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                ArraySize: count,
                Format: DXGI_FORMAT_NV12,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_DECODER,
                ..Default::default()
            },
        )?;
        let view = |index| {
            let desc = D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC {
                DecodeProfile: profile,
                ViewDimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
                ArraySlice: index,
            };
            // SAFETY: the texture belongs to the device, the description is valid, and the view is
            // written to a local variable.
            unsafe {
                Com::create("CreateVideoDecoderOutputView", |view| {
                    com!(
                        device.0.video_device,
                        CreateVideoDecoderOutputView(textures.com().as_raw(), &desc, view)
                    )
                })
            }
        };
        let views = (0..count).map(view).collect::<Result<_>>()?;
        Ok(Self(Arc::new(PoolState {
            textures,
            views,
            free: Mutex::new((0..count).rev().collect()),
            staging: Mutex::default(),
        })))
    }

    /// Returns a picture that nothing else uses. It goes back to the pool when it is dropped.
    pub(super) fn acquire(&self) -> Result<PooledTexture> {
        let index = lock(&self.0.free).pop().ok_or(Error::NotAvailable(
            "all pictures of the decoder are in use, because too many decoded ones are kept",
        ))?;
        Ok(PooledTexture {
            index,
            pool: self.clone(),
        })
    }

    /// Returns whether `texture` is from this pool.
    pub(super) fn contains(&self, texture: &PooledTexture) -> bool {
        Arc::ptr_eq(&self.0, &texture.pool.0)
    }
}

/// Locks a mutex whose content is valid even if another thread panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A picture that is currently in use.
pub(super) struct PooledTexture {
    index: u32,
    pool: TexturePool,
}

impl PooledTexture {
    /// Returns the index of the picture in the texture array.
    pub(super) fn index(&self) -> u32 {
        self.index
    }

    /// Returns the texture array that contains the picture.
    pub(super) fn array(&self) -> &Texture {
        &self.pool.0.textures
    }

    /// Returns the picture as the target of the decoder.
    pub(super) fn view(&self) -> &Com<ID3D11VideoDecoderOutputView> {
        &self.pool.0.views[self.index as usize]
    }
}

impl Drop for PooledTexture {
    fn drop(&mut self) {
        lock(&self.pool.0.free).push(self.index);
    }
}

/// A decoded NV12 picture in GPU memory.
///
/// Clones refer to the same picture. The decoder reuses the memory when all of them are dropped.
/// It has a limited number of pictures, so only a few should be kept.
#[derive(Clone)]
pub struct TextureFrame {
    texture: Arc<PooledTexture>,
    crop: CropRect,
}

impl fmt::Debug for TextureFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextureFrame")
            .field("width", &self.width())
            .field("height", &self.height())
            .finish_non_exhaustive()
    }
}

impl TextureFrame {
    /// `crop` is relative to the coded size of the video, which can be smaller than the texture.
    pub(super) fn new(
        texture: Arc<PooledTexture>,
        (coded_width, coded_height): (u32, u32),
        crop: CropRect,
    ) -> Self {
        let (width, height) = texture.array().size();
        Self {
            texture,
            crop: CropRect {
                right: crop.right + width.saturating_sub(coded_width),
                bottom: crop.bottom + height.saturating_sub(coded_height),
                ..crop
            },
        }
    }

    /// Returns the width of the visible part of the picture in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.crop.apply(self.texture.array().size()).0
    }

    /// Returns the height of the visible part of the picture in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.crop.apply(self.texture.array().size()).1
    }

    pub(super) fn texture(&self) -> &Arc<PooledTexture> {
        &self.texture
    }

    pub(super) fn crop(&self) -> CropRect {
        self.crop
    }

    /// Waits until the picture is decoded, and copies its visible part to CPU memory.
    pub fn to_cpu(&self) -> Result<CpuFrame> {
        let (width, height) = (self.width(), self.height());
        let mut frame = CpuFrame::new(width, height, PixelFormat::Nv12)?;
        let (layouts, _) = PixelFormat::Nv12.plane_layouts(width, height)?;

        let textures = self.texture.array();
        let mut staging = lock(&self.texture.pool.0.staging);
        let staging = match &mut *staging {
            Some(staging) => staging,
            none => none.insert(Staging::new(&textures.device, textures.size())?),
        };
        staging.texture().copy_from(textures, self.texture.index());
        staging.read(|planes| {
            for (i, (source, source_stride)) in planes.into_iter().enumerate() {
                // Both planes have one byte per column, but half of the rows are missing in UV.
                let top = self.crop.top as usize >> i;
                let left = self.crop.left as usize & !i;
                let stride = frame.stride(i);
                let rows = source.chunks(source_stride).skip(top);
                let target_rows = frame.plane_mut(i).chunks_mut(stride);
                for (row, target) in rows.zip(target_rows).take(layouts[i].height) {
                    let len = layouts[i].width_bytes;
                    target[..len].copy_from_slice(&row[left..][..len]);
                }
            }
        })?;
        Ok(frame)
    }
}

//! Sharing pictures in GPU memory with other APIs and processes, without copying them to the CPU.

use std::ffi::c_void;
use std::fmt;
use std::os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};
use std::ptr;

use super::device::Device;
use super::ffi::*;
use super::texture::{Texture, TextureFrame};
use crate::bitstream::CropRect;
use crate::error::{Error, Result};
use crate::frame::{MAX_DIMENSION, PixelFormat};

/// A picture in GPU memory that other code also uses.
///
/// Within a program, Direct3D 11 code can use the texture directly ([`from_raw`](Self::from_raw)
/// and [`as_raw`](Self::as_raw)). Other devices, other APIs such as Direct3D 12 and Vulkan, and
/// other processes on the same GPU need a handle ([`open`](Self::open) and
/// [`export`](Self::export)).
///
/// Direct3D 11 does not synchronize different devices. Before a picture from another device is
/// used, that device must have finished writing it, and it must not write to it again until the
/// picture is not used anymore.
#[derive(Clone)]
pub struct SharedTexture {
    texture: Texture,
    index: u32,
    /// The part of the picture that is not visible.
    pub crop: CropRect,
}

impl fmt::Debug for SharedTexture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedTexture")
            .field("size", &self.texture.size())
            .field("format", &self.texture.desc().Format)
            .field("index", &self.index)
            .field("crop", &self.crop)
            .finish_non_exhaustive()
    }
}

impl SharedTexture {
    /// Allocates an NV12 picture that decoded pictures can be copied to, see
    /// [`TextureFrame::copy_to`].
    ///
    /// Sizes are rounded up to multiples of two, and the additional pixels are cropped.
    pub fn new(device: &Device, width: u32, height: u32) -> Result<Self> {
        // This checks the size.
        PixelFormat::Nv12.plane_layouts(width, height)?;
        let size = (width.next_multiple_of(2), height.next_multiple_of(2));
        let texture = Texture::new(
            device,
            D3D11_TEXTURE2D_DESC {
                Width: size.0,
                Height: size.1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                MiscFlags: D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
                ..Default::default()
            },
        )?;
        Ok(Self {
            texture,
            index: 0,
            crop: CropRect {
                right: size.0 - width,
                bottom: size.1 - height,
                ..Default::default()
            },
        })
    }

    /// Uses a texture of `device`, which has to be created with [`Device::from_raw`] if the texture
    /// belongs to another part of the program. `index` is the position in a texture array.
    ///
    /// The format has to be NV12, BGRA, BGRX, or RGBA with 8 bits per channel. Textures with a
    /// keyed mutex are not supported.
    ///
    /// # Safety
    ///
    /// `texture` must be a valid `ID3D11Texture2D` pointer. This adds a reference to it, so the
    /// caller keeps its own.
    pub unsafe fn from_raw(device: &Device, texture: *mut c_void, index: u32) -> Result<Self> {
        // SAFETY: guaranteed by the caller.
        let texture = unsafe { Com::<ID3D11Texture2D>::from_borrowed(texture) }
            .ok_or(Error::NotAvailable("no Direct3D 11 texture"))?;
        // SAFETY: the device of the texture is written to a local variable.
        let owner = unsafe {
            let mut owner = ptr::null_mut();
            com!(texture, GetDevice(&mut owner));
            Com::<ID3D11Device>::from_raw(owner)
        };
        // Only this interface has the same address for all references to an object.
        let owner = owner.map(|owner| owner.cast::<IUnknown>()).transpose()?;
        let expected = device.0.device.cast::<IUnknown>()?;
        if owner.is_none_or(|owner| owner.as_raw() != expected.as_raw()) {
            return Err(Error::InvalidSetting("the texture is from another device"));
        }
        Self::check(Texture::from_com(device, texture), index)
    }

    /// Opens a texture that was shared by another device or process on the same GPU.
    ///
    /// `handle` is an NT handle, which `IDXGIResource1::CreateSharedHandle`,
    /// `ID3D12Device::CreateSharedHandle`, and Vulkan's `OPAQUE_WIN32` and `D3D11_TEXTURE` handle
    /// types provide. It is not needed anymore afterwards. The supported textures are the same as
    /// for [`from_raw`](Self::from_raw).
    ///
    /// Opening takes longer than using the texture, so this should not be done for every frame.
    pub fn open(device: &Device, handle: BorrowedHandle<'_>) -> Result<Self> {
        let device1 = device.0.device.cast::<ID3D11Device1>()?;
        // SAFETY: the handle is open, and the texture is written to a local variable.
        let texture = unsafe {
            Com::<ID3D11Texture2D>::create("OpenSharedResource1", |texture| {
                com!(
                    device1,
                    OpenSharedResource1(handle.as_raw_handle(), &ID3D11Texture2D::IID, texture)
                )
            })
        }?;
        Self::check(Texture::from_com(device, texture), 0)
    }

    /// Wraps a texture if it has supported properties.
    fn check(texture: Texture, index: u32) -> Result<Self> {
        let desc = texture.desc();
        let (width, height) = texture.size();
        if !matches!(
            desc.Format,
            DXGI_FORMAT_NV12
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_B8G8R8X8_UNORM
                | DXGI_FORMAT_R8G8B8A8_UNORM
        ) {
            return Err(Error::Unsupported("pixel format of a texture"));
        }
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "dimension exceeds MAX_DIMENSION",
            });
        }
        if desc.Usage != D3D11_USAGE_DEFAULT || desc.SampleDesc.Count != 1 {
            return Err(Error::Unsupported("staging and multisampled textures"));
        }
        if desc.MiscFlags & D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX != 0 {
            return Err(Error::Unsupported("textures with a keyed mutex"));
        }
        if index >= desc.ArraySize {
            return Err(Error::InvalidSetting("the texture array is smaller"));
        }
        Ok(Self {
            texture,
            index,
            crop: CropRect::default(),
        })
    }

    /// Returns a handle that other devices, APIs, and processes can open.
    ///
    /// The texture must have been created by [`new`](Self::new), or with
    /// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`. The handle refers to all pictures of a texture array.
    /// The memory exists until the texture is not used anymore and all handles are closed.
    pub fn export(&self) -> Result<OwnedHandle> {
        if self.texture.desc().MiscFlags & D3D11_RESOURCE_MISC_SHARED_NTHANDLE == 0 {
            return Err(Error::Unsupported(
                "sharing a texture that is not shareable",
            ));
        }
        let resource = self.texture.com().cast::<IDXGIResource1>()?;
        let mut handle = ptr::null_mut();
        // SAFETY: the default security attributes and no name are valid. The handle is written to a
        // local variable, which owns it.
        unsafe {
            let access = DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE;
            let result = com!(
                resource,
                CreateSharedHandle(ptr::null(), access, ptr::null(), &mut handle)
            );
            check("CreateSharedHandle", result)?;
            Ok(OwnedHandle::from_raw_handle(handle))
        }
    }

    /// Returns the `ID3D11Texture2D` pointer of the texture, without adding a reference.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.texture.com().as_raw()
    }

    /// Returns the size of the visible part of the picture.
    #[must_use]
    pub fn visible_size(&self) -> (u32, u32) {
        self.crop.apply(self.texture.size())
    }

    pub(super) fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Returns the position in the texture array.
    pub(super) fn index(&self) -> u32 {
        self.index
    }

    /// Returns an error if nothing is visible, or if `device` can't use the texture.
    pub(super) fn check_usable(&self, device: &Device) -> Result<()> {
        if self.texture.device().as_raw() != device.as_raw() {
            return Err(Error::InvalidSetting("the texture is from another device"));
        }
        let (width, height) = self.texture.size();
        let visible = self.visible_size();
        if visible.0 == 0 || visible.1 == 0 {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "nothing is visible",
            });
        }
        Ok(())
    }
}

impl TextureFrame {
    /// Copies the visible part of the picture to the top left corner of `target`, which must have
    /// the same visible size, and waits for the GPU. Afterwards, other devices can use `target`.
    ///
    /// The pictures of decoders can't be shared directly, because not all drivers support that.
    pub fn copy_to(&self, target: &SharedTexture) -> Result<()> {
        let source = self.texture().array();
        let device = source.device();
        target.check_usable(device)?;
        let size = (self.width(), self.height());
        let is_suitable = target.texture.desc().Format == DXGI_FORMAT_NV12
            && target.visible_size() == size
            && (target.crop.left, target.crop.top) == (0, 0);
        if !is_suitable {
            return Err(Error::InvalidDimensions {
                width: size.0,
                height: size.1,
                reason: "the target must be an NV12 picture of this size",
            });
        }
        let crop = self.crop();
        let target_picture = (&target.texture, target.index, (0, 0));
        source.copy_region(
            self.texture().index(),
            (crop.left, crop.top),
            size,
            target_picture,
        );
        device.wait()
    }

    /// Returns the `ID3D11Texture2D` pointer of the texture array that contains the picture, and
    /// the index of the picture, without adding a reference.
    ///
    /// The texture must not be modified, because the decoder may still refer to it.
    #[must_use]
    pub fn as_raw(&self) -> (*mut c_void, u32) {
        let texture = self.texture();
        (texture.array().com().as_raw(), texture.index())
    }
}

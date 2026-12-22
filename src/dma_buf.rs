//! Pictures in GPU memory that several APIs and processes use, without copying them.

use std::any::Any;
use std::ffi::{c_int, c_short, c_ulong};
use std::fs::File;
use std::io::{self, Seek, SeekFrom};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;

use crate::bitstream::CropRect;
use crate::error::{Error, Result};
use crate::frame::{MAX_DIMENSION, PixelFormat};

/// Returns a four-character code as used by DRM and VA-API.
pub(crate) const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

/// `DRM_FORMAT_MOD_LINEAR`: rows are stored one after the other.
pub(crate) const LINEAR: u64 = 0;

/// Pixel formats, and the ones that have the same layout. Alpha channels are ignored.
const FORMATS: [(u32, PixelFormat); 5] = [
    (fourcc(b"NV12"), PixelFormat::Nv12),
    (fourcc(b"XR24"), PixelFormat::Bgra),
    (fourcc(b"AR24"), PixelFormat::Bgra),
    (fourcc(b"XB24"), PixelFormat::Rgba),
    (fourcc(b"AB24"), PixelFormat::Rgba),
];

/// Returns the pixel format with the same layout as a DRM format, or `None` if it isn't supported.
pub(crate) fn pixel_format(drm_format: u32) -> Option<PixelFormat> {
    let mut formats = FORMATS.into_iter();
    formats
        .find(|&(name, _)| name == drm_format)
        .map(|(_, format)| format)
}

/// A picture in GPU memory, described like in the Linux DRM subsystem.
///
/// Screen capture (PipeWire), compositors (Wayland), Vulkan, and EGL use the same description.
///
/// The kernel makes GPU operations wait for earlier ones that write to the picture, except if they
/// were submitted with explicit synchronization. In that case, wait for them before using the
/// picture.
#[derive(Debug, Clone)]
pub struct DmaBuf {
    /// Width of the picture in pixels, including cropped columns.
    pub width: u32,
    /// Height of the picture in pixels, including cropped rows.
    pub height: u32,
    /// The part of the picture that is not visible.
    pub crop: CropRect,
    /// Pixel format as a DRM four-character code (`DRM_FORMAT_*`).
    pub format: u32,
    /// Memory layout (`DRM_FORMAT_MOD_*`).
    pub modifier: u64,
    /// The planes of the format, followed by additional ones that `modifier` may require.
    pub planes: Vec<DmaBufPlane>,
    /// Prevents the decoder from reusing the memory.
    pub(crate) _source: Option<Arc<dyn Any + Send + Sync>>,
}

/// A plane of a [`DmaBuf`].
#[derive(Debug, Clone)]
pub struct DmaBufPlane {
    /// The memory that contains the plane. Planes in the same memory share the descriptor.
    pub fd: Arc<OwnedFd>,
    /// Position of the plane in the memory, in bytes.
    pub offset: u32,
    /// Distance between the starts of rows, in bytes.
    pub stride: u32,
}

impl DmaBuf {
    /// Describes a picture without cropping.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        format: u32,
        modifier: u64,
        planes: Vec<DmaBufPlane>,
    ) -> Self {
        Self {
            width,
            height,
            crop: CropRect::default(),
            format,
            modifier,
            planes,
            _source: None,
        }
    }

    /// Returns the size of the visible part of the picture.
    #[must_use]
    pub fn visible_size(&self) -> (u32, u32) {
        self.crop.apply((self.width, self.height))
    }

    /// Checks the description, and returns the format.
    pub(crate) fn validate(&self) -> Result<PixelFormat> {
        let (width, height) = (self.width, self.height);
        let invalid = |reason| Error::InvalidDimensions {
            width,
            height,
            reason,
        };
        let format =
            pixel_format(self.format).ok_or(Error::Unsupported("pixel format of a DMA-BUF"))?;
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(invalid("dimension exceeds MAX_DIMENSION"));
        }
        let (visible_width, visible_height) = self.visible_size();
        if visible_width == 0 || visible_height == 0 {
            return Err(invalid("nothing is visible"));
        }
        let (layouts, expected) = format.plane_layouts(width, height)?;
        if !(expected..=4).contains(&self.planes.len()) {
            return Err(Error::InvalidPlaneCount {
                format,
                expected,
                actual: self.planes.len(),
            });
        }
        for (i, plane) in self.planes.iter().enumerate() {
            let len = memory_size(&plane.fd)?;
            let mut required = plane.offset as usize + 1;
            // Only the driver knows where other layouts end.
            if self.modifier == LINEAR && i < expected {
                let layout = &layouts[i];
                let stride = plane.stride as usize;
                if stride < layout.width_bytes {
                    return Err(Error::InvalidStride {
                        plane: i,
                        stride,
                        min_stride: layout.width_bytes,
                    });
                }
                let last_row = stride.saturating_mul(layout.height - 1);
                required = last_row.saturating_add(plane.offset as usize + layout.width_bytes);
            }
            if len < required {
                return Err(Error::BufferTooSmall {
                    plane: i,
                    len,
                    required,
                });
            }
        }
        Ok(format)
    }

    /// Waits until the GPU operations that write to the picture have finished, like the kernel does
    /// for APIs that support implicit synchronization.
    pub(crate) fn wait_for_writers(&self) -> Result<()> {
        for plane in &self.planes {
            let mut entry = PollFd {
                fd: plane.fd.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            };
            loop {
                // SAFETY: there is one entry, whose file descriptor is open.
                match unsafe { poll(&mut entry, 1, TIMEOUT) } {
                    1.. => break,
                    0 => {
                        return Err(Error::Driver {
                            function: "poll",
                            message: "timeout",
                        });
                    }
                    _ if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => {}
                    _ => {
                        return Err(Error::Driver {
                            function: "poll",
                            message: "waiting for a DMA-BUF failed",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Returns the number of bytes that a DMA-BUF consists of.
pub(crate) fn memory_size(fd: &OwnedFd) -> Result<usize> {
    let size = fd
        .try_clone()
        .and_then(|fd| File::from(fd).seek(SeekFrom::End(0)))
        .map_err(|_| Error::NotAvailable("the file descriptor is not a DMA-BUF"))?;
    Ok(size.try_into().unwrap_or(usize::MAX))
}

/// How long GPU operations of others may take, in milliseconds.
const TIMEOUT: c_int = 5000;

/// The descriptor can be read, which means for a DMA-BUF that nothing writes to it.
const POLLIN: c_short = 1;

/// `struct pollfd`
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

unsafe extern "C" {
    fn poll(entries: *mut PollFd, count: c_ulong, timeout: c_int) -> c_int;
}

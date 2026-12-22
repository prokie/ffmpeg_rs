//! VA-API devices, configurations, contexts, and buffers.

use std::ffi::{CStr, c_int, c_uint, c_void};
use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use super::ffi::*;
use super::surface::{Surface, integer_attribute};
use crate::codec::Codec;
use crate::error::{Error, Result};

/// Calls a libva function with a display as first argument, and checks its status.
macro_rules! va {
    ($display:expr, $function:ident($($arg:expr),* $(,)?)) => {{
        let inner = &*$display.0;
        let status = (inner.library.$function)(inner.handle, $($arg),*);
        inner.library.check(stringify!($function), status)
    }};
}
pub(super) use va;

/// A connection to a VA-API driver.
///
/// Clones share the connection, which is closed when nothing uses it anymore.
#[derive(Clone)]
pub struct Display(pub(super) Arc<Inner>);

pub(super) struct Inner {
    pub(super) library: &'static Library,
    pub(super) handle: VADisplay,
    driver: String,
    /// The driver uses this file until the display is terminated.
    _device: File,
}

// SAFETY: libva functions are thread-safe (see "Multithreading Guide" in va.h). Contexts must not
// be used by several threads at the same time, which `Context` prevents by not being `Sync`.
unsafe impl Send for Inner {}
// SAFETY: see above.
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the display is initialized. Everything created from it holds a reference to
        // `self`, so nothing uses it anymore.
        unsafe { (self.library.vaTerminate)(self.handle) };
    }
}

impl fmt::Debug for Display {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Display").field(&self.0.driver).finish()
    }
}

/// A codec that the hardware can encode or decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capability {
    /// The codec.
    pub codec: Codec,
    /// Width of the largest supported picture.
    pub max_width: u32,
    /// Height of the largest supported picture.
    pub max_height: u32,
}

impl Display {
    /// Opens the first GPU that has a VA-API driver.
    ///
    /// Returns [`Error::NotAvailable`] if there is none, or if libva is not installed.
    pub fn open() -> Result<Self> {
        Library::get()?;
        let nodes = std::fs::read_dir("/dev/dri").into_iter().flatten();
        let mut nodes: Vec<_> = nodes.flatten().map(|entry| entry.path()).collect();
        nodes.retain(|path| path.to_string_lossy().contains("renderD"));
        nodes.sort();
        nodes
            .iter()
            .find_map(|path| Self::open_device(path).ok())
            .ok_or(Error::NotAvailable("no GPU with a VA-API driver"))
    }

    /// Opens a specific GPU by the path of its render node, such as `/dev/dri/renderD128`.
    pub fn open_device(path: impl AsRef<Path>) -> Result<Self> {
        let library = Library::get()?;
        let device = File::options()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|_| Error::NotAvailable("cannot open the GPU device"))?;
        // SAFETY: the file descriptor is open, and `Inner` keeps it open.
        let handle = unsafe { (library.vaGetDisplayDRM)(device.as_raw_fd()) };
        if handle.is_null() {
            return Err(Error::NotAvailable("not a GPU device"));
        }
        // SAFETY: the display is valid. Without callbacks, libva does not write to stderr.
        unsafe {
            (library.vaSetErrorCallback)(handle, None, ptr::null_mut());
            (library.vaSetInfoCallback)(handle, None, ptr::null_mut());
        }
        let (mut major, mut minor) = (0, 0);
        // SAFETY: the display is valid, and the version is written to local variables.
        let status = unsafe { (library.vaInitialize)(handle, &mut major, &mut minor) };
        if let Err(error) = library.check("vaInitialize", status) {
            // SAFETY: the display is valid and not used again. This frees it.
            unsafe { (library.vaTerminate)(handle) };
            return Err(error);
        }
        // SAFETY: the display is initialized. The driver returns null or a C string that is valid
        // while the display is.
        let driver = unsafe {
            let vendor = (library.vaQueryVendorString)(handle);
            if vendor.is_null() {
                String::new()
            } else {
                CStr::from_ptr(vendor).to_string_lossy().into_owned()
            }
        };
        Ok(Self(Arc::new(Inner {
            library,
            handle,
            driver,
            _device: device,
        })))
    }

    /// Returns the name and version of the driver.
    #[must_use]
    pub fn driver(&self) -> &str {
        &self.0.driver
    }

    /// Returns the codecs that this device can decode.
    #[must_use]
    pub fn decoders(&self) -> Vec<Capability> {
        self.capabilities(|profile| {
            let entrypoints = self.entrypoints(profile);
            entrypoints
                .contains(&VAEntrypointVLD)
                .then_some(VAEntrypointVLD)
        })
    }

    /// Returns the codecs that this device can encode.
    #[must_use]
    pub fn encoders(&self) -> Vec<Capability> {
        self.capabilities(|profile| self.encode_entrypoint(profile))
    }

    /// Lists the codecs that have a profile for which `entrypoint` returns a value.
    fn capabilities(
        &self,
        entrypoint: impl Fn(VAProfile) -> Option<VAEntrypoint>,
    ) -> Vec<Capability> {
        let capability = |codec| {
            let (profile, entrypoint) = profiles(codec)
                .iter()
                .find_map(|&profile| Some((profile, entrypoint(profile)?)))?;
            let (max_width, max_height) = self.max_size(profile, entrypoint);
            Some(Capability {
                codec,
                max_width,
                max_height,
            })
        };
        [Codec::H264, Codec::Hevc, Codec::Av1]
            .into_iter()
            .filter_map(capability)
            .collect()
    }

    /// Returns the operations that are supported for `profile`.
    pub(super) fn entrypoints(&self, profile: VAProfile) -> Vec<VAEntrypoint> {
        let inner = &*self.0;
        // SAFETY: the display is initialized.
        let max = unsafe { (inner.library.vaMaxNumEntrypoints)(inner.handle) };
        let mut entrypoints = vec![0; max.max(0) as usize];
        let mut count = 0;
        // SAFETY: the list has space for the maximum number of entries.
        let result = unsafe {
            va!(
                self,
                vaQueryConfigEntrypoints(profile, entrypoints.as_mut_ptr(), &mut count)
            )
        };
        let count = if result.is_ok() { count.max(0) } else { 0 };
        entrypoints.truncate(count as usize);
        entrypoints
    }

    /// Returns which kind of encoder is available for `profile`.
    pub(super) fn encode_entrypoint(&self, profile: VAProfile) -> Option<VAEntrypoint> {
        let available = self.entrypoints(profile);
        [VAEntrypointEncSlice, VAEntrypointEncSliceLP]
            .into_iter()
            .find(|entrypoint| available.contains(entrypoint))
    }

    /// Returns the value of a configuration attribute, or `None` if the driver doesn't know it.
    pub(super) fn attribute(
        &self,
        profile: VAProfile,
        entrypoint: VAEntrypoint,
        attribute: c_uint,
    ) -> Option<u32> {
        let mut attribute = VAConfigAttrib {
            type_: attribute,
            value: VA_ATTRIB_NOT_SUPPORTED,
        };
        // SAFETY: the pointer refers to one attribute, which matches the count.
        let result = unsafe {
            va!(
                self,
                vaGetConfigAttributes(profile, entrypoint, &mut attribute, 1)
            )
        };
        (result.is_ok() && attribute.value != VA_ATTRIB_NOT_SUPPORTED).then_some(attribute.value)
    }

    /// Returns the size of the largest supported picture.
    pub(super) fn max_size(&self, profile: VAProfile, entrypoint: VAEntrypoint) -> (u32, u32) {
        let max = |attribute| {
            self.attribute(profile, entrypoint, attribute)
                .unwrap_or(4096)
        };
        (
            max(VAConfigAttribMaxPictureWidth),
            max(VAConfigAttribMaxPictureHeight),
        )
    }
}

/// Returns the profiles for 8-bit 4:2:0 video, from the most to the least capable one.
pub(super) fn profiles(codec: Codec) -> &'static [VAProfile] {
    match codec {
        Codec::H264 => &[
            VAProfileH264High,
            VAProfileH264Main,
            VAProfileH264ConstrainedBaseline,
        ],
        Codec::Hevc => &[VAProfileHEVCMain],
        Codec::Av1 => &[VAProfileAV1Profile0],
    }
}

/// An operation with specific settings that contexts can be created for.
pub(super) struct Config {
    pub(super) display: Display,
    pub(super) id: VAConfigID,
}

impl Config {
    pub(super) fn new(
        display: &Display,
        profile: VAProfile,
        entrypoint: VAEntrypoint,
        attributes: &[(c_uint, u32)],
    ) -> Result<Self> {
        let mut attributes: Vec<_> = attributes
            .iter()
            .map(|&(type_, value)| VAConfigAttrib { type_, value })
            .collect();
        let mut id = VA_INVALID_ID;
        // SAFETY: the attribute pointer and count belong together, and the identifier is written
        // to a local variable.
        unsafe {
            va!(
                display,
                vaCreateConfig(
                    profile,
                    entrypoint,
                    attributes.as_mut_ptr(),
                    attributes.len() as c_int,
                    &mut id,
                )
            )?;
        }
        Ok(Self {
            display: display.clone(),
            id,
        })
    }

    /// Returns a requirement for surfaces, or `None` if the driver doesn't know it.
    pub(super) fn surface_attribute(&self, type_: c_uint) -> Option<u32> {
        let mut count = 0;
        // SAFETY: without a list, the driver only writes the number of attributes.
        unsafe {
            va!(
                self.display,
                vaQuerySurfaceAttributes(self.id, ptr::null_mut(), &mut count)
            )
        }
        .ok()?;
        let mut attributes = vec![integer_attribute(0, 0); count as usize];
        // SAFETY: the list has space for `count` attributes.
        unsafe {
            va!(
                self.display,
                vaQuerySurfaceAttributes(self.id, attributes.as_mut_ptr(), &mut count)
            )
        }
        .ok()?;
        attributes.truncate(count as usize);
        let attribute = attributes.iter().find(|attribute| {
            attribute.type_ == type_
                && attribute.flags & VA_SURFACE_ATTRIB_GETTABLE != 0
                && attribute.value.type_ == VAGenericValueTypeInteger
        })?;
        // SAFETY: the type says that this is an integer.
        Some(unsafe { attribute.value.value.i }.cast_unsigned())
    }
}

impl Drop for Config {
    fn drop(&mut self) {
        // SAFETY: the configuration exists, and `Context` keeps the ones it uses.
        let _ = unsafe { va!(self.display, vaDestroyConfig(self.id)) };
    }
}

/// An encoder, decoder, or video processor for one picture size.
pub(super) struct Context {
    pub(super) config: Config,
    id: VAContextID,
    /// Contexts must not be used by several threads at the same time.
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl Context {
    pub(super) fn new(config: Config, width: u32, height: u32) -> Result<Self> {
        let mut id = VA_INVALID_ID;
        // SAFETY: the configuration exists. The list of render targets may be empty, because
        // drivers accept any surface later.
        unsafe {
            va!(
                config.display,
                vaCreateContext(
                    config.id,
                    width as c_int,
                    height as c_int,
                    VA_PROGRESSIVE,
                    ptr::null_mut(),
                    0,
                    &mut id,
                )
            )?;
        }
        Ok(Self {
            config,
            id,
            _not_sync: std::marker::PhantomData,
        })
    }

    pub(super) fn display(&self) -> &Display {
        &self.config.display
    }

    /// Creates a buffer with the parameters for one picture or slice.
    pub(super) fn parameters<T: Parameters>(&self, parameters: &T) -> Result<Buffer> {
        self.parameter_list(std::slice::from_ref(parameters))
    }

    /// Creates a buffer with the parameters for several slices.
    pub(super) fn parameter_list<T: Parameters>(&self, parameters: &[T]) -> Result<Buffer> {
        let data = parameters.as_ptr().cast_mut().cast();
        // SAFETY: `Parameters` guarantees that the type is right and has no dangling pointers.
        unsafe { self.create_buffer(T::TYPE, size_of::<T>(), parameters.len(), data) }
    }

    /// Creates a buffer that contains a part of a bitstream.
    pub(super) fn bitstream(&self, type_: VABufferType, data: &[u8]) -> Result<Buffer> {
        debug_assert!(type_ == VASliceDataBufferType || type_ == VAEncPackedHeaderDataBufferType);
        // SAFETY: buffers of these types contain any bytes, and the size is the one of the slice.
        unsafe { self.create_buffer(type_, data.len(), 1, data.as_ptr().cast_mut().cast()) }
    }

    /// Creates a buffer that an encoder writes up to `size` bytes to.
    pub(super) fn coded_buffer(&self, size: usize) -> Result<Buffer> {
        // SAFETY: the driver allocates the memory if there is no initial data.
        unsafe { self.create_buffer(VAEncCodedBufferType, size, 1, ptr::null_mut()) }
    }

    /// Creates a buffer with a copy of `data`.
    ///
    /// # Safety
    ///
    /// `data` must be null, or point to `count` elements of `size` bytes that are valid content for
    /// a buffer of type `type_`. If they contain pointers, those must be valid while the buffer is
    /// used.
    pub(super) unsafe fn create_buffer(
        &self,
        type_: VABufferType,
        size: usize,
        count: usize,
        data: *mut c_void,
    ) -> Result<Buffer> {
        let to_uint =
            |value| c_uint::try_from(value).map_err(|_| Error::Unsupported("oversized packets"));
        let (size, count) = (to_uint(size)?, to_uint(count)?);
        let mut id = VA_INVALID_ID;
        // SAFETY: the context exists, and the caller guarantees that the data is valid. libva
        // only reads it, even though the pointer is mutable.
        unsafe {
            va!(
                self.display(),
                vaCreateBuffer(self.id, type_, size, count, data, &mut id)
            )?;
        }
        Ok(Buffer {
            display: self.display().clone(),
            id,
        })
    }

    /// Starts an operation that reads from (encoder) or writes to (otherwise) `surface`.
    pub(super) fn render(&self, surface: &Surface, buffers: &[Buffer]) -> Result<()> {
        let mut ids: Vec<VABufferID> = buffers.iter().map(|buffer| buffer.id).collect();
        // SAFETY: the context, the surface, and the buffers exist until the operation was
        // submitted, after which the driver keeps what it needs. The operation is always ended.
        unsafe {
            va!(self.display(), vaBeginPicture(self.id, surface.id()))?;
            let rendered = va!(
                self.display(),
                vaRenderPicture(self.id, ids.as_mut_ptr(), ids.len() as c_int)
            );
            let ended = va!(self.display(), vaEndPicture(self.id));
            rendered.and(ended)
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the context exists and is not used anymore.
        let _ = unsafe { va!(self.display(), vaDestroyContext(self.id)) };
    }
}

/// Memory that is shared with the driver.
pub(super) struct Buffer {
    display: Display,
    id: VABufferID,
}

impl Buffer {
    pub(super) fn id(&self) -> VABufferID {
        self.id
    }

    /// Waits for the encoder, and appends the bitstream it wrote to this coded buffer to `out`.
    ///
    /// `surface` is the picture that was encoded.
    pub(super) fn read_coded(&self, surface: &Surface, out: &mut Vec<u8>) -> Result<()> {
        surface.sync()?;
        let mapping = Mapping::new(&self.display, self.id)?;
        let mut segment = mapping.data.cast::<VACodedBufferSegment>().cast_const();
        // SAFETY: a mapped coded buffer starts with a list of segments, which point to the data
        // and to the next segment or null. All of it is valid while the buffer is mapped.
        while let Some(current) = unsafe { segment.as_ref() } {
            if current.status & VA_CODED_BUF_STATUS_SLICE_OVERFLOW_MASK != 0 {
                return Err(Error::Driver {
                    function: "vaMapBuffer",
                    message: "encoded picture does not fit into the buffer",
                });
            }
            if current.status & VA_CODED_BUF_STATUS_BAD_BITSTREAM != 0 {
                return Err(Error::Driver {
                    function: "vaMapBuffer",
                    message: "encoding failed",
                });
            }
            if current.size > 0 && !current.buf.is_null() {
                // SAFETY: see above.
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(current.buf.cast(), current.size as usize)
                });
            }
            segment = current.next.cast();
        }
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the buffer exists and is not used anymore.
        let _ = unsafe { va!(self.display, vaDestroyBuffer(self.id)) };
    }
}

/// Makes the content of a buffer accessible until it is dropped.
pub(super) struct Mapping<'a> {
    display: &'a Display,
    id: VABufferID,
    pub(super) data: *mut c_void,
}

impl<'a> Mapping<'a> {
    pub(super) fn new(display: &'a Display, id: VABufferID) -> Result<Self> {
        let mut data = ptr::null_mut();
        // SAFETY: the address is written to a local variable. Invalid buffers are reported.
        unsafe { va!(display, vaMapBuffer(id, &mut data)) }?;
        if data.is_null() {
            return Err(Error::Driver {
                function: "vaMapBuffer",
                message: "no data",
            });
        }
        Ok(Self { display, id, data })
    }
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        // SAFETY: the buffer is mapped, and `data` is not used anymore.
        let _ = unsafe { va!(self.display, vaUnmapBuffer(self.id)) };
    }
}

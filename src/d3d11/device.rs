//! GPUs, their capabilities, and the locks that serialize their use.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use super::ffi::*;
use crate::codec::Codec;
use crate::error::{Error, Result};
use crate::hardware::Capability;

/// A GPU, opened with Direct3D 11.
///
/// Clones share the device, which is closed when nothing uses it anymore. It can be used by
/// several threads at the same time.
#[derive(Clone)]
pub struct Device(pub(super) Arc<Inner>);

pub(super) struct Inner {
    pub(super) device: Com<ID3D11Device>,
    pub(super) context: Com<ID3D11DeviceContext>,
    pub(super) video_device: Com<ID3D11VideoDevice>,
    pub(super) video_context: Com<ID3D11VideoContext>,
    multithread: Com<ID3D10Multithread>,
    /// Name of the GPU.
    name: String,
    pub(super) vendor_id: u32,
    /// Gives Media Foundation access to the device. Created for the first encoder.
    manager: OnceLock<Result<Com<IMFDXGIDeviceManager>>>,
    /// Encoders, which are found when they are needed for the first time.
    encoders: OnceLock<Vec<Capability>>,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Device").field(&self.0.name).finish()
    }
}

/// Picture sizes that are tried to find the largest supported one, from the largest to the
/// smallest.
pub(super) const PROBED_SIZES: [(u32, u32); 5] = [
    (8192, 8192),
    (8192, 4352),
    (4096, 4096),
    (4096, 2304),
    (1920, 1088),
];

impl Device {
    /// Opens the first GPU that supports Direct3D 11, skipping software renderers.
    ///
    /// Returns [`Error::NotAvailable`] if there is none.
    pub fn open() -> Result<Self> {
        let adapters = adapters()?;
        adapters
            .iter()
            .filter(|(_, desc)| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE == 0)
            .find_map(|(adapter, desc)| Self::create(adapter, desc).ok())
            .ok_or(Error::NotAvailable("no GPU with Direct3D 11 video support"))
    }

    /// Opens a specific GPU by its position in the list of DXGI, where 0 is the primary GPU.
    pub fn open_adapter(index: u32) -> Result<Self> {
        let adapters = adapters()?;
        let (adapter, desc) = adapters
            .get(index as usize)
            .ok_or(Error::NotAvailable("no GPU with this index"))?;
        Self::create(adapter, desc)
    }

    fn create(adapter: &Com<IDXGIAdapter1>, desc: &DXGI_ADAPTER_DESC1) -> Result<Self> {
        let graphics = Graphics::get()?;
        let levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut context = ptr::null_mut();
        // SAFETY: the adapter is valid, the list of feature levels has the given length, and the
        // device and context are written to local variables, whose references this takes over.
        let (device, context) = unsafe {
            let device = Com::<ID3D11Device>::create("D3D11CreateDevice", |device| {
                (graphics.D3D11CreateDevice)(
                    adapter.as_raw(),
                    D3D_DRIVER_TYPE_UNKNOWN,
                    ptr::null_mut(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                    levels.as_ptr(),
                    levels.len() as u32,
                    D3D11_SDK_VERSION,
                    device,
                    ptr::null_mut(),
                    &mut context,
                )
            })?;
            let context = Com::<ID3D11DeviceContext>::from_raw(context).ok_or(Error::Driver {
                function: "D3D11CreateDevice",
                message: "no immediate context",
            })?;
            (device, context)
        };
        // SAFETY: (for both) the object is a D3D11 device or context.
        unsafe { Self::from_parts(device, context, desc) }
    }

    /// Completes a device.
    ///
    /// # Safety
    ///
    /// `context` must be the immediate context of `device`, which belongs to the GPU of `desc`.
    unsafe fn from_parts(
        device: Com<ID3D11Device>,
        context: Com<ID3D11DeviceContext>,
        desc: &DXGI_ADAPTER_DESC1,
    ) -> Result<Self> {
        let not_available = |_| Error::NotAvailable("the GPU has no video functions");
        let video_device = device.cast::<ID3D11VideoDevice>().map_err(not_available)?;
        let video_context = context
            .cast::<ID3D11VideoContext>()
            .map_err(not_available)?;
        let multithread = context.cast::<ID3D10Multithread>()?;
        // SAFETY: protecting the immediate context with a lock has no requirements. Media
        // Foundation requires it, and this crate uses the context from several threads.
        unsafe { com!(multithread, SetMultithreadProtected(1)) };
        let name_length = desc.Description.iter().position(|&c| c == 0);
        let name = &desc.Description[..name_length.unwrap_or(desc.Description.len())];
        Ok(Self(Arc::new(Inner {
            device,
            context,
            video_device,
            video_context,
            multithread,
            name: String::from_utf16_lossy(name),
            vendor_id: desc.VendorId,
            manager: OnceLock::new(),
            encoders: OnceLock::new(),
        })))
    }

    /// Uses a device that was created elsewhere, for example to share textures with it without
    /// copying them. It must have been created with `D3D11_CREATE_DEVICE_VIDEO_SUPPORT`.
    ///
    /// The immediate context of the device is protected by a lock from now on
    /// (`ID3D10Multithread::SetMultithreadProtected`), which other users of the context have to
    /// take as well (`ID3D10Multithread::Enter`) if they use it from several threads.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `ID3D11Device` pointer. This adds a reference to it, so the caller
    /// keeps its own.
    pub unsafe fn from_raw(device: *mut c_void) -> Result<Self> {
        // SAFETY: the caller guarantees that this is a device.
        let device = unsafe { Com::<ID3D11Device>::from_borrowed(device) }
            .ok_or(Error::NotAvailable("no Direct3D 11 device"))?;
        // SAFETY: the device stores its immediate context in the given location.
        let context = unsafe {
            let mut context = ptr::null_mut();
            com!(device, GetImmediateContext(&mut context));
            Com::<ID3D11DeviceContext>::from_raw(context).ok_or(Error::Driver {
                function: "GetImmediateContext",
                message: "no immediate context",
            })?
        };
        let dxgi_device = device.cast::<IDXGIDevice>()?;
        // SAFETY: the adapter and its description are written to local variables.
        let desc = unsafe {
            let adapter = Com::<IUnknown>::create("GetAdapter", |adapter| {
                com!(dxgi_device, GetAdapter(adapter))
            })?;
            let adapter = adapter.cast::<IDXGIAdapter1>()?;
            let mut desc = DXGI_ADAPTER_DESC1::default();
            check("GetDesc1", com!(adapter, GetDesc1(&mut desc)))?;
            desc
        };
        // SAFETY: the context is the immediate context of the device, which belongs to the adapter.
        unsafe { Self::from_parts(device, context, &desc) }
    }

    /// Returns the `ID3D11Device` pointer of this device, without adding a reference.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.0.device.as_raw()
    }

    /// Returns the name of the GPU.
    #[must_use]
    pub fn driver(&self) -> &str {
        &self.0.name
    }

    /// Returns the codecs that this device can decode.
    #[must_use]
    pub fn decoders(&self) -> Vec<Capability> {
        let profiles = self.decoder_profiles();
        let capability = |codec| {
            let profile = decoder_profile(codec);
            if !profiles.contains(&profile) {
                return None;
            }
            let mut supported = 0;
            // SAFETY: the profile is valid, and the result is written to a local variable.
            let result = unsafe {
                com!(
                    self.0.video_device,
                    CheckVideoDecoderFormat(&profile, DXGI_FORMAT_NV12, &mut supported)
                )
            };
            if result < 0 || supported == 0 {
                return None;
            }
            let (max_width, max_height) = PROBED_SIZES.into_iter().find(|&size| {
                self.decoder_configs(profile, size)
                    .is_ok_and(|c| !c.is_empty())
            })?;
            Some(Capability {
                codec,
                max_width,
                max_height,
            })
        };
        CODECS.into_iter().filter_map(capability).collect()
    }

    /// Returns the codecs that this device can encode.
    #[must_use]
    pub fn encoders(&self) -> Vec<Capability> {
        self.0
            .encoders
            .get_or_init(|| super::encoder::probe(self))
            .clone()
    }

    /// Returns the decoding profiles that the GPU supports.
    fn decoder_profiles(&self) -> Vec<GUID> {
        let video = &self.0.video_device;
        // SAFETY: the count has no requirements, and each profile is written to a local variable.
        unsafe {
            let count = com!(video, GetVideoDecoderProfileCount());
            (0..count)
                .filter_map(|i| {
                    let mut profile = GUID::default();
                    let result = com!(video, GetVideoDecoderProfile(i, &mut profile));
                    (result >= 0).then_some(profile)
                })
                .collect()
        }
    }

    /// Returns the ways in which the GPU can decode pictures of the given size with `profile`.
    pub(super) fn decoder_configs(
        &self,
        profile: GUID,
        (width, height): (u32, u32),
    ) -> Result<Vec<D3D11_VIDEO_DECODER_CONFIG>> {
        let desc = D3D11_VIDEO_DECODER_DESC {
            Guid: profile,
            SampleWidth: width,
            SampleHeight: height,
            OutputFormat: DXGI_FORMAT_NV12,
        };
        let video = &self.0.video_device;
        let mut count = 0;
        // SAFETY: the description is valid, and the results are written to local variables.
        unsafe {
            check(
                "GetVideoDecoderConfigCount",
                com!(video, GetVideoDecoderConfigCount(&desc, &mut count)),
            )?;
            (0..count)
                .map(|i| {
                    let mut config = D3D11_VIDEO_DECODER_CONFIG::default();
                    let result = com!(video, GetVideoDecoderConfig(&desc, i, &mut config));
                    check("GetVideoDecoderConfig", result).map(|()| config)
                })
                .collect()
        }
    }

    /// Returns the object that gives Media Foundation transforms access to this device.
    pub(super) fn manager(&self) -> Result<&Com<IMFDXGIDeviceManager>> {
        self.0
            .manager
            .get_or_init(|| {
                let library = MediaFoundation::get()?;
                let mut token = 0;
                // SAFETY: the manager is written to a local variable, and is then given the device
                // with the token that belongs to it.
                unsafe {
                    let manager = Com::<IMFDXGIDeviceManager>::create(
                        "MFCreateDXGIDeviceManager",
                        |manager| (library.MFCreateDXGIDeviceManager)(&mut token, manager),
                    )?;
                    let result = com!(manager, ResetDevice(self.0.device.as_raw(), token));
                    check("ResetDevice", result)?;
                    Ok(manager)
                }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Takes the lock of the immediate context until the result is dropped. The lock can be taken
    /// several times by the same thread.
    pub(super) fn lock(&self) -> DeviceLock<'_> {
        // SAFETY: the lock is released when the guard is dropped.
        unsafe { com!(self.0.multithread, Enter()) };
        DeviceLock(self)
    }

    /// Waits until the GPU has finished all work that was submitted before.
    ///
    /// This is needed before other devices or processes read the results.
    pub(crate) fn wait(&self) -> Result<()> {
        let desc = D3D11_QUERY_DESC {
            Query: D3D11_QUERY_EVENT,
            MiscFlags: 0,
        };
        // SAFETY: the query is written to a local variable. Its result is a `BOOL`, which is
        // written to a local variable of that size.
        unsafe {
            let query = Com::<ID3D11Query>::create("CreateQuery", |query| {
                com!(self.0.device, CreateQuery(&desc, query))
            })?;
            com!(self.0.context, End(query.as_raw()));
            let start = Instant::now();
            loop {
                let mut done: BOOL = 0;
                let result = com!(
                    self.0.context,
                    GetData(
                        query.as_raw(),
                        (&raw mut done).cast(),
                        size_of::<BOOL>() as u32,
                        0
                    )
                );
                check("GetData", result)?;
                if result == S_OK && done != 0 {
                    return Ok(());
                }
                // Most operations take less than a millisecond, but sleeping can take longer.
                if start.elapsed() < Duration::from_millis(1) {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }
}

/// Keeps the immediate context of a device locked.
pub(super) struct DeviceLock<'a>(&'a Device);

impl Drop for DeviceLock<'_> {
    fn drop(&mut self) {
        // SAFETY: the lock was taken by `Device::lock` on this thread.
        unsafe { com!(self.0.0.multithread, Leave()) };
    }
}

/// The codecs in the order in which capabilities are listed.
pub(super) const CODECS: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];

/// Returns the profile for 8-bit 4:2:0 video.
pub(super) fn decoder_profile(codec: Codec) -> GUID {
    match codec {
        Codec::H264 => D3D11_DECODER_PROFILE_H264_VLD_NOFGT,
        Codec::Hevc => D3D11_DECODER_PROFILE_HEVC_VLD_MAIN,
        Codec::Av1 => DXVA_ModeAV1_VLD_Profile0,
    }
}

/// Lists the GPUs with their descriptions.
fn adapters() -> Result<Vec<(Com<IDXGIAdapter1>, DXGI_ADAPTER_DESC1)>> {
    let graphics = Graphics::get()?;
    // SAFETY: the factory and the adapters are written to local variables. The loop ends when
    // there are no more adapters.
    unsafe {
        let factory = Com::<IDXGIFactory1>::create("CreateDXGIFactory1", |factory| {
            (graphics.CreateDXGIFactory1)(&IDXGIFactory1::IID, factory)
        })?;
        let mut adapters = Vec::new();
        for index in 0.. {
            let mut adapter = ptr::null_mut();
            let result = com!(factory, EnumAdapters1(index, &mut adapter));
            if result == DXGI_ERROR_NOT_FOUND {
                break;
            }
            check("EnumAdapters1", result)?;
            let Some(adapter) = Com::<IDXGIAdapter1>::from_raw(adapter) else {
                break;
            };
            let mut desc = DXGI_ADAPTER_DESC1::default();
            check("GetDesc1", com!(adapter, GetDesc1(&mut desc)))?;
            adapters.push((adapter, desc));
        }
        Ok(adapters)
    }
}

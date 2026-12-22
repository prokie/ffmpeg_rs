//! Direct3D 11, DXGI, DXVA, and Media Foundation types and functions.
//!
//! These are written by hand from the headers of the Windows SDK 10.0.19041, and the AV1
//! structures of DXVA from mingw-w64, so builds don't need them. Only the parts that this crate
//! uses are here: the method tables of COM interfaces have placeholders for the other methods. The
//! DLLs are loaded at runtime, because Windows N editions have no Media Foundation.

#![allow(
    non_snake_case,
    non_camel_case_types,
    non_upper_case_globals,
    clippy::upper_case_acronyms
)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::error::{Error, Result};

pub type HRESULT = i32;
pub type BOOL = i32;
pub type HANDLE = *mut c_void;
pub type DXGI_FORMAT = u32;

pub const S_OK: HRESULT = 0;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub const DXGI_ERROR_WAS_STILL_DRAWING: HRESULT = 0x887A_000A_u32 as i32;
pub const MF_E_NO_EVENTS_AVAILABLE: HRESULT = 0xC00D_3E80_u32 as i32;

pub const DXGI_FORMAT_R8G8B8A8_UNORM: DXGI_FORMAT = 28;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: DXGI_FORMAT = 87;
pub const DXGI_FORMAT_B8G8R8X8_UNORM: DXGI_FORMAT = 88;
pub const DXGI_FORMAT_NV12: DXGI_FORMAT = 103;

/// `DXGI_ADAPTER_FLAG_SOFTWARE`: the Microsoft Basic Render Driver.
pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const DXGI_SHARED_RESOURCE_READ: u32 = 0x8000_0000;
pub const DXGI_SHARED_RESOURCE_WRITE: u32 = 1;

pub const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xb100;
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
pub const D3D11_SDK_VERSION: u32 = 7;
pub const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
pub const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;

pub const D3D11_USAGE_DEFAULT: u32 = 0;
pub const D3D11_USAGE_STAGING: u32 = 3;
pub const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
pub const D3D11_BIND_DECODER: u32 = 0x200;
pub const D3D11_CPU_ACCESS_WRITE: u32 = 0x1_0000;
pub const D3D11_CPU_ACCESS_READ: u32 = 0x2_0000;
pub const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;
pub const D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX: u32 = 0x100;
pub const D3D11_RESOURCE_MISC_SHARED_NTHANDLE: u32 = 0x800;
pub const D3D11_MAP_READ: u32 = 1;
pub const D3D11_MAP_WRITE: u32 = 2;
pub const D3D11_QUERY_EVENT: u32 = 0;

pub const D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS: u32 = 0;
pub const D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX: u32 = 4;
pub const D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL: u32 = 5;
pub const D3D11_VIDEO_DECODER_BUFFER_BITSTREAM: u32 = 6;
pub const D3D11_VDOV_DIMENSION_TEXTURE2D: u32 = 1;
pub const D3D11_VPIV_DIMENSION_TEXTURE2D: u32 = 1;
pub const D3D11_VPOV_DIMENSION_TEXTURE2D: u32 = 1;
pub const D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE: u32 = 0;
pub const D3D11_VIDEO_USAGE_OPTIMAL_QUALITY: u32 = 2;
pub const D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT: u32 = 1;

pub const MF_VERSION: u32 = 0x0002_0070;
pub const MFSTARTUP_LITE: u32 = 1;
pub const MFT_ENUM_FLAG_HARDWARE: u32 = 0x4;
pub const MFT_ENUM_FLAG_SORTANDFILTER: u32 = 0x40;
pub const MFT_MESSAGE_COMMAND_FLUSH: u32 = 0;
pub const MFT_MESSAGE_SET_D3D_MANAGER: u32 = 2;
pub const MFT_MESSAGE_NOTIFY_BEGIN_STREAMING: u32 = 0x1000_0000;
pub const MFT_MESSAGE_NOTIFY_END_STREAMING: u32 = 0x1000_0001;
pub const MFT_MESSAGE_NOTIFY_START_OF_STREAM: u32 = 0x1000_0003;
pub const MF_EVENT_FLAG_NO_WAIT: u32 = 1;
pub const METransformNeedInput: u32 = 601;
pub const METransformHaveOutput: u32 = 602;
pub const MFVideoInterlace_Progressive: u32 = 2;
pub const MFNominalRange_16_235: u32 = 2;
pub const MFVideoTransferMatrix_BT709: u32 = 1;
pub const MFVideoPrimaries_BT709: u32 = 2;
pub const MFVideoTransFunc_709: u32 = 5;
pub const eAVEncCommonRateControlMode_CBR: u32 = 0;
pub const eAVEncH264VProfile_High: u32 = 100;
pub const eAVEncH265VProfile_Main_420_8: u32 = 1;
pub const eAVEncAV1VProfile_Main_420_8: u32 = 1;

pub const VT_BOOL: u16 = 11;
pub const VT_UI4: u16 = 19;
pub const VARIANT_TRUE: i16 = -1;

/// A globally unique identifier, for example of an interface.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl GUID {
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

/// Implements `Default` as all zeros, which is how the APIs expect unused and reserved fields.
macro_rules! zeroed_default {
    ($($name:ident),* $(,)?) => {$(
        impl Default for $name {
            fn default() -> Self {
                // SAFETY: the type consists of integers, floats, and nullable pointers, for which
                // all zeros are valid.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

/// Defines a set of C bit fields, which are packed into an integer from the lowest bit up.
macro_rules! bit_fields {
    (
        $(#[$doc:meta])*
        $name:ident: $int:ty { $($(#[$field_doc:meta])* $field:ident: $width:literal),* $(,)? }
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name {
            $($(#[$field_doc])* pub $field: u32),*
        }

        impl $name {
            /// Returns the value of the C union that contains these bit fields.
            pub fn pack(self) -> $int {
                let mut value: $int = 0;
                let mut shift = 0;
                $(
                    debug_assert!(
                        self.$field < 1 << $width,
                        concat!(stringify!($field), " does not fit")
                    );
                    value |= (self.$field as $int) << shift;
                    shift += $width;
                )*
                let _ = shift;
                value
            }
        }
    };
}

/// The methods that every COM interface starts with.
#[repr(C)]
pub struct IUnknownVtbl {
    pub QueryInterface: unsafe extern "system" fn(
        this: *mut c_void,
        riid: *const GUID,
        object: *mut *mut c_void,
    ) -> HRESULT,
    pub AddRef: unsafe extern "system" fn(this: *mut c_void) -> u32,
    pub Release: unsafe extern "system" fn(this: *mut c_void) -> u32,
}

/// A COM interface, whose objects start with a pointer to a table of methods.
///
/// # Safety
///
/// `Vtable` must be `#[repr(C)]`, start with an [`IUnknownVtbl`], and have the methods of the
/// interface with the identifier `IID` in the order of its header.
pub unsafe trait Interface {
    const IID: GUID;
    type Vtable;
}

/// Declares a COM interface and its method table, which extends `IUnknownVtbl`.
macro_rules! com_interface {
    (
        $(#[$doc:meta])*
        $name:ident, $iid:expr,
        $vtable:ident { $($fields:tt)* }
    ) => {
        $(#[$doc])*
        pub enum $name {}

        // SAFETY: the method tables are generated from the C declarations in the headers.
        unsafe impl Interface for $name {
            const IID: GUID = $iid;
            type Vtable = $vtable;
        }

        #[repr(C)]
        pub struct $vtable {
            pub base: IUnknownVtbl,
            $($fields)*
        }
    };
}

/// Any COM object.
pub enum IUnknown {}

// SAFETY: this is the interface that all others extend.
unsafe impl Interface for IUnknown {
    const IID: GUID = GUID::new(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
    type Vtable = IUnknownVtbl;
}

/// Calls a method of a [`Com`] object.
macro_rules! com {
    ($object:expr, $method:ident($($arg:expr),* $(,)?)) => {{
        let object = &$object;
        (object.vtable().$method)(object.as_raw(), $($arg),*)
    }};
}
pub(super) use com;

/// A reference to a COM object, which is released when this is dropped.
pub struct Com<T: Interface> {
    object: NonNull<c_void>,
    _interface: PhantomData<T>,
}

// SAFETY: this crate only uses free-threaded objects: Direct3D 11 objects, whose immediate context
// is protected by a lock (`ID3D10Multithread`), and Media Foundation objects in the multithreaded
// apartment.
unsafe impl<T: Interface> Send for Com<T> {}
// SAFETY: see above.
unsafe impl<T: Interface> Sync for Com<T> {}

impl<T: Interface> Com<T> {
    /// Takes over a reference to an object, or returns `None` for null.
    ///
    /// # Safety
    ///
    /// `object` must be null, or an object that implements `T` and is referenced by nothing else
    /// that releases it.
    pub unsafe fn from_raw(object: *mut c_void) -> Option<Self> {
        NonNull::new(object).map(|object| Self {
            object,
            _interface: PhantomData,
        })
    }

    /// Adds a reference to an object that the caller keeps, or returns `None` for null.
    ///
    /// # Safety
    ///
    /// `object` must be null, or an object that implements `T`.
    pub unsafe fn from_borrowed(object: *mut c_void) -> Option<Self> {
        // SAFETY: guaranteed by the caller. The reference of the caller is not released, because
        // this is never dropped.
        let borrowed = std::mem::ManuallyDrop::new(unsafe { Self::from_raw(object) }?);
        Some(Self::clone(&borrowed))
    }

    /// Calls `create` with a location for an object, and takes over the object it creates.
    ///
    /// # Safety
    ///
    /// `create` must store null or an object that implements `T` at the location, and return its
    /// result.
    pub unsafe fn create(
        function: &'static str,
        create: impl FnOnce(*mut *mut c_void) -> HRESULT,
    ) -> Result<Self> {
        let mut object = ptr::null_mut();
        check(function, create(&mut object))?;
        // SAFETY: guaranteed by the caller.
        unsafe { Self::from_raw(object) }.ok_or(Error::Driver {
            function,
            message: "no object",
        })
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.object.as_ptr()
    }

    pub fn vtable(&self) -> &T::Vtable {
        // SAFETY: COM objects start with a pointer to their method table, which is valid while the
        // object exists.
        unsafe { &**self.object.as_ptr().cast::<*const T::Vtable>() }
    }

    fn unknown(&self) -> &IUnknownVtbl {
        // SAFETY: all method tables start with those of `IUnknown`.
        unsafe { &**self.object.as_ptr().cast::<*const IUnknownVtbl>() }
    }

    /// Returns another interface of the same object.
    pub fn cast<U: Interface>(&self) -> Result<Com<U>> {
        // SAFETY: `QueryInterface` stores an object of the requested interface, or fails.
        unsafe {
            Com::create("QueryInterface", |object| {
                (self.unknown().QueryInterface)(self.as_raw(), &U::IID, object)
            })
        }
    }
}

impl<T: Interface> Clone for Com<T> {
    fn clone(&self) -> Self {
        // SAFETY: the object is valid, and the new reference is released by the clone.
        unsafe { (self.unknown().AddRef)(self.as_raw()) };
        Self {
            object: self.object,
            _interface: PhantomData,
        }
    }
}

impl<T: Interface> Drop for Com<T> {
    fn drop(&mut self) {
        // SAFETY: this owns one reference, which is not used anymore.
        unsafe { (self.unknown().Release)(self.as_raw()) };
    }
}

/// Returns an error if `result` says that `function` failed.
pub fn check(function: &'static str, result: HRESULT) -> Result<()> {
    if result >= 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            function,
            message: message(result),
        })
    }
}

/// Describes an error code.
fn message(result: HRESULT) -> &'static str {
    match result as u32 {
        0x8000_4001 => "not implemented",
        0x8000_4002 => "interface not supported",
        0x8000_4005 => "unspecified failure",
        0x8000_000A => "the data is not available yet",
        0x8007_000E => "out of memory",
        0x8007_0057 => "invalid argument",
        0x887A_0001 => "invalid call",
        0x887A_0004 => "not supported by the GPU or driver",
        0x887A_0005 => "the GPU was removed or its driver was updated",
        0x887A_0006 => "the GPU stopped responding",
        0x887A_0007 => "the GPU was reset",
        0x887A_0020 => "internal driver error",
        0xC00D_36B4 => "the media type is not supported",
        0xC00D_36B5 => "the transform does not accept input now",
        0xC00D_3704 => "the hardware encoder failed to start",
        0xC00D_6D60 => "the media type is not set",
        0xC00D_6D76 => "the transform does not support this Direct3D device",
        0xC00D_6D77 => "the asynchronous transform is locked",
        _ => {
            // Unknown codes are kept, so that each of them is formatted once.
            static UNKNOWN: OnceLock<Mutex<HashMap<HRESULT, &'static str>>> = OnceLock::new();
            let mut known = UNKNOWN
                .get_or_init(Mutex::default)
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            known.entry(result).or_insert_with(|| {
                Box::leak(format!("error 0x{:08X}", result as u32).into_boxed_str())
            })
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LUID {
    pub LowPart: u32,
    pub HighPart: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DXGI_ADAPTER_DESC1 {
    pub Description: [u16; 128],
    pub VendorId: u32,
    pub DeviceId: u32,
    pub SubSysId: u32,
    pub Revision: u32,
    pub DedicatedVideoMemory: usize,
    pub DedicatedSystemMemory: usize,
    pub SharedSystemMemory: usize,
    pub AdapterLuid: LUID,
    pub Flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DXGI_SAMPLE_DESC {
    pub Count: u32,
    pub Quality: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DXGI_RATIONAL {
    pub Numerator: u32,
    pub Denominator: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3D11_TEXTURE2D_DESC {
    pub Width: u32,
    pub Height: u32,
    pub MipLevels: u32,
    pub ArraySize: u32,
    pub Format: DXGI_FORMAT,
    pub SampleDesc: DXGI_SAMPLE_DESC,
    pub Usage: u32,
    pub BindFlags: u32,
    pub CPUAccessFlags: u32,
    pub MiscFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3D11_MAPPED_SUBRESOURCE {
    pub pData: *mut c_void,
    pub RowPitch: u32,
    pub DepthPitch: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_BOX {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_QUERY_DESC {
    pub Query: u32,
    pub MiscFlags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RECT {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3D11_VIDEO_DECODER_DESC {
    pub Guid: GUID,
    pub SampleWidth: u32,
    pub SampleHeight: u32,
    pub OutputFormat: DXGI_FORMAT,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3D11_VIDEO_DECODER_CONFIG {
    pub guidConfigBitstreamEncryption: GUID,
    pub guidConfigMBcontrolEncryption: GUID,
    pub guidConfigResidDiffEncryption: GUID,
    pub ConfigBitstreamRaw: u32,
    pub ConfigMBcontrolRasterOrder: u32,
    pub ConfigResidDiffHost: u32,
    pub ConfigSpatialResid8: u32,
    pub ConfigResid8Subtraction: u32,
    pub ConfigSpatialHost8or9Clipping: u32,
    pub ConfigSpatialResidInterleaved: u32,
    pub ConfigIntraResidUnsigned: u32,
    pub ConfigResidDiffAccelerator: u32,
    pub ConfigHostInverseScan: u32,
    pub ConfigSpecificIDCT: u32,
    pub Config4GroupedCoefs: u32,
    pub ConfigMinRenderTargetBuffCount: u16,
    pub ConfigDecoderSpecific: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC {
    pub DecodeProfile: GUID,
    pub ViewDimension: u32,
    pub ArraySlice: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3D11_VIDEO_DECODER_BUFFER_DESC {
    pub BufferType: u32,
    pub BufferIndex: u32,
    pub DataOffset: u32,
    pub DataSize: u32,
    pub FirstMBaddress: u32,
    pub NumMBsInBuffer: u32,
    pub Width: u32,
    pub Height: u32,
    pub Stride: u32,
    pub ReservedBits: u32,
    pub pIV: *mut c_void,
    pub IVSize: u32,
    pub PartialEncryption: BOOL,
    pub EncryptedBlockInfo: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
    pub InputFrameFormat: u32,
    pub InputFrameRate: DXGI_RATIONAL,
    pub InputWidth: u32,
    pub InputHeight: u32,
    pub OutputFrameRate: DXGI_RATIONAL,
    pub OutputWidth: u32,
    pub OutputHeight: u32,
    pub Usage: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
    pub FourCC: u32,
    pub ViewDimension: u32,
    pub MipSlice: u32,
    pub ArraySlice: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
    pub ViewDimension: u32,
    /// `MipSlice`, followed by the unused fields of a texture array view.
    pub MipSlice: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3D11_VIDEO_PROCESSOR_STREAM {
    pub Enable: BOOL,
    pub OutputIndex: u32,
    pub InputFrameOrField: u32,
    pub PastFrames: u32,
    pub FutureFrames: u32,
    pub ppPastSurfaces: *mut *mut c_void,
    pub pInputSurface: *mut c_void,
    pub ppFutureSurfaces: *mut *mut c_void,
    pub ppPastSurfacesRight: *mut *mut c_void,
    pub pInputSurfaceRight: *mut c_void,
    pub ppFutureSurfacesRight: *mut *mut c_void,
}

bit_fields! {
    /// `D3D11_VIDEO_PROCESSOR_COLOR_SPACE`.
    D3D11_VIDEO_PROCESSOR_COLOR_SPACE_FIELDS: u32 {
        Usage: 1,
        /// 0 for full range RGB, 1 for limited range.
        RGB_Range: 1,
        /// 0 for BT.601, 1 for BT.709.
        YCbCr_Matrix: 1,
        YCbCr_xvYCC: 1,
        /// 1 for limited range YCbCr, 2 for full range.
        Nominal_Range: 2,
    }
}

pub type D3D11_VIDEO_PROCESSOR_COLOR_SPACE = u32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MFT_REGISTER_TYPE_INFO {
    pub guidMajorType: GUID,
    pub guidSubtype: GUID,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MFT_OUTPUT_STREAM_INFO {
    pub dwFlags: u32,
    pub cbSize: u32,
    pub cbAlignment: u32,
}

#[repr(C)]
#[derive(Debug)]
pub struct MFT_OUTPUT_DATA_BUFFER {
    pub dwStreamID: u32,
    pub pSample: *mut c_void,
    pub dwStatus: u32,
    pub pEvents: *mut c_void,
}

/// The value of a property. Only integers and booleans are used here.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VARIANT {
    pub vt: u16,
    pub reserved: [u16; 3],
    pub value: VARIANT_VALUE,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union VARIANT_VALUE {
    pub ulVal: u32,
    pub ullVal: u64,
    pub boolVal: i16,
    /// The largest member, which holds two pointers.
    pub record: [usize; 2],
}

impl VARIANT {
    pub fn u32(value: u32) -> Self {
        Self::new(VT_UI4, VARIANT_VALUE { ulVal: value })
    }

    pub fn boolean(value: bool) -> Self {
        let value = if value { VARIANT_TRUE } else { 0 };
        Self::new(VT_BOOL, VARIANT_VALUE { boolVal: value })
    }

    fn new(vt: u16, value: VARIANT_VALUE) -> Self {
        let mut variant = Self {
            vt,
            reserved: [0; 3],
            value: VARIANT_VALUE { record: [0; 2] },
        };
        // Writing a smaller member keeps the zeros of the larger one.
        // SAFETY: all members are plain integers.
        unsafe {
            match vt {
                VT_UI4 => variant.value.ulVal = value.ulVal,
                VT_BOOL => variant.value.boolVal = value.boolVal,
                _ => variant.value.ullVal = value.ullVal,
            }
        }
        variant
    }
}

/// Defines a table of DLL functions and how to load it.
macro_rules! functions {
    ($(#[$doc:meta])* $library:ident { $($name:ident: ($($arg:ty),* $(,)?) $(-> $ret:ty)?;)* }) => {
        $(#[$doc])*
        pub struct $library {
            $(pub $name: unsafe extern "system" fn($($arg),*) $(-> $ret)?),*
        }

        impl $library {
            /// Looks up all functions in `modules`.
            ///
            /// # Safety
            ///
            /// `modules` must be loaded DLLs that export these functions, if at all, with the
            /// declared signatures.
            unsafe fn find_functions(modules: &[HANDLE]) -> Option<Self> {
                Some(Self {$(
                    $name: {
                        let name = concat!(stringify!($name), "\0");
                        let symbol = modules.iter().find_map(|&module| {
                            // SAFETY: the module is loaded, and the name ends with a zero byte.
                            let symbol = unsafe { GetProcAddress(module, name.as_ptr()) };
                            (!symbol.is_null()).then_some(symbol)
                        })?;
                        // SAFETY: this is the address of the function with this name, which has
                        // the declared signature.
                        unsafe {
                            std::mem::transmute::<
                                *mut c_void,
                                unsafe extern "system" fn($($arg),*) $(-> $ret)?,
                            >(symbol)
                        }
                    }
                ),*})
            }
        }
    };
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: HANDLE, flags: u32) -> HANDLE;
    fn GetProcAddress(module: HANDLE, name: *const u8) -> *mut c_void;
}

/// Only looks for DLLs in the system directory (`LOAD_LIBRARY_SEARCH_SYSTEM32`).
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

functions! {
    /// Functions of Direct3D 11 and DXGI, which are part of all editions of Windows 10 and later.
    Graphics {
        D3D11CreateDevice: (
            HANDLE, u32, HANDLE, u32, *const u32, u32, u32,
            *mut *mut c_void, *mut u32, *mut *mut c_void,
        ) -> HRESULT;
        CreateDXGIFactory1: (*const GUID, *mut *mut c_void) -> HRESULT;
    }
}

functions! {
    /// Functions of Media Foundation and COM.
    MediaFoundation {
        MFStartup: (u32, u32) -> HRESULT;
        MFTEnumEx: (
            GUID, u32, *const MFT_REGISTER_TYPE_INFO, *const MFT_REGISTER_TYPE_INFO,
            *mut *mut *mut c_void, *mut u32,
        ) -> HRESULT;
        MFCreateMediaType: (*mut *mut c_void) -> HRESULT;
        MFCreateSample: (*mut *mut c_void) -> HRESULT;
        MFCreateDXGISurfaceBuffer: (*const GUID, *mut c_void, u32, BOOL, *mut *mut c_void) -> HRESULT;
        MFCreateDXGIDeviceManager: (*mut u32, *mut *mut c_void) -> HRESULT;
        CoTaskMemFree: (*mut c_void);
        CoIncrementMTAUsage: (*mut *mut c_void) -> HRESULT;
    }
}

/// Loads DLLs from the system directory, and returns null for those that are missing.
fn load(names: &[&str]) -> Vec<HANDLE> {
    let load = |name: &&str| {
        let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: the name is a zero-terminated UTF-16 string.
        unsafe { LoadLibraryExW(name.as_ptr(), ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
    };
    names.iter().map(load).collect()
}

impl Graphics {
    /// Loads the DLLs on first use. They are never unloaded.
    pub fn get() -> Result<&'static Self> {
        static LIBRARY: OnceLock<Option<Graphics>> = OnceLock::new();
        LIBRARY
            .get_or_init(|| {
                let modules = load(&["d3d11.dll", "dxgi.dll"]);
                if modules.contains(&ptr::null_mut()) {
                    return None;
                }
                // SAFETY: the modules are the system's DLLs of Direct3D 11 and DXGI.
                unsafe { Self::find_functions(&modules) }
            })
            .as_ref()
            .ok_or(Error::NotAvailable("Direct3D 11 is not installed"))
    }
}

impl MediaFoundation {
    /// Loads and starts Media Foundation on first use. It is never stopped.
    pub fn get() -> Result<&'static Self> {
        static LIBRARY: OnceLock<Option<MediaFoundation>> = OnceLock::new();
        LIBRARY
            .get_or_init(|| {
                let modules = load(&["mfplat.dll", "ole32.dll"]);
                if modules.contains(&ptr::null_mut()) {
                    return None;
                }
                // SAFETY: the modules are the system's DLLs of Media Foundation and COM.
                let library = unsafe { Self::find_functions(&modules) }?;
                let mut cookie = ptr::null_mut();
                // SAFETY: both functions may be called at any time. COM stays initialized for the
                // multithreaded apartment, so threads that don't initialize COM themselves can use
                // Media Foundation objects.
                unsafe {
                    check(
                        "CoIncrementMTAUsage",
                        (library.CoIncrementMTAUsage)(&mut cookie),
                    )
                    .ok()?;
                    check("MFStartup", (library.MFStartup)(MF_VERSION, MFSTARTUP_LITE)).ok()?;
                }
                Some(library)
            })
            .as_ref()
            .ok_or(Error::NotAvailable("Media Foundation is not installed"))
    }
}

pub const MFT_CATEGORY_VIDEO_ENCODER: GUID = GUID::new(
    0xf79eac7d,
    0xe545,
    0x4387,
    [0xbd, 0xee, 0xd6, 0x47, 0xd7, 0xbd, 0xe4, 0x2a],
);
pub const MFMediaType_Video: GUID = GUID::new(
    0x73646976,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
pub const MFVideoFormat_NV12: GUID = GUID::new(
    0x3231564e,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
pub const MFVideoFormat_H264: GUID = GUID::new(
    0x34363248,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
pub const MFVideoFormat_HEVC: GUID = GUID::new(
    0x43564548,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
pub const MFVideoFormat_AV1: GUID = GUID::new(
    0x31305641,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
pub const MF_MT_MAJOR_TYPE: GUID = GUID::new(
    0x48eba18e,
    0xf8c9,
    0x4687,
    [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
);
pub const MF_MT_SUBTYPE: GUID = GUID::new(
    0xf7e34c9a,
    0x42e8,
    0x4714,
    [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5],
);
pub const MF_MT_FRAME_SIZE: GUID = GUID::new(
    0x1652c33d,
    0xd6b2,
    0x4012,
    [0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d],
);
pub const MF_MT_FRAME_RATE: GUID = GUID::new(
    0xc459a2e8,
    0x3d2c,
    0x4e44,
    [0xb1, 0x32, 0xfe, 0xe5, 0x15, 0x6c, 0x7b, 0xb0],
);
pub const MF_MT_AVG_BITRATE: GUID = GUID::new(
    0x20332624,
    0xfb0d,
    0x4d9e,
    [0xbd, 0x0d, 0xcb, 0xf6, 0x78, 0x6c, 0x10, 0x2e],
);
pub const MF_MT_INTERLACE_MODE: GUID = GUID::new(
    0xe2724bb8,
    0xe676,
    0x4806,
    [0xb4, 0xb2, 0xa8, 0xd6, 0xef, 0xb4, 0x4c, 0xcd],
);
pub const MF_MT_PIXEL_ASPECT_RATIO: GUID = GUID::new(
    0xc6376a1e,
    0x8d0a,
    0x4027,
    [0xbe, 0x45, 0x6d, 0x9a, 0x0a, 0xd3, 0x9b, 0xb6],
);
pub const MF_MT_MPEG2_PROFILE: GUID = GUID::new(
    0xad76a80b,
    0x2d5c,
    0x4e0b,
    [0xb3, 0x75, 0x64, 0xe5, 0x20, 0x13, 0x70, 0x36],
);
pub const MF_MT_VIDEO_NOMINAL_RANGE: GUID = GUID::new(
    0xc21b8ee5,
    0xb956,
    0x4071,
    [0x8d, 0xaf, 0x32, 0x5e, 0xdf, 0x5c, 0xab, 0x11],
);
pub const MF_MT_YUV_MATRIX: GUID = GUID::new(
    0x3e23d450,
    0x2c75,
    0x4d25,
    [0xa0, 0x0e, 0xb9, 0x16, 0x70, 0xd1, 0x23, 0x27],
);
pub const MF_MT_VIDEO_PRIMARIES: GUID = GUID::new(
    0xdbfbe4d7,
    0x0740,
    0x4ee0,
    [0x81, 0x92, 0x85, 0x0a, 0xb0, 0xe2, 0x19, 0x35],
);
pub const MF_MT_TRANSFER_FUNCTION: GUID = GUID::new(
    0x5fb0fce9,
    0xbe5c,
    0x4935,
    [0xa8, 0x11, 0xec, 0x83, 0x8f, 0x8e, 0xed, 0x93],
);
pub const MF_MT_MPEG_SEQUENCE_HEADER: GUID = GUID::new(
    0x3c036de7,
    0x3ad0,
    0x4c9e,
    [0x92, 0x16, 0xee, 0x6d, 0x6a, 0xc2, 0x1c, 0xb3],
);
pub const MF_TRANSFORM_ASYNC_UNLOCK: GUID = GUID::new(
    0xe5666d6b,
    0x3422,
    0x4eb6,
    [0xa4, 0x21, 0xda, 0x7d, 0xb1, 0xf8, 0xe2, 0x07],
);
pub const MFT_ENUM_HARDWARE_VENDOR_ID_Attribute: GUID = GUID::new(
    0x3aecb0cc,
    0x035b,
    0x4bcc,
    [0x81, 0x85, 0x2b, 0x8d, 0x55, 0x1e, 0xf3, 0xaf],
);
pub const MFSampleExtension_CleanPoint: GUID = GUID::new(
    0x9cdf01d8,
    0xa0f0,
    0x43ba,
    [0xb0, 0x77, 0xea, 0xa0, 0x6c, 0xbd, 0x72, 0x8a],
);
pub const CODECAPI_AVEncCommonRateControlMode: GUID = GUID::new(
    0x1c0608e9,
    0x370c,
    0x4710,
    [0x8a, 0x58, 0xcb, 0x61, 0x81, 0xc4, 0x24, 0x23],
);
pub const CODECAPI_AVEncCommonQualityVsSpeed: GUID = GUID::new(
    0x98332df8,
    0x03cd,
    0x476b,
    [0x89, 0xfa, 0x3f, 0x9e, 0x44, 0x2d, 0xec, 0x9f],
);
pub const CODECAPI_AVEncCommonMeanBitRate: GUID = GUID::new(
    0xf7222374,
    0x2144,
    0x4815,
    [0xb5, 0x50, 0xa3, 0x7f, 0x8e, 0x12, 0xee, 0x52],
);
pub const CODECAPI_AVEncCommonBufferSize: GUID = GUID::new(
    0x0db96574,
    0xb6a4,
    0x4c8b,
    [0x81, 0x06, 0x37, 0x73, 0xde, 0x03, 0x10, 0xcd],
);
pub const CODECAPI_AVEncMPVGOPSize: GUID = GUID::new(
    0x95f31b26,
    0x95a4,
    0x41aa,
    [0x93, 0x03, 0x24, 0x6a, 0x7f, 0xc6, 0xee, 0xf1],
);
pub const CODECAPI_AVEncMPVDefaultBPictureCount: GUID = GUID::new(
    0x8d390aac,
    0xdc5c,
    0x4200,
    [0xb5, 0x7f, 0x81, 0x4d, 0x04, 0xba, 0xba, 0xb2],
);
pub const CODECAPI_AVLowLatencyMode: GUID = GUID::new(
    0x9c27891a,
    0xed7a,
    0x40e1,
    [0x88, 0xe8, 0xb2, 0x27, 0x27, 0xa0, 0x24, 0xee],
);
pub const CODECAPI_AVEncVideoForceKeyFrame: GUID = GUID::new(
    0x398c1b98,
    0x8353,
    0x475a,
    [0x9e, 0xf2, 0x8f, 0x26, 0x5d, 0x26, 0x03, 0x45],
);
pub const CODECAPI_AVEncVideoMinQP: GUID = GUID::new(
    0x0ee22c6a,
    0xa37c,
    0x4568,
    [0xb5, 0xf1, 0x9d, 0x4c, 0x2b, 0x3a, 0xb8, 0x86],
);
pub const CODECAPI_AVEncVideoMaxNumRefFrame: GUID = GUID::new(
    0x964829ed,
    0x94f9,
    0x43b4,
    [0xb7, 0x4d, 0xef, 0x40, 0x94, 0x4b, 0x69, 0xa0],
);
pub const D3D11_DECODER_PROFILE_H264_VLD_NOFGT: GUID = GUID::new(
    0x1b81be68,
    0xa0c7,
    0x11d3,
    [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5],
);
pub const D3D11_DECODER_PROFILE_HEVC_VLD_MAIN: GUID = GUID::new(
    0x5b11d51b,
    0x2f4c,
    0x4452,
    [0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0],
);
pub const DXVA_ModeAV1_VLD_Profile0: GUID = GUID::new(
    0xb8be4ccb,
    0xcf53,
    0x46ba,
    [0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a],
);
pub const DXVA_NoEncrypt: GUID = GUID::new(
    0x1b81bed0,
    0xa0c7,
    0x11d3,
    [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5],
);

com_interface! {
    /// Enumerates GPUs. `dxgi.h`
    IDXGIFactory1, GUID::new(0x770aae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]),
    IDXGIFactory1Vtbl {
        /// SetPrivateData, SetPrivateDataInterface, GetPrivateData, GetParent, EnumAdapters, MakeWindowAssociation, GetWindowAssociation, CreateSwapChain, CreateSoftwareAdapter.
        _3: [usize; 9],
        pub EnumAdapters1: unsafe extern "system" fn(this: *mut c_void, index: u32, adapter: *mut *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// A GPU. `dxgi.h`
    IDXGIAdapter1, GUID::new(0x29038f61, 0x3839, 0x4626, [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05]),
    IDXGIAdapter1Vtbl {
        /// SetPrivateData, SetPrivateDataInterface, GetPrivateData, GetParent, EnumOutputs, GetDesc, CheckInterfaceSupport.
        _3: [usize; 7],
        pub GetDesc1: unsafe extern "system" fn(this: *mut c_void, desc: *mut DXGI_ADAPTER_DESC1) -> HRESULT,
    }
}

com_interface! {
    /// The DXGI side of a D3D11 device. `dxgi.h`
    IDXGIDevice, GUID::new(0x54ec77fa, 0x1377, 0x44e6, [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c]),
    IDXGIDeviceVtbl {
        /// SetPrivateData, SetPrivateDataInterface, GetPrivateData, GetParent.
        _3: [usize; 4],
        pub GetAdapter: unsafe extern "system" fn(this: *mut c_void, adapter: *mut *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// The DXGI side of a texture. `dxgi1_2.h`
    IDXGIResource1, GUID::new(0x30961379, 0x4609, 0x4a41, [0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0, 0xc1]),
    IDXGIResource1Vtbl {
        /// SetPrivateData, SetPrivateDataInterface, GetPrivateData, GetParent, GetDevice, GetSharedHandle, GetUsage, SetEvictionPriority, GetEvictionPriority, CreateSubresourceSurface.
        _3: [usize; 10],
        pub CreateSharedHandle: unsafe extern "system" fn(this: *mut c_void, attributes: *const c_void, access: u32, name: *const u16, handle: *mut HANDLE) -> HRESULT,
    }
}

com_interface! {
    /// A D3D11 device. `d3d11.h`
    ID3D11Device, GUID::new(0xdb6f6ddb, 0xac77, 0x4e88, [0x82, 0x53, 0x81, 0x9d, 0xf9, 0xbb, 0xf1, 0x40]),
    ID3D11DeviceVtbl {
        /// CreateBuffer, CreateTexture1D.
        _3: [usize; 2],
        pub CreateTexture2D: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_TEXTURE2D_DESC, initial_data: *const c_void, texture: *mut *mut c_void) -> HRESULT,
        /// CreateTexture3D, CreateShaderResourceView, CreateUnorderedAccessView, CreateRenderTargetView, CreateDepthStencilView, CreateInputLayout, CreateVertexShader, CreateGeometryShader, CreateGeometryShaderWithStreamOutput, CreatePixelShader, CreateHullShader, CreateDomainShader, CreateComputeShader, CreateClassLinkage, CreateBlendState, CreateDepthStencilState, CreateRasterizerState, CreateSamplerState.
        _6: [usize; 18],
        pub CreateQuery: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_QUERY_DESC, query: *mut *mut c_void) -> HRESULT,
        /// CreatePredicate, CreateCounter, CreateDeferredContext, OpenSharedResource.
        _25: [usize; 4],
        pub CheckFormatSupport: unsafe extern "system" fn(this: *mut c_void, format: DXGI_FORMAT, support: *mut u32) -> HRESULT,
        /// CheckMultisampleQualityLevels, CheckCounterInfo, CheckCounter, CheckFeatureSupport, GetPrivateData, SetPrivateData, SetPrivateDataInterface, GetFeatureLevel, GetCreationFlags.
        _30: [usize; 9],
        pub GetDeviceRemovedReason: unsafe extern "system" fn(this: *mut c_void) -> HRESULT,
        pub GetImmediateContext: unsafe extern "system" fn(this: *mut c_void, context: *mut *mut c_void),
    }
}

com_interface! {
    /// A D3D11.1 device. `d3d11_1.h`
    ID3D11Device1, GUID::new(0xa04bfb29, 0x08ef, 0x43d6, [0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86]),
    ID3D11Device1Vtbl {
        /// CreateBuffer, CreateTexture1D, CreateTexture2D, CreateTexture3D, CreateShaderResourceView, CreateUnorderedAccessView, CreateRenderTargetView, CreateDepthStencilView, CreateInputLayout, CreateVertexShader, CreateGeometryShader, CreateGeometryShaderWithStreamOutput, CreatePixelShader, CreateHullShader, CreateDomainShader, CreateComputeShader, CreateClassLinkage, CreateBlendState, CreateDepthStencilState, CreateRasterizerState, CreateSamplerState, CreateQuery, CreatePredicate, CreateCounter, CreateDeferredContext, OpenSharedResource, CheckFormatSupport, CheckMultisampleQualityLevels, CheckCounterInfo, CheckCounter, CheckFeatureSupport, GetPrivateData, SetPrivateData, SetPrivateDataInterface, GetFeatureLevel, GetCreationFlags, GetDeviceRemovedReason, GetImmediateContext, SetExceptionMode, GetExceptionMode, GetImmediateContext1, CreateDeferredContext1, CreateBlendState1, CreateRasterizerState1, CreateDeviceContextState.
        _3: [usize; 45],
        pub OpenSharedResource1: unsafe extern "system" fn(this: *mut c_void, handle: HANDLE, riid: *const GUID, resource: *mut *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// The immediate context of a device. `d3d11.h`
    ID3D11DeviceContext, GUID::new(0xc0bfa96c, 0xe089, 0x44fb, [0x8e, 0xaf, 0x26, 0xf8, 0x79, 0x61, 0x90, 0xda]),
    ID3D11DeviceContextVtbl {
        /// GetDevice, GetPrivateData, SetPrivateData, SetPrivateDataInterface, VSSetConstantBuffers, PSSetShaderResources, PSSetShader, PSSetSamplers, VSSetShader, DrawIndexed, Draw.
        _3: [usize; 11],
        pub Map: unsafe extern "system" fn(this: *mut c_void, resource: *mut c_void, subresource: u32, map_type: u32, flags: u32, mapped: *mut D3D11_MAPPED_SUBRESOURCE) -> HRESULT,
        pub Unmap: unsafe extern "system" fn(this: *mut c_void, resource: *mut c_void, subresource: u32),
        /// PSSetConstantBuffers, IASetInputLayout, IASetVertexBuffers, IASetIndexBuffer, DrawIndexedInstanced, DrawInstanced, GSSetConstantBuffers, GSSetShader, IASetPrimitiveTopology, VSSetShaderResources, VSSetSamplers, Begin.
        _16: [usize; 12],
        pub End: unsafe extern "system" fn(this: *mut c_void, asynchronous: *mut c_void),
        pub GetData: unsafe extern "system" fn(this: *mut c_void, asynchronous: *mut c_void, data: *mut c_void, size: u32, flags: u32) -> HRESULT,
        /// SetPredication, GSSetShaderResources, GSSetSamplers, OMSetRenderTargets, OMSetRenderTargetsAndUnorderedAccessViews, OMSetBlendState, OMSetDepthStencilState, SOSetTargets, DrawAuto, DrawIndexedInstancedIndirect, DrawInstancedIndirect, Dispatch, DispatchIndirect, RSSetState, RSSetViewports, RSSetScissorRects.
        _30: [usize; 16],
        pub CopySubresourceRegion: unsafe extern "system" fn(this: *mut c_void, target: *mut c_void, target_subresource: u32, x: u32, y: u32, z: u32, source: *mut c_void, source_subresource: u32, source_box: *const D3D11_BOX),
        pub CopyResource: unsafe extern "system" fn(this: *mut c_void, target: *mut c_void, source: *mut c_void),
        /// UpdateSubresource, CopyStructureCount, ClearRenderTargetView, ClearUnorderedAccessViewUint, ClearUnorderedAccessViewFloat, ClearDepthStencilView, GenerateMips, SetResourceMinLOD, GetResourceMinLOD, ResolveSubresource, ExecuteCommandList, HSSetShaderResources, HSSetShader, HSSetSamplers, HSSetConstantBuffers, DSSetShaderResources, DSSetShader, DSSetSamplers, DSSetConstantBuffers, CSSetShaderResources, CSSetUnorderedAccessViews, CSSetShader, CSSetSamplers, CSSetConstantBuffers, VSGetConstantBuffers, PSGetShaderResources, PSGetShader, PSGetSamplers, VSGetShader, PSGetConstantBuffers, IAGetInputLayout, IAGetVertexBuffers, IAGetIndexBuffer, GSGetConstantBuffers, GSGetShader, IAGetPrimitiveTopology, VSGetShaderResources, VSGetSamplers, GetPredication, GSGetShaderResources, GSGetSamplers, OMGetRenderTargets, OMGetRenderTargetsAndUnorderedAccessViews, OMGetBlendState, OMGetDepthStencilState, SOGetTargets, RSGetState, RSGetViewports, RSGetScissorRects, HSGetShaderResources, HSGetShader, HSGetSamplers, HSGetConstantBuffers, DSGetShaderResources, DSGetShader, DSGetSamplers, DSGetConstantBuffers, CSGetShaderResources, CSGetUnorderedAccessViews, CSGetShader, CSGetSamplers, CSGetConstantBuffers, ClearState.
        _48: [usize; 63],
        pub Flush: unsafe extern "system" fn(this: *mut c_void),
    }
}

com_interface! {
    /// A 2D texture or texture array. `d3d11.h`
    ID3D11Texture2D, GUID::new(0x6f15aaf2, 0xd208, 0x4e89, [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c]),
    ID3D11Texture2DVtbl {
        pub GetDevice: unsafe extern "system" fn(this: *mut c_void, device: *mut *mut c_void),
        /// GetPrivateData, SetPrivateData, SetPrivateDataInterface, GetType, SetEvictionPriority, GetEvictionPriority.
        _4: [usize; 6],
        pub GetDesc: unsafe extern "system" fn(this: *mut c_void, desc: *mut D3D11_TEXTURE2D_DESC),
    }
}

com_interface! {
    /// A GPU query. `d3d11.h`
    ID3D11Query, GUID::new(0xd6c00747, 0x87b7, 0x425e, [0xb8, 0x4d, 0x44, 0xd1, 0x08, 0x56, 0x0a, 0xfd]),
    ID3D11QueryVtbl {

    }
}

com_interface! {
    /// Serializes the use of a device by several threads. `d3d10.h`
    ID3D10Multithread, GUID::new(0x9b7e4e00, 0x342c, 0x4106, [0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0]),
    ID3D10MultithreadVtbl {
        pub Enter: unsafe extern "system" fn(this: *mut c_void),
        pub Leave: unsafe extern "system" fn(this: *mut c_void),
        pub SetMultithreadProtected: unsafe extern "system" fn(this: *mut c_void, protect: BOOL) -> BOOL,
    }
}

com_interface! {
    /// The video functions of a device. `d3d11.h`
    ID3D11VideoDevice, GUID::new(0x10ec4d5b, 0x975a, 0x4689, [0xb9, 0xe4, 0xd0, 0xaa, 0xc3, 0x0f, 0xe3, 0x33]),
    ID3D11VideoDeviceVtbl {
        pub CreateVideoDecoder: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_VIDEO_DECODER_DESC, config: *const D3D11_VIDEO_DECODER_CONFIG, decoder: *mut *mut c_void) -> HRESULT,
        pub CreateVideoProcessor: unsafe extern "system" fn(this: *mut c_void, enumerator: *mut c_void, rate_conversion_index: u32, processor: *mut *mut c_void) -> HRESULT,
        /// CreateAuthenticatedChannel, CreateCryptoSession.
        _5: [usize; 2],
        pub CreateVideoDecoderOutputView: unsafe extern "system" fn(this: *mut c_void, resource: *mut c_void, desc: *const D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC, view: *mut *mut c_void) -> HRESULT,
        pub CreateVideoProcessorInputView: unsafe extern "system" fn(this: *mut c_void, resource: *mut c_void, enumerator: *mut c_void, desc: *const D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC, view: *mut *mut c_void) -> HRESULT,
        pub CreateVideoProcessorOutputView: unsafe extern "system" fn(this: *mut c_void, resource: *mut c_void, enumerator: *mut c_void, desc: *const D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC, view: *mut *mut c_void) -> HRESULT,
        pub CreateVideoProcessorEnumerator: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_VIDEO_PROCESSOR_CONTENT_DESC, enumerator: *mut *mut c_void) -> HRESULT,
        pub GetVideoDecoderProfileCount: unsafe extern "system" fn(this: *mut c_void) -> u32,
        pub GetVideoDecoderProfile: unsafe extern "system" fn(this: *mut c_void, index: u32, profile: *mut GUID) -> HRESULT,
        pub CheckVideoDecoderFormat: unsafe extern "system" fn(this: *mut c_void, profile: *const GUID, format: DXGI_FORMAT, supported: *mut BOOL) -> HRESULT,
        pub GetVideoDecoderConfigCount: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_VIDEO_DECODER_DESC, count: *mut u32) -> HRESULT,
        pub GetVideoDecoderConfig: unsafe extern "system" fn(this: *mut c_void, desc: *const D3D11_VIDEO_DECODER_DESC, index: u32, config: *mut D3D11_VIDEO_DECODER_CONFIG) -> HRESULT,
    }
}

com_interface! {
    /// The video functions of the immediate context. `d3d11.h`
    ID3D11VideoContext, GUID::new(0x61f21c45, 0x3c0e, 0x4a74, [0x9c, 0xea, 0x67, 0x10, 0x0d, 0x9a, 0xd5, 0xe4]),
    ID3D11VideoContextVtbl {
        /// GetDevice, GetPrivateData, SetPrivateData, SetPrivateDataInterface.
        _3: [usize; 4],
        pub GetDecoderBuffer: unsafe extern "system" fn(this: *mut c_void, decoder: *mut c_void, type_: u32, size: *mut u32, buffer: *mut *mut c_void) -> HRESULT,
        pub ReleaseDecoderBuffer: unsafe extern "system" fn(this: *mut c_void, decoder: *mut c_void, type_: u32) -> HRESULT,
        pub DecoderBeginFrame: unsafe extern "system" fn(this: *mut c_void, decoder: *mut c_void, view: *mut c_void, content_key_size: u32, content_key: *const c_void) -> HRESULT,
        pub DecoderEndFrame: unsafe extern "system" fn(this: *mut c_void, decoder: *mut c_void) -> HRESULT,
        pub SubmitDecoderBuffers: unsafe extern "system" fn(this: *mut c_void, decoder: *mut c_void, count: u32, descs: *const D3D11_VIDEO_DECODER_BUFFER_DESC) -> HRESULT,
        /// DecoderExtension.
        _12: [usize; 1],
        pub VideoProcessorSetOutputTargetRect: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, enable: BOOL, rect: *const RECT),
        pub VideoProcessorSetOutputBackgroundColor: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, ycbcr: BOOL, color: *const [f32; 4]),
        pub VideoProcessorSetOutputColorSpace: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, color_space: *const D3D11_VIDEO_PROCESSOR_COLOR_SPACE),
        /// VideoProcessorSetOutputAlphaFillMode, VideoProcessorSetOutputConstriction, VideoProcessorSetOutputStereoMode, VideoProcessorSetOutputExtension, VideoProcessorGetOutputTargetRect, VideoProcessorGetOutputBackgroundColor, VideoProcessorGetOutputColorSpace, VideoProcessorGetOutputAlphaFillMode, VideoProcessorGetOutputConstriction, VideoProcessorGetOutputStereoMode, VideoProcessorGetOutputExtension.
        _16: [usize; 11],
        pub VideoProcessorSetStreamFrameFormat: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, stream: u32, format: u32),
        pub VideoProcessorSetStreamColorSpace: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, stream: u32, color_space: *const D3D11_VIDEO_PROCESSOR_COLOR_SPACE),
        /// VideoProcessorSetStreamOutputRate.
        _29: [usize; 1],
        pub VideoProcessorSetStreamSourceRect: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, stream: u32, enable: BOOL, rect: *const RECT),
        pub VideoProcessorSetStreamDestRect: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, stream: u32, enable: BOOL, rect: *const RECT),
        /// VideoProcessorSetStreamAlpha, VideoProcessorSetStreamPalette, VideoProcessorSetStreamPixelAspectRatio, VideoProcessorSetStreamLumaKey, VideoProcessorSetStreamStereoFormat.
        _32: [usize; 5],
        pub VideoProcessorSetStreamAutoProcessingMode: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, stream: u32, enable: BOOL),
        /// VideoProcessorSetStreamFilter, VideoProcessorSetStreamExtension, VideoProcessorGetStreamFrameFormat, VideoProcessorGetStreamColorSpace, VideoProcessorGetStreamOutputRate, VideoProcessorGetStreamSourceRect, VideoProcessorGetStreamDestRect, VideoProcessorGetStreamAlpha, VideoProcessorGetStreamPalette, VideoProcessorGetStreamPixelAspectRatio, VideoProcessorGetStreamLumaKey, VideoProcessorGetStreamStereoFormat, VideoProcessorGetStreamAutoProcessingMode, VideoProcessorGetStreamFilter, VideoProcessorGetStreamExtension.
        _38: [usize; 15],
        pub VideoProcessorBlt: unsafe extern "system" fn(this: *mut c_void, processor: *mut c_void, view: *mut c_void, output_frame: u32, stream_count: u32, streams: *const D3D11_VIDEO_PROCESSOR_STREAM) -> HRESULT,
    }
}

com_interface! {
    /// A hardware decoder. `d3d11.h`
    ID3D11VideoDecoder, GUID::new(0x3c9c5b51, 0x995d, 0x48d1, [0x9b, 0x8d, 0xfa, 0x5c, 0xae, 0xde, 0xd6, 0x5c]),
    ID3D11VideoDecoderVtbl {

    }
}

com_interface! {
    /// A picture that a decoder writes to. `d3d11.h`
    ID3D11VideoDecoderOutputView, GUID::new(0xc2931aea, 0x2a85, 0x4f20, [0x86, 0x0f, 0xfb, 0xa1, 0xfd, 0x25, 0x6e, 0x18]),
    ID3D11VideoDecoderOutputViewVtbl {

    }
}

com_interface! {
    /// The capabilities of a video processor. `d3d11.h`
    ID3D11VideoProcessorEnumerator, GUID::new(0x31627037, 0x53ab, 0x4200, [0x90, 0x61, 0x05, 0xfa, 0xa9, 0xab, 0x45, 0xf9]),
    ID3D11VideoProcessorEnumeratorVtbl {
        /// GetDevice, GetPrivateData, SetPrivateData, SetPrivateDataInterface, GetVideoProcessorContentDesc.
        _3: [usize; 5],
        pub CheckVideoProcessorFormat: unsafe extern "system" fn(this: *mut c_void, format: DXGI_FORMAT, flags: *mut u32) -> HRESULT,
    }
}

com_interface! {
    /// Converts and scales pictures. `d3d11.h`
    ID3D11VideoProcessor, GUID::new(0x1d7b0652, 0x185f, 0x41c6, [0x85, 0xce, 0x0c, 0x5b, 0xe3, 0xd4, 0xae, 0x6c]),
    ID3D11VideoProcessorVtbl {

    }
}

com_interface! {
    /// A picture that a video processor reads. `d3d11.h`
    ID3D11VideoProcessorInputView, GUID::new(0x11ec5a5f, 0x51dc, 0x4945, [0xab, 0x34, 0x6e, 0x8c, 0x21, 0x30, 0x0e, 0xa5]),
    ID3D11VideoProcessorInputViewVtbl {

    }
}

com_interface! {
    /// A picture that a video processor writes to. `d3d11.h`
    ID3D11VideoProcessorOutputView, GUID::new(0xa048285e, 0x25a9, 0x4527, [0xbd, 0x93, 0xd6, 0x8b, 0x68, 0xc4, 0x42, 0x54]),
    ID3D11VideoProcessorOutputViewVtbl {

    }
}

com_interface! {
    /// A set of attributes. `mfobjects.h`
    IMFAttributes, GUID::new(0x2cd2d921, 0xc447, 0x44a7, [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3]),
    IMFAttributesVtbl {
        /// GetItem, GetItemType, CompareItem, Compare.
        _3: [usize; 4],
        pub GetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u32) -> HRESULT,
        pub GetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u64) -> HRESULT,
        /// GetDouble.
        _9: [usize; 1],
        pub GetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut GUID) -> HRESULT,
        /// GetStringLength, GetString.
        _11: [usize; 2],
        pub GetAllocatedString: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, string: *mut *mut u16, length: *mut u32) -> HRESULT,
        pub GetBlobSize: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, size: *mut u32) -> HRESULT,
        pub GetBlob: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, buffer: *mut u8, size: u32, actual_size: *mut u32) -> HRESULT,
        /// GetAllocatedBlob, GetUnknown, SetItem, DeleteItem, DeleteAllItems.
        _16: [usize; 5],
        pub SetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u32) -> HRESULT,
        pub SetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u64) -> HRESULT,
        /// SetDouble.
        _23: [usize; 1],
        pub SetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *const GUID) -> HRESULT,
    }
}

com_interface! {
    /// A media type. `mfobjects.h`
    IMFMediaType, GUID::new(0x44ae0fa8, 0xea31, 0x4109, [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55]),
    IMFMediaTypeVtbl {
        /// GetItem, GetItemType, CompareItem, Compare.
        _3: [usize; 4],
        pub GetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u32) -> HRESULT,
        pub GetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u64) -> HRESULT,
        /// GetDouble.
        _9: [usize; 1],
        pub GetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut GUID) -> HRESULT,
        /// GetStringLength, GetString.
        _11: [usize; 2],
        pub GetAllocatedString: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, string: *mut *mut u16, length: *mut u32) -> HRESULT,
        pub GetBlobSize: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, size: *mut u32) -> HRESULT,
        pub GetBlob: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, buffer: *mut u8, size: u32, actual_size: *mut u32) -> HRESULT,
        /// GetAllocatedBlob, GetUnknown, SetItem, DeleteItem, DeleteAllItems.
        _16: [usize; 5],
        pub SetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u32) -> HRESULT,
        pub SetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u64) -> HRESULT,
        /// SetDouble.
        _23: [usize; 1],
        pub SetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *const GUID) -> HRESULT,
    }
}

com_interface! {
    /// A frame or packet. `mfobjects.h`
    IMFSample, GUID::new(0xc40a00f2, 0xb93a, 0x4d80, [0xae, 0x8c, 0x5a, 0x1c, 0x63, 0x4f, 0x58, 0xe4]),
    IMFSampleVtbl {
        /// GetItem, GetItemType, CompareItem, Compare.
        _3: [usize; 4],
        pub GetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u32) -> HRESULT,
        pub GetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u64) -> HRESULT,
        /// GetDouble.
        _9: [usize; 1],
        pub GetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut GUID) -> HRESULT,
        /// GetStringLength, GetString.
        _11: [usize; 2],
        pub GetAllocatedString: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, string: *mut *mut u16, length: *mut u32) -> HRESULT,
        pub GetBlobSize: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, size: *mut u32) -> HRESULT,
        pub GetBlob: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, buffer: *mut u8, size: u32, actual_size: *mut u32) -> HRESULT,
        /// GetAllocatedBlob, GetUnknown, SetItem, DeleteItem, DeleteAllItems.
        _16: [usize; 5],
        pub SetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u32) -> HRESULT,
        pub SetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u64) -> HRESULT,
        /// SetDouble.
        _23: [usize; 1],
        pub SetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *const GUID) -> HRESULT,
        /// SetString, SetBlob, SetUnknown, LockStore, UnlockStore, GetCount, GetItemByIndex, CopyAllItems, GetSampleFlags, SetSampleFlags.
        _25: [usize; 10],
        pub GetSampleTime: unsafe extern "system" fn(this: *mut c_void, time: *mut i64) -> HRESULT,
        pub SetSampleTime: unsafe extern "system" fn(this: *mut c_void, time: i64) -> HRESULT,
        /// GetSampleDuration.
        _37: [usize; 1],
        pub SetSampleDuration: unsafe extern "system" fn(this: *mut c_void, duration: i64) -> HRESULT,
        /// GetBufferCount, GetBufferByIndex.
        _39: [usize; 2],
        pub ConvertToContiguousBuffer: unsafe extern "system" fn(this: *mut c_void, buffer: *mut *mut c_void) -> HRESULT,
        pub AddBuffer: unsafe extern "system" fn(this: *mut c_void, buffer: *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// Memory of a sample. `mfobjects.h`
    IMFMediaBuffer, GUID::new(0x045fa593, 0x8799, 0x42b8, [0xbc, 0x8d, 0x89, 0x68, 0xc6, 0x45, 0x35, 0x07]),
    IMFMediaBufferVtbl {
        pub Lock: unsafe extern "system" fn(this: *mut c_void, data: *mut *mut u8, max_length: *mut u32, current_length: *mut u32) -> HRESULT,
        pub Unlock: unsafe extern "system" fn(this: *mut c_void) -> HRESULT,
        /// GetCurrentLength.
        _5: [usize; 1],
        pub SetCurrentLength: unsafe extern "system" fn(this: *mut c_void, length: u32) -> HRESULT,
    }
}

com_interface! {
    /// An encoder. `mftransform.h`
    IMFTransform, GUID::new(0xbf94c121, 0x5b05, 0x4e6f, [0x80, 0x00, 0xba, 0x59, 0x89, 0x61, 0x41, 0x4d]),
    IMFTransformVtbl {
        /// GetStreamLimits, GetStreamCount.
        _3: [usize; 2],
        pub GetStreamIDs: unsafe extern "system" fn(this: *mut c_void, input_count: u32, input_ids: *mut u32, output_count: u32, output_ids: *mut u32) -> HRESULT,
        /// GetInputStreamInfo.
        _6: [usize; 1],
        pub GetOutputStreamInfo: unsafe extern "system" fn(this: *mut c_void, stream: u32, info: *mut MFT_OUTPUT_STREAM_INFO) -> HRESULT,
        pub GetAttributes: unsafe extern "system" fn(this: *mut c_void, attributes: *mut *mut c_void) -> HRESULT,
        /// GetInputStreamAttributes, GetOutputStreamAttributes, DeleteInputStream, AddInputStreams.
        _9: [usize; 4],
        pub GetInputAvailableType: unsafe extern "system" fn(this: *mut c_void, stream: u32, index: u32, media_type: *mut *mut c_void) -> HRESULT,
        /// GetOutputAvailableType.
        _14: [usize; 1],
        pub SetInputType: unsafe extern "system" fn(this: *mut c_void, stream: u32, media_type: *mut c_void, flags: u32) -> HRESULT,
        pub SetOutputType: unsafe extern "system" fn(this: *mut c_void, stream: u32, media_type: *mut c_void, flags: u32) -> HRESULT,
        /// GetInputCurrentType.
        _17: [usize; 1],
        pub GetOutputCurrentType: unsafe extern "system" fn(this: *mut c_void, stream: u32, media_type: *mut *mut c_void) -> HRESULT,
        /// GetInputStatus, GetOutputStatus, SetOutputBounds, ProcessEvent.
        _19: [usize; 4],
        pub ProcessMessage: unsafe extern "system" fn(this: *mut c_void, message: u32, param: usize) -> HRESULT,
        pub ProcessInput: unsafe extern "system" fn(this: *mut c_void, stream: u32, sample: *mut c_void, flags: u32) -> HRESULT,
        pub ProcessOutput: unsafe extern "system" fn(this: *mut c_void, flags: u32, count: u32, buffers: *mut MFT_OUTPUT_DATA_BUFFER, status: *mut u32) -> HRESULT,
    }
}

com_interface! {
    /// The events of an asynchronous transform. `mfobjects.h`
    IMFMediaEventGenerator, GUID::new(0x2cd0bd52, 0xbcd5, 0x4b89, [0xb6, 0x2c, 0xea, 0xdc, 0x0c, 0x03, 0x1e, 0x7d]),
    IMFMediaEventGeneratorVtbl {
        pub GetEvent: unsafe extern "system" fn(this: *mut c_void, flags: u32, event: *mut *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// An event. `mfobjects.h`
    IMFMediaEvent, GUID::new(0xdf598932, 0xf10c, 0x4e39, [0xbb, 0xa2, 0xc3, 0x08, 0xf1, 0x01, 0xda, 0xa3]),
    IMFMediaEventVtbl {
        /// GetItem, GetItemType, CompareItem, Compare.
        _3: [usize; 4],
        pub GetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u32) -> HRESULT,
        pub GetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u64) -> HRESULT,
        /// GetDouble.
        _9: [usize; 1],
        pub GetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut GUID) -> HRESULT,
        /// GetStringLength, GetString.
        _11: [usize; 2],
        pub GetAllocatedString: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, string: *mut *mut u16, length: *mut u32) -> HRESULT,
        pub GetBlobSize: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, size: *mut u32) -> HRESULT,
        pub GetBlob: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, buffer: *mut u8, size: u32, actual_size: *mut u32) -> HRESULT,
        /// GetAllocatedBlob, GetUnknown, SetItem, DeleteItem, DeleteAllItems.
        _16: [usize; 5],
        pub SetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u32) -> HRESULT,
        pub SetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u64) -> HRESULT,
        /// SetDouble.
        _23: [usize; 1],
        pub SetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *const GUID) -> HRESULT,
        /// SetString, SetBlob, SetUnknown, LockStore, UnlockStore, GetCount, GetItemByIndex, CopyAllItems.
        _25: [usize; 8],
        pub GetType: unsafe extern "system" fn(this: *mut c_void, event_type: *mut u32) -> HRESULT,
        /// GetExtendedType.
        _34: [usize; 1],
        pub GetStatus: unsafe extern "system" fn(this: *mut c_void, status: *mut HRESULT) -> HRESULT,
    }
}

com_interface! {
    /// Creates a transform. `mfobjects.h`
    IMFActivate, GUID::new(0x7fee9e9a, 0x4a89, 0x47a6, [0x89, 0x9c, 0xb6, 0xa5, 0x3a, 0x70, 0xfb, 0x67]),
    IMFActivateVtbl {
        /// GetItem, GetItemType, CompareItem, Compare.
        _3: [usize; 4],
        pub GetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u32) -> HRESULT,
        pub GetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut u64) -> HRESULT,
        /// GetDouble.
        _9: [usize; 1],
        pub GetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *mut GUID) -> HRESULT,
        /// GetStringLength, GetString.
        _11: [usize; 2],
        pub GetAllocatedString: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, string: *mut *mut u16, length: *mut u32) -> HRESULT,
        pub GetBlobSize: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, size: *mut u32) -> HRESULT,
        pub GetBlob: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, buffer: *mut u8, size: u32, actual_size: *mut u32) -> HRESULT,
        /// GetAllocatedBlob, GetUnknown, SetItem, DeleteItem, DeleteAllItems.
        _16: [usize; 5],
        pub SetUINT32: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u32) -> HRESULT,
        pub SetUINT64: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: u64) -> HRESULT,
        /// SetDouble.
        _23: [usize; 1],
        pub SetGUID: unsafe extern "system" fn(this: *mut c_void, key: *const GUID, value: *const GUID) -> HRESULT,
        /// SetString, SetBlob, SetUnknown, LockStore, UnlockStore, GetCount, GetItemByIndex, CopyAllItems.
        _25: [usize; 8],
        pub ActivateObject: unsafe extern "system" fn(this: *mut c_void, riid: *const GUID, object: *mut *mut c_void) -> HRESULT,
        pub ShutdownObject: unsafe extern "system" fn(this: *mut c_void) -> HRESULT,
    }
}

com_interface! {
    /// Gives transforms access to a device. `mfobjects.h`
    IMFDXGIDeviceManager, GUID::new(0xeb533d5d, 0x2db6, 0x40f8, [0x97, 0xa9, 0x49, 0x46, 0x92, 0x01, 0x4f, 0x07]),
    IMFDXGIDeviceManagerVtbl {
        /// CloseDeviceHandle, GetVideoService, LockDevice, OpenDeviceHandle.
        _3: [usize; 4],
        pub ResetDevice: unsafe extern "system" fn(this: *mut c_void, device: *mut c_void, token: u32) -> HRESULT,
    }
}

com_interface! {
    /// The settings of an encoder. `strmif.h`
    ICodecAPI, GUID::new(0x901db4c7, 0x31ce, 0x41a2, [0x85, 0xdc, 0x8f, 0xa0, 0xbf, 0x41, 0xb8, 0xda]),
    ICodecAPIVtbl {
        pub IsSupported: unsafe extern "system" fn(this: *mut c_void, api: *const GUID) -> HRESULT,
        /// IsModifiable, GetParameterRange, GetParameterValues, GetDefaultValue.
        _4: [usize; 4],
        pub GetValue: unsafe extern "system" fn(this: *mut c_void, api: *const GUID, value: *mut VARIANT) -> HRESULT,
        pub SetValue: unsafe extern "system" fn(this: *mut c_void, api: *const GUID, value: *const VARIANT) -> HRESULT,
    }
}

/// `DXVA_PicEntry_H264` and `DXVA_PicEntry_HEVC`: the index of a picture in the texture array of
/// the decoder in the lower 7 bits, and a flag in the top bit.
pub type DXVA_PicEntry = u8;
/// A picture entry that refers to nothing.
pub const DXVA_INVALID_PICTURE: DXVA_PicEntry = 0xff;

bit_fields! {
    /// `wBitFields` of `DXVA_PicParams_H264`.
    DXVA_PicParams_H264_Flags: u16 {
        field_pic_flag: 1,
        MbaffFrameFlag: 1,
        residual_colour_transform_flag: 1,
        sp_for_switch_flag: 1,
        chroma_format_idc: 2,
        RefPicFlag: 1,
        constrained_intra_pred_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_idc: 2,
        MbsConsecutiveFlag: 1,
        frame_mbs_only_flag: 1,
        transform_8x8_mode_flag: 1,
        MinLumaBipredSize8x8Flag: 1,
        IntraPicFlag: 1,
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_H264 {
    pub wFrameWidthInMbsMinus1: u16,
    pub wFrameHeightInMbsMinus1: u16,
    pub CurrPic: DXVA_PicEntry,
    pub num_ref_frames: u8,
    pub wBitFields: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub Reserved16Bits: u16,
    pub StatusReportFeedbackNumber: u32,
    pub RefFrameList: [DXVA_PicEntry; 16],
    pub CurrFieldOrderCnt: [i32; 2],
    pub FieldOrderCntList: [[i32; 2]; 16],
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub ContinuationFlag: u8,
    pub pic_init_qp_minus26: i8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub Reserved8BitsA: u8,
    pub FrameNumList: [u16; 16],
    pub UsedForReferenceFlags: u32,
    pub NonExistingFrameFlags: u16,
    pub frame_num: u16,
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: u8,
    pub direct_8x8_inference_flag: u8,
    pub entropy_coding_mode_flag: u8,
    pub pic_order_present_flag: u8,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub redundant_pic_cnt_present_flag: u8,
    pub Reserved8BitsB: u8,
    pub slice_group_change_rate_minus1: u16,
    pub SliceGroupMap: [u8; 810],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_Qmatrix_H264 {
    pub bScalingLists4x4: [[u8; 16]; 6],
    pub bScalingLists8x8: [[u8; 64]; 2],
}

/// `DXVA_Slice_H264_Short` and `DXVA_Slice_HEVC_Short`: the location of a slice in the bitstream.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct DXVA_Slice_Short {
    pub BSNALunitDataLocation: u32,
    pub SliceBytesInBuffer: u32,
    pub wBadSliceChopping: u16,
}

bit_fields! {
    /// `wFormatAndSequenceInfoFlags` of `DXVA_PicParams_HEVC`.
    DXVA_PicParams_HEVC_Format: u16 {
        chroma_format_idc: 2,
        separate_colour_plane_flag: 1,
        bit_depth_luma_minus8: 3,
        bit_depth_chroma_minus8: 3,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        NoPicReorderingFlag: 1,
        NoBiPredFlag: 1,
    }
}

bit_fields! {
    /// `dwCodingParamToolFlags` of `DXVA_PicParams_HEVC`.
    DXVA_PicParams_HEVC_Tools: u32 {
        scaling_list_enabled_flag: 1,
        amp_enabled_flag: 1,
        sample_adaptive_offset_enabled_flag: 1,
        pcm_enabled_flag: 1,
        pcm_sample_bit_depth_luma_minus1: 4,
        pcm_sample_bit_depth_chroma_minus1: 4,
        log2_min_pcm_luma_coding_block_size_minus3: 2,
        log2_diff_max_min_pcm_luma_coding_block_size: 2,
        pcm_loop_filter_disabled_flag: 1,
        long_term_ref_pics_present_flag: 1,
        sps_temporal_mvp_enabled_flag: 1,
        strong_intra_smoothing_enabled_flag: 1,
        dependent_slice_segments_enabled_flag: 1,
        output_flag_present_flag: 1,
        num_extra_slice_header_bits: 3,
        sign_data_hiding_enabled_flag: 1,
        cabac_init_present_flag: 1,
    }
}

bit_fields! {
    /// `dwCodingSettingPicturePropertyFlags` of `DXVA_PicParams_HEVC`.
    DXVA_PicParams_HEVC_Picture: u32 {
        constrained_intra_pred_flag: 1,
        transform_skip_enabled_flag: 1,
        cu_qp_delta_enabled_flag: 1,
        pps_slice_chroma_qp_offsets_present_flag: 1,
        weighted_pred_flag: 1,
        weighted_bipred_flag: 1,
        transquant_bypass_enabled_flag: 1,
        tiles_enabled_flag: 1,
        entropy_coding_sync_enabled_flag: 1,
        uniform_spacing_flag: 1,
        loop_filter_across_tiles_enabled_flag: 1,
        pps_loop_filter_across_slices_enabled_flag: 1,
        deblocking_filter_override_enabled_flag: 1,
        pps_deblocking_filter_disabled_flag: 1,
        lists_modification_present_flag: 1,
        slice_segment_header_extension_present_flag: 1,
        IrapPicFlag: 1,
        IdrPicFlag: 1,
        IntraPicFlag: 1,
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_HEVC {
    pub PicWidthInMinCbsY: u16,
    pub PicHeightInMinCbsY: u16,
    pub wFormatAndSequenceInfoFlags: u16,
    pub CurrPic: DXVA_PicEntry,
    pub sps_max_dec_pic_buffering_minus1: u8,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub ucNumDeltaPocsOfRefRpsIdx: u8,
    pub wNumBitsForShortTermRPSInSlice: u16,
    pub ReservedBits2: u16,
    pub dwCodingParamToolFlags: u32,
    pub dwCodingSettingPicturePropertyFlags: u32,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    pub diff_cu_qp_delta_depth: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub log2_parallel_merge_level_minus2: u8,
    pub CurrPicOrderCntVal: i32,
    pub RefPicList: [DXVA_PicEntry; 15],
    pub ReservedBits5: u8,
    pub PicOrderCntValList: [i32; 15],
    /// Indices in `RefPicList`.
    pub RefPicSetStCurrBefore: [u8; 8],
    pub RefPicSetStCurrAfter: [u8; 8],
    pub RefPicSetLtCurr: [u8; 8],
    pub ReservedBits6: u16,
    pub ReservedBits7: u16,
    pub StatusReportFeedbackNumber: u32,
}

/// The first index is the matrix, in the order of the bitstream.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_Qmatrix_HEVC {
    pub ucScalingLists0: [[u8; 16]; 6],
    pub ucScalingLists1: [[u8; 64]; 6],
    pub ucScalingLists2: [[u8; 64]; 6],
    pub ucScalingLists3: [[u8; 64]; 2],
    pub ucScalingListDCCoefSizeID2: [u8; 6],
    pub ucScalingListDCCoefSizeID3: [u8; 2],
}

bit_fields! {
    /// `coding` in `DXVA_PicParams_AV1`.
    DXVA_PicParams_AV1_Coding: u32 {
        use_128x128_superblock: 1,
        intra_edge_filter: 1,
        interintra_compound: 1,
        masked_compound: 1,
        warped_motion: 1,
        dual_filter: 1,
        jnt_comp: 1,
        screen_content_tools: 1,
        integer_mv: 1,
        cdef: 1,
        restoration: 1,
        film_grain: 1,
        intrabc: 1,
        high_precision_mv: 1,
        switchable_motion_mode: 1,
        filter_intra: 1,
        disable_frame_end_update_cdf: 1,
        disable_cdf_update: 1,
        reference_mode: 1,
        skip_mode: 1,
        reduced_tx_set: 1,
        superres: 1,
        tx_mode: 2,
        use_ref_frame_mvs: 1,
        enable_ref_frame_mvs: 1,
        reference_frame_update: 1,
    }
}

bit_fields! {
    /// `format` in `DXVA_PicParams_AV1`.
    DXVA_PicParams_AV1_Format: u8 {
        frame_type: 2,
        show_frame: 1,
        showable_frame: 1,
        subsampling_x: 1,
        subsampling_y: 1,
        mono_chrome: 1,
    }
}

bit_fields! {
    /// `ControlFlags` of `loop_filter` in `DXVA_PicParams_AV1`.
    DXVA_PicParams_AV1_LoopFilterFlags: u8 {
        mode_ref_delta_enabled: 1,
        mode_ref_delta_update: 1,
        delta_lf_multi: 1,
        delta_lf_present: 1,
    }
}

bit_fields! {
    /// `ControlFlags` of `segmentation` in `DXVA_PicParams_AV1`.
    DXVA_PicParams_AV1_SegmentationFlags: u8 {
        enabled: 1,
        update_map: 1,
        update_data: 1,
        temporal_update: 1,
    }
}

bit_fields! {
    /// `ControlFlags` of `film_grain` in `DXVA_PicParams_AV1`.
    DXVA_PicParams_AV1_FilmGrainFlags: u16 {
        apply_grain: 1,
        scaling_shift_minus8: 2,
        chroma_scaling_from_luma: 1,
        ar_coeff_lag: 2,
        ar_coeff_shift_minus6: 2,
        grain_scale_shift: 2,
        overlap_flag: 1,
        clip_to_restricted_range: 1,
        matrix_coeff_is_identity: 1,
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicEntry_AV1 {
    pub width: u32,
    pub height: u32,
    pub wmmat: [i32; 6],
    /// Bit 0 is `wminvalid`, and bits 1 and 2 are `wmtype`.
    pub GlobalMotionFlags: u8,
    /// Index in `RefFrameMapTextureIndex`.
    pub Index: u8,
    pub Reserved16Bits: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_Tiles {
    pub cols: u8,
    pub rows: u8,
    pub context_update_id: u16,
    pub widths: [u16; 64],
    pub heights: [u16; 64],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_LoopFilter {
    pub filter_level: [u8; 2],
    pub filter_level_u: u8,
    pub filter_level_v: u8,
    pub sharpness_level: u8,
    pub ControlFlags: u8,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub delta_lf_res: u8,
    pub frame_restoration_type: [u8; 3],
    pub log2_restoration_unit_size: [u16; 3],
    pub Reserved16Bits: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_Quantization {
    /// Bit 0 is `delta_q_present`, and bits 1 and 2 are `delta_q_res`.
    pub ControlFlags: u8,
    pub base_qindex: u8,
    pub y_dc_delta_q: i8,
    pub u_dc_delta_q: i8,
    pub v_dc_delta_q: i8,
    pub u_ac_delta_q: i8,
    pub v_ac_delta_q: i8,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub Reserved16Bits: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_Cdef {
    /// Bits 0 and 1 are `damping`, and bits 2 and 3 are `bits`.
    pub ControlFlags: u8,
    /// The primary strength in the lower 6 bits, and the secondary one in the upper 2 bits.
    pub y_strengths: [u8; 8],
    pub uv_strengths: [u8; 8],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_Segmentation {
    pub ControlFlags: u8,
    pub Reserved24Bits: [u8; 3],
    pub feature_mask: [u8; 8],
    pub feature_data: [[i16; 8]; 8],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1_FilmGrain {
    pub ControlFlags: u16,
    pub grain_seed: u16,
    pub scaling_points_y: [[u8; 2]; 14],
    pub num_y_points: u8,
    pub scaling_points_cb: [[u8; 2]; 10],
    pub num_cb_points: u8,
    pub scaling_points_cr: [[u8; 2]; 10],
    pub num_cr_points: u8,
    pub ar_coeffs_y: [u8; 24],
    pub ar_coeffs_cb: [u8; 25],
    pub ar_coeffs_cr: [u8; 25],
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub Reserved8Bits: u8,
    pub cb_offset: i16,
    pub cr_offset: i16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_PicParams_AV1 {
    pub width: u32,
    pub height: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub CurrPicTextureIndex: u8,
    pub superres_denom: u8,
    pub bitdepth: u8,
    pub seq_profile: u8,
    pub tiles: DXVA_PicParams_AV1_Tiles,
    pub coding: u32,
    pub format: u8,
    pub primary_ref_frame: u8,
    pub order_hint: u8,
    pub order_hint_bits: u8,
    pub frame_refs: [DXVA_PicEntry_AV1; 7],
    pub RefFrameMapTextureIndex: [u8; 8],
    pub loop_filter: DXVA_PicParams_AV1_LoopFilter,
    pub quantization: DXVA_PicParams_AV1_Quantization,
    pub cdef: DXVA_PicParams_AV1_Cdef,
    pub interp_filter: u8,
    pub segmentation: DXVA_PicParams_AV1_Segmentation,
    pub film_grain: DXVA_PicParams_AV1_FilmGrain,
    pub Reserved32Bits: u32,
    pub StatusReportFeedbackNumber: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DXVA_Tile_AV1 {
    pub DataOffset: u32,
    pub DataSize: u32,
    pub row: u16,
    pub column: u16,
    pub Reserved16Bits: u16,
    pub anchor_frame: u8,
    pub Reserved8Bits: u8,
}

/// A type that is the content of a decoder buffer.
///
/// # Safety
///
/// `TYPE` must be the type of buffers that contain `Self`, which must have no padding.
pub unsafe trait Parameters: Copy {
    const TYPE: u32;
}

macro_rules! parameters {
    ($($buffer_type:ident: $($name:ident),*;)*) => {$($(
        // SAFETY: the DXVA specifications document this type for these buffers, and packed types
        // that consist of integers have no padding.
        unsafe impl Parameters for $name {
            const TYPE: u32 = $buffer_type;
        }
    )*)*};
}

parameters! {
    D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS:
        DXVA_PicParams_H264, DXVA_PicParams_HEVC, DXVA_PicParams_AV1;
    D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX: DXVA_Qmatrix_H264, DXVA_Qmatrix_HEVC;
    D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL: DXVA_Slice_Short, DXVA_Tile_AV1;
}

/// Returns the memory of decoder parameters.
pub fn bytes_of<T: Parameters>(parameters: &[T]) -> &[u8] {
    // SAFETY: the memory is initialized, because the type has no padding, and any bytes are valid.
    unsafe { std::slice::from_raw_parts(parameters.as_ptr().cast(), size_of_val(parameters)) }
}

zeroed_default!(
    D3D11_VIDEO_DECODER_BUFFER_DESC,
    D3D11_VIDEO_DECODER_CONFIG,
    D3D11_VIDEO_PROCESSOR_STREAM,
    DXGI_ADAPTER_DESC1,
    MFT_OUTPUT_DATA_BUFFER,
    DXVA_PicParams_H264,
    DXVA_Qmatrix_H264,
    DXVA_PicParams_HEVC,
    DXVA_PicEntry_AV1,
    DXVA_PicParams_AV1_Tiles,
    DXVA_PicParams_AV1_LoopFilter,
    DXVA_PicParams_AV1_Quantization,
    DXVA_PicParams_AV1_Cdef,
    DXVA_PicParams_AV1_Segmentation,
    DXVA_PicParams_AV1_FilmGrain,
    DXVA_PicParams_AV1,
);

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    /// The expected sizes are those of the C types in the Windows SDK 10.0.19041, for x86_64.
    #[test]
    fn types_have_the_same_size_as_in_c() {
        macro_rules! assert_sizes {
            ($($name:ty: $size:literal),* $(,)?) => {$(
                assert_eq!(size_of::<$name>(), $size, stringify!($name));
            )*};
        }
        assert_sizes!(
            DXGI_ADAPTER_DESC1: 312,
            D3D11_TEXTURE2D_DESC: 44,
            D3D11_MAPPED_SUBRESOURCE: 16,
            D3D11_BOX: 24,
            D3D11_QUERY_DESC: 8,
            RECT: 16,
            D3D11_VIDEO_DECODER_DESC: 28,
            D3D11_VIDEO_DECODER_CONFIG: 100,
            D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC: 24,
            D3D11_VIDEO_DECODER_BUFFER_DESC: 72,
            D3D11_VIDEO_PROCESSOR_CONTENT_DESC: 40,
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC: 16,
            D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC: 16,
            D3D11_VIDEO_PROCESSOR_STREAM: 72,
            D3D11_VIDEO_PROCESSOR_COLOR_SPACE: 4,
            MFT_REGISTER_TYPE_INFO: 32,
            MFT_OUTPUT_STREAM_INFO: 12,
            MFT_OUTPUT_DATA_BUFFER: 32,
            VARIANT: 24,
            DXVA_PicParams_H264: 1040,
            DXVA_Qmatrix_H264: 224,
            DXVA_Slice_Short: 10,
            DXVA_PicParams_HEVC: 232,
            DXVA_Qmatrix_HEVC: 1000,
            DXVA_PicEntry_AV1: 36,
            DXVA_PicParams_AV1: 912,
            DXVA_Tile_AV1: 16,
        );
        let offsets = [
            std::mem::offset_of!(DXVA_PicParams_AV1, coding),
            std::mem::offset_of!(DXVA_PicParams_AV1, frame_refs),
            std::mem::offset_of!(DXVA_PicParams_AV1, loop_filter),
            std::mem::offset_of!(DXVA_PicParams_AV1, quantization),
            std::mem::offset_of!(DXVA_PicParams_AV1, cdef),
            std::mem::offset_of!(DXVA_PicParams_AV1, segmentation),
            std::mem::offset_of!(DXVA_PicParams_AV1, film_grain),
        ];
        assert_eq!(offsets, [280, 288, 548, 576, 588, 606, 746]);
    }
}

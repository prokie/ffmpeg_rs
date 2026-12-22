//! Helpers for the bindings of the Linux backends. The libraries are loaded at runtime, because none
//! of them is part of every Linux system.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::NonNull;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Resolve all symbols when loading a library (`RTLD_NOW`).
const RTLD_NOW: c_int = 2;

/// A library that stays loaded until the process ends.
#[derive(Clone, Copy)]
pub(crate) struct SharedLibrary(NonNull<c_void>);

impl SharedLibrary {
    /// Loads a library, or returns `None` if it is not installed.
    pub(crate) fn open(name: &CStr) -> Option<Self> {
        // SAFETY: the name is a C string. The libraries that this crate loads have no requirements
        // for loading them.
        NonNull::new(unsafe { dlopen(name.as_ptr(), RTLD_NOW) }).map(Self)
    }

    /// Returns the address of a function, whose name must end with a zero byte.
    pub(crate) fn symbol(self, name: &str) -> Option<*mut c_void> {
        let name = CStr::from_bytes_with_nul(name.as_bytes()).ok()?;
        // SAFETY: the library is loaded, and the name is a C string.
        let symbol = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        (!symbol.is_null()).then_some(symbol)
    }
}

/// Implements `Default` as all zeros, which is how C libraries expect unused and reserved fields.
macro_rules! zeroed_default {
    ($($name:ident),* $(,)?) => {$(
        impl Default for $name {
            fn default() -> Self {
                // SAFETY: the type consists of integers and nullable pointers, for which all
                // zeros are valid.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

/// Defines a set of C bit fields, which are packed into an integer from the lowest bit up.
///
/// Most of them are only written or only read, and not all fields are of interest.
macro_rules! bit_fields {
    ($(#[$doc:meta])* $name:ident: $int:ty { $($field:ident: $width:literal),* $(,)? }) => {
        $(#[$doc])*
        #[allow(dead_code)]
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name {
            $(pub $field: u32),*
        }

        impl $name {
            /// Returns the value of the C union that contains these bit fields.
            #[allow(dead_code)]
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

            /// Extracts the bit fields from the value of the C union.
            #[allow(dead_code)]
            pub fn unpack(value: $int) -> Self {
                let mut rest = u32::from(value);
                Self {
                    $($field: {
                        let field = rest & ((1 << $width) - 1);
                        rest >>= $width;
                        let _ = rest;
                        field
                    }),*
                }
            }
        }
    };
}

pub(crate) use {bit_fields, zeroed_default};

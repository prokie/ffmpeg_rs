//! Keeps AV1 decoders of AMD's driver, because releasing them is not safe.
//!
//! The driver (tested with 32.0.32031) has a bug: when an AV1 decoder is released, other ones that
//! are in use or are created later can stop writing their pictures. No function returns an error.
//! Locking the device and waiting for the GPU don't help. So these decoders are never released, but
//! used again for videos of the same size.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::{Mutex, PoisonError};

use crate::codec::Codec;
use crate::d3d11::device::{Device, decoder_profile};
use crate::d3d11::ffi::*;
use crate::error::Result;

/// The PCI vendor ID of AMD.
const AMD: u32 = 0x1002;

/// Decoders that can be used again.
static UNUSED: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// A decoder of the driver, and what it was created for.
struct Entry {
    device: Device,
    profile: GUID,
    /// Size of the pictures.
    size: (u32, u32),
    decoder: Com<ID3D11VideoDecoder>,
}

/// A decoder of the driver, which is kept for later if releasing it is not safe.
pub(super) struct PooledDecoder(ManuallyDrop<Entry>);

impl PooledDecoder {
    /// Creates a decoder with a configuration that the device returned for the profile and size of
    /// `desc`. The same configuration must be used for all decoders with this profile and size.
    pub(super) fn new(
        device: &Device,
        desc: &D3D11_VIDEO_DECODER_DESC,
        config: &D3D11_VIDEO_DECODER_CONFIG,
    ) -> Result<Self> {
        let size = (desc.SampleWidth, desc.SampleHeight);
        // The list is valid at all times, also after a panic.
        let mut unused = UNUSED.lock().unwrap_or_else(PoisonError::into_inner);
        let index = unused.iter().position(|entry| {
            entry.device.as_raw() == device.as_raw()
                && entry.profile == desc.Guid
                && entry.size == size
        });
        if let Some(index) = index {
            return Ok(Self(ManuallyDrop::new(unused.swap_remove(index))));
        }
        drop(unused);
        // SAFETY: the description and configuration are valid, and the decoder is written to a
        // local variable.
        let decoder = unsafe {
            Com::create("CreateVideoDecoder", |decoder| {
                com!(
                    device.0.video_device,
                    CreateVideoDecoder(desc, config, decoder)
                )
            })
        }?;
        Ok(Self(ManuallyDrop::new(Entry {
            device: device.clone(),
            profile: desc.Guid,
            size,
            decoder,
        })))
    }

    pub(super) fn as_raw(&self) -> *mut c_void {
        self.0.decoder.as_raw()
    }
}

impl Drop for PooledDecoder {
    fn drop(&mut self) {
        // SAFETY: the entry is not used after this.
        let entry = unsafe { ManuallyDrop::take(&mut self.0) };
        if entry.device.0.vendor_id == AMD && entry.profile == decoder_profile(Codec::Av1) {
            let mut unused = UNUSED.lock().unwrap_or_else(PoisonError::into_inner);
            unused.push(entry);
        }
    }
}

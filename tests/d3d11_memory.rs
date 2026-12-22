//! Checks that encoding and decoding many frames doesn't leak memory. This is a separate program,
//! because the memory usage of other tests would be counted too. Run it with
//! `cargo test --test d3d11_memory -- --ignored`.
#![cfg(target_os = "windows")]

use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsHandle;

use ffmpeg_rs::d3d11::{Decoder, DecoderConfig, Device, Encoder, EncoderConfig, SharedTexture};
use ffmpeg_rs::{CpuFrame, PixelFormat, VideoDecoder, VideoEncoder};

/// Number of frames for each codec.
const FRAMES: u64 = 10_000;

/// `PROCESS_MEMORY_COUNTERS_EX`.
#[repr(C)]
#[derive(Default)]
struct ProcessMemory {
    size: u32,
    page_faults: u32,
    working_set: [usize; 2],
    pools: [usize; 4],
    pagefile: [usize; 2],
    private: usize,
}

/// `DXGI_QUERY_VIDEO_MEMORY_INFO`.
#[repr(C)]
#[derive(Default)]
struct VideoMemory {
    budget: u64,
    usage: u64,
    available_for_reservation: u64,
    reservation: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessHandleCount(process: *mut c_void, count: *mut u32) -> i32;
    fn K32GetProcessMemoryInfo(process: *mut c_void, info: *mut ProcessMemory, size: u32) -> i32;
}

/// Returns the method of a COM object with the given number.
///
/// # Safety
///
/// `object` must be valid, and `T` must be the type of the method.
unsafe fn method<T: Copy>(object: *mut c_void, index: usize) -> T {
    assert_eq!(size_of::<T>(), size_of::<usize>());
    // SAFETY: COM objects start with a pointer to their method table. The rest is guaranteed by the
    // caller.
    unsafe {
        let methods = *object.cast::<*const usize>();
        std::mem::transmute_copy(&*methods.add(index))
    }
}

/// Returns another interface of an object, which is never released.
///
/// # Safety
///
/// `object` must be valid.
unsafe fn interface(object: *mut c_void, id: u128) -> *mut c_void {
    type QueryInterface =
        unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
    let (a, b) = ((id >> 96) as u32, (id >> 80) as u16);
    let (c, d) = ((id >> 64) as u16, id as u64);
    let mut guid = [0; 16];
    guid[..4].copy_from_slice(&a.to_ne_bytes());
    guid[4..6].copy_from_slice(&b.to_ne_bytes());
    guid[6..8].copy_from_slice(&c.to_ne_bytes());
    guid[8..].copy_from_slice(&d.to_be_bytes());
    let mut result = std::ptr::null_mut();
    // SAFETY: `QueryInterface` is the first method of all objects.
    let status = unsafe { method::<QueryInterface>(object, 0)(object, &guid, &mut result) };
    assert_eq!(status, 0);
    result
}

/// Finds the `IDXGIAdapter3` of a device.
fn adapter(device: &Device) -> *mut c_void {
    type GetAdapter = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
    let mut adapter = std::ptr::null_mut();
    // SAFETY: the device is valid, and `GetAdapter` is the method 7 of `IDXGIDevice`.
    unsafe {
        let device = interface(device.as_raw(), 0x54ec77fa_1377_44e6_8c32_88fd5f44c84c);
        let status = method::<GetAdapter>(device, 7)(device, &mut adapter);
        assert_eq!(status, 0);
        interface(adapter, 0x645967a4_1392_4310_a798_8053ce3e93fd)
    }
}

/// Returns the KiB of CPU memory and GPU memory, and the number of handles that this process uses.
fn usage(adapter: *mut c_void) -> [u64; 3] {
    type QueryVideoMemoryInfo =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut VideoMemory) -> i32;
    let mut memory = ProcessMemory::default();
    let mut handles = 0;
    // SAFETY: the results are written to local variables of the given size.
    // `QueryVideoMemoryInfo` is the method 14 of `IDXGIAdapter3`.
    unsafe {
        let process = GetCurrentProcess();
        let size = size_of::<ProcessMemory>() as u32;
        assert_ne!(K32GetProcessMemoryInfo(process, &mut memory, size), 0);
        assert_ne!(GetProcessHandleCount(process, &mut handles), 0);
        // Dedicated and shared memory.
        let gpu = [0, 1].map(|segment| {
            let mut info = VideoMemory::default();
            let query = method::<QueryVideoMemoryInfo>(adapter, 14);
            assert_eq!(query(adapter, 0, segment, &mut info), 0);
            info.usage
        });
        [
            memory.private as u64 / 1024,
            gpu.iter().sum::<u64>() / 1024,
            handles.into(),
        ]
    }
}

#[test]
#[ignore = "takes a few minutes"]
fn memory_usage_does_not_grow() {
    let Ok(device) = Device::open() else {
        return;
    };
    // The same lock as in the other tests.
    let lock = File::create(concat!(env!("CARGO_TARGET_TMPDIR"), "/hardware.lock")).unwrap();
    lock.lock().unwrap();
    let adapter = adapter(&device);
    let frames = [40, 200].map(|value| {
        let mut frame = CpuFrame::new(320, 180, PixelFormat::Bgra).unwrap();
        frame.plane_mut(0).fill(value);
        frame
    });
    for capability in device.encoders() {
        let codec = capability.codec;
        let config = EncoderConfig {
            codec,
            width: 320,
            height: 180,
            frame_rate: 60,
            bitrate: 1_000_000,
            keyframe_interval: None,
        };
        let mut encoder = Encoder::new(&device, config).unwrap();
        let config = DecoderConfig {
            codec,
            low_delay: true,
        };
        let mut decoder = Decoder::new(&device, config).unwrap();
        let mut start = None;
        for i in 0..FRAMES {
            // Changing the size replaces most hardware resources.
            if i % 250 == 0 {
                let (width, height) = [(320, 180), (640, 360)][i as usize / 250 % 2];
                encoder.set_dimensions(width, height).unwrap();
            }
            let frame = &frames[i as usize / 7 % 2];
            let packet = encoder.encode(&frame.as_ref(), i).unwrap();
            if i % 2 == 0 {
                assert_eq!(decoder.decode(&packet.data, i).unwrap().len(), 1);
            } else {
                let textures = decoder.decode_to_textures(&packet.data, i).unwrap();
                let frame = &textures[0].frame;
                // This packet is not decoded, so the next one has to be a keyframe.
                if i % 50 == 49 {
                    let shared =
                        SharedTexture::new(&device, frame.width(), frame.height()).unwrap();
                    frame.copy_to(&shared).unwrap();
                    let handle = shared.export().unwrap();
                    let opened = SharedTexture::open(&device, handle.as_handle()).unwrap();
                    encoder.encode_texture(&opened, i).unwrap();
                    encoder.request_keyframe();
                }
            }
            // Allocators and drivers keep some memory for later.
            if i == FRAMES / 5 {
                start = Some(usage(adapter));
            }
        }
        let (start, end) = (start.unwrap(), usage(adapter));
        eprintln!("{codec:?}: {start:?} KiB and handles, {end:?} after {FRAMES} frames");
        // AMD's driver keeps three handles for each H.264 or HEVC encoder, also those of FFmpeg.
        for (i, limit) in [16 * 1024, 16 * 1024, 150].into_iter().enumerate() {
            let (start, end) = (start[i], end[i]);
            assert!(end < start + limit, "{codec:?}: {start} to {end}");
        }
    }
}

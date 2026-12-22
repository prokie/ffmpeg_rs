//! Safe wrappers around FFmpeg's encoders, decoders, and parsers.

use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;

use super::{raw, silence_logs, to_av_pixel_format};
use crate::codec::{Codec, DecodedFrame, EncodedPacket};
use crate::frame::{CpuFrame, CpuFrameRef, PixelFormat};

/// Zero bytes that FFmpeg requires after input data (`AV_INPUT_BUFFER_PADDING_SIZE`).
const INPUT_PADDING: usize = 64;

/// `AVERROR_EOF`, which is a macro that `bindgen` can't translate.
const AVERROR_EOF: c_int = -c_int::from_le_bytes(*b"EOF ");

/// Returns an error with FFmpeg's description if `code` is negative.
pub(super) fn check(function: &str, code: c_int) -> Result<c_int, String> {
    if code >= 0 {
        return Ok(code);
    }
    let mut message = [0u8; 128];
    // SAFETY: `av_strerror` writes a zero-terminated string into a buffer of the given size.
    let message = unsafe {
        raw::av_strerror(code, message.as_mut_ptr().cast(), message.len());
        CStr::from_ptr(message.as_ptr().cast::<c_char>())
    };
    Err(format!("{function}: {}", message.to_string_lossy()))
}

/// Returns whether `code` means that more input is needed, or that the stream ended.
pub(super) fn is_again(code: c_int) -> bool {
    code == -(raw::EAGAIN as c_int) || code == AVERROR_EOF
}

pub(super) fn av_codec_id(codec: Codec) -> raw::AVCodecID {
    match codec {
        Codec::H264 => raw::AVCodecID_AV_CODEC_ID_H264,
        Codec::Hevc => raw::AVCodecID_AV_CODEC_ID_HEVC,
        Codec::Av1 => raw::AVCodecID_AV_CODEC_ID_AV1,
    }
}

/// Owned FFmpeg object that is freed with a function of the form `free(T **)`.
pub(super) struct Handle<T> {
    ptr: *mut T,
    free: unsafe extern "C" fn(*mut *mut T),
}

impl<T> Handle<T> {
    /// Takes ownership of `ptr`, which must be null or valid until it is passed to `free`.
    pub(super) fn new(
        ptr: *mut T,
        free: unsafe extern "C" fn(*mut *mut T),
    ) -> Result<Self, String> {
        if ptr.is_null() {
            return Err(format!(
                "FFmpeg failed to allocate {}",
                std::any::type_name::<T>()
            ));
        }
        Ok(Self { ptr, free })
    }

    pub(super) fn ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T> Drop for Handle<T> {
    fn drop(&mut self) {
        // SAFETY: `ptr` is owned by this handle and `free` is the matching function.
        unsafe { (self.free)(&mut self.ptr) };
    }
}

/// `AVPacket`.
pub(super) struct Packet(Handle<raw::AVPacket>);

impl Packet {
    fn empty() -> Result<Self, String> {
        // SAFETY: `av_packet_alloc` has no requirements.
        Handle::new(unsafe { raw::av_packet_alloc() }, raw::av_packet_free).map(Self)
    }

    /// Creates a packet with a copy of `data`.
    pub(super) fn new(data: &[u8], pts: i64) -> Result<Self, String> {
        let packet = Self::empty()?;
        let len = c_int::try_from(data.len()).map_err(|e| e.to_string())?;
        // SAFETY: `av_new_packet` allocates `len` bytes, which are initialized before use.
        unsafe {
            check("av_new_packet", raw::av_new_packet(packet.ptr(), len))?;
            ptr::copy_nonoverlapping(data.as_ptr(), (*packet.ptr()).data, data.len());
            (*packet.ptr()).pts = pts;
            (*packet.ptr()).dts = pts;
        }
        Ok(packet)
    }

    pub(super) fn ptr(&self) -> *mut raw::AVPacket {
        self.0.ptr()
    }
}

pub(super) fn new_frame() -> Result<Handle<raw::AVFrame>, String> {
    // SAFETY: `av_frame_alloc` has no requirements.
    Handle::new(unsafe { raw::av_frame_alloc() }, raw::av_frame_free)
}

fn new_context(codec: *const raw::AVCodec) -> Result<Handle<raw::AVCodecContext>, String> {
    // SAFETY: `codec` is a codec that FFmpeg returned, and those are never freed.
    let context = unsafe { raw::avcodec_alloc_context3(codec) };
    Handle::new(context, raw::avcodec_free_context)
}

/// Settings for an [`OracleEncoder`].
#[derive(Debug, Clone, Copy)]
pub struct EncoderOptions<'a> {
    /// FFmpeg encoder name, such as `libx264` or `hevc_vaapi`.
    pub name: &'a str,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Format of the frames to encode. Must be [`PixelFormat::Nv12`] for VA-API.
    pub format: PixelFormat,
    /// Maximum number of frames between keyframes.
    pub gop_size: i32,
    /// Maximum number of consecutive B-frames.
    pub max_b_frames: i32,
    /// Private options of the encoder.
    pub private: &'a [(&'a str, &'a str)],
}

/// FFmpeg video encoder.
pub struct OracleEncoder {
    context: Handle<raw::AVCodecContext>,
    /// Pool of GPU surfaces, for VA-API encoders.
    surfaces: Option<Handle<raw::AVBufferRef>>,
}

impl OracleEncoder {
    /// Opens an encoder. Fails if FFmpeg or the hardware does not support it.
    pub fn new(options: &EncoderOptions<'_>) -> Result<Self, String> {
        silence_logs();
        let name = CString::new(options.name).map_err(|e| e.to_string())?;
        // SAFETY: `name` is a valid C string.
        let codec = unsafe { raw::avcodec_find_encoder_by_name(name.as_ptr()) };
        if codec.is_null() {
            return Err(format!("FFmpeg has no encoder {}", options.name));
        }
        let context = new_context(codec)?;
        let surfaces = options
            .name
            .ends_with("_vaapi")
            .then(|| {
                let size = (options.width, options.height);
                vaapi_surfaces(options.format, size, 20)
            })
            .transpose()?;
        // SAFETY: `context` is valid and not opened yet, so its fields may be changed. The option
        // dictionary is freed after opening.
        unsafe {
            let c = &mut *context.ptr();
            c.width = options.width as c_int;
            c.height = options.height as c_int;
            c.time_base = raw::AVRational {
                num: 1,
                den: 1_000_000,
            };
            c.framerate = raw::AVRational { num: 60, den: 1 };
            c.pix_fmt = to_av_pixel_format(options.format);
            c.gop_size = options.gop_size;
            c.max_b_frames = options.max_b_frames;
            c.bit_rate = 2_000_000;
            c.color_range = raw::AVColorRange_AVCOL_RANGE_MPEG;
            c.colorspace = raw::AVColorSpace_AVCOL_SPC_BT709;
            if let Some(surfaces) = &surfaces {
                c.pix_fmt = raw::AVPixelFormat_AV_PIX_FMT_VAAPI;
                c.hw_frames_ctx = raw::av_buffer_ref(surfaces.ptr());
            }

            let mut dictionary = ptr::null_mut();
            for (key, value) in options.private {
                let key = CString::new(*key).map_err(|e| e.to_string())?;
                let value = CString::new(*value).map_err(|e| e.to_string())?;
                raw::av_dict_set(&mut dictionary, key.as_ptr(), value.as_ptr(), 0);
            }
            let result = raw::avcodec_open2(context.ptr(), codec, &mut dictionary);
            // Options that the encoder doesn't know are left in the dictionary.
            let all_used = dictionary.is_null();
            raw::av_dict_free(&mut dictionary);
            check("avcodec_open2", result)?;
            if !all_used {
                return Err(format!("{} does not know all options", options.name));
            }
        }
        Ok(Self { context, surfaces })
    }

    /// Encodes one frame, as an IDR frame if `force_keyframe` is set, and returns the packets that
    /// are ready in decoding order.
    pub fn encode(
        &mut self,
        frame: &CpuFrameRef<'_>,
        pts_us: u64,
        force_keyframe: bool,
    ) -> Result<Vec<EncodedPacket>, String> {
        let mut input = to_av_frame(frame)?;
        if let Some(surfaces) = &self.surfaces {
            input = upload(surfaces, &input)?;
        }
        // SAFETY: the frame is valid.
        unsafe {
            let f = &mut *input.ptr();
            f.pts = pts_us as i64;
            f.color_range = raw::AVColorRange_AVCOL_RANGE_MPEG;
            f.colorspace = raw::AVColorSpace_AVCOL_SPC_BT709;
            if force_keyframe {
                f.pict_type = raw::AVPictureType_AV_PICTURE_TYPE_I;
            }
        }
        self.send(input.ptr())
    }

    /// Returns the packets that the encoder still holds back. No frames can be encoded after this.
    pub fn flush(&mut self) -> Result<Vec<EncodedPacket>, String> {
        self.send(ptr::null())
    }

    /// Encodes all `frames` at 60 frames per second and returns all packets in decoding order.
    pub fn encode_all(&mut self, frames: &[CpuFrame]) -> Result<Vec<EncodedPacket>, String> {
        let mut packets = Vec::new();
        for (i, frame) in frames.iter().enumerate() {
            packets.extend(self.encode(&frame.as_ref(), i as u64 * 16_667, false)?);
        }
        packets.extend(self.flush()?);
        Ok(packets)
    }

    /// Sends a frame, or null to flush, and returns all available packets.
    fn send(&mut self, frame: *const raw::AVFrame) -> Result<Vec<EncodedPacket>, String> {
        let mut packets = Vec::new();
        // SAFETY: `frame` is null or a valid frame in the format of the opened encoder. The data of
        // a received packet is valid for `size` bytes until the packet is reused.
        unsafe {
            check(
                "avcodec_send_frame",
                raw::avcodec_send_frame(self.context.ptr(), frame),
            )?;
            let packet = Packet::empty()?;
            loop {
                let result = raw::avcodec_receive_packet(self.context.ptr(), packet.ptr());
                if is_again(result) {
                    return Ok(packets);
                }
                check("avcodec_receive_packet", result)?;
                let p = &*packet.ptr();
                packets.push(EncodedPacket {
                    data: std::slice::from_raw_parts(p.data, p.size as usize).to_vec(),
                    pts_us: p.pts as u64,
                    is_keyframe: p.flags as u32 & raw::AV_PKT_FLAG_KEY != 0,
                });
            }
        }
    }
}

/// Single-threaded FFmpeg software decoder.
pub struct OracleDecoder {
    context: Handle<raw::AVCodecContext>,
}

impl OracleDecoder {
    /// Opens a decoder. It logs H.264 reference pictures, which
    /// [`capture_log`](super::capture_log) can observe.
    pub fn new(codec: Codec) -> Result<Self, String> {
        silence_logs();
        // SAFETY: the context is configured before it is opened, and all pointers are checked.
        unsafe {
            // FFmpeg's own AV1 decoder only works with hardware.
            let decoder = if codec == Codec::Av1 {
                raw::avcodec_find_decoder_by_name(c"libdav1d".as_ptr())
            } else {
                raw::avcodec_find_decoder(av_codec_id(codec))
            };
            if decoder.is_null() {
                return Err(format!("FFmpeg has no decoder for {codec:?}"));
            }
            let context = new_context(decoder)?;
            (*context.ptr()).thread_count = 1;
            (*context.ptr()).debug = raw::FF_DEBUG_MMCO as c_int;
            if codec == Codec::H264 {
                // Otherwise, FFmpeg guesses the delay of streams that don't contain it, such as
                // those of NVENC, and drops pictures if the guess was too low.
                (*context.ptr()).strict_std_compliance = raw::FF_COMPLIANCE_STRICT as c_int;
            }
            check(
                "avcodec_open2",
                raw::avcodec_open2(context.ptr(), decoder, ptr::null_mut()),
            )?;
            Ok(Self { context })
        }
    }

    /// Decodes one packet and returns the frames that are ready in output order.
    pub fn decode(&mut self, data: &[u8], pts_us: u64) -> Result<Vec<DecodedFrame>, String> {
        self.send(Packet::new(data, pts_us as i64)?.ptr())
    }

    /// Returns the frames that the decoder still holds back. Nothing can be decoded after this.
    pub fn flush(&mut self) -> Result<Vec<DecodedFrame>, String> {
        self.send(ptr::null())
    }

    /// Decodes all `packets` and returns all frames in output order.
    pub fn decode_all(&mut self, packets: &[EncodedPacket]) -> Result<Vec<DecodedFrame>, String> {
        let mut frames = Vec::new();
        for packet in packets {
            frames.extend(self.decode(&packet.data, packet.pts_us)?);
        }
        frames.extend(self.flush()?);
        Ok(frames)
    }

    /// Sends a packet, or null to flush, and returns all available frames.
    fn send(&mut self, packet: *const raw::AVPacket) -> Result<Vec<DecodedFrame>, String> {
        let mut frames = Vec::new();
        // SAFETY: `packet` is null or a valid packet. A received frame has the planes of its format
        // with rows of at least the visible width.
        unsafe {
            check(
                "avcodec_send_packet",
                raw::avcodec_send_packet(self.context.ptr(), packet),
            )?;
            let frame = new_frame()?;
            loop {
                let result = raw::avcodec_receive_frame(self.context.ptr(), frame.ptr());
                if is_again(result) {
                    return Ok(frames);
                }
                check("avcodec_receive_frame", result)?;
                frames.push(copy_frame(&*frame.ptr())?);
            }
        }
    }
}

/// Creates a pool of VA-API pictures in GPU memory.
pub(super) fn vaapi_surfaces(
    format: PixelFormat,
    size: (u32, u32),
    count: c_int,
) -> Result<Handle<raw::AVBufferRef>, String> {
    hardware_frames(
        raw::AVHWDeviceType_AV_HWDEVICE_TYPE_VAAPI,
        raw::AVPixelFormat_AV_PIX_FMT_VAAPI,
        format,
        size,
        count,
        |_| {},
    )
}

/// Creates a pool of pictures in GPU memory on a new device. `configure` can change settings that
/// depend on the type of the device.
pub(super) fn hardware_frames(
    device_type: raw::AVHWDeviceType,
    hardware_format: raw::AVPixelFormat,
    format: PixelFormat,
    (width, height): (u32, u32),
    count: c_int,
    configure: impl FnOnce(&mut raw::AVHWFramesContext),
) -> Result<Handle<raw::AVBufferRef>, String> {
    let device = open_device(device_type, None)?;
    frames_on_device(
        &device,
        hardware_format,
        format,
        (width, height),
        count,
        configure,
    )
}

/// Opens a GPU, which is the default one without a name.
pub(super) fn open_device(
    device_type: raw::AVHWDeviceType,
    name: Option<&CStr>,
) -> Result<Handle<raw::AVBufferRef>, String> {
    let name = name.map_or(ptr::null(), CStr::as_ptr);
    let mut device = ptr::null_mut();
    // SAFETY: the name is null or a C string, and the device is written to a local variable.
    let result =
        unsafe { raw::av_hwdevice_ctx_create(&mut device, device_type, name, ptr::null_mut(), 0) };
    check("av_hwdevice_ctx_create", result)?;
    Handle::new(device, raw::av_buffer_unref)
}

/// Like [`hardware_frames`], but for a device that is already open.
pub(super) fn frames_on_device(
    device: &Handle<raw::AVBufferRef>,
    hardware_format: raw::AVPixelFormat,
    format: PixelFormat,
    (width, height): (u32, u32),
    count: c_int,
    configure: impl FnOnce(&mut raw::AVHWFramesContext),
) -> Result<Handle<raw::AVBufferRef>, String> {
    // SAFETY: the frame context is created and initialized as `libavutil/hwcontext.h` requires. It
    // keeps its own device reference.
    unsafe {
        let surfaces = Handle::new(
            raw::av_hwframe_ctx_alloc(device.ptr()),
            raw::av_buffer_unref,
        )?;
        let frames = &mut *(*surfaces.ptr()).data.cast::<raw::AVHWFramesContext>();
        frames.format = hardware_format;
        frames.sw_format = to_av_pixel_format(format);
        frames.width = width as c_int;
        frames.height = height as c_int;
        frames.initial_pool_size = count;
        configure(frames);
        check(
            "av_hwframe_ctx_init",
            raw::av_hwframe_ctx_init(surfaces.ptr()),
        )?;
        Ok(surfaces)
    }
}

/// Copies a frame.
pub(super) fn to_av_frame(frame: &CpuFrameRef<'_>) -> Result<Handle<raw::AVFrame>, String> {
    let copy = new_frame()?;
    let (layouts, count) = frame
        .format()
        .plane_layouts(frame.width(), frame.height())
        .map_err(|e| e.to_string())?;
    // SAFETY: `copy` is allocated with the size and format of `frame`, whose planes were validated
    // for them, so all rows are in bounds of both.
    unsafe {
        let f = &mut *copy.ptr();
        f.width = frame.width() as c_int;
        f.height = frame.height() as c_int;
        f.format = to_av_pixel_format(frame.format());
        check("av_frame_get_buffer", raw::av_frame_get_buffer(f, 0))?;
        for (p, layout) in layouts[..count].iter().enumerate() {
            for y in 0..layout.height {
                let row = &frame.plane(p)[y * frame.stride(p)..][..layout.width_bytes];
                let target = f.data[p].add(y * f.linesize[p] as usize);
                ptr::copy_nonoverlapping(row.as_ptr(), target, row.len());
            }
        }
    }
    Ok(copy)
}

/// Copies a frame to GPU memory.
pub(super) fn upload(
    surfaces: &Handle<raw::AVBufferRef>,
    frame: &Handle<raw::AVFrame>,
) -> Result<Handle<raw::AVFrame>, String> {
    let surface = new_frame()?;
    // SAFETY: the pool and the frame are valid, and `surface` is empty.
    unsafe {
        check(
            "av_hwframe_get_buffer",
            raw::av_hwframe_get_buffer(surfaces.ptr(), surface.ptr(), 0),
        )?;
        check(
            "av_hwframe_transfer_data",
            raw::av_hwframe_transfer_data(surface.ptr(), frame.ptr(), 0),
        )?;
    }
    Ok(surface)
}

/// Copies a decoded frame.
///
/// # Safety
///
/// `f` must be a valid frame in CPU memory.
pub(super) unsafe fn copy_frame(f: &raw::AVFrame) -> Result<DecodedFrame, String> {
    let format = match f.format {
        raw::AVPixelFormat_AV_PIX_FMT_YUV420P => PixelFormat::Yuv420p,
        raw::AVPixelFormat_AV_PIX_FMT_YUV444P => PixelFormat::Yuv444p,
        raw::AVPixelFormat_AV_PIX_FMT_NV12 => PixelFormat::Nv12,
        other => return Err(format!("unexpected pixel format {other}")),
    };
    let (width, height) = (f.width as u32, f.height as u32);
    let mut frame = CpuFrame::new(width, height, format).map_err(|e| e.to_string())?;
    let (layouts, count) = format
        .plane_layouts(width, height)
        .map_err(|e| e.to_string())?;
    for (p, layout) in layouts[..count].iter().enumerate() {
        let stride = frame.stride(p);
        for y in 0..layout.height {
            let row = &mut frame.plane_mut(p)[y * stride..][..layout.width_bytes];
            // SAFETY: the caller guarantees that `f` is valid, so each plane has `layout.height`
            // rows of at least `width_bytes` bytes.
            unsafe {
                let source = f.data[p].offset(y as isize * f.linesize[p] as isize);
                ptr::copy_nonoverlapping(source, row.as_mut_ptr(), row.len());
            }
        }
    }
    Ok(DecodedFrame {
        frame,
        pts_us: f.pts as u64,
    })
}

/// Returns the picture order count that FFmpeg's H.264 or HEVC parser finds for each packet.
pub fn picture_numbers(codec: Codec, packets: &[EncodedPacket]) -> Result<Vec<i32>, String> {
    silence_logs();
    let context = new_context(ptr::null())?;
    // SAFETY: the parser is closed before returning, and the input is padded as FFmpeg requires.
    unsafe {
        // The type of the parameter depends on the version of FFmpeg.
        let parser = raw::av_parser_init(av_codec_id(codec) as _);
        if parser.is_null() {
            return Err(format!("FFmpeg has no parser for {codec:?}"));
        }
        // Every packet is a complete picture (`PARSER_FLAG_COMPLETE_FRAMES`).
        (*parser).flags |= 1;
        let mut numbers = Vec::new();
        for packet in packets {
            let mut data = packet.data.clone();
            data.resize(packet.data.len() + INPUT_PADDING, 0);
            let (mut out, mut out_len) = (ptr::null_mut(), 0);
            raw::av_parser_parse2(
                parser,
                context.ptr(),
                &mut out,
                &mut out_len,
                data.as_ptr(),
                packet.data.len() as c_int,
                packet.pts_us as i64,
                packet.pts_us as i64,
                0,
            );
            numbers.push((*parser).output_picture_number);
        }
        raw::av_parser_close(parser);
        Ok(numbers)
    }
}

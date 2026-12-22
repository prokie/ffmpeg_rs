//! Captures FFmpeg's log output, and the syntax elements that FFmpeg and this library read.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Once;

use super::codec::{Handle, Packet, av_codec_id, check, is_again};
use super::raw;
use crate::codec::Codec;

/// One syntax element of a header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxElement {
    /// Name in the codec specification, without subscripts.
    pub name: String,
    /// Position of the first bit in the NAL unit or OBU.
    pub position: usize,
    /// Number of bits.
    pub len: usize,
    /// Value.
    pub value: i64,
}

thread_local! {
    /// Log lines of the current [`capture_log`] call.
    static LOG: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    /// Elements of the current [`record_syntax`] call.
    static ELEMENTS: RefCell<Option<Vec<SyntaxElement>>> = const { RefCell::new(None) };
}

/// Runs `f` and returns the syntax elements that this library's parsers read in it.
pub fn record_syntax<R>(f: impl FnOnce() -> R) -> (R, Vec<SyntaxElement>) {
    ELEMENTS.set(Some(Vec::new()));
    let result = f();
    (result, ELEMENTS.take().unwrap_or_default())
}

pub(crate) fn record_element(name: &'static str, position: usize, len: usize, value: i64) {
    ELEMENTS.with_borrow_mut(|elements| {
        if let Some(elements) = elements {
            elements.push(SyntaxElement {
                name: name.to_owned(),
                position,
                len,
                value,
            });
        }
    });
}

/// Keeps FFmpeg from logging to stderr. Only [`capture_log`] sees its messages from now on.
pub fn silence_logs() {
    /// The type of a `va_list` parameter. On x86_64 Linux, `va_list` is an array, which is passed
    /// as a pointer. Other architectures of Linux need a different type.
    #[cfg(target_os = "linux")]
    type VaList = *mut raw::__va_list_tag;
    /// On Windows, `va_list` is a pointer on all architectures.
    #[cfg(target_os = "windows")]
    type VaList = raw::va_list;

    /// Appends one message to the log of the calling thread.
    ///
    /// # Safety
    ///
    /// Must only be called by `av_log`, with matching `format` and `args`.
    unsafe extern "C" fn log_callback(
        context: *mut c_void,
        level: c_int,
        format: *const c_char,
        args: VaList,
    ) {
        LOG.with_borrow_mut(|log| {
            let Some(log) = log else { return };
            let mut line = [0u8; 2048];
            let mut print_prefix = 0;
            // SAFETY: `av_log` passes a valid context, format string, and argument list, and
            // `line` has the given size. The result is always terminated by a zero byte.
            let text = unsafe {
                raw::av_log_format_line2(
                    context,
                    level,
                    format,
                    args,
                    line.as_mut_ptr().cast(),
                    line.len() as c_int,
                    &mut print_prefix,
                );
                CStr::from_ptr(line.as_ptr().cast())
            };
            log.push(text.to_string_lossy().trim_end().to_owned());
        });
    }

    static LOG_INIT: Once = Once::new();
    LOG_INIT.call_once(|| {
        // SAFETY: `log_callback` has the required signature and is safe to call from any thread.
        unsafe { raw::av_log_set_callback(Some(log_callback)) };
    });
}

/// Runs `f` and returns the messages that FFmpeg logged on this thread in it, at any log level.
pub fn capture_log<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    silence_logs();
    LOG.set(Some(Vec::new()));
    let result = f();
    (result, LOG.take().unwrap_or_default())
}

/// Returns the syntax elements that FFmpeg's `trace_headers` filter finds in each unit (NAL unit or
/// OBU) of `packets`.
pub fn trace_headers(codec: Codec, packets: &[&[u8]]) -> Result<Vec<Vec<SyntaxElement>>, String> {
    let (result, log) = capture_log(|| run_trace_filter(codec, packets));
    result.map_err(|error| {
        let last_lines = &log[log.len().saturating_sub(5)..];
        format!("{error}: {}", last_lines.join("\n"))
    })?;
    let mut units: Vec<Vec<SyntaxElement>> = Vec::new();
    for element in log.iter().filter_map(|line| parse_trace_line(line)) {
        if matches!(&*element.name, "forbidden_zero_bit" | "obu_forbidden_bit") {
            units.push(Vec::new());
        }
        if let Some(unit) = units.last_mut() {
            unit.push(element);
        }
    }
    Ok(units)
}

/// Parses a line like `12  offset_for_ref_frame[3]    00101 = -2`.
fn parse_trace_line(line: &str) -> Option<SyntaxElement> {
    let (left, value) = line.rsplit_once(" = ")?;
    let mut words = left.split_whitespace();
    let position = words.next()?.parse().ok()?;
    // Some names in AV1 have a prefix, for example `delta_q_y_dc.delta_coded`.
    let name = words
        .next()?
        .split('[')
        .next()?
        .rsplit('.')
        .next()?
        .to_owned();
    let bits = words.next().unwrap_or_default();
    Some(SyntaxElement {
        name,
        position,
        len: bits.len(),
        value: value.trim().parse().ok()?,
    })
}

fn run_trace_filter(codec: Codec, packets: &[&[u8]]) -> Result<(), String> {
    // SAFETY: the filter context is created, configured, and freed as `libavcodec/bsf.h` requires,
    // and every pointer is checked before use.
    unsafe {
        let filter = raw::av_bsf_get_by_name(c"trace_headers".as_ptr());
        if filter.is_null() {
            return Err("FFmpeg was built without the trace_headers filter".to_owned());
        }
        let mut bsf = std::ptr::null_mut();
        check("av_bsf_alloc", raw::av_bsf_alloc(filter, &mut bsf))?;
        let bsf = Handle::new(bsf, raw::av_bsf_free)?;
        (*(*bsf.ptr()).par_in).codec_id = av_codec_id(codec);
        check("av_bsf_init", raw::av_bsf_init(bsf.ptr()))?;
        for data in packets {
            let packet = Packet::new(data, 0)?;
            check(
                "av_bsf_send_packet",
                raw::av_bsf_send_packet(bsf.ptr(), packet.ptr()),
            )?;
            loop {
                let result = raw::av_bsf_receive_packet(bsf.ptr(), packet.ptr());
                if is_again(result) {
                    break;
                }
                check("av_bsf_receive_packet", result)?;
                raw::av_packet_unref(packet.ptr());
            }
        }
    }
    Ok(())
}

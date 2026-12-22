//! AV1 decoding with `rav1d`, whose interface is the C API of dav1d.

use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dLogger, Dav1dSettings};
use rav1d::include::dav1d::headers::DAV1D_PIXEL_LAYOUT_I420;
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::{
    Dav1dResult, dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings,
    dav1d_flush, dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

use super::{CodecDecoder, Picture};
use crate::bitstream::av1::{Parser, SequenceHeader, Unit, obus};
use crate::codec::{Codec, DecodedFrame};
use crate::common::{Capability, av1_visible_size, check_av1};
use crate::error::{Error, Result};
use crate::scaler::CpuScaler;

/// The largest pictures of levels 6.0 to 6.3.
pub(super) const DECODER: Capability = Capability {
    codec: Codec::Av1,
    max_width: 8192,
    max_height: 4352,
};

/// More threads hardly help, because every picture has to be complete before the next one.
const MAX_THREADS: usize = 4;

pub(super) struct Decoder {
    /// Finds unsupported streams and missing references before `rav1d` sees them.
    parser: Parser,
    context: Context,
    scaler: CpuScaler,
    /// The last sequence header OBU.
    sequence: Vec<u8>,
    /// Whether `rav1d` knows `sequence`.
    has_sequence: bool,
}

impl Decoder {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            parser: Parser::new(),
            context: Context::new()?,
            scaler: CpuScaler::default(),
            sequence: Vec::new(),
            has_sequence: false,
        })
    }

    /// Checks the headers of a packet, and remembers its sequence header.
    fn parse(&mut self, packet: &[u8]) -> Result<()> {
        let mut is_incomplete = false;
        for obu in obus(packet) {
            let obu = obu?;
            match self.parser.parse(obu)? {
                Unit::Sequence(sequence) => {
                    check_supported(&sequence)?;
                    if !self.has_sequence || self.sequence != obu {
                        self.sequence = obu.to_vec();
                        self.has_sequence = false;
                    }
                }
                Unit::Frame(frame, tiles) => {
                    is_incomplete = match tiles {
                        Some(tiles) => !tiles.is_last,
                        None => frame.header.show_existing_frame.is_none(),
                    };
                }
                Unit::TileGroup(tiles) => is_incomplete = !tiles.is_last,
                Unit::Other(_) => {}
            }
        }
        if is_incomplete {
            // The rest of the frame was lost.
            return Err(Error::Truncated {
                element: "tile_group_obu",
            });
        }
        Ok(())
    }

    fn decode_packet(
        &mut self,
        data: &[u8],
        pts_us: u64,
        output: &mut Vec<DecodedFrame>,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut data = Data::new(data)?;
        loop {
            let is_accepted = data.is_empty() || self.context.send(&mut data)?;
            match self.context.picture()? {
                Some(picture) => output.push(DecodedFrame {
                    frame: picture.to_nv12(&mut self.scaler)?,
                    pts_us,
                }),
                None if data.is_empty() => return Ok(()),
                // It has to do one or the other.
                None if !is_accepted => {
                    return Err(Error::Driver {
                        function: "dav1d_send_data",
                        message: "the decoder accepts no more data",
                    });
                }
                None => {}
            }
        }
    }
}

impl CodecDecoder for Decoder {
    fn decode(&mut self, packet: &[u8], pts_us: u64, output: &mut Vec<DecodedFrame>) -> Result<()> {
        self.parse(packet)?;
        if !self.has_sequence && !self.sequence.is_empty() {
            // Packets may lack it, because it only has to be repeated for new receivers.
            let sequence = std::mem::take(&mut self.sequence);
            let result = self.decode_packet(&sequence, pts_us, output);
            self.sequence = sequence;
            result?;
            self.has_sequence = true;
        }
        self.decode_packet(packet, pts_us, output)
    }

    fn flush(&mut self, _output: &mut Vec<DecodedFrame>) {
        // Nothing is delayed. Later frames must not refer to earlier ones.
        self.parser.forget_references();
        self.context.flush();
        self.has_sequence = false;
    }
}

fn check_supported(sequence: &SequenceHeader) -> Result<()> {
    check_av1(sequence)?;
    let (width, height) = sequence.max_size();
    DECODER.check_size(width, height)
}

/// Converts a result of `rav1d`. Returns `false` if it needs other input or output first.
fn check(function: &'static str, result: Dav1dResult) -> Result<bool> {
    /// The value on Linux and Windows.
    const EAGAIN: c_int = 11;
    match result.0 {
        0 => Ok(true),
        code if code == -EAGAIN => Ok(false),
        _ => Err(Error::Driver {
            function,
            message: "the data is invalid",
        }),
    }
}

/// An open decoder.
struct Context(Option<Dav1dContext>);

// SAFETY: the context is a reference-counted pointer to a `Rav1dContext`, which is `Send` and `Sync`.
unsafe impl Send for Context {}

impl Context {
    fn new() -> Result<Self> {
        let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
        // SAFETY: the function initializes the settings.
        let mut settings = unsafe {
            dav1d_default_settings(NonNull::from(&mut settings).cast());
            settings.assume_init()
        };
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        settings.n_threads = threads.min(MAX_THREADS) as c_int;
        // Output every picture before the next packet.
        settings.max_frame_delay = 1;
        settings.all_layers = 0;
        settings.frame_size_limit = DECODER.max_width * DECODER.max_height;
        // SAFETY: there is no callback that could be called.
        settings.logger = unsafe { Dav1dLogger::new(None, None) };
        let mut context = None;
        // SAFETY: both pointers are valid, and the settings are initialized.
        let result = unsafe {
            dav1d_open(
                Some(NonNull::from(&mut context)),
                Some(NonNull::from(&mut settings)),
            )
        };
        check("dav1d_open", result)?;
        Ok(Self(context))
    }

    /// Passes data to the decoder. Returns `false` if it has to output a picture first.
    fn send(&mut self, data: &mut Data) -> Result<bool> {
        // SAFETY: the context is open, and `data` is valid. The decoder takes ownership of the data
        // that it accepts, and updates `data`.
        let result = unsafe { dav1d_send_data(self.0, Some(NonNull::from(&mut data.0))) };
        check("dav1d_send_data", result)
    }

    /// Returns the next picture, or `None` if the decoder needs more data.
    fn picture(&mut self) -> Result<Option<DecodedPicture>> {
        let mut picture = DecodedPicture(Dav1dPicture::default());
        // SAFETY: the context is open. The function overwrites the picture, which is empty.
        let result = unsafe { dav1d_get_picture(self.0, Some(NonNull::from(&mut picture.0))) };
        Ok(check("dav1d_get_picture", result)?.then_some(picture))
    }

    /// Forgets all pictures and headers.
    fn flush(&mut self) {
        if let Some(context) = self.0 {
            // SAFETY: the context is open.
            unsafe { dav1d_flush(context) };
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the context is open, and is replaced with `None`.
        unsafe { dav1d_close(Some(NonNull::from(&mut self.0))) };
    }
}

/// A packet, or the part of it that was not decoded yet.
struct Data(Dav1dData);

impl Data {
    fn new(packet: &[u8]) -> Result<Self> {
        let mut data = Self(Dav1dData::default());
        // SAFETY: `data` is empty, so nothing is lost when it is overwritten.
        let target = unsafe { dav1d_data_create(Some(NonNull::from(&mut data.0)), packet.len()) };
        if target.is_null() {
            return Err(Error::Driver {
                function: "dav1d_data_create",
                message: "not enough memory",
            });
        }
        // SAFETY: `target` has space for `packet.len()` bytes, and nothing else refers to it yet.
        unsafe { target.copy_from_nonoverlapping(packet.as_ptr(), packet.len()) };
        Ok(data)
    }

    fn is_empty(&self) -> bool {
        self.0.sz == 0
    }
}

impl Drop for Data {
    fn drop(&mut self) {
        // SAFETY: the data is valid, or empty if the decoder took ownership.
        unsafe { dav1d_data_unref(Some(NonNull::from(&mut self.0))) };
    }
}

/// A picture that the decoder may still use as reference.
struct DecodedPicture(Dav1dPicture);

impl DecodedPicture {
    fn to_nv12(&self, scaler: &mut CpuScaler) -> Result<crate::frame::CpuFrame> {
        let picture = &self.0;
        let header = picture.frame_hdr.ok_or(Error::Driver {
            function: "dav1d_get_picture",
            message: "there is no picture",
        })?;
        if picture.p.layout != DAV1D_PIXEL_LAYOUT_I420 || picture.p.bpc != 8 {
            return Err(Error::Unsupported("AV1 formats except 8-bit 4:2:0"));
        }
        // SAFETY: the header belongs to the picture, which keeps it.
        let (render_width, render_height) = unsafe {
            let header = header.as_ptr();
            ((*header).render_width, (*header).render_height)
        };
        let size = (picture.p.w as u32, picture.p.h as u32);
        let planes = picture.data.map(|plane| {
            plane.map_or(std::ptr::null(), |plane| {
                plane.as_ptr().cast::<u8>().cast_const()
            })
        });
        let picture = Picture {
            // Only rows and columns at the end can be removed.
            size: av1_visible_size(size, (render_width as u32, render_height as u32)),
            planes,
            strides: picture.stride.map(isize::unsigned_abs),
        };
        // SAFETY: the planes have the size of the picture, which is not smaller than the visible
        // one. The default allocator uses positive strides. Nothing changes a finished picture.
        unsafe { picture.to_nv12(scaler) }
    }
}

impl Drop for DecodedPicture {
    fn drop(&mut self) {
        // SAFETY: the picture is valid or empty, and is replaced with an empty one.
        unsafe { dav1d_picture_unref(Some(NonNull::from(&mut self.0))) };
    }
}

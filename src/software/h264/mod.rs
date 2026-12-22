//! H.264 encoding and decoding with OpenH264.

mod decoder;
mod encoder;

pub(super) use decoder::Decoder;
pub use encoder::Encoder;

use crate::codec::Codec;
use crate::common::Capability;

/// The largest pictures of level 5.2. OpenH264 has no larger ones.
pub(super) const DECODER: Capability = Capability {
    codec: Codec::H264,
    max_width: 4096,
    max_height: 2304,
};

/// The largest pictures that OpenH264 can encode.
pub(super) const ENCODER: Capability = Capability {
    codec: Codec::H264,
    max_width: 3840,
    max_height: 2160,
};

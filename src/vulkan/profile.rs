//! Descriptions of the video formats that sessions, pictures, and buffers are created for.

use std::ffi::{CStr, c_void};
use std::ptr;

use super::ffi::*;
use crate::codec::Codec;

/// What a queue does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Operation {
    Decode,
    Encode,
}

/// 8-bit 4:2:0 video with the most capable profile of a codec, H.264 High or HEVC Main.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Profile {
    pub(super) operation: Operation,
    pub(super) codec: VideoCodec,
}

/// The codecs that this backend supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VideoCodec {
    H264,
    Hevc,
}

impl VideoCodec {
    pub(super) const ALL: [Self; 2] = [Self::H264, Self::Hevc];

    pub(super) fn new(codec: Codec) -> Option<Self> {
        match codec {
            Codec::H264 => Some(Self::H264),
            Codec::Hevc => Some(Self::Hevc),
            Codec::Av1 => None,
        }
    }
}

impl From<VideoCodec> for Codec {
    fn from(codec: VideoCodec) -> Self {
        match codec {
            VideoCodec::H264 => Self::H264,
            VideoCodec::Hevc => Self::Hevc,
        }
    }
}

impl Profile {
    /// Returns the bit that stands for the codec and the operation.
    pub(super) fn codec_operation(self) -> u32 {
        match (self.operation, self.codec) {
            (Operation::Decode, VideoCodec::H264) => VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            (Operation::Decode, VideoCodec::Hevc) => VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
            (Operation::Encode, VideoCodec::H264) => VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
            (Operation::Encode, VideoCodec::Hevc) => VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
        }
    }

    /// Returns the device extension that the profile needs, in addition to those for its operation.
    pub(super) fn extension(self) -> &'static CStr {
        match (self.operation, self.codec) {
            (Operation::Decode, VideoCodec::H264) => c"VK_KHR_video_decode_h264",
            (Operation::Decode, VideoCodec::Hevc) => c"VK_KHR_video_decode_h265",
            (Operation::Encode, VideoCodec::H264) => c"VK_KHR_video_encode_h264",
            (Operation::Encode, VideoCodec::Hevc) => c"VK_KHR_video_encode_h265",
        }
    }

    /// Returns the name and version of the headers for the codec-specific structures.
    pub(super) fn std_header(self) -> VkExtensionProperties {
        std_header(match (self.operation, self.codec) {
            (Operation::Decode, VideoCodec::H264) => c"VK_STD_vulkan_video_codec_h264_decode",
            (Operation::Decode, VideoCodec::Hevc) => c"VK_STD_vulkan_video_codec_h265_decode",
            (Operation::Encode, VideoCodec::H264) => c"VK_STD_vulkan_video_codec_h264_encode",
            (Operation::Encode, VideoCodec::Hevc) => c"VK_STD_vulkan_video_codec_h265_encode",
        })
    }

    /// Calls `access` with the Vulkan description, whose pointers are valid until this returns.
    ///
    /// Everything that is used together has to be created with equal descriptions.
    pub(super) fn with_info<R>(self, access: impl FnOnce(&VkVideoProfileInfoKHR) -> R) -> R {
        const H264_HIGH: u32 = 100;
        const HEVC_MAIN: u32 = 1;
        let call = |codec_info: *const c_void| {
            access(&VkVideoProfileInfoKHR {
                pNext: codec_info,
                videoCodecOperation: self.codec_operation(),
                chromaSubsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                lumaBitDepth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                chromaBitDepth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                ..Default::default()
            })
        };
        // Encoders must not look at later frames. NVIDIA's driver does not support the mode for ultra
        // low latency on all GPUs.
        let usage = VkVideoEncodeUsageInfoKHR {
            videoUsageHints: VK_VIDEO_ENCODE_USAGE_STREAMING_BIT_KHR,
            tuningMode: VK_VIDEO_ENCODE_TUNING_MODE_LOW_LATENCY_KHR,
            ..Default::default()
        };
        match (self.operation, self.codec) {
            (Operation::Decode, VideoCodec::H264) => call(
                ptr::from_ref(&VkVideoDecodeH264ProfileInfoKHR {
                    stdProfileIdc: H264_HIGH,
                    pictureLayout: VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
                    ..Default::default()
                })
                .cast(),
            ),
            (Operation::Decode, VideoCodec::Hevc) => call(
                ptr::from_ref(&VkVideoDecodeH265ProfileInfoKHR {
                    stdProfileIdc: HEVC_MAIN,
                    ..Default::default()
                })
                .cast(),
            ),
            (Operation::Encode, VideoCodec::H264) => call(
                ptr::from_ref(&VkVideoEncodeH264ProfileInfoKHR {
                    pNext: ptr::from_ref(&usage).cast(),
                    stdProfileIdc: H264_HIGH,
                    ..Default::default()
                })
                .cast(),
            ),
            (Operation::Encode, VideoCodec::Hevc) => call(
                ptr::from_ref(&VkVideoEncodeH265ProfileInfoKHR {
                    pNext: ptr::from_ref(&usage).cast(),
                    stdProfileIdc: HEVC_MAIN,
                    ..Default::default()
                })
                .cast(),
            ),
        }
    }

    /// Like [`with_info`](Self::with_info), for structures that accept a list of descriptions.
    pub(super) fn with_list<R>(self, access: impl FnOnce(&VkVideoProfileListInfoKHR) -> R) -> R {
        self.with_info(|info| {
            access(&VkVideoProfileListInfoKHR {
                profileCount: 1,
                pProfiles: info,
                ..Default::default()
            })
        })
    }
}

/// What a GPU can do with a [`Profile`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    pub(super) min_size: (u32, u32),
    pub(super) max_size: (u32, u32),
    /// The GPU accesses pictures in blocks of this size.
    pub(super) granularity: (u32, u32),
    /// Offsets and sizes of bitstreams in buffers have to be multiples of this.
    pub(super) bitstream_alignment: usize,
    /// How many pictures can be kept, including the current one.
    pub(super) max_slots: u32,
    /// How many pictures the current one can refer to.
    pub(super) max_references: u32,
    /// Zero for decoders.
    pub(super) max_bitrate: u64,
    /// How encoders control the bitrate. Zero for decoders.
    pub(super) rate_control_mode: u32,
    /// How thoroughly encoders search for the best way to encode a picture. Zero for decoders.
    pub(super) quality_level: u32,
}

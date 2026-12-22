//! Selects the lowest level that allows a video, which tells decoders how fast they have to be.

/// Limits of a level, in the units of the codec.
struct Level {
    /// Value of the syntax element.
    code: u8,
    /// Number of samples or macroblocks per second.
    rate: u64,
    /// Number of samples or macroblocks per picture.
    picture_size: u32,
    /// Maximum width and height.
    max_size: (u32, u32),
    /// Maximum bitrates in kbit/s for the main and high tier. The latter is 0 if there is none.
    bitrates: [u32; 2],
}

/// Returns the code of the lowest suitable level or the highest existing one, and whether the high
/// tier is required.
fn select(
    levels: impl Iterator<Item = Level>,
    (width, height): (u32, u32),
    frame_rate: u32,
    bitrate: u32,
) -> (u8, bool) {
    let picture_size = width * height;
    let mut result = (0, false);
    for level in levels {
        let tier = level
            .bitrates
            .iter()
            .position(|&max| u64::from(bitrate) <= u64::from(max) * 1000);
        result = (level.code, level.bitrates[1] > 0);
        let is_suitable = picture_size <= level.picture_size
            && u64::from(picture_size) * u64::from(frame_rate) <= level.rate
            && width <= level.max_size.0
            && height <= level.max_size.1;
        if let (true, Some(tier)) = (is_suitable, tier) {
            return (level.code, tier == 1);
        }
    }
    result
}

/// Returns `level_idc` for an H.264 video with the given size in pixels, number of frames per
/// second, and number of bits per second.
#[must_use]
pub fn h264(profile_idc: u8, (width, height): (u32, u32), frame_rate: u32, bitrate: u32) -> u8 {
    // Table A-1: level_idc, MaxMBPS, MaxFS, MaxBR.
    const LEVELS: [(u8, u32, u32, u32); 19] = [
        (10, 1485, 99, 64),
        (11, 3000, 396, 192),
        (12, 6000, 396, 384),
        (13, 11_880, 396, 768),
        (20, 11_880, 396, 2000),
        (21, 19_800, 792, 4000),
        (22, 20_250, 1620, 4000),
        (30, 40_500, 1620, 10_000),
        (31, 108_000, 3600, 14_000),
        (32, 216_000, 5120, 20_000),
        (40, 245_760, 8192, 20_000),
        (41, 245_760, 8192, 50_000),
        (42, 522_240, 8704, 50_000),
        (50, 589_824, 22_080, 135_000),
        (51, 983_040, 36_864, 240_000),
        (52, 2_073_600, 36_864, 240_000),
        (60, 4_177_920, 139_264, 240_000),
        (61, 8_355_840, 139_264, 480_000),
        (62, 16_711_680, 139_264, 800_000),
    ];
    let levels = LEVELS.iter().map(|&(code, rate, picture_size, bitrate)| {
        let max = (picture_size * 8).isqrt();
        Level {
            code,
            rate: rate.into(),
            picture_size,
            max_size: (max, max),
            bitrates: [
                if profile_idc == 100 {
                    bitrate / 4 * 5
                } else {
                    bitrate
                },
                0,
            ],
        }
    });
    let size = (width.div_ceil(16), height.div_ceil(16));
    select(levels, size, frame_rate, bitrate).0
}

/// Returns `general_level_idc` and `general_tier_flag` for an HEVC video with the given coded size
/// in pixels, number of frames per second, and number of bits per second.
#[must_use]
pub fn hevc(size: (u32, u32), frame_rate: u32, bitrate: u32) -> (u8, bool) {
    // Tables A.8 and A.9: general_level_idc, MaxLumaSr, MaxLumaPs, MaxBR.
    const LEVELS: [(u8, u64, u32, [u32; 2]); 13] = [
        (30, 552_960, 36_864, [128, 0]),
        (60, 3_686_400, 122_880, [1500, 0]),
        (63, 7_372_800, 245_760, [3000, 0]),
        (90, 16_588_800, 552_960, [6000, 0]),
        (93, 33_177_600, 983_040, [10_000, 0]),
        (120, 66_846_720, 2_228_224, [12_000, 30_000]),
        (123, 133_693_440, 2_228_224, [20_000, 50_000]),
        (150, 267_386_880, 8_912_896, [25_000, 100_000]),
        (153, 534_773_760, 8_912_896, [40_000, 160_000]),
        (156, 1_069_547_520, 8_912_896, [60_000, 240_000]),
        (180, 1_069_547_520, 35_651_584, [60_000, 240_000]),
        (183, 2_139_095_040, 35_651_584, [120_000, 480_000]),
        (186, 4_278_190_080, 35_651_584, [240_000, 800_000]),
    ];
    let levels = LEVELS.iter().map(|&(code, rate, picture_size, bitrates)| {
        let max = (picture_size * 8).isqrt();
        Level {
            code,
            rate,
            picture_size,
            max_size: (max, max),
            bitrates,
        }
    });
    select(levels, size, frame_rate, bitrate)
}

/// Returns `seq_level_idx` and `seq_tier` for an AV1 video with the given coded size in pixels,
/// number of frames per second, and number of bits per second.
#[must_use]
pub fn av1(size: (u32, u32), frame_rate: u32, bitrate: u32) -> (u8, bool) {
    // Section A.3: seq_level_idx, MaxDisplayRate, MaxPicSize, MaxHSize, MaxVSize, MainMbps * 1000,
    // and HighMbps * 1000.
    const LEVELS: [[u32; 7]; 14] = [
        [0, 4_423_680, 147_456, 2048, 1152, 1500, 0],
        [1, 8_363_520, 278_784, 2816, 1584, 3000, 0],
        [4, 19_975_680, 665_856, 4352, 2448, 6000, 0],
        [5, 31_950_720, 1_065_024, 5504, 3096, 10_000, 0],
        [8, 70_778_880, 2_359_296, 6144, 3456, 12_000, 30_000],
        [9, 141_557_760, 2_359_296, 6144, 3456, 20_000, 50_000],
        [12, 267_386_880, 8_912_896, 8192, 4352, 30_000, 100_000],
        [13, 534_773_760, 8_912_896, 8192, 4352, 40_000, 160_000],
        [14, 1_069_547_520, 8_912_896, 8192, 4352, 60_000, 240_000],
        [15, 1_069_547_520, 8_912_896, 8192, 4352, 60_000, 240_000],
        [16, 1_069_547_520, 35_651_584, 16_384, 8704, 60_000, 240_000],
        [
            17,
            2_139_095_040,
            35_651_584,
            16_384,
            8704,
            100_000,
            480_000,
        ],
        [
            18,
            4_278_190_080,
            35_651_584,
            16_384,
            8704,
            160_000,
            800_000,
        ],
        [
            19,
            4_278_190_080,
            35_651_584,
            16_384,
            8704,
            160_000,
            800_000,
        ],
    ];
    let levels =
        LEVELS.iter().map(
            |&[code, rate, picture_size, width, height, main, high]| Level {
                code: code as u8,
                rate: rate.into(),
                picture_size,
                max_size: (width, height),
                bitrates: [main, high],
            },
        );
    select(levels, size, frame_rate, bitrate)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: (u32, u32) = (1280, 720);
    const FULL_HD: (u32, u32) = (1920, 1080);
    const ULTRA_HD: (u32, u32) = (3840, 2160);

    #[test]
    fn common_videos_have_the_usual_level() {
        assert_eq!(h264(100, HD, 30, 5_000_000), 31);
        assert_eq!(h264(100, FULL_HD, 30, 8_000_000), 40);
        assert_eq!(h264(100, FULL_HD, 60, 8_000_000), 42);
        assert_eq!(h264(100, ULTRA_HD, 60, 50_000_000), 52);

        assert_eq!(hevc(HD, 30, 5_000_000), (93, false));
        assert_eq!(hevc((1920, 1088), 60, 8_000_000), (123, false));
        assert_eq!(hevc(ULTRA_HD, 60, 30_000_000), (153, false));

        // These are the examples in section A.3.
        assert_eq!(av1((426, 240), 30, 1_000_000), (0, false));
        assert_eq!(av1(HD, 30, 5_000_000), (5, false));
        assert_eq!(av1(FULL_HD, 60, 8_000_000), (9, false));
        assert_eq!(av1(ULTRA_HD, 60, 30_000_000), (13, false));
    }

    #[test]
    fn high_bitrates_need_a_higher_level_or_tier() {
        assert_eq!(h264(100, FULL_HD, 30, 25_000_000), 40);
        assert_eq!(h264(77, FULL_HD, 30, 25_000_000), 41);
        assert_eq!(hevc(FULL_HD, 60, 50_000_000), (123, true));
        assert_eq!(hevc(FULL_HD, 60, 50_000_001), (150, true));
        assert_eq!(hevc(HD, 30, 20_000_000), (120, true));
        assert_eq!(av1(FULL_HD, 60, 21_000_000), (9, true));
    }

    #[test]
    fn unusual_videos_get_the_level_for_their_shape_or_the_highest_one() {
        // Few pixels, but the width is limited to sqrt(MaxFS * 8) macroblocks, which are 256 in
        // level 4 and 263 in level 4.2.
        assert_eq!(h264(100, (256 * 16, 64), 30, 1_000_000), 40);
        assert_eq!(h264(100, (263 * 16, 64), 30, 1_000_000), 42);
        assert_eq!(h264(100, (264 * 16, 64), 30, 1_000_000), 50);
        assert_eq!(h264(100, (8192, 4352), 300, 1_000_000), 62);
        assert_eq!(hevc((8192, 4320), 240, u32::MAX), (186, true));
        assert_eq!(av1((8192, 4320), 240, u32::MAX), (19, true));
    }
}

// Converts pictures to limited-range BT.709 NV12. The results are exactly those of `CpuScaler`.
//
// Builds use the compiled `convert.spv`. Update it with naga-cli 31.0.1:
// naga src/vulkan/convert.wgsl src/vulkan/convert.spv

struct Parameters {
    // Size of the result.
    size: vec2<u32>,
    // Size of the written picture, which repeats the last columns and rows of the result. The width
    // is a multiple of 4.
    padded_size: vec2<u32>,
    // The visible part of the source.
    origin: vec2<u32>,
    source_size: vec2<u32>,
    is_rgb: u32,
    // Whether chroma samples are the average of 2x2 RGB pixels.
    is_averaged: u32,
    // Positions of the filters for luma and chroma columns and rows in `filters`.
    luma_filters: vec2<u32>,
    chroma_filters: vec2<u32>,
    // For each sample of the result, the first source sample, and the number and position of the
    // weights. The weights are 14-bit fixed-point numbers.
    filters: array<u32>,
}

// RGB, or the Y plane.
@group(0) @binding(0) var first_plane: texture_2d<f32>;
// The UV plane. Not used for RGB.
@group(0) @binding(1) var second_plane: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> parameters: Parameters;
// Both planes, without gaps between rows.
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

const Y = vec3<i32>(5983, 20127, 2032);
const U = vec3<i32>(-3298, -11094, 14392);
const V = vec3<i32>(14392, -13072, -1320);

fn load(plane: texture_2d<f32>, position: vec2<u32>) -> vec3<i32> {
    return vec3<i32>(textureLoad(plane, position, 0).rgb * 255.0 + 0.5);
}

// Returns Y, or U and V, at a position in the visible part of the source.
fn source(is_chroma: bool, position: vec2<u32>) -> vec2<i32> {
    if parameters.is_rgb == 0u {
        if is_chroma {
            return load(second_plane, parameters.origin / 2u + position).xy;
        }
        return load(first_plane, parameters.origin + position).xx;
    }
    let rgb = load(first_plane, parameters.origin + position);
    if is_chroma {
        return ((vec2(dot(rgb, U), dot(rgb, V)) + 16384) >> vec2(15u)) + 128;
    }
    return vec2(((dot(rgb, Y) + 16384) >> 15u) + 16);
}

fn filtered(is_chroma: bool, position: vec2<u32>) -> vec2<u32> {
    let tables = select(parameters.luma_filters, parameters.chroma_filters, is_chroma);
    let column = tables.x + 3u * position.x;
    let row = tables.y + 3u * position.y;
    let first = vec2(parameters.filters[column], parameters.filters[row]);
    let count = vec2(parameters.filters[column + 1u], parameters.filters[row + 1u]);
    let weights = vec2(parameters.filters[column + 2u], parameters.filters[row + 2u]);
    var sum = vec2(1 << 19u);
    for (var y = 0u; y < count.y; y++) {
        var line = vec2(128);
        for (var x = 0u; x < count.x; x++) {
            let weight = bitcast<i32>(parameters.filters[weights.x + x]);
            line += source(is_chroma, first + vec2(x, y)) * weight;
        }
        line = clamp(line >> vec2(8u), vec2(0), vec2(16384));
        sum += line * bitcast<i32>(parameters.filters[weights.y + y]);
    }
    return vec2<u32>(clamp(sum >> vec2(20u), vec2(0), vec2(255)));
}

// Returns U and V for 2x2 RGB pixels, of which those at the edges are repeated.
fn averaged(position: vec2<u32>) -> vec2<u32> {
    let first = parameters.origin + 2u * position;
    let last = min(first + 1u, parameters.origin + parameters.source_size - 1u);
    let rgb = load(first_plane, first)
        + load(first_plane, vec2(last.x, first.y))
        + load(first_plane, vec2(first.x, last.y))
        + load(first_plane, last);
    return vec2<u32>(((vec2(dot(rgb, U), dot(rgb, V)) + 65536) >> vec2(17u)) + 128);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let padded_size = parameters.padded_size;
    if id.x >= padded_size.x / 4u || id.y >= padded_size.y / 2u * 3u {
        return;
    }
    var samples = 0u;
    if id.y < padded_size.y {
        for (var i = 0u; i < 4u; i++) {
            let position = min(vec2(4u * id.x + i, id.y), parameters.size - 1u);
            samples |= filtered(false, position).x << (8u * i);
        }
    } else {
        for (var i = 0u; i < 2u; i++) {
            let position = vec2(2u * id.x + i, id.y - padded_size.y);
            let visible = min(position, (parameters.size + 1u) / 2u - 1u);
            var uv: vec2<u32>;
            if parameters.is_averaged != 0u {
                uv = averaged(visible);
            } else {
                uv = filtered(true, visible);
            }
            samples |= (uv.x | uv.y << 8u) << (16u * i);
        }
    }
    result[id.y * (padded_size.x / 4u) + id.x] = samples;
}

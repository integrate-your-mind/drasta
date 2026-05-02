// Drasta GPU port of `Sample::LogPolarTiled` shader.
//
// Mirrors src/render.rs `shade_sample` for the LogPolarTiled arm,
// `Tile::fold` from src/tile.rs, `Nibble::evaluate` from src/nibble.rs,
// and `Linear::to_srgb_u8` from src/color.rs.
//
// CPU is f64; we run f32 here. SSAA is done in linear-light space inside
// the fragment shader, then a single sRGB conversion at write-out.

struct Params {
    // 0
    c_re: f32,
    c_im: f32,
    inv_c_re: f32,
    inv_c_im: f32,
    // 16
    z0_re: f32,
    z0_im: f32,
    log_gamma: f32,
    tiled_n: f32,
    // 32
    tiled_m: f32,
    view_center_re: f32,
    view_center_im: f32,
    view_radius: f32,
    // 48
    width: f32,
    height: f32,
    ssaa: f32,
    _pad0: f32,
    // 64
    background: vec4<f32>,
    ink: vec4<f32>,
    paper: vec4<f32>,
    edge: vec4<f32>,
    // horizontal nibble: 6 fourier (a,b,0,0) + 6 bumps (center,width,amp,0)
    h_fourier: array<vec4<f32>, 6>,
    h_bumps: array<vec4<f32>, 6>,
    v_fourier: array<vec4<f32>, 6>,
    v_bumps: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> params: Params;

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717958;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering NDC [-1, 1]^2 with one extra over.
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: VsOut;
    let xy = p[vid];
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    // uv in [0, 1] — flipped on Y so (0,0) is top-left like the CPU image.
    out.uv = vec2<f32>((xy.x + 1.0) * 0.5, 1.0 - (xy.y + 1.0) * 0.5);
    return out;
}

fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn complex_ln(z: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(log(length(z)), atan2(z.y, z.x));
}

fn nibble_evaluate(fourier: array<vec4<f32>, 6>, bumps: array<vec4<f32>, 6>, t: f32) -> f32 {
    var sum: f32 = 0.0;
    var f = fourier;
    var b = bumps;
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let n = f32(k + 1u);
        let theta = 2.0 * PI * n * t;
        sum = sum + f[k].x * sin(theta);
        sum = sum + f[k].y * (cos(theta) - 1.0);
    }
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let center = b[i].x;
        let width = b[i].y;
        let amp = b[i].z;
        let d = (t - center) / width;
        sum = sum + amp * exp(-d * d) * sin(PI * t);
    }
    return sum;
}

fn h_eval(t: f32) -> f32 {
    return nibble_evaluate(params.h_fourier, params.h_bumps, t);
}

fn v_eval(t: f32) -> f32 {
    return nibble_evaluate(params.v_fourier, params.v_bumps, t);
}

// Tile::fold from src/tile.rs lines 51-77.
// Returns (i_as_f32, j_as_f32, sdf, parity).
fn tile_fold(z: vec2<f32>) -> vec4<f32> {
    var i: i32 = i32(floor(z.x));
    var j: i32 = i32(floor(z.y));
    for (var step: u32 = 0u; step < 8u; step = step + 1u) {
        let ux = z.x - f32(i);
        let vy = z.y - f32(j);
        let h = h_eval(ux);
        let v = v_eval(vy);
        let new_i = i32(floor(z.x - v));
        let new_j = i32(floor(z.y - h));
        if (new_i == i && new_j == j) {
            break;
        }
        i = new_i;
        j = new_j;
    }
    let ux = z.x - f32(i);
    let vy = z.y - f32(j);
    let h = h_eval(ux);
    let v = v_eval(vy);
    let u = ux - v;
    let v_out = vy - h;
    // signed distance: 0.5 - max(|u-0.5|, |v-0.5|)
    let du = abs(u - 0.5);
    let dv = abs(v_out - 0.5);
    let sdf = 0.5 - max(du, dv);
    // parity = ((i mod 2) + (j mod 2)) mod 2 — but use bit AND for correctness across signs.
    let pi = i32(u32(i) & 1u);
    let pj = i32(u32(j) & 1u);
    let parity = f32((pi + pj) & 1);
    return vec4<f32>(f32(i), f32(j), sdf, parity);
}

fn lerp_lin(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a + (b - a) * t;
}

// Pixel coords (px, py) → world Complex.
// Mirror src/render.rs::View::pixel_to_world: y is flipped (center.im - sy*radius).
fn pixel_to_world(px: f32, py: f32) -> vec2<f32> {
    let short = min(params.width, params.height);
    let sx = (px - params.width * 0.5) / (short * 0.5);
    let sy = (py - params.height * 0.5) / (short * 0.5);
    return vec2<f32>(
        params.view_center_re + sx * params.view_radius,
        params.view_center_im - sy * params.view_radius,
    );
}

fn shade_sample_logpolar_tiled(world: vec2<f32>) -> vec3<f32> {
    let bg = params.background.rgb;
    let z0 = vec2<f32>(params.z0_re, params.z0_im);
    let inv_c = vec2<f32>(params.inv_c_re, params.inv_c_im);
    // rel = world / z0  (complex divide via mul by conj over mag^2)
    let mag2 = z0.x * z0.x + z0.y * z0.y;
    if (mag2 == 0.0) {
        return bg;
    }
    let rel = vec2<f32>(
        (world.x * z0.x + world.y * z0.y) / mag2,
        (world.y * z0.x - world.x * z0.y) / mag2,
    );
    let rel_mag2 = rel.x * rel.x + rel.y * rel.y;
    if (rel_mag2 == 0.0 || params.log_gamma <= 0.0 || params.tiled_n <= 0.0 || params.tiled_m <= 0.0) {
        return bg;
    }
    let lr = complex_ln(rel);
    let log_coord = complex_mul(inv_c, lr);
    let source = vec2<f32>(
        log_coord.x * params.tiled_n / params.log_gamma,
        log_coord.y * params.tiled_m / TAU,
    );
    let f = tile_fold(source);
    let parity = f.w;
    let sdf = f.z;
    var base: vec3<f32>;
    if (parity < 0.5) {
        base = params.ink.rgb;
    } else {
        base = params.paper.rgb;
    }
    let edge_falloff = 0.015;
    let t = min(abs(sdf) / edge_falloff, 1.0);
    let edge_amount = (1.0 - t) * (1.0 - t);
    return lerp_lin(base, params.edge.rgb, 0.45 * edge_amount);
}

// Mirror color.rs::linear_to_srgb but produce float in [0,1] (the
// final write to Rgba8Unorm will quantize via floor(v*255+0.5)).
// We emulate the "(v*255 + 0.5) as u8" cast by quantizing here, then
// dividing back to [0,1] for Rgba8Unorm storage.
fn linear_to_srgb_component(x: f32) -> f32 {
    let xc = clamp(x, 0.0, 1.0);
    var v: f32;
    if (xc <= 0.0031308) {
        v = 12.92 * xc;
    } else {
        v = 1.055 * pow(xc, 1.0 / 2.4) - 0.055;
    }
    // Match Rust `(v * 255.0 + 0.5) as u8` (truncating cast).
    let q = floor(v * 255.0 + 0.5);
    return q / 255.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Pixel coords in image space, top-left origin (uv.y already flipped in vs_main).
    let px_base = in.uv.x * params.width;
    let py_base = in.uv.y * params.height;
    // Recover the integer pixel: floor toward 0..width-1.
    let pxi = floor(px_base);
    let pyi = floor(py_base);

    let ssaa = max(params.ssaa, 1.0);
    let step = 1.0 / ssaa;
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var n_samples = 0.0;
    let ssaa_u = u32(ssaa);
    for (var sy: u32 = 0u; sy < ssaa_u; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < ssaa_u; sx = sx + 1u) {
            let px = pxi + (f32(sx) + 0.5) * step;
            let py = pyi + (f32(sy) + 0.5) * step;
            let world = pixel_to_world(px, py);
            acc = acc + shade_sample_logpolar_tiled(world);
            n_samples = n_samples + 1.0;
        }
    }
    let lin = acc / n_samples;
    let r = linear_to_srgb_component(lin.x);
    let g = linear_to_srgb_component(lin.y);
    let b = linear_to_srgb_component(lin.z);
    return vec4<f32>(r, g, b, 1.0);
}

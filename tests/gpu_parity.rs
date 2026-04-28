//! Parity check: GPU LogPolarTiled fragment shader vs CPU `render::render`.
//!
//! Renders the same 256×256 LogPolarTiled view both ways and asserts max
//! per-channel u8 diff ≤ 1. CPU is f64; GPU is f32. Off-by-one is allowed.

use drasta::color::palette;
use drasta::gpu::{HeadlessRenderer, RenderParams};
use drasta::nibble::Nibble;
use drasta::render::{render, Pass, Sample, View};
use drasta::tile::Tile;
use drasta::warp::Warp;
use num_complex::Complex64;

const W: u32 = 256;
const H: u32 = 256;
const SSAA: u32 = 1;

fn build() -> (Pass, RenderParams) {
    let seed: u64 = 7;
    let horizontal = Nibble::creature(seed);
    let vertical = Nibble::creature(seed.wrapping_add(0xA5A5_A5A5));
    let tile = Tile::new(horizontal.clone(), vertical.clone());
    let warp = Warp::print_gallery(256.0, 1);
    let log_gamma = 256.0_f64.ln();
    let pass = Pass {
        view: View {
            width: W,
            height: H,
            center: Complex64::new(0.0, 0.0),
            radius: 1.8,
            ssaa: SSAA,
        },
        warp,
        tile,
        background: palette::VOID,
        ink: palette::INK,
        paper: palette::PAPER,
        edge: palette::OCHRE,
        sample: Sample::LogPolarTiled { log_gamma, n: 12.0, m: 8.0 },
    };
    let params = RenderParams::from_pieces(
        (warp.c.re, warp.c.im),
        (warp.inv_c.re, warp.inv_c.im),
        (warp.z0.re, warp.z0.im),
        log_gamma,
        12.0,
        8.0,
        (0.0, 0.0),
        1.8,
        W,
        H,
        SSAA,
        [palette::VOID.r as f32, palette::VOID.g as f32, palette::VOID.b as f32],
        [palette::INK.r as f32, palette::INK.g as f32, palette::INK.b as f32],
        [palette::PAPER.r as f32, palette::PAPER.g as f32, palette::PAPER.b as f32],
        [palette::OCHRE.r as f32, palette::OCHRE.g as f32, palette::OCHRE.b as f32],
        &horizontal,
        &vertical,
    );
    (pass, params)
}

#[test]
fn gpu_logpolar_tiled_matches_cpu_within_1_lsb() {
    let (pass, params) = build();
    let cpu_rgb = render(&pass);

    let renderer = match HeadlessRenderer::new() {
        Some(r) => r,
        None => {
            eprintln!("gpu_parity: no compatible wgpu adapter — skipping");
            return;
        }
    };
    let gpu_rgba = renderer.render(W, H, &params);

    assert_eq!(cpu_rgb.len(), (W * H * 3) as usize);
    assert_eq!(gpu_rgba.len(), (W * H * 4) as usize);

    let mut max_diff: i32 = 0;
    let mut total_diff: u64 = 0;
    let mut over_one_count: u32 = 0;
    let mut sample_offender: Option<(u32, u32, [u8; 3], [u8; 3])> = None;

    for y in 0..H {
        for x in 0..W {
            let cpu_off = ((y * W + x) * 3) as usize;
            let gpu_off = ((y * W + x) * 4) as usize;
            let cpu = [cpu_rgb[cpu_off], cpu_rgb[cpu_off + 1], cpu_rgb[cpu_off + 2]];
            let gpu = [gpu_rgba[gpu_off], gpu_rgba[gpu_off + 1], gpu_rgba[gpu_off + 2]];
            for c in 0..3 {
                let d = (cpu[c] as i32 - gpu[c] as i32).abs();
                total_diff += d as u64;
                if d > max_diff {
                    max_diff = d;
                }
                if d > 1 {
                    over_one_count += 1;
                    if sample_offender.is_none() {
                        sample_offender = Some((x, y, cpu, gpu));
                    }
                }
            }
        }
    }
    let pixels = (W * H) as f64;
    eprintln!(
        "gpu_parity: max_diff={} avg_diff={:.4} pixels_over_1={}",
        max_diff,
        total_diff as f64 / (pixels * 3.0),
        over_one_count
    );
    if let Some((x, y, cpu, gpu)) = sample_offender {
        eprintln!("  first offender at ({},{}): cpu={:?} gpu={:?}", x, y, cpu, gpu);
    }

    assert!(
        max_diff <= 1,
        "expected max per-channel u8 diff ≤ 1, got {} (pixels with diff > 1: {})",
        max_diff,
        over_one_count
    );
}

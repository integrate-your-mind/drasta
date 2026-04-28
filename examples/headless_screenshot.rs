//! Renders the GPU LogPolarTiled panel headlessly into
//! `drasta-viewer-frame.png` — same path the live viewer's `S` key
//! produces. Exists so this image is reproducible without a display.

use drasta::color::palette;
use drasta::gpu::{HeadlessRenderer, RenderParams};
use drasta::nibble::Nibble;
use drasta::warp::Warp;

fn main() {
    let w: u32 = 1280;
    let h: u32 = 720;
    let seed: u64 = 7;
    let horizontal = Nibble::creature(seed);
    let vertical = Nibble::creature(seed.wrapping_add(0xA5A5_A5A5));
    let warp = Warp::print_gallery(256.0, 1);
    let log_gamma = 256.0_f64.ln();
    let params = RenderParams::from_pieces(
        (warp.c.re, warp.c.im),
        (warp.inv_c.re, warp.inv_c.im),
        (warp.z0.re, warp.z0.im),
        log_gamma,
        12.0,
        8.0,
        (0.0, 0.0),
        1.8,
        w,
        h,
        3,
        [palette::VOID.r as f32, palette::VOID.g as f32, palette::VOID.b as f32],
        [palette::INK.r as f32, palette::INK.g as f32, palette::INK.b as f32],
        [palette::PAPER.r as f32, palette::PAPER.g as f32, palette::PAPER.b as f32],
        [palette::OCHRE.r as f32, palette::OCHRE.g as f32, palette::OCHRE.b as f32],
        &horizontal,
        &vertical,
    );
    let r = HeadlessRenderer::new().expect("adapter");
    let rgba = r.render(w, h, &params);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for chunk in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&chunk[..3]);
    }
    image::save_buffer("drasta-viewer-frame.png", &rgb, w, h, image::ExtendedColorType::Rgb8)
        .unwrap();
    println!("wrote drasta-viewer-frame.png ({}x{})", w, h);
}

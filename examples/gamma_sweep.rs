//! Renders 90 PNG frames sweeping γ logarithmically from 4 → 256 so
//! ffmpeg can stitch them into a smooth Droste zoom video.
//!
//! Logarithmic γ-spacing matters: the self-similarity is
//! `f(γ·z) = γ^c · f(z)`, so equal multiplicative steps in γ
//! correspond to equal amounts of "falling further into the spiral",
//! which is what the eye expects for a constant-rate zoom.
//!
//! Everything except γ is held constant — same seed, same nibble
//! shapes, same view, same (n, m) tiling — so consecutive frames
//! differ only in the conformal warp's scale factor.
//!
//! Run with:
//!     cargo run --release --example gamma_sweep
//! then stitch via:
//!     ffmpeg -y -framerate 30 -i /tmp/drasta-frames/frame-%03d.png \
//!         -c:v libx264 -pix_fmt yuv420p -crf 18 drasta-zoom.mp4

use drasta::color::palette;
use drasta::nibble::Nibble;
use drasta::render::{render, Pass, Sample, View};
use drasta::tile::Tile;
use drasta::warp::Warp;
use num_complex::Complex64;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let frames: u32 = 90;
    let width: u32 = 720;
    let height: u32 = 720;
    let ssaa: u32 = 2;
    let seed: u64 = 7;
    let winding: i32 = 1;
    let gamma_start: f64 = 4.0;
    let gamma_end: f64 = 256.0;

    // Build the tile ONCE so frame-to-frame nibble shapes are identical.
    // The whole point of this sweep is that γ is the only thing moving;
    // accidentally re-seeding here would jitter the creature outlines
    // every frame and the result would look like noise.
    let horizontal = Nibble::creature(seed);
    let vertical = Nibble::creature(seed.wrapping_add(0xA5A5_A5A5));
    let tile = Tile::new(horizontal, vertical);

    let out_dir = PathBuf::from("/tmp/drasta-frames");
    std::fs::create_dir_all(&out_dir)?;

    eprintln!(
        "drasta gamma_sweep: {} frames {}x{} ssaa={} γ ∈ [{}, {}] (log) → {}",
        frames,
        width,
        height,
        ssaa,
        gamma_start,
        gamma_end,
        out_dir.display(),
    );

    let total_start = std::time::Instant::now();
    for i in 0..frames {
        let t = i as f64 / (frames - 1) as f64;
        let gamma = gamma_start * (gamma_end / gamma_start).powf(t);
        let warp = Warp::print_gallery(gamma, winding);
        let pass = Pass {
            view: View {
                width,
                height,
                center: Complex64::new(0.0, 0.0),
                radius: 1.8,
                ssaa,
            },
            warp,
            tile: tile.clone(),
            background: palette::VOID,
            ink: palette::INK,
            paper: palette::PAPER,
            edge: palette::OCHRE,
            sample: Sample::LogPolarTiled {
                log_gamma: gamma.ln(),
                n: 12.0,
                m: 8.0,
            },
        };

        let frame_start = std::time::Instant::now();
        let buf = render(&pass);
        let path = out_dir.join(format!("frame-{:03}.png", i));
        image::save_buffer(&path, &buf, width, height, image::ExtendedColorType::Rgb8)?;
        eprintln!(
            "  frame {:03}/{:03}  γ={:7.3}  {:.2?}",
            i,
            frames - 1,
            gamma,
            frame_start.elapsed(),
        );
    }
    eprintln!("done in {:.2?}", total_start.elapsed());
    Ok(())
}

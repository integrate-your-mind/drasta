//! Drasta CLI — ships an Escher Print Gallery PNG.
//!
//! For v0 the default output is a side-by-side:
//!     straight p1 tessellation  |  z^c-warped spiral (Escher)
//! rendered from the same tile, with the transcript-exact `c`.

use anyhow::bail;
use clap::{Parser, Subcommand};
use drasta::color::palette;
use drasta::nibble::Nibble;
use drasta::render::{render, side_by_side, Pass, Sample, View};
use drasta::tile::Tile;
use drasta::warp::Warp;
use num_complex::Complex64;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "drasta",
    version,
    about = "Procedural MC Escher prints via z^c conformal warps."
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Render the two-panel Print Gallery comparison PNG.
    Diptych {
        /// Width per panel in pixels.
        #[arg(long, default_value_t = 1600)]
        width: u32,
        /// Height in pixels.
        #[arg(long, default_value_t = 1600)]
        height: u32,
        /// Subpixel samples per axis (ssaa × ssaa per pixel).
        #[arg(long, default_value_t = 3)]
        ssaa: u32,
        /// Droste scale factor γ. Escher used 256.
        #[arg(long, default_value_t = 256.0, allow_negative_numbers = true)]
        gamma: f64,
        /// Winding integer — turns per scale step.
        #[arg(long, default_value_t = 1)]
        winding: i32,
        /// Nibble-shape RNG seed.
        #[arg(long, default_value_t = 7)]
        seed: u64,
        /// Output path.
        #[arg(long, default_value = "drasta.png")]
        out: PathBuf,
    },
    /// Render just the warped panel at higher resolution.
    Spiral {
        #[arg(long, default_value_t = 3200)]
        width: u32,
        #[arg(long, default_value_t = 3200)]
        height: u32,
        #[arg(long, default_value_t = 4)]
        ssaa: u32,
        #[arg(long, default_value_t = 256.0, allow_negative_numbers = true)]
        gamma: f64,
        #[arg(long, default_value_t = 1)]
        winding: i32,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value = "drasta-spiral.png")]
        out: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Diptych { width, height, ssaa, gamma, winding, seed, out } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            let tile = make_tile(seed);
            let warp = Warp::print_gallery(gamma, winding);
            let experiment_sample = experiment_warped_sample(gamma);

            let straight_pass = Pass {
                view: View {
                    width,
                    height,
                    center: Complex64::new(2.0, 2.0),
                    radius: 3.5,
                    ssaa,
                },
                warp,
                tile: tile.clone(),
                background: palette::PAPER,
                ink: palette::INK,
                paper: palette::PAPER,
                edge: palette::OCHRE,
                sample: Sample::Straight,
            };

            let warped_pass = Pass {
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
                sample: experiment_sample,
            };

            eprintln!(
                "drasta: rendering diptych {}x{} ssaa={} γ={} k={} …",
                width, height, ssaa, gamma, winding
            );
            eprintln!("  c = {:.4} + {:.4}i", warp.c.re, warp.c.im);

            let t = std::time::Instant::now();
            let left = render(&straight_pass);
            let right = render(&warped_pass);
            let stitched = side_by_side(&left, &right, width, height, 16);
            let full_w = width * 2 + 16;
            eprintln!("  render: {:.2?}", t.elapsed());

            image::save_buffer(
                &out,
                &stitched,
                full_w,
                height,
                image::ExtendedColorType::Rgb8,
            )?;
            eprintln!("  wrote {}", out.display());
        }
        Cmd::Spiral { width, height, ssaa, gamma, winding, seed, out } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            let tile = make_tile(seed);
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
                tile,
                background: palette::VOID,
                ink: palette::INK,
                paper: palette::PAPER,
                edge: palette::OCHRE,
                sample: Sample::InverseSquare,
            };
            eprintln!(
                "drasta: rendering spiral {}x{} ssaa={} γ={} k={} …",
                width, height, ssaa, gamma, winding
            );
            eprintln!("  c = {:.4} + {:.4}i", warp.c.re, warp.c.im);
            let t = std::time::Instant::now();
            let buf = render(&pass);
            eprintln!("  render: {:.2?}", t.elapsed());
            image::save_buffer(&out, &buf, width, height, image::ExtendedColorType::Rgb8)?;
            eprintln!("  wrote {}", out.display());
        }
    }
    Ok(())
}

fn validate_render_args(
    width: u32,
    height: u32,
    ssaa: u32,
    gamma: f64,
    winding: i32,
) -> anyhow::Result<()> {
    if width == 0 {
        bail!("width must be > 0");
    }
    if height == 0 {
        bail!("height must be > 0");
    }
    if ssaa == 0 {
        bail!("ssaa must be > 0");
    }
    if !(gamma > 0.0) {
        bail!("gamma must be positive (got {gamma})");
    }
    if gamma == 1.0 && winding == 0 {
        bail!("singular parameters: gamma=1 with winding=0 gives a NaN warp");
    }

    // TODO: Mirror this validation in Warp::print_gallery or a fallible constructor
    // so non-CLI callers get the same defensive guardrails.
    Ok(())
}

fn experiment_warped_sample(gamma: f64) -> Sample {
    match std::env::var("DRASTA_TILED").ok().as_deref() {
        None | Some("") | Some("0") => Sample::InverseSquare,
        Some(spec) => {
            let (n, m) = match spec.split_once(',') {
                Some((a, b)) => (a.parse::<f64>().unwrap_or(1.0), b.parse::<f64>().unwrap_or(1.0)),
                None => {
                    let v = spec.parse::<f64>().unwrap_or(1.0);
                    (v, v)
                }
            };
            Sample::LogPolarTiled { log_gamma: gamma.ln(), n, m }
        }
    }
}

fn make_tile(seed: u64) -> Tile {
    let h = Nibble::creature(seed);
    let v = Nibble::creature(seed.wrapping_add(0xA5A5_A5A5));
    Tile::new(h, v)
}

#[cfg(test)]
mod tests {
    use super::validate_render_args;

    #[test]
    fn accepts_default_render_args() {
        assert!(validate_render_args(1600, 1600, 3, 256.0, 1).is_ok());
    }

    #[test]
    fn rejects_zero_width() {
        let err = validate_render_args(0, 1600, 3, 256.0, 1).unwrap_err();
        assert_eq!(err.to_string(), "width must be > 0");
    }

    #[test]
    fn rejects_non_positive_gamma() {
        let err = validate_render_args(1600, 1600, 3, -1.0, 1).unwrap_err();
        assert_eq!(err.to_string(), "gamma must be positive (got -1)");
    }

    #[test]
    fn rejects_singular_gamma_and_winding() {
        let err = validate_render_args(1600, 1600, 3, 1.0, 0).unwrap_err();
        assert_eq!(
            err.to_string(),
            "singular parameters: gamma=1 with winding=0 gives a NaN warp"
        );
    }
}

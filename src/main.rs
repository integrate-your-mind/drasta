//! Drasta CLI — ships an Escher Print Gallery PNG.
//!
//! For v0 the default output is a side-by-side:
//!     straight p1 tessellation  |  z^c-warped spiral (Escher)
//! rendered from the same tile, with the transcript-exact `c`.

use anyhow::bail;
use clap::{Parser, Subcommand, ValueEnum};
use drasta::color::palette;
use drasta::nibble::Nibble;
use drasta::render::{render, side_by_side, FractalKind, Pass, Sample, View};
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
        /// LogPolarTiled radial subdivisions per γ-period.
        #[arg(long, default_value_t = 12.0)]
        tiled_n: f64,
        /// LogPolarTiled angular subdivisions per 2π revolution.
        #[arg(long, default_value_t = 8.0)]
        tiled_m: f64,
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
        /// LogPolarTiled radial subdivisions per γ-period.
        #[arg(long, default_value_t = 12.0)]
        tiled_n: f64,
        /// LogPolarTiled angular subdivisions per 2π revolution.
        #[arg(long, default_value_t = 8.0)]
        tiled_m: f64,
        #[arg(long, default_value = "drasta-spiral.png")]
        out: PathBuf,
    },
    /// Open a live wgpu viewer for the warped panel.
    Viewer {
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
    },
    /// Render a Droste-warped escape-time fractal panel.
    Fractal {
        /// Which iterated map to evaluate.
        #[arg(long, value_enum, default_value_t = FractalCli::Mandelbrot)]
        kind: FractalCli,
        /// Image width.
        #[arg(long, default_value_t = 1600)]
        width: u32,
        /// Image height.
        #[arg(long, default_value_t = 1600)]
        height: u32,
        /// Subpixel samples per axis (ssaa²).
        #[arg(long, default_value_t = 2)]
        ssaa: u32,
        /// Droste scale γ for the warp.
        #[arg(long, default_value_t = 256.0, allow_negative_numbers = true)]
        gamma: f64,
        /// Winding integer.
        #[arg(long, default_value_t = 1)]
        winding: i32,
        /// Iteration cap.
        #[arg(long, default_value_t = 256)]
        max_iter: u32,
        /// Bailout magnitude (must be ≥ 2.0 for stable smoothing).
        #[arg(long, default_value_t = 4.0)]
        escape_radius: f64,
        /// Skip the warp — render the fractal in straight world space
        /// for a side-by-side comparison.
        #[arg(long, default_value_t = false)]
        flat: bool,
        /// Fold the warped source coord modulo the Droste lattice
        /// `(log γ, 2π)` before iterating — produces a literally
        /// Droste-periodic fractal field, recursively self-similar at
        /// every γ-zoom step. Without it, the warp just conformally
        /// distorts a single Mandelbrot.
        #[arg(long, default_value_t = false)]
        tile: bool,
        /// World-space half-extent. Default 1.8 to match the spiral
        /// panel; raise for flat Mandelbrot.
        #[arg(long, default_value_t = 1.8)]
        radius: f64,
        /// Real part of the world-space view centre.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_re: f64,
        /// Imaginary part of the world-space view centre.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_im: f64,
        /// Julia seed real part (only used when `--kind julia`).
        #[arg(long, default_value_t = -0.7, allow_negative_numbers = true)]
        julia_re: f64,
        /// Julia seed imaginary part.
        #[arg(long, default_value_t = 0.27015, allow_negative_numbers = true)]
        julia_im: f64,
        /// Output path.
        #[arg(long, default_value = "fractal.png")]
        out: PathBuf,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum FractalCli {
    Mandelbrot,
    Julia,
    Newton,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Diptych { width, height, ssaa, gamma, winding, seed, tiled_n, tiled_m, out } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            validate_tiled_args(tiled_n, tiled_m)?;
            let tile = make_tile(seed);
            let warp = Warp::print_gallery(gamma, winding);
            let warped_sample = Sample::LogPolarTiled {
                log_gamma: gamma.ln(),
                n: tiled_n,
                m: tiled_m,
            };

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
                sample: warped_sample,
            };

            eprintln!(
                "drasta: rendering diptych {}x{} ssaa={} γ={} k={} tiled=({},{}) …",
                width, height, ssaa, gamma, winding, tiled_n, tiled_m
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
        Cmd::Spiral { width, height, ssaa, gamma, winding, seed, tiled_n, tiled_m, out } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            validate_tiled_args(tiled_n, tiled_m)?;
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
                sample: Sample::LogPolarTiled {
                    log_gamma: gamma.ln(),
                    n: tiled_n,
                    m: tiled_m,
                },
            };
            eprintln!(
                "drasta: rendering spiral {}x{} ssaa={} γ={} k={} tiled=({},{}) …",
                width, height, ssaa, gamma, winding, tiled_n, tiled_m
            );
            eprintln!("  c = {:.4} + {:.4}i", warp.c.re, warp.c.im);
            let t = std::time::Instant::now();
            let buf = render(&pass);
            eprintln!("  render: {:.2?}", t.elapsed());
            image::save_buffer(&out, &buf, width, height, image::ExtendedColorType::Rgb8)?;
            eprintln!("  wrote {}", out.display());
        }
        Cmd::Viewer { width, height } => {
            if width == 0 || height == 0 {
                bail!("viewer width/height must be > 0");
            }
            drasta::viewer::run(width, height)?;
        }
        Cmd::Fractal {
            kind,
            width,
            height,
            ssaa,
            gamma,
            winding,
            max_iter,
            escape_radius,
            flat,
            tile,
            radius,
            center_re,
            center_im,
            julia_re,
            julia_im,
            out,
        } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            if max_iter == 0 {
                bail!("max-iter must be > 0");
            }
            if !(escape_radius >= 2.0) {
                bail!("escape-radius must be ≥ 2.0 for stable smoothing (got {escape_radius})");
            }
            if !(radius > 0.0) {
                bail!("radius must be positive (got {radius})");
            }

            let fractal = match kind {
                FractalCli::Mandelbrot => FractalKind::Mandelbrot,
                FractalCli::Julia => FractalKind::Julia(Complex64::new(julia_re, julia_im)),
                FractalCli::Newton => FractalKind::Newton,
            };
            let warp = Warp::print_gallery(gamma, winding);
            // Tile is unused on the fractal arm but Pass requires one.
            let dummy_tile = make_tile(7);
            let pass = Pass {
                view: View {
                    width,
                    height,
                    center: Complex64::new(center_re, center_im),
                    radius,
                    ssaa,
                },
                warp,
                tile: dummy_tile,
                background: palette::VOID,
                ink: palette::INK,
                paper: palette::PAPER,
                edge: palette::OCHRE,
                sample: Sample::FractalEscape {
                    kind: fractal,
                    max_iter,
                    escape_radius,
                    warped: !flat,
                    tile_period: if tile {
                        Some((gamma.ln(), std::f64::consts::TAU))
                    } else {
                        None
                    },
                },
            };
            eprintln!(
                "drasta: rendering fractal {:?} {}x{} ssaa={} γ={} k={} max_iter={} R={} {}{} …",
                kind,
                width,
                height,
                ssaa,
                gamma,
                winding,
                max_iter,
                escape_radius,
                if flat { "flat" } else { "warped" },
                if tile { " tiled" } else { "" }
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

fn validate_tiled_args(tiled_n: f64, tiled_m: f64) -> anyhow::Result<()> {
    if !(tiled_n > 0.0) {
        bail!("tiled-n must be positive (got {tiled_n})");
    }
    if !(tiled_m > 0.0) {
        bail!("tiled-m must be positive (got {tiled_m})");
    }
    Ok(())
}

fn make_tile(seed: u64) -> Tile {
    let h = Nibble::creature(seed);
    let v = Nibble::creature(seed.wrapping_add(0xA5A5_A5A5));
    Tile::new(h, v)
}

#[cfg(test)]
mod tests {
    use super::{validate_render_args, validate_tiled_args};

    #[test]
    fn accepts_default_render_args() {
        assert!(validate_render_args(1600, 1600, 3, 256.0, 1).is_ok());
    }

    #[test]
    fn accepts_default_tiled_args() {
        assert!(validate_tiled_args(12.0, 8.0).is_ok());
    }

    #[test]
    fn rejects_zero_tiled_n() {
        let err = validate_tiled_args(0.0, 8.0).unwrap_err();
        assert_eq!(err.to_string(), "tiled-n must be positive (got 0)");
    }

    #[test]
    fn rejects_negative_tiled_m() {
        let err = validate_tiled_args(12.0, -1.0).unwrap_err();
        assert_eq!(err.to_string(), "tiled-m must be positive (got -1)");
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

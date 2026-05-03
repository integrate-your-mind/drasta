//! Drasta CLI — ships an Escher Print Gallery PNG.
//!
//! For v0 the default output is a side-by-side:
//!     straight p1 tessellation  |  z^c-warped spiral (Escher)
//! rendered from the same tile, with the transcript-exact `c`.

use anyhow::bail;
use clap::{Parser, Subcommand, ValueEnum};
use drasta::color::Palette;
use drasta::nibble::{Nibble, Role};
use drasta::render::{render, side_by_side, Pass, Sample, View};
use drasta::tile::Tile;
use drasta::warp::Warp;
use num_complex::Complex64;
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum PaletteName {
    /// v0 cream/ink/ochre/void — the canonical default.
    Current,
    /// Bumped-contrast variant of `current` — bone paper, inkier ink.
    Escher,
    /// Warm browns on cream — etched-print sepia.
    Sepia,
    /// Deep blue-black ink on warm ivory — Escher 1956 litho register.
    Litho,
    /// Modernist duotone — deep teal ink on icy paper, hot magenta edge.
    DuotoneCyan,
}

impl PaletteName {
    fn resolve(self) -> Palette {
        match self {
            PaletteName::Current => Palette::current(),
            PaletteName::Escher => Palette::escher(),
            PaletteName::Sepia => Palette::sepia(),
            PaletteName::Litho => Palette::litho(),
            PaletteName::DuotoneCyan => Palette::duotone_cyan(),
        }
    }
}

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
        /// Palette preset.
        #[arg(long, value_enum, default_value_t = PaletteName::Current)]
        palette: PaletteName,
        /// Real part of the warped panel's view centre. Defaults to 0.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_re: f64,
        /// Imag part of the warped panel's view centre. Defaults to 0.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_im: f64,
        /// Half-extent of the warped panel along its short axis. Defaults to 1.8.
        #[arg(long, default_value_t = 1.8)]
        radius: f64,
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
        /// Palette preset.
        #[arg(long, value_enum, default_value_t = PaletteName::Current)]
        palette: PaletteName,
        /// Real part of the view centre. Defaults to 0.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_re: f64,
        /// Imag part of the view centre. Defaults to 0.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        center_im: f64,
        /// Half-extent along the short axis. Defaults to 1.8.
        #[arg(long, default_value_t = 1.8)]
        radius: f64,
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
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Diptych {
            width,
            height,
            ssaa,
            gamma,
            winding,
            seed,
            tiled_n,
            tiled_m,
            palette,
            center_re,
            center_im,
            radius,
            out,
        } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            validate_tiled_args(tiled_n, tiled_m)?;
            validate_view_args(radius)?;
            let pal = palette.resolve();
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
                background: pal.paper,
                ink: pal.ink,
                paper: pal.paper,
                edge: pal.edge,
                sample: Sample::Straight,
            };

            let warped_pass = Pass {
                view: View {
                    width,
                    height,
                    center: Complex64::new(center_re, center_im),
                    radius,
                    ssaa,
                },
                warp,
                tile: tile.clone(),
                background: pal.background,
                ink: pal.ink,
                paper: pal.paper,
                edge: pal.edge,
                sample: warped_sample,
            };

            eprintln!(
                "drasta: rendering diptych {}x{} ssaa={} γ={} k={} tiled=({},{}) palette={:?} centre=({:.3},{:.3}) r={} …",
                width, height, ssaa, gamma, winding, tiled_n, tiled_m, palette, center_re, center_im, radius
            );
            eprintln!("  c = {:.4} + {:.4}i", warp.c.re, warp.c.im);

            let t = std::time::Instant::now();
            let left = render(&straight_pass);
            let right = render(&warped_pass);
            let stitched = side_by_side(&left, &right, width, height, 16, pal.paper);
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
        Cmd::Spiral {
            width,
            height,
            ssaa,
            gamma,
            winding,
            seed,
            tiled_n,
            tiled_m,
            palette,
            center_re,
            center_im,
            radius,
            out,
        } => {
            validate_render_args(width, height, ssaa, gamma, winding)?;
            validate_tiled_args(tiled_n, tiled_m)?;
            validate_view_args(radius)?;
            let pal = palette.resolve();
            let tile = make_tile(seed);
            let warp = Warp::print_gallery(gamma, winding);
            let pass = Pass {
                view: View {
                    width,
                    height,
                    center: Complex64::new(center_re, center_im),
                    radius,
                    ssaa,
                },
                warp,
                tile,
                background: pal.background,
                ink: pal.ink,
                paper: pal.paper,
                edge: pal.edge,
                sample: Sample::LogPolarTiled {
                    log_gamma: gamma.ln(),
                    n: tiled_n,
                    m: tiled_m,
                },
            };
            eprintln!(
                "drasta: rendering spiral {}x{} ssaa={} γ={} k={} tiled=({},{}) palette={:?} centre=({:.3},{:.3}) r={} …",
                width, height, ssaa, gamma, winding, tiled_n, tiled_m, palette, center_re, center_im, radius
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

fn validate_view_args(radius: f64) -> anyhow::Result<()> {
    if !(radius > 0.0) {
        bail!("radius must be positive (got {radius})");
    }
    Ok(())
}

fn make_tile(seed: u64) -> Tile {
    // Top/bottom edges carry the spine (head + tail along x);
    // left/right edges carry the limbs (front/hind pairs along y).
    // Different roles break the 4-fold radial symmetry that comes
    // from using the same template on both axes — without this the
    // tile reads as a starburst rather than a creature.
    let h = Nibble::creature_with_role(seed, Role::Spine);
    let v = Nibble::creature_with_role(seed.wrapping_add(0xA5A5_A5A5), Role::Limbs);
    Tile::new(h, v)
}

#[cfg(test)]
mod tests {
    use super::{validate_render_args, validate_tiled_args, validate_view_args};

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

    #[test]
    fn accepts_default_view_radius() {
        assert!(validate_view_args(1.8).is_ok());
    }

    #[test]
    fn rejects_non_positive_radius() {
        let err = validate_view_args(0.0).unwrap_err();
        assert_eq!(err.to_string(), "radius must be positive (got 0)");
    }
}

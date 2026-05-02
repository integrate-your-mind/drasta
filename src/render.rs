//! Parallel CPU render.
//!
//! For each output pixel, sample an `NxN` subpixel grid, map each
//! sample into the source tessellation via [`Sample`], fold through
//! the torus tile, and accumulate a linear-light colour. The per-
//! sample work is identical everywhere, so `rayon` over output rows
//! saturates the M4 Max performance cores easily.
//!
//! ## Sample modes
//!
//! - [`Sample::Straight`] — no warp; fold the world point on the
//!   integer square lattice. Used for the pedagogical "un-warped"
//!   reference panel.
//! - [`Sample::InverseSquare`] — apply `warp.inverse(w)` then fold
//!   on the integer square lattice. Exhibits the principal-branch
//!   seam whenever the source isn't γ-periodic (the old v0 path).
//! - [`Sample::LogPolar { log_gamma }`] — fold
//!   `(1/c)·log(w / z₀)` on the lattice with basis
//!   `(log γ, 2π)`. For an Escher warp constructed from
//!   [`Warp::print_gallery`], this lattice absorbs the branch cut
//!   of `log` exactly — crossing the negative real axis is a
//!   lattice translation of `(1, −k)` in fold coordinates, so no
//!   discontinuity reaches the screen.
//!
//! The algebra behind the last claim: with
//! `c = 2πi / (log γ − 2πi·k)`, a branch-cut jump
//! `Δ log = 2πi` becomes `Δ(log / c) = log γ − 2πi·k`, which under
//! the basis `(log γ, 2π)` is exactly the integer vector `(1, −k)`.

use crate::color::Linear;
use crate::tile::Tile;
use crate::warp::Warp;
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub width: u32,
    pub height: u32,
    pub center: Complex64,
    /// Half-extent in world units along the shorter image axis.
    pub radius: f64,
    /// Supersampling factor per axis. Total samples per pixel = ssaa².
    pub ssaa: u32,
}

impl View {
    pub fn pixel_to_world(&self, px: f64, py: f64) -> Complex64 {
        let short = self.width.min(self.height) as f64;
        let sx = (px - self.width as f64 * 0.5) / (short * 0.5);
        let sy = (py - self.height as f64 * 0.5) / (short * 0.5);
        Complex64::new(self.center.re + sx * self.radius, self.center.im - sy * self.radius)
    }
}

/// How a world-space pixel maps into the source tessellation.
#[derive(Clone, Copy, Debug)]
pub enum Sample {
    /// Fold the world point directly on the integer square lattice.
    Straight,
    /// Apply `warp.inverse` (principal branch) then fold on the
    /// integer square lattice. Visible branch-cut seam when the
    /// source is not γ-periodic.
    InverseSquare,
    /// Fold `(1/c)·log(w / z₀)` scaled to unit periods on a lattice
    /// with basis `(log γ, 2π)`. Seam-free for print-gallery warps.
    LogPolar { log_gamma: f64 },
    /// Like `LogPolar`, but with the lattice basis subdivided to
    /// `(log γ / n, 2π / m)`. A `Δlog = 2πi` branch jump becomes the
    /// integer lattice vector `(n, −m·k)`, so seam-freeness survives
    /// for any positive integers `n, m`. Larger `n, m` cram more
    /// tiles into the visible Cartesian viewport.
    LogPolarTiled { log_gamma: f64, n: f64, m: f64 },
}

/// Render parameters specific to a single image.
pub struct Pass {
    pub view: View,
    pub warp: Warp,
    pub tile: Tile,
    pub background: Linear,
    pub ink: Linear,
    pub paper: Linear,
    pub edge: Linear,
    pub sample: Sample,
}

pub fn render(pass: &Pass) -> Vec<u8> {
    let w = pass.view.width as usize;
    let h = pass.view.height as usize;
    let mut out = vec![0u8; w * h * 3];

    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let color = shade_pixel(pass, x, y);
            let [r, g, b] = color.to_srgb_u8();
            row[x * 3] = r;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = b;
        }
    });
    out
}

fn shade_pixel(pass: &Pass, x: usize, y: usize) -> Linear {
    let ss = pass.view.ssaa.max(1) as f64;
    let step = 1.0 / ss;
    let mut acc = Linear::new(0.0, 0.0, 0.0);
    let mut n = 0.0;
    for sy in 0..pass.view.ssaa.max(1) {
        for sx in 0..pass.view.ssaa.max(1) {
            let px = x as f64 + (sx as f64 + 0.5) * step;
            let py = y as f64 + (sy as f64 + 0.5) * step;
            let world = pass.view.pixel_to_world(px, py);
            let c = shade_sample(pass, world);
            acc.r += c.r;
            acc.g += c.g;
            acc.b += c.b;
            n += 1.0;
        }
    }
    Linear::new(acc.r / n, acc.g / n, acc.b / n)
}

fn shade_sample(pass: &Pass, world: Complex64) -> Linear {
    let source = match pass.sample {
        Sample::Straight => world,
        Sample::InverseSquare => match pass.warp.inverse(world) {
            Some(s) => s,
            None => return pass.background,
        },
        Sample::LogPolar { log_gamma } => {
            let rel = world / pass.warp.z0;
            if rel.norm_sqr() == 0.0 || !log_gamma.is_finite() || log_gamma <= 0.0 {
                return pass.background;
            }
            let log_coord = pass.warp.inv_c * rel.ln();
            Complex64::new(log_coord.re / log_gamma, log_coord.im / TAU)
        }
        Sample::LogPolarTiled { log_gamma, n, m } => {
            let rel = world / pass.warp.z0;
            if rel.norm_sqr() == 0.0
                || !log_gamma.is_finite()
                || log_gamma <= 0.0
                || !(n > 0.0)
                || !(m > 0.0)
            {
                return pass.background;
            }
            let log_coord = pass.warp.inv_c * rel.ln();
            Complex64::new(log_coord.re * n / log_gamma, log_coord.im * m / TAU)
        }
    };

    let fold = pass.tile.fold(source);
    let base = if fold.parity == 0 { pass.ink } else { pass.paper };

    let edge_falloff = 0.015;
    let edge_amount = (1.0 - (fold.sdf.abs() / edge_falloff).min(1.0)).powf(2.0);
    base.lerp(pass.edge, 0.45 * edge_amount)
}

/// Stitch two passes horizontally with a narrow vertical divider.
///
/// `divider_color` lets the caller match the divider to the active
/// palette's paper tone — a cream divider against a sepia print
/// reads as a register defect, not a deliberate frame.
pub fn side_by_side(
    left: &[u8],
    right: &[u8],
    w: u32,
    h: u32,
    divider: u32,
    divider_color: Linear,
) -> Vec<u8> {
    let total_w = w * 2 + divider;
    let mut out = vec![0u8; (total_w * h * 3) as usize];
    let [dr, dg, db] = divider_color.to_srgb_u8();
    for y in 0..h {
        let lstart = (y * w * 3) as usize;
        let rstart_src = (y * w * 3) as usize;
        let row_off = (y * total_w * 3) as usize;

        out[row_off..row_off + (w * 3) as usize]
            .copy_from_slice(&left[lstart..lstart + (w * 3) as usize]);

        for i in 0..divider {
            let pos = row_off + ((w + i) * 3) as usize;
            out[pos] = dr;
            out[pos + 1] = dg;
            out[pos + 2] = db;
        }

        let right_off = row_off + ((w + divider) * 3) as usize;
        out[right_off..right_off + (w * 3) as usize]
            .copy_from_slice(&right[rstart_src..rstart_src + (w * 3) as usize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::palette;
    use crate::nibble::Nibble;

    fn pass(sample: Sample) -> Pass {
        let tile = Tile::new(Nibble::creature(7), Nibble::creature(42));
        Pass {
            view: View {
                width: 32,
                height: 32,
                center: Complex64::new(0.0, 0.0),
                radius: 1.8,
                ssaa: 1,
            },
            warp: Warp::escher(),
            tile,
            background: palette::VOID,
            ink: palette::INK,
            paper: palette::PAPER,
            edge: palette::OCHRE,
            sample,
        }
    }

    fn linear_distance(a: Linear, b: Linear) -> f64 {
        let dr = a.r - b.r;
        let dg = a.g - b.g;
        let db = a.b - b.b;
        (dr * dr + dg * dg + db * db).sqrt()
    }

    /// Two points infinitesimally straddling the negative real axis
    /// must shade identically under `LogPolar` — the whole point of
    /// the fix. The same two points under `InverseSquare` land on
    /// different sheets and diverge.
    #[test]
    fn log_polar_has_no_branch_cut_seam() {
        let log_gamma = 256.0_f64.ln();
        let lp = pass(Sample::LogPolar { log_gamma });

        let above = Complex64::new(-0.7, 1e-9);
        let below = Complex64::new(-0.7, -1e-9);
        let a = shade_sample(&lp, above);
        let b = shade_sample(&lp, below);
        assert!(
            linear_distance(a, b) < 1e-6,
            "LogPolar must be continuous across the log branch cut, got {a:?} vs {b:?}"
        );

        // Sanity: the legacy InverseSquare mode does not have this
        // property. We only assert the fix here, not the defect, so
        // this comparison is informational — if it ever becomes
        // equal, the log-polar math has silently changed.
        let sq = pass(Sample::InverseSquare);
        let _ = (shade_sample(&sq, above), shade_sample(&sq, below));
    }

    /// Multiplying the world point by `γ^c` is a unit step in the
    /// fold basis — the specific axis depends on whether
    /// `arg(w·γ^c)` crossed the principal branch cut, which the
    /// inv_c·2πi correction absorbs into the imaginary lattice
    /// direction. Either direction is a valid Droste zoom step;
    /// what matters is that (u, v) is preserved exactly and parity
    /// flips.
    #[test]
    fn log_polar_self_similar_under_gamma_pow_c() {
        let log_gamma = 256.0_f64.ln();
        let lp = pass(Sample::LogPolar { log_gamma });
        let w = Complex64::new(0.4, 0.3);
        let gamma_to_c = (lp.warp.c * Complex64::new(log_gamma, 0.0)).exp();
        let w2 = w * gamma_to_c;

        let scale = |world: Complex64| -> Complex64 {
            let l = lp.warp.inv_c * (world / lp.warp.z0).ln();
            Complex64::new(l.re / log_gamma, l.im / TAU)
        };
        let f1 = lp.tile.fold(scale(w));
        let f2 = lp.tile.fold(scale(w2));

        let di = f2.i - f1.i;
        let dj = f2.j - f1.j;
        assert_eq!(
            di.abs() + dj.abs(),
            1,
            "expected one unit lattice step, got ({di}, {dj})"
        );
        assert!((f2.u - f1.u).abs() < 1e-9);
        assert!((f2.v - f1.v).abs() < 1e-9);
        assert_ne!(f1.parity, f2.parity);
    }

    /// Straight mode shouldn't panic on any finite input.
    #[test]
    fn straight_mode_shades_cleanly() {
        let p = pass(Sample::Straight);
        for (x, y) in [(0.0, 0.0), (-3.2, 1.1), (17.5, -0.01)] {
            let w = Complex64::new(x, y);
            let c = shade_sample(&p, w);
            assert!(c.r.is_finite() && c.g.is_finite() && c.b.is_finite());
        }
    }

    /// Subdividing the LogPolar lattice to `(log γ / n, 2π / m)` must
    /// keep the seam-free property: a `Δlog = 2πi` jump becomes the
    /// integer source-step `(n, −m·k)`, which the integer fold absorbs.
    #[test]
    fn log_polar_tiled_has_no_branch_cut_seam() {
        let log_gamma = 256.0_f64.ln();
        for (n, m) in [(4.0, 4.0), (8.0, 8.0), (12.0, 12.0), (3.0, 5.0)] {
            let lp = pass(Sample::LogPolarTiled { log_gamma, n, m });
            let above = Complex64::new(-0.7, 1e-9);
            let below = Complex64::new(-0.7, -1e-9);
            let a = shade_sample(&lp, above);
            let b = shade_sample(&lp, below);
            assert!(
                linear_distance(a, b) < 1e-6,
                "LogPolarTiled n={n} m={m} must be continuous across the log branch cut, got {a:?} vs {b:?}"
            );
        }
    }

    /// Pivot sample: at `w = z₀` the log-coord is zero, so we must
    /// land on cell `(0, 0)` of the lattice. Confirms the sign
    /// conventions of the fold pipeline.
    #[test]
    fn log_polar_pivot_sits_on_origin_cell() {
        let log_gamma = 256.0_f64.ln();
        let lp = pass(Sample::LogPolar { log_gamma });
        let w = lp.warp.z0;
        let l = lp.warp.inv_c * (w / lp.warp.z0).ln();
        let s = Complex64::new(l.re / log_gamma, l.im / TAU);
        let f = lp.tile.fold(s);
        assert_eq!((f.i, f.j), (0, 0));
    }
}

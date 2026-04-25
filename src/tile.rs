//! The `p1` wallpaper tessellation — the torus `ℂ/ℤ[i]` with
//! nibble-deformed tile boundaries.
//!
//! A point `z ∈ ℂ` belongs to the tile of lattice cell `(i, j)` iff
//!
//! ```text
//! j + h(x − i) < y < j + 1 + h(x − i)
//! i + v(y − j) < x < i + 1 + v(y − j)
//! ```
//!
//! where `h`, `v` are the horizontal and vertical nibble functions
//! (periodic, zero at endpoints). Because the same nibble deforms
//! both partners of each edge pair, every point of the plane
//! belongs to exactly one tile — the tessellation partitions ℂ.
//!
//! Classification is done by fixed-point iteration. For typical
//! nibble amplitudes (`|h|, |v| < 0.4`) the map is a contraction
//! and converges in 2–4 steps; we cap at 8 for safety.

use crate::nibble::Nibble;
use num_complex::Complex64;

#[derive(Clone)]
pub struct Tile {
    pub horizontal: Nibble,
    pub vertical: Nibble,
}

/// Result of folding a plane point into its tile.
///
/// `i`, `j` are the lattice cell indices; `(u, v)` are the
/// intrinsic coordinates inside the fundamental domain `[0, 1)²`.
/// `parity` is `(i + j) mod 2` for the two-colour figure-ground
/// rendering. `sdf` is the signed distance from the point to the
/// tile's boundary (positive inside, roughly unit-scaled).
#[derive(Clone, Copy, Debug)]
pub struct Fold {
    pub i: i64,
    pub j: i64,
    pub u: f64,
    pub v: f64,
    pub parity: u8,
    pub sdf: f64,
}

impl Tile {
    pub fn new(horizontal: Nibble, vertical: Nibble) -> Self {
        Self { horizontal, vertical }
    }

    pub fn fold(&self, z: Complex64) -> Fold {
        let (mut i, mut j) = (z.re.floor() as i64, z.im.floor() as i64);
        for _ in 0..8 {
            let ux = z.re - i as f64;
            let vy = z.im - j as f64;
            let h = self.horizontal.evaluate(ux);
            let v = self.vertical.evaluate(vy);
            let new_i = (z.re - v).floor() as i64;
            let new_j = (z.im - h).floor() as i64;
            if new_i == i && new_j == j {
                break;
            }
            i = new_i;
            j = new_j;
        }
        let ux = z.re - i as f64;
        let vy = z.im - j as f64;
        let h = self.horizontal.evaluate(ux);
        let v = self.vertical.evaluate(vy);

        let u = ux - v;
        let v_out = vy - h;
        let sdf = signed_distance(u, v_out);
        let parity = ((i.rem_euclid(2) + j.rem_euclid(2)) % 2) as u8;

        Fold { i, j, u, v: v_out, parity, sdf }
    }
}

/// Approximate signed distance to the boundary of the unit cell
/// in intrinsic `(u, v)` coordinates. Positive inside, 0 on the
/// edge, negative outside. For the nibble-deformed tile this is a
/// first-order approximation; adequate for supersampled AA at the
/// pixel scale.
fn signed_distance(u: f64, v: f64) -> f64 {
    let du = (u - 0.5).abs();
    let dv = (v - 0.5).abs();
    0.5 - du.max(dv)
}

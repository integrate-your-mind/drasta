//! Conformal warps — the core of Escher's trick.
//!
//! A Droste image in the plane is doubly periodic after a `log`
//! pullback: horizontally by `log(γ)` (one Droste zoom) and
//! vertically by `2πi` (one full revolution). In that log-space,
//! multiplying by a complex constant `c` rotates and scales the
//! lattice. Choose `c` so that the *diagonal* lattice vector
//! `log(γ) − 2πi` maps onto a pure vertical `2πi`. Then applying
//! `exp` afterward turns that now-vertical line segment into a
//! closed loop — the Escher spiral.
//!
//! Derivation of `c` (3b1b video 21:41, paraphrased):
//!     c · (log γ − 2πi) = 2πi
//!     c = 2πi / (log γ − 2πi)
//! For γ = 256 this gives `c ≈ −0.5622 + 0.4963i`.
//!
//! The full map is
//!     f(z) = z₀ · (z / z₀)^c  =  exp(c · (log z − log z₀) + log z₀)
//! where `z₀` is the pivot — the world position where the "big
//! creature" is anchored. Default `z₀ = 1`, reducing the map to
//! the clean `z^c`.
//!
//! For rendering we invert: given an output pixel `w` on the
//! Escher-warped plane, we need the straight-space source
//!     z = z₀ · (w / z₀)^(1/c)
//! then fold that into the periodic tessellation.

use num_complex::Complex64;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Warp {
    /// Forward multiplier in log-space (what the transcript calls `c`).
    pub c: Complex64,
    /// Reciprocal for inverse-sampling.
    pub inv_c: Complex64,
    /// Pivot point — stays fixed under the map.
    pub z0: Complex64,
}

impl Warp {
    /// The exact de Smit–Lenstra / 3b1b construction for a Droste
    /// image with scale factor `gamma` and winding integer `k` (one
    /// full revolution per one scale step for `k = 1`).
    pub fn print_gallery(gamma: f64, k: i32) -> Self {
        let log_gamma = gamma.ln();
        let diag = Complex64::new(log_gamma, -2.0 * PI * k as f64);
        let c = Complex64::new(0.0, 2.0 * PI) / diag;
        Self::from_c(c, Complex64::new(1.0, 0.0))
    }

    /// The conventional Escher parameters: γ = 256, one twist.
    pub fn escher() -> Self {
        Self::print_gallery(256.0, 1)
    }

    pub fn identity() -> Self {
        Self::from_c(Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0))
    }

    pub fn from_c(c: Complex64, z0: Complex64) -> Self {
        Self { c, inv_c: 1.0 / c, z0 }
    }

    /// `f(z) = z₀·(z/z₀)^c` — straight plane → Escher-twisted plane.
    pub fn forward(&self, z: Complex64) -> Option<Complex64> {
        let rel = z / self.z0;
        if rel.norm_sqr() == 0.0 {
            return None;
        }
        Some(self.z0 * (self.c * rel.ln()).exp())
    }

    /// Principal-branch inverse — twisted plane → straight plane.
    ///
    /// This uses the principal branch of `log(w / z₀)`. It is therefore
    /// only a literal inverse for samples whose forward log phase
    /// `Im(c * log(z / z₀))` already lies in `(-π, π]`.
    ///
    /// When that phase crosses the branch cut, the sheet index is lost
    /// and the result jumps by the Droste sheet step `exp(2πi / c)`.
    /// That is inherent for backward sampling unless the source image is
    /// itself periodic under that step or the caller supplies an explicit
    /// sheet offset via [`Self::inverse_on_sheet`].
    pub fn inverse(&self, w: Complex64) -> Option<Complex64> {
        self.inverse_on_sheet(w, 0)
    }

    /// Inverse on a chosen logarithm sheet.
    ///
    /// `sheet = 0` matches [`Self::inverse`]. `sheet = -1` undoes one
    /// principal-branch wrap, `sheet = 1` adds one.
    pub fn inverse_on_sheet(&self, w: Complex64, sheet: i32) -> Option<Complex64> {
        let rel = w / self.z0;
        if rel.norm_sqr() == 0.0 {
            return None;
        }
        let sheet_offset = Complex64::new(0.0, 2.0 * PI * sheet as f64);
        Some(self.z0 * (self.inv_c * (rel.ln() + sheet_offset)).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escher_c_matches_transcript() {
        let w = Warp::escher();
        // Transcript: c ≈ −0.5622 + 0.4963i for γ = 256.
        assert!((w.c.re - (-0.5622)).abs() < 0.001);
        assert!((w.c.im - 0.4963).abs() < 0.001);
    }

    #[test]
    fn forward_inverse_roundtrip() {
        let w = Warp::escher();
        let z = Complex64::new(1.4, -0.7);
        let round = w.inverse(w.forward(z).unwrap()).unwrap();
        assert!((round - z).norm() < 1e-10);
    }

    #[test]
    fn inverse_forward_stays_on_principal_strip() {
        let w = Warp::escher();
        let z = Complex64::new(1.4, -0.7);
        let forward_log = w.c * (z / w.z0).ln();
        assert!(forward_log.im > -PI && forward_log.im <= PI);

        let round = w.inverse(w.forward(z).unwrap()).unwrap();
        assert!((round - z).norm() < 1e-10);
    }

    #[test]
    fn inverse_forward_can_jump_sheets() {
        let w = Warp::escher();
        let z = Complex64::new(0.0, 0.01);
        let warped = w.forward(z).unwrap();
        let round = w.inverse(warped).unwrap();
        let expected = Complex64::new(0.0, 2.56);

        assert!((round - expected).norm() < 1e-12);
        assert!((round - z).norm() > 1.0);
    }

    #[test]
    fn inverse_on_sheet_recovers_wrapped_sample() {
        let w = Warp::escher();
        let z = Complex64::new(0.0, 0.01);
        let warped = w.forward(z).unwrap();
        let round = w.inverse_on_sheet(warped, -1).unwrap();

        assert!((round - z).norm() < 1e-12);
    }

    #[test]
    fn pivot_is_fixed() {
        let w = Warp::escher();
        let fixed = w.forward(w.z0).unwrap();
        assert!((fixed - w.z0).norm() < 1e-12);
    }
}

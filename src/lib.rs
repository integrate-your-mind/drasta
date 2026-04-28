//! # Drasta — a procedural Escher engine in Rust.
//!
//! The thesis is simple: every Escher piece is a continuous field
//! `F: S → Color` on a Riemann surface `S`, rendered via a
//! covering map `π: ℂ → S`. For the Print Gallery, `S` is the
//! torus `ℂ/Λ` (a doubly periodic tessellation) and `π(z) = z^c`
//! with the complex exponent derived in `warp.rs`.
//!
//! At small scale, `z^c` is conformal — tiny squares stay square —
//! which is the whole reason this trick works visually. Shape is
//! preserved locally even as the global geometry spirals.
//!
//! ## Modules
//! - `nibble` — edge deformation; the Escher "take a bite from one
//!   side, add it to the other" rule in Fourier + Gaussian-bump form.
//! - `tile`   — the torus tessellation: given a plane point, decide
//!   which lattice cell owns it and where it sits inside that cell.
//! - `warp`   — the conformal map `z ↦ z₀·(z/z₀)^c` and its inverse.
//! - `color`  — sRGB ↔ linear-light, palette primitives.
//! - `render` — parallel CPU inverse-sampler with supersampled AA.

pub mod color;
pub mod gpu;
pub mod nibble;
pub mod render;
pub mod tile;
pub mod viewer;
pub mod warp;

pub use num_complex::Complex64 as C;

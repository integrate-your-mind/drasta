//! Edge deformation functions — the Escher "nibble."
//!
//! A nibble is a displacement `f: [0,1] → ℝ` with `f(0) = f(1) = 0`.
//! When used as a lattice-edge deformation it satisfies the Escher
//! conservation law: whatever shape is taken from one edge is added
//! to its translate on the opposite side, preserving area and tiling.
//!
//! Deformations are built from a Fourier series with smooth rolloff,
//! plus asymmetric Gaussian bumps placed along the edge to produce
//! lizard-limb-like features.

use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Nibble {
    pub fourier: Vec<(f64, f64)>,
    pub bumps: Vec<Bump>,
}

#[derive(Clone, Debug)]
pub struct Bump {
    pub center: f64,
    pub width: f64,
    pub amplitude: f64,
}

impl Nibble {
    pub fn flat() -> Self {
        Self { fourier: vec![], bumps: vec![] }
    }

    pub fn creature(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut fourier = Vec::new();
        for k in 1..=6 {
            let decay = 1.0 / (k as f64).powf(1.6);
            let a = rng.uniform(-1.0, 1.0) * decay * 0.22;
            let b = rng.uniform(-1.0, 1.0) * decay * 0.22;
            fourier.push((a, b));
        }
        let bumps = vec![
            Bump { center: rng.uniform(0.15, 0.4), width: 0.07, amplitude: rng.uniform(0.18, 0.28) },
            Bump { center: rng.uniform(0.55, 0.8), width: 0.09, amplitude: rng.uniform(-0.28, -0.18) },
        ];
        Self { fourier, bumps }
    }

    pub fn evaluate(&self, t: f64) -> f64 {
        let mut sum = 0.0;
        for (k, (a, b)) in self.fourier.iter().enumerate() {
            let n = (k + 1) as f64;
            sum += a * (2.0 * PI * n * t).sin();
            sum += b * ((2.0 * PI * n * t).cos() - 1.0);
        }
        for bump in &self.bumps {
            let d = (t - bump.center) / bump.width;
            sum += bump.amplitude * (-d * d).exp() * (PI * t).sin();
        }
        sum
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let x = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        lo + x * (hi - lo)
    }
}

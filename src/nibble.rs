//! Edge deformation functions — the Escher "nibble."
//!
//! A nibble is a displacement `f: [0,1] → ℝ` with `f(0) = f(1) = 0`.
//! When used as a lattice-edge deformation it satisfies the Escher
//! conservation law: whatever shape is taken from one edge is added
//! to its translate on the opposite side, preserving area and tiling.
//!
//! A `p1` tile carries two nibbles: a *horizontal* nibble that
//! deforms its top and bottom edges, and a *vertical* nibble that
//! deforms its left and right edges. To get a creature silhouette
//! rather than a 4-fold starburst, the two nibbles must encode
//! anatomically different roles. We use:
//!
//! * `Role::Spine` — for the horizontal nibble. One outward head
//!   bump near `t=0.15` and one outward tail bump near `t=0.90`,
//!   with a paired inward dent between them so the body curves and
//!   the tile's mate above/below plugs cleanly into the spine line.
//!   Quiet middle.
//! * `Role::Limbs` — for the vertical nibble. Two pairs of bumps
//!   in the middle (front limbs ~ `t=0.30`, hind limbs ~ `t=0.65`),
//!   each pair an outward lobe followed by an inward socket so the
//!   limb of one tile slots into the body of its neighbour. Quiet
//!   ends.
//!
//! Each role still carries six bumps so the GPU's fixed-size uniform
//! layout (src/shaders/drasta.wgsl) is unchanged; the un-anatomical
//! slots just hold low-amplitude organic ripples.

use std::f64::consts::PI;

/// Fixed structural sizes — both the CPU evaluator here and the GPU
/// fragment shader (src/shaders/drasta.wgsl) rely on these counts.
/// Changing them requires lockstep edits in:
///   - `Nibble::creature` (this file)
///   - `RenderParams::h_fourier`/`h_bumps`/`v_fourier`/`v_bumps` and
///     the four `assert_eq!` calls in `RenderParams::from_pieces`
///     (src/gpu.rs)
///   - the `array<vec4<f32>, N>` declarations and the loop bounds in
///     `nibble_evaluate` (src/shaders/drasta.wgsl)
pub const FOURIER_TERMS: usize = 6;
pub const BUMP_COUNT: usize = 6;

/// Anatomical role — which bumps the nibble carries. Picking
/// different roles for the horizontal and vertical nibbles is what
/// breaks the 4-fold radial symmetry and lets a tile read as one
/// creature instead of a hedgehog of identical limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Head + tail along the edge, quiet middle. Used on top/bottom.
    Spine,
    /// Two limb pairs in the middle, quiet ends. Used on left/right.
    Limbs,
}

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

    /// Build a lizard nibble with the legacy default role (`Spine`).
    /// Kept for binary compatibility with callers that don't yet
    /// pass a role; new code should prefer `creature_with_role`.
    pub fn creature(seed: u64) -> Self {
        Self::creature_with_role(seed, Role::Spine)
    }

    /// Build a stylised lizard nibble for a specific anatomical role.
    ///
    /// The bump placements are deterministic per `(seed, role)`. Only
    /// modest jitter is applied so the silhouette stays recognisable.
    /// Amplitudes sit around 0.13–0.18 with widths 0.06–0.09; the
    /// ratio is well below the spike threshold (≈4) seen in the
    /// previous draft, so each protrusion reads as a lobe, not a
    /// finger.
    pub fn creature_with_role(seed: u64, role: Role) -> Self {
        let mut rng = Rng::new(seed.wrapping_add(role_salt(role)));

        // Small Fourier component — organic ripple on top of the
        // bump silhouette. Weight halved from the original 0.22 so
        // the anatomical bumps dominate.
        let mut fourier = Vec::with_capacity(FOURIER_TERMS);
        for k in 1..=FOURIER_TERMS {
            let decay = 1.0 / (k as f64).powf(1.6);
            let a = rng.uniform(-1.0, 1.0) * decay * 0.07;
            let b = rng.uniform(-1.0, 1.0) * decay * 0.07;
            fourier.push((a, b));
        }

        // Six (center, width, signed_amplitude) bumps. Outward =
        // positive (tile bulges into neighbour); inward = negative
        // (tile pulls back, mate plugs the gap). Tiny "filler" bumps
        // (low amplitude) live in the otherwise-quiet regions so the
        // 6-slot uniform layout stays full without affecting the
        // silhouette.
        let template: [(f64, f64, f64); BUMP_COUNT] = match role {
            Role::Spine => [
                // Head — broad outward lobe.
                (0.15, 0.075, 0.18),
                // Mid-spine inward dent — gives the body a waist.
                (0.30, 0.07, -0.13),
                // Quiet body — tiny filler ripple.
                (0.50, 0.06, 0.04),
                // Hip rise — small outward swell before the tail.
                (0.70, 0.07, 0.10),
                // Tail-base inward pinch.
                (0.82, 0.05, -0.10),
                // Tail tip — narrow, pronounced outward.
                (0.92, 0.045, 0.20),
            ],
            Role::Limbs => [
                // Quiet near the head — small outward shoulder.
                (0.12, 0.05, 0.05),
                // Front limb — outward lobe.
                (0.30, 0.07, 0.18),
                // Front limb mate — inward socket where the next
                // tile's limb plugs in.
                (0.42, 0.06, -0.15),
                // Hind limb — outward lobe.
                (0.62, 0.07, 0.17),
                // Hind limb mate — inward socket.
                (0.74, 0.06, -0.14),
                // Quiet near the tail — small outward filler.
                (0.90, 0.05, 0.05),
            ],
        };

        let mut bumps = Vec::with_capacity(BUMP_COUNT);
        for (center, width, amp) in template {
            // ±0.012 jitter keeps every center well inside (0, 1)
            // so f(0)=f(1)=0 stays exact through the sin(πt) envelope
            // in `evaluate`.
            let c = (center + rng.uniform(-0.012, 0.012)).clamp(0.06, 0.94);
            let w = (width + rng.uniform(-0.005, 0.005)).clamp(0.04, 0.09);
            let a = amp * (1.0 + rng.uniform(-0.10, 0.10));
            bumps.push(Bump { center: c, width: w, amplitude: a });
        }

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

/// Per-role RNG salt — keeps Spine and Limbs jitter streams from
/// colliding when they're both seeded from the same base value.
fn role_salt(role: Role) -> u64 {
    match role {
        Role::Spine => 0x517C_BEAF_5A7E_C0DE,
        Role::Limbs => 0xC0FF_EE15_DEAD_BEEF,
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

//! Linear-light colour helpers.
//!
//! All blending happens in linear space and is converted to sRGB
//! at write-out. This matters for the nibble edges, where a soft
//! SDF blend between two colours in gamma space looks dirty.
//!
//! The palette follows Escher's print-making aesthetic: bone
//! white, ink black, and a single warm tertiary (ochre) for the
//! rendered spiral grid. Extend as needed.

#[derive(Clone, Copy, Debug)]
pub struct Linear {
    pub r: f64,
    pub g: f64,
    pub b: f64,
}

impl Linear {
    pub const fn new(r: f64, g: f64, b: f64) -> Self {
        Self { r, g, b }
    }

    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self {
            r: self.r + (other.r - self.r) * t,
            g: self.g + (other.g - self.g) * t,
            b: self.b + (other.b - self.b) * t,
        }
    }

    pub fn to_srgb_u8(self) -> [u8; 3] {
        [linear_to_srgb(self.r), linear_to_srgb(self.g), linear_to_srgb(self.b)]
    }
}

fn linear_to_srgb(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let v = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (v * 255.0 + 0.5) as u8
}

/// Escher-inspired duotone palette, approximately matched to the
/// litho ink + paper tone of the original print gallery.
pub mod palette {
    use super::Linear;
    pub const PAPER: Linear = Linear::new(0.945, 0.922, 0.862);
    pub const INK: Linear = Linear::new(0.082, 0.074, 0.068);
    pub const OCHRE: Linear = Linear::new(0.62, 0.38, 0.12);
    pub const VOID: Linear = Linear::new(0.0, 0.0, 0.0);
}

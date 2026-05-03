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

/// A four-colour palette: tile ink/paper, the warp's outer
/// background, and the soft edge accent that bleeds along the
/// nibble SDF.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub paper: Linear,
    pub ink: Linear,
    pub edge: Linear,
    /// Background outside the warped panel (the "void" surrounding
    /// the spiral), and divider colour between diptych panels.
    pub background: Linear,
}

impl Palette {
    /// The original Escher-inspired duotone — the v0 default.
    /// Cream paper, ink near-black, ochre edge, deep void.
    pub const fn current() -> Self {
        Self {
            paper: palette::PAPER,
            ink: palette::INK,
            edge: palette::OCHRE,
            background: palette::VOID,
        }
    }

    /// A slightly hotter version of `current` — bone-white paper,
    /// inkier ink, the same ochre. Visually similar but bumped for
    /// contrast against the new sepia/litho options.
    pub const fn escher() -> Self {
        Self {
            paper: Linear::new(0.965, 0.940, 0.870),
            ink: Linear::new(0.040, 0.034, 0.028),
            edge: Linear::new(0.66, 0.40, 0.12),
            background: Linear::new(0.020, 0.018, 0.020),
        }
    }

    /// Etched-print sepia: warm browns on cream, no pure black.
    /// Reads like a 19th-century intaglio plate.
    pub const fn sepia() -> Self {
        Self {
            paper: Linear::new(0.955, 0.905, 0.790),
            ink: Linear::new(0.130, 0.062, 0.025),
            edge: Linear::new(0.520, 0.260, 0.080),
            background: Linear::new(0.060, 0.030, 0.012),
        }
    }

    /// Deep blue-black ink on warm ivory — the 1956 Escher litho
    /// register. Slight prussian shift in the ink, the edge accent
    /// is a desaturated burnt umber so it doesn't fight the cool ink.
    pub const fn litho() -> Self {
        Self {
            paper: Linear::new(0.940, 0.918, 0.840),
            ink: Linear::new(0.020, 0.030, 0.080),
            edge: Linear::new(0.380, 0.200, 0.060),
            background: Linear::new(0.012, 0.014, 0.028),
        }
    }

    /// Modernist duotone: deep teal ink on icy paper, with a hot
    /// magenta edge accent. High contrast; the edge bleed adds a
    /// risograph-print frisson at the nibble seams.
    pub const fn duotone_cyan() -> Self {
        Self {
            paper: Linear::new(0.890, 0.940, 0.945),
            ink: Linear::new(0.010, 0.060, 0.090),
            edge: Linear::new(0.780, 0.120, 0.300),
            background: Linear::new(0.015, 0.030, 0.050),
        }
    }
}

/// Escher-inspired duotone palette, approximately matched to the
/// litho ink + paper tone of the original print gallery.
///
/// These are the v0 constants. They remain the canonical source of
/// truth for `Palette::current()` and for the GPU parity test in
/// `tests/gpu_parity.rs`.
pub mod palette {
    use super::Linear;
    pub const PAPER: Linear = Linear::new(0.945, 0.922, 0.862);
    pub const INK: Linear = Linear::new(0.082, 0.074, 0.068);
    pub const OCHRE: Linear = Linear::new(0.62, 0.38, 0.12);
    pub const VOID: Linear = Linear::new(0.0, 0.0, 0.0);
}

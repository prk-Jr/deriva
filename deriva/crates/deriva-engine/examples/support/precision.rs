//! Simulated reduced precision on the f64 engine: rounding values to the
//! grids of narrower formats, and an SGD optimizer that stores parameters or
//! gradients on such a grid.
//!
//! Shared by the `reduced_precision` example and `tests/precision.rs`.

use deriva_nn::{NnError, Optimizer};
use deriva_tensor::{Tensor, Var};

/// How a value between two grid points is resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rounding {
    /// The nearer grid point; exact ties go to the one with an even last bit.
    NearestEven,
    /// The grid point between the value and zero (bit truncation).
    TowardZero,
}

/// A binary floating-point format, described by the grid it puts on the reals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Format {
    /// Significant bits of a normal number, counting the leading 1.
    pub precision: i32,
    /// Exponent of the smallest positive normal number, `2^min_exponent`.
    /// Below it the spacing stays `2^(min_exponent - precision + 1)`
    /// (subnormal numbers).
    pub min_exponent: i32,
    /// The largest finite value.
    pub max_finite: f64,
    /// How values between grid points are rounded.
    pub rounding: Rounding,
}

/// IEEE binary32, Rust's `f32`.
pub const F32: Format = Format {
    precision: 24,
    min_exponent: -126,
    max_finite: f32::MAX as f64,
    rounding: Rounding::NearestEven,
};

/// Bfloat16: binary32's exponent range with 8 significant bits.
pub const BF16: Format = Format {
    precision: 8,
    min_exponent: -126,
    // (2 - 2^-7) × 2^127, the largest value with 8 significant bits.
    max_finite: 3.389_531_389_251_535_5e38,
    rounding: Rounding::NearestEven,
};

/// Bfloat16 made by dropping the low 16 bits of an `f32`: rounding toward zero.
pub const BF16_TRUNCATED: Format = Format {
    rounding: Rounding::TowardZero,
    ..BF16
};

/// IEEE binary16: 11 significant bits, smallest normal 2^-14, largest 65504.
pub const F16: Format = Format {
    precision: 11,
    min_exponent: -14,
    max_finite: 65504.0,
    rounding: Rounding::NearestEven,
};

/// `2^k` for `-1022 <= k <= 1023`, built from its bits so that it is exact.
fn power_of_two(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k), "2^{k} is not a normal f64");
    f64::from_bits(((k + 1023) as u64) << 52)
}

impl Format {
    /// `x` rounded to this format's grid, returned as an f64.
    ///
    /// NaN stays NaN and infinities stay infinite. Rounding to nearest turns a
    /// value beyond the largest finite one into an infinity (overflow), as
    /// IEEE 754 does; rounding toward zero stops at the largest finite value.
    pub fn round(self, x: f64) -> f64 {
        if !x.is_finite() || x == 0.0 {
            return x;
        }
        // The binary exponent of |x|; f64 subnormals give -1023, below every
        // format's minimum.
        let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        let quantum = power_of_two(exponent.max(self.min_exponent) - self.precision + 1);
        // Dividing and multiplying by a power of two are exact here.
        let steps = x / quantum;
        let steps = match self.rounding {
            Rounding::NearestEven => steps.round_ties_even(),
            Rounding::TowardZero => steps.trunc(),
        };
        let rounded = steps * quantum;
        if rounded.abs() <= self.max_finite {
            rounded
        } else if self.rounding == Rounding::NearestEven {
            f64::INFINITY.copysign(x)
        } else {
            self.max_finite.copysign(x)
        }
    }
}

/// Where values are narrowed during training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// The grid every stored parameter is rounded to, or `None` for f64.
    pub parameters: Option<Format>,
    /// The grid gradients are rounded to (after multiplying by the loss
    /// scale), or `None` for f64.
    pub gradients: Option<Format>,
    /// Multiplies gradients before rounding and divides after, in f64.
    pub loss_scale: f64,
    /// Keep an f64 master copy: updates apply to it, and the model's
    /// parameters are its rounded copies.
    pub master: bool,
}

impl Policy {
    /// Everything in f64.
    pub const F64: Self = Self {
        parameters: None,
        gradients: None,
        loss_scale: 1.0,
        master: false,
    };
}

/// What happened to the entries of all updates so far.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    /// Entries whose intended change `learning_rate × gradient` was not zero.
    pub updates: usize,
    /// Of those, entries whose stored parameter did not change.
    pub unchanged: usize,
    /// Gradient entries that were not zero in f64.
    pub gradients: usize,
    /// Of those, entries that rounding turned into zero.
    pub flushed: usize,
    /// The smallest non-zero `|gradient|` seen in f64, before any scaling;
    /// infinite before the first one.
    pub smallest: f64,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            updates: 0,
            unchanged: 0,
            gradients: 0,
            flushed: 0,
            smallest: f64::INFINITY,
        }
    }
}

/// Plain SGD, `p ← p - learning_rate × g`, under a rounding [`Policy`].
pub struct SimulatedSgd {
    parameters: Vec<Var>,
    learning_rate: f64,
    policy: Policy,
    master: Option<Vec<Vec<f64>>>,
    stats: Stats,
}

fn round_with(format: Option<Format>, x: f64) -> f64 {
    format.map_or(x, |f| f.round(x))
}

fn not_finite(what: &'static str) -> NnError {
    NnError::NotFinite { what }
}

impl SimulatedSgd {
    /// Takes the parameters and rounds them to the policy's grid at once, so
    /// training starts from representable values.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless the learning rate and the loss scale
    /// are finite and positive; [`NnError::NotFinite`] if an initial value
    /// does not fit the format.
    pub fn new(parameters: Vec<Var>, learning_rate: f64, policy: Policy) -> Result<Self, NnError> {
        for (name, value) in [
            ("the learning rate", learning_rate),
            ("the loss scale", policy.loss_scale),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(NnError::InvalidSetting { name, value });
            }
        }
        let exact: Vec<Vec<f64>> = parameters.iter().map(|p| p.value().to_vec()).collect();
        for (p, values) in parameters.iter().zip(&exact) {
            let stored: Vec<f64> = values
                .iter()
                .map(|&v| round_with(policy.parameters, v))
                .collect();
            if !stored.iter().all(|v| v.is_finite()) {
                return Err(not_finite("a rounded initial parameter"));
            }
            p.set_value(Tensor::from_vec(stored, &p.shape())?)?;
        }
        Ok(Self {
            master: policy.master.then_some(exact),
            parameters,
            learning_rate,
            policy,
            stats: Stats::default(),
        })
    }

    /// Counts of changed, unchanged and flushed entries so far.
    pub fn stats(&self) -> Stats {
        self.stats
    }
}

impl Optimizer for SimulatedSgd {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    /// Computes every new value first and changes nothing if any gradient is
    /// missing or any rounded value is not finite.
    fn step(&mut self) -> Result<(), NnError> {
        let Policy {
            parameters: parameter_format,
            gradients: gradient_format,
            loss_scale,
            ..
        } = self.policy;
        let mut stats = self.stats;
        let mut planned = Vec::with_capacity(self.parameters.len());
        for (index, p) in self.parameters.iter().enumerate() {
            let grad = p
                .grad()
                .ok_or(NnError::MissingGradient { parameter: index })?;
            let stored_now = p.value().to_vec();
            let base = self.master.as_ref().map_or(&stored_now, |m| &m[index]);
            let mut exact = Vec::with_capacity(base.len());
            let mut stored = Vec::with_capacity(base.len());
            for ((g, &b), &now) in grad.iter().zip(base).zip(&stored_now) {
                let rounded = round_with(gradient_format, g * loss_scale);
                if !rounded.is_finite() {
                    return Err(not_finite("a scaled gradient"));
                }
                let g_used = rounded / loss_scale;
                stats.gradients += usize::from(g != 0.0);
                stats.flushed += usize::from(g != 0.0 && g_used == 0.0);
                if g != 0.0 {
                    stats.smallest = stats.smallest.min(g.abs());
                }
                let change = self.learning_rate * g_used;
                let new = b - change;
                let kept = round_with(parameter_format, new);
                if !kept.is_finite() {
                    return Err(not_finite("a rounded parameter"));
                }
                stats.updates += usize::from(change != 0.0);
                stats.unchanged += usize::from(change != 0.0 && kept == now);
                exact.push(new);
                stored.push(kept);
            }
            planned.push((exact, Tensor::from_vec(stored, &p.shape())?));
        }
        for (index, (exact, stored)) in planned.into_iter().enumerate() {
            self.parameters[index].set_value(stored)?;
            if let Some(master) = &mut self.master {
                master[index] = exact;
            }
        }
        self.stats = stats;
        Ok(())
    }
}

---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
  - text: Optimizers
    link: /course/part-4/theory/06-optimizers
  - text: 'Capstone: Iris Classifier'
    link: /course/part-8/implementation-experiments/iris-capstone
companions:
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
  - text: Quantization
    link: /course/part-8/advanced-theory/quantization
---

# Simulated Reduced-Precision Training

<LessonMeta />

[Mixed Precision](/course/part-7/theory/07-mixed-precision) described narrow formats, master weights and loss scaling, and ended with "Part VII keeps training in `f64`." This experiment asks what would happen if it did not. It trains the Iris model from the [capstone](/course/part-8/implementation-experiments/iris-capstone) eight times from the same start, each time rounding the stored parameters to a narrower format after every update, or the gradients before it, and compares each run with `f64` training.

**This is a simulation.** Every forward pass, backward pass and update is still computed in `f64` by the same engine. The only change is that selected values are rounded to the grid of a narrower format (binary32, bfloat16 or binary16) at chosen points, and kept as `f64` numbers that happen to lie on that grid. It shows what *storing* values in those formats does to training. It does not show what narrow *arithmetic* inside matrix products does, and it says nothing about speed: real mixed-precision hardware is not involved. [Locate the precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

The experiment reuses the capstone's parser and split by including its support module unchanged. It adds no dependency and changes no existing file: one shared module, one example and one integration test in `crates/deriva-engine`.

## Learning objective {#lowp-objective}

Simulate parameter and gradient storage in narrower formats on an `f64` engine, and explain from measurements why bfloat16 parameters stall updates, why an `f64` master copy fixes that, and when loss scaling matters.

## Question and prediction {#lowp-question}

**Question.** Starting from the same weights and batch order, how do final loss, validation accuracy and final parameters change when the parameters are rounded to binary32, bfloat16 or binary16 after every update, or the gradients before it?

The eight policies:

| Policy | What is rounded | Loss scale |
| --- | --- | --- |
| f64 | nothing | 1 |
| f32 parameters | parameters to binary32 (24 significant bits) | 1 |
| bf16 parameters | parameters to bfloat16 (8 bits), nearest | 1 |
| bf16 parameters, truncated | parameters to bfloat16 by dropping bits (toward zero) | 1 |
| bf16 parameters + f64 master | the update goes to an `f64` master copy; the model holds its bfloat16 rounding | 1 |
| f16 gradients | gradients to binary16 (11 bits, smallest value $2^{-24}$) before the update | 1 |
| f16 gradients, loss × $2^{-16}$ | the same, for a loss $2^{16}$ times smaller | $2^{-16}$ |
| + loss scaling × $2^{10}$ | the same small loss, scaled up by $2^{10}$ before rounding | $2^{-6}$ |

The last two need a word. A loss multiplied by $2^{-16}$ has gradients $2^{16}$ times smaller; with a learning rate $2^{16}$ times larger, exact SGD makes identical updates. Rounding the scaled gradient $g \cdot 2^{-16}$ to binary16 and then dividing by $2^{-16}$ before the update simulates exactly that "small loss" world, because multiplying by a power of two is exact in `f64`. The last policy then applies loss scaling as Part VII describes it: multiply by $2^{10}$ before the narrow format, divide in wide arithmetic after. [What a training precision policy would need](/course/part-7/theory/07-mixed-precision#training-precision-policy)

**Prediction.** Work these out from the theory before you run the example. Training uses plain SGD with learning rate 0.1, so a typical change is $0.1 \times |g|$, around $10^{-3}$ for gradients near $10^{-2}$.

- *f32 parameters.* The spacing of binary32 near 1 is $2^{-23} \approx 1.2\times10^{-7}$, far below the changes. Prediction: the same losses as `f64` to four decimals, final parameters within about $10^{-6}$.
- *bf16 parameters.* The spacing near 1 is $2^{-7} \approx 0.0078$, so a change smaller than half of it, about 0.004, rounds back to the old value ([spacing](/glossary/s-z#spacing)). Prediction: a large share of updates lost, slower training, a visibly higher final loss.
- *Truncated bf16.* Truncation always moves toward zero, so a small change that *grows* a weight's magnitude is lost, while a small change that *shrinks* it drops a whole step. Prediction: weights biased toward zero, and a worse loss than rounding to nearest.
- *Master copy.* Small changes accumulate in `f64` until they cross a bfloat16 grid point. Prediction: close to `f64`, even though most individual updates leave the stored bfloat16 value unchanged ([master weights](/glossary/g-m#master-weights)).
- *f16 gradients.* Binary16 can represent magnitudes down to $2^{-24} \approx 6\times10^{-8}$ (with reduced precision below $2^{-14}$, the subnormal range). If Iris gradients stay above that, nothing flushes. Prediction: no visible change at scale 1; many flushed gradients at loss × $2^{-16}$; few again with loss scaling.

## Method {#lowp-method}

Fixed in the code, with one change after the first run (see step 6):

1. Data as in the capstone: split seed 1936, scaler fitted on the 120 training rows. Model: widths 4, 8, 3, tanh, Xavier initialization from seed 7. Training: plain SGD with learning rate 0.1, batches of 16, 60 epochs, no early stopping, the same `Random` seed for every run, so every policy sees the same initial weights and batch order. (The capstone used Adam; plain SGD makes the rounded update $p - \eta g$ easy to follow.)
2. Parameters are rounded to the policy's format once at the start, so training begins from representable values, and after every update.
3. Rounding is implemented from the definition of each format: $p$ significant bits, a smallest normal exponent, subnormal spacing below it, a largest finite value, and round-to-nearest-even or truncation. Binary32 rounding is tested against Rust's own `f64 as f32` conversion on 20,000 random bit patterns.
4. Record, per run: final-epoch training loss, validation loss and correct count, the percentage of non-zero updates that left the stored parameter unchanged, the percentage of non-zero gradients flushed to zero, the largest absolute difference between the final parameters and the `f64` run's, and the sum of the absolute parameter values. Also the smallest non-zero gradient magnitude seen in the `f64` run.
5. An update or rounding that produces an infinity is an error, not a silent value. [Overflow](/glossary/n-r#overflow)
6. **Changed after the first run.** The first version had one loss-scaling policy, f16 gradients with scale 1024 at the normal loss. It flushed nothing, like the unscaled run, so it could not show what scaling is for. It was replaced by the two small-loss policies above, and a column for the sum of absolute parameter values was added to check the truncation explanation below. Everything else was unchanged, and the table shows every policy that was run.

## What you will build {#lowp-build}

```text
crates/deriva-engine/
  examples/support/precision.rs   formats, rounding, the rounding SGD optimizer (shared)
  examples/reduced_precision.rs   eight training runs and the comparison
  tests/precision.rs              rounding rules, master copy, flushing, errors
```

**Overview only:**

```rust
pub struct Format { pub precision: i32, pub min_exponent: i32, pub max_finite: f64, pub rounding: Rounding }
pub const F32: Format; pub const BF16: Format; pub const BF16_TRUNCATED: Format; pub const F16: Format;
impl Format { pub fn round(self, x: f64) -> f64; }
pub struct Policy { pub parameters: Option<Format>, pub gradients: Option<Format>, pub loss_scale: f64, pub master: bool }
impl SimulatedSgd {
    pub fn new(parameters: Vec<Var>, learning_rate: f64, policy: Policy) -> Result<SimulatedSgd, NnError>;
    pub fn stats(&self) -> Stats;
}
impl Optimizer for SimulatedSgd { /* parameters, step */ }
```

## Step 1 — Formats and a rounding optimizer {#lowp-support}

**Rounding to a format.** A binary format with $p$ significant bits spaces its values $2^{e-p+1}$ apart between $2^e$ and $2^{e+1}$ ([spacing and machine epsilon](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon)). Below the smallest normal exponent $e_{\min}$ the spacing stays $2^{e_{\min}-p+1}$: those are the subnormal numbers. So `Format::round` reads the exponent $e$ of $x$ from its `f64` bits, raises it to $e_{\min}$ if it is smaller, divides $x$ by the spacing (exact, since the spacing is a power of two), rounds to a whole number, and multiplies back. A result above the largest finite value becomes an infinity when rounding to nearest, as in IEEE 754; truncation never rounds up, so it stops at the largest finite value. NaN, infinities and signed zeros pass through unchanged.

**The optimizer.** `SimulatedSgd` implements Part IV's `Optimizer` trait, so `fit` drives it unchanged. Its `step` reads each gradient, optionally multiplies by the loss scale and rounds to the gradient format, divides the scale back out in `f64`, subtracts $\eta g$ from the `f64` master value (or from the stored value without a master), and rounds the result to the parameter format. It computes every new value before changing any parameter, so a missing gradient, a NaN or an overflow changes nothing.

`Var` has no way to overwrite a gradient, so the gradient rounding happens inside the optimizer, on its copy of the gradient. That is also where a real mixed-precision system would read a narrow gradient.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `f64::to_bits`, `>> 52`, `& 0x7ff` | Read the 11 exponent bits of an `f64` to find $e$ without `log2`, which could round. | [Scientific notation, in binary](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary) |
| `f64::from_bits(((k + 1023) as u64) << 52)` | Build $2^k$ exactly from its bits, for the spacing. | [Significand](/glossary/s-z#significand) |
| `round_ties_even`, `trunc` | Round to nearest with ties to even, the IEEE default; or toward zero, which is what dropping the low bits of a binary32 value to get bfloat16 does. | [Correctly rounded](/glossary/a-c#correctly-rounded) |
| `copysign` | An overflowing value keeps its sign: `+inf`, `-inf` or `±max_finite`. | [Special values](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |
| `impl Optimizer for SimulatedSgd` | Plug into `fit` and `train_epoch` without changing them. | [Optimizer state](/course/part-4/theory/06-optimizers#rust-state) |
| `Var::set_value` | Store the rounded parameters; the next forward pass uses them. | [Optimizers implementation](/course/part-4/implementation/05-optimizers) |
| `Option<Vec<Vec<f64>>>` for the master copy | `None` when the policy has no master; otherwise one `f64` list per parameter. | [Master weights](/glossary/g-m#master-weights) |
| `struct Stats` with a manual `Default` | Counters start at 0, but the smallest gradient starts at infinity, so `derive(Default)` would be wrong. | [Rust building blocks](/course/theory/08-rust-building-blocks) |

**Alternatives not chosen.**

- *`f32` values in the engine.* Rust has `f32`, but Deriva's tensors are `f64` throughout. A second element type is a large change, and it would still give only one narrow format. Rounding on a grid gives all three and keeps the engine untouched.
- *Rust's `f16` type.* It is not stable in the Rust release this course uses, and bfloat16 has no standard Rust type at all.
- *bfloat16 by the bit trick on `f32`.* Converting to `f32` and dropping or rounding the low 16 bits is how many libraries convert. From `f64` it rounds twice (first to binary32, then to bfloat16), which can differ from one direct rounding in rare ties. Rounding from the format's definition avoids the question. Truncation is kept as its own policy because it is what "drop the low bits" means.
- *Rounding inside the forward and backward passes.* Narrow arithmetic in every product and sum is what hardware mixed precision does, and would need changes to the tensor operations. This experiment measures storage only, and says so.
- *Dynamic loss scaling.* Real systems lower the scale after an overflow and raise it after many good steps. A fixed scale is enough to show the mechanism; an overflow here is an error.

::: code-group

```rust [crates/deriva-engine/examples/support/precision.rs]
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
```

:::

## Step 2 — Test rounding, the master copy and flushing {#lowp-tests}

- **Formats.** Binary32 rounding equals Rust's conversion on 20,000 random `f64` bit patterns and on edge cases (a tie at $1 + 2^{-24}$, the overflow boundary, subnormals). Bfloat16: ties to even, 8 significant bits, the Part VII example $10^{-8}$ survives in bfloat16 but not binary16, overflow to infinity. Truncation rounds toward zero. Binary16: subnormals down to $2^{-24}$, ties to even at zero, 65504 kept, 65520 overflows. NaN, infinities, signed zeros and `f64` subnormals.
- **Optimizer.** The `f64` policy is plain SGD; initial values are rounded; a change of $2^{-10}$ to a bfloat16 weight of 1 is lost eight times in a row, while with a master copy the eight changes add up to one bfloat16 step (with the tie at four changes going to even); truncation loses growth but not shrinkage; a gradient of $2^{-26}$ flushes in binary16 unless the loss is scaled by 1024; overflow, NaN and missing gradients change nothing; bad settings are rejected.

::: code-group

```rust [crates/deriva-engine/tests/precision.rs]
//! Simulated formats and the rounding SGD optimizer.

#[path = "../examples/support/precision.rs"]
mod precision;

use deriva_nn::{NnError, Optimizer, Random};
use deriva_tensor::{Tensor, Var};
use precision::{BF16, BF16_TRUNCATED, F16, F32, Policy, SimulatedSgd, Stats};

#[test]
fn f32_rounding_matches_the_hardware_conversion() {
    let mut random = Random::new(32);
    for _ in 0..20_000 {
        // Random bit patterns cover every exponent, sign and fraction.
        let x = f64::from_bits(random.next_u64());
        if !x.is_finite() {
            continue;
        }
        let expected = f64::from(x as f32);
        assert_eq!(F32.round(x).to_bits(), expected.to_bits(), "{x:e}");
    }
    for x in [
        1.0 + 2f64.powi(-24),
        3.4028235677973366e38,
        1e-46,
        -7e-46,
        1.5e-45,
    ] {
        assert_eq!(
            F32.round(x).to_bits(),
            f64::from(x as f32).to_bits(),
            "{x:e}"
        );
    }
}

#[test]
fn bf16_keeps_eight_significant_bits_and_the_f32_range() {
    assert_eq!(BF16.round(1.0 + 2f64.powi(-8)), 1.0); // a tie: to even
    assert_eq!(BF16.round(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
    assert_eq!(BF16.round(1.0 + 2f64.powi(-7)), 1.0 + 2f64.powi(-7));
    assert_eq!(BF16.round(1.01), 1.0078125);
    assert_eq!(BF16.round(-1.01), -1.0078125);
    // 1e-8 stays non-zero in bfloat16 but not in binary16 (Part VII theory).
    assert!(BF16.round(1e-8) > 0.0);
    assert_eq!(F16.round(1e-8), 0.0);
    assert_eq!(BF16.round(BF16.max_finite), BF16.max_finite);
    assert_eq!(BF16.max_finite, (2.0 - 2f64.powi(-7)) * 2f64.powi(127));
    assert_eq!(BF16.round(3.4e38), f64::INFINITY);
}

#[test]
fn truncation_rounds_toward_zero() {
    let x = 1.0 + 255.0 * 2f64.powi(-15); // between grid points 1 and 1 + 2^-7
    assert_eq!(BF16_TRUNCATED.round(x), 1.0);
    assert_eq!(BF16.round(x), 1.0078125);
    assert_eq!(BF16_TRUNCATED.round(-x), -1.0);
    assert_eq!(BF16_TRUNCATED.round(1e39), BF16.max_finite);
    assert_eq!(BF16_TRUNCATED.round(-1e39), -BF16.max_finite);
}

#[test]
fn f16_has_subnormals_and_overflows_at_65520() {
    let smallest = 2f64.powi(-24);
    assert_eq!(F16.round(smallest), smallest);
    assert_eq!(F16.round(0.75 * smallest), smallest);
    assert_eq!(F16.round(0.5 * smallest), 0.0); // a tie: to even, zero
    assert_eq!(F16.round(1.5 * smallest), 2.0 * smallest);
    assert_eq!(F16.round(3.0 * smallest + 0.1 * smallest), 3.0 * smallest);
    assert_eq!(F16.round(2f64.powi(-14)), 2f64.powi(-14));
    assert_eq!(F16.round(1.0 + 2f64.powi(-11)), 1.0);
    assert_eq!(F16.round(1.0 + 2f64.powi(-10)), 1.0 + 2f64.powi(-10));
    assert_eq!(F16.round(65504.0), 65504.0);
    assert_eq!(F16.round(65519.0), 65504.0);
    assert_eq!(F16.round(65520.0), f64::INFINITY);
    assert_eq!(F16.round(-65520.0), f64::NEG_INFINITY);
}

#[test]
fn special_values_pass_through() {
    for format in [F32, BF16, BF16_TRUNCATED, F16] {
        assert!(format.round(f64::NAN).is_nan());
        assert_eq!(format.round(f64::INFINITY), f64::INFINITY);
        assert_eq!(format.round(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(format.round(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(format.round(0.0).to_bits(), 0.0_f64.to_bits());
        // An f64 subnormal is far below every format's smallest value.
        assert_eq!(format.round(5e-324), 0.0);
    }
}

/// One parameter with a fixed gradient: loss = Σ g ⊙ p, so ∂loss/∂p = g.
fn parameter_with_gradient(value: &[f64], gradient: &[f64]) -> Var {
    let p = Var::new(Tensor::vector(value));
    let g = Var::constant(Tensor::vector(gradient));
    p.try_mul(&g).unwrap().sum().backward().unwrap();
    p
}

fn values(p: &Var) -> Vec<f64> {
    p.value().to_vec()
}

#[test]
fn f64_policy_is_plain_sgd() {
    let p = parameter_with_gradient(&[1.0, -2.0, 3.0], &[-0.5, 4.0, 0.0]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 0.25, Policy::F64).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&p), [1.125, -3.0, 3.0]);
    // A zero gradient is neither an update nor a flushed gradient.
    let stats = sgd.stats();
    assert_eq!((stats.updates, stats.unchanged), (2, 0));
    assert_eq!(
        (stats.gradients, stats.flushed, stats.smallest),
        (2, 0, 0.5)
    );
}

#[test]
fn initial_parameters_are_rounded() {
    let p = Var::new(Tensor::vector(&[1.01, 0.1]));
    let policy = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    SimulatedSgd::new(vec![p.clone()], 0.1, policy).unwrap();
    assert_eq!(values(&p), [BF16.round(1.01), BF16.round(0.1)]);
    let big = Var::new(Tensor::vector(&[1e5]));
    let f16 = Policy {
        parameters: Some(F16),
        ..Policy::F64
    };
    let error = SimulatedSgd::new(vec![big], 0.1, f16).err().unwrap();
    assert!(matches!(error, NnError::NotFinite { .. }));
}

#[test]
fn a_small_update_is_lost_without_a_master_copy() {
    // A change of 2^-10 is below half of bf16's spacing 2^-7 at 1.
    let bf16 = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    let p = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 2f64.powi(-10), bf16).unwrap();
    for _ in 0..8 {
        sgd.step().unwrap();
    }
    assert_eq!(values(&p), [1.0]);
    assert_eq!((sgd.stats().updates, sgd.stats().unchanged), (8, 8));

    // With a master copy the eight changes add up to 2^-7: one bf16 step.
    let master = Policy {
        master: true,
        ..bf16
    };
    let q = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![q.clone()], 2f64.powi(-10), master).unwrap();
    let mut seen = Vec::new();
    for _ in 0..8 {
        sgd.step().unwrap();
        seen.push(values(&q)[0]);
    }
    // 1 + 4·2^-10 is a tie and rounds to even (1); from five steps on, the
    // master value is nearer 1 + 2^-7.
    let up = 1.0 + 2f64.powi(-7);
    assert_eq!(seen, [1.0, 1.0, 1.0, 1.0, up, up, up, up]);
    assert_eq!(sgd.stats().unchanged, 7);
}

#[test]
fn truncation_loses_growth_but_not_shrinkage() {
    let truncated = Policy {
        parameters: Some(BF16_TRUNCATED),
        ..Policy::F64
    };
    // A small increase of a positive weight is cut back toward zero ...
    let grow = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![grow.clone()], 2f64.powi(-10), truncated).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&grow), [1.0]);
    // ... but a small decrease falls a whole step (2^-8 just below 1).
    let shrink = parameter_with_gradient(&[1.0], &[1.0]);
    let mut sgd = SimulatedSgd::new(vec![shrink.clone()], 2f64.powi(-10), truncated).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&shrink), [1.0 - 2f64.powi(-8)]);
}

#[test]
fn small_gradients_flush_in_f16_unless_the_loss_is_scaled() {
    let small = 2f64.powi(-26); // below half of f16's smallest value 2^-24
    let unscaled = Policy {
        gradients: Some(F16),
        ..Policy::F64
    };
    let p = parameter_with_gradient(&[1.0, 1.0], &[small, 0.5]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 1.0, unscaled).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&p), [1.0, 0.5]);
    let stats = sgd.stats();
    assert_eq!(
        (stats.gradients, stats.flushed, stats.smallest),
        (2, 1, small)
    );
    // The change was zero, so that entry is not counted as an update.
    assert_eq!((stats.updates, stats.unchanged), (1, 0));

    let scaled = Policy {
        loss_scale: 1024.0,
        ..unscaled
    };
    let q = parameter_with_gradient(&[1.0, 1.0], &[small, 0.5]);
    let mut sgd = SimulatedSgd::new(vec![q.clone()], 1.0, scaled).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&q), [1.0 - small, 0.5]);
    assert_eq!(sgd.stats().flushed, 0);
}

#[test]
fn overflow_and_missing_gradients_change_nothing() {
    let f16 = Policy {
        gradients: Some(F16),
        loss_scale: 1e6,
        ..Policy::F64
    };
    let fine = parameter_with_gradient(&[1.0], &[1e-9]);
    let big = parameter_with_gradient(&[1.0], &[1.0]); // 1e6 > 65504
    let mut sgd = SimulatedSgd::new(vec![fine.clone(), big.clone()], 0.5, f16).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!((values(&fine), values(&big)), (vec![1.0], vec![1.0]));
    assert_eq!(sgd.stats(), Stats::default());

    let bf16 = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    let edge = parameter_with_gradient(&[3e38], &[-1e38]);
    let mut sgd = SimulatedSgd::new(vec![edge.clone()], 1.0, bf16).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!(values(&edge), [BF16.round(3e38)]);

    let first = parameter_with_gradient(&[1.0], &[1.0]);
    let without = Var::new(Tensor::vector(&[2.0]));
    let mut sgd = SimulatedSgd::new(vec![first.clone(), without], 0.5, Policy::F64).unwrap();
    let error = sgd.step().unwrap_err();
    assert!(matches!(error, NnError::MissingGradient { parameter: 1 }));
    assert_eq!(values(&first), [1.0]);
}

#[test]
fn nan_gradients_are_rejected_before_any_change() {
    let p = parameter_with_gradient(&[1.0, 2.0], &[0.5, f64::NAN]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 0.5, Policy::F64).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!(values(&p), [1.0, 2.0]);
}

#[test]
fn rejects_invalid_settings() {
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let p = Var::new(Tensor::vector(&[1.0]));
        assert!(matches!(
            SimulatedSgd::new(vec![p.clone()], bad, Policy::F64),
            Err(NnError::InvalidSetting { .. })
        ));
        let policy = Policy {
            loss_scale: bad,
            ..Policy::F64
        };
        assert!(matches!(
            SimulatedSgd::new(vec![p], 0.1, policy),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}

#[test]
fn stats_start_empty() {
    let stats = Stats::default();
    assert_eq!(
        (
            stats.updates,
            stats.unchanged,
            stats.gradients,
            stats.flushed
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(stats.smallest, f64::INFINITY);
    let sgd = SimulatedSgd::new(vec![], 0.1, Policy::F64).unwrap();
    assert!(sgd.parameters().is_empty());
}
```

:::

```bash
cargo test -p deriva-engine --test precision
```

All 14 tests pass.

## Step 3 — Train under each policy {#lowp-run}

::: code-group

```rust [crates/deriva-engine/examples/reduced_precision.rs]
//! Trains the Iris model under simulated reduced-precision policies and
//! compares each run with f64 training from the same start.

// This example uses the capstone's parser and split but not its save and load
// functions; the module is shared unchanged, so allow those to go unused here.
#[allow(dead_code)]
#[path = "support/iris.rs"]
mod iris;
#[path = "support/precision.rs"]
mod precision;

use std::error::Error;
use std::fs;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Dataset, FitSettings, Init, Layer, Random, Standardizer, fit};
use precision::{BF16, BF16_TRUNCATED, F16, F32, Format, Policy, SimulatedSgd};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const VALIDATION_ROWS: usize = 30;
const SPLIT_SEED: u64 = 1936;
const MODEL_SEED: u64 = 7;
const WIDTHS: [usize; 3] = [iris::FEATURES, 8, 3];
const LEARNING_RATE: f64 = 0.1;
const SETTINGS: FitSettings = FitSettings {
    epochs: 60,
    batch_size: 16,
    patience: None,
};

/// A loss 2^16 times smaller, with a learning rate 2^16 times larger: the same
/// updates in exact arithmetic, but gradients 2^16 times smaller.
const SMALL_LOSS: f64 = 1.0 / 65536.0;

const fn policy(
    parameters: Option<Format>,
    gradients: Option<Format>,
    loss_scale: f64,
    master: bool,
) -> Policy {
    Policy {
        parameters,
        gradients,
        loss_scale,
        master,
    }
}

const POLICIES: [(&str, Policy); 8] = [
    ("f64", Policy::F64),
    ("f32 parameters", policy(Some(F32), None, 1.0, false)),
    ("bf16 parameters", policy(Some(BF16), None, 1.0, false)),
    (
        "bf16 parameters, truncated",
        policy(Some(BF16_TRUNCATED), None, 1.0, false),
    ),
    (
        "bf16 parameters + f64 master",
        policy(Some(BF16), None, 1.0, true),
    ),
    ("f16 gradients", policy(None, Some(F16), 1.0, false)),
    (
        "f16 gradients, loss x 2^-16",
        policy(None, Some(F16), SMALL_LOSS, false),
    ),
    (
        "  + loss scaling x 2^10",
        policy(None, Some(F16), SMALL_LOSS * 1024.0, false),
    ),
];

/// The result of one training run.
struct Run {
    /// Loss, accuracy and counters, formatted as one table row.
    line: String,
    /// Every final parameter value, in order.
    parameters: Vec<f64>,
    /// The smallest non-zero |gradient| the optimizer saw.
    smallest: f64,
}

/// One training run from the same initial weights and batch order.
fn run(policy: Policy, train: &Dataset, validation: &Dataset) -> Result<Run, Box<dyn Error>> {
    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let mut optimizer = SimulatedSgd::new(model.parameters(), LEARNING_RATE, policy)?;
    let history = fit(
        &model,
        &mut optimizer,
        train,
        validation,
        SETTINGS,
        &mut random,
    )?;
    let last = history.last().ok_or("no epochs")?;
    let stats = optimizer.stats();
    let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
    let line = format!(
        "{:>10.4} {:>9.4} {:>5.0}/{VALIDATION_ROWS} {:>9.1}% {:>8.2}%",
        last.train_loss,
        last.validation.loss,
        last.validation.accuracy * VALIDATION_ROWS as f64,
        percent(stats.unchanged, stats.updates),
        percent(stats.flushed, stats.gradients),
    );
    let parameters = model
        .parameters()
        .iter()
        .flat_map(|p| p.value().to_vec())
        .collect();
    Ok(Run {
        line,
        parameters,
        smallest: stats.smallest,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, SPLIT_SEED)?;
    let scaler = Standardizer::fit(&train_raw)?;
    let (train, validation) = (scaler.apply(&train_raw)?, scaler.apply(&validation_raw)?);
    println!(
        "Iris, widths {WIDTHS:?} tanh, SGD {LEARNING_RATE}, batch {}, {} epochs; f64 arithmetic throughout",
        SETTINGS.batch_size, SETTINGS.epochs
    );
    println!(
        "{:<30} {:>10} {:>9} {:>8} {:>10} {:>9} {:>11} {:>7}",
        "policy", "train loss", "val loss", "val", "unchanged", "flushed", "max|p-p64|", "sum|p|"
    );
    let reference = run(Policy::F64, &train, &validation)?;
    for (name, policy) in POLICIES {
        let result = run(policy, &train, &validation)?;
        let distance = result
            .parameters
            .iter()
            .zip(&reference.parameters)
            .map(|(p, r)| (p - r).abs())
            .fold(0.0, f64::max);
        let size: f64 = result.parameters.iter().map(|p| p.abs()).sum();
        println!("{name:<30} {} {distance:>11.1e} {size:>7.2}", result.line);
    }
    println!(
        "smallest non-zero |gradient| in the f64 run: {:.1e}",
        reference.smallest
    );
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example reduced_precision
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example reduced_precision]
Iris, widths [4, 8, 3] tanh, SGD 0.1, batch 16, 60 epochs; f64 arithmetic throughout
policy                         train loss  val loss      val  unchanged   flushed  max|p-p64|  sum|p|
f64                                0.0659    0.1124    28/30       0.0%     0.00%       0.0e0   39.31
f32 parameters                     0.0659    0.1124    28/30       0.0%     0.00%      1.3e-6   39.31
bf16 parameters                    0.0826    0.1268    28/30      47.2%     0.00%      6.7e-1   37.20
bf16 parameters, truncated         0.1605    0.2127    28/30      34.4%     0.00%       1.1e0   24.16
bf16 parameters + f64 master       0.0658    0.1125    28/30      43.4%     0.00%      3.5e-3   39.32
f16 gradients                      0.0659    0.1124    28/30       0.0%     0.00%      7.6e-5   39.31
f16 gradients, loss x 2^-16        0.0659    0.1124    28/30       0.0%    12.01%      7.4e-3   39.30
  + loss scaling x 2^10            0.0659    0.1124    28/30       0.0%     0.01%      7.7e-5   39.31
smallest non-zero |gradient| in the f64 run: 6.8e-7
```

:::

Columns: final-epoch training loss (the mean over that epoch's batches, as in the capstone); validation loss and correct count after training; the percentage of non-zero updates that left the stored parameter unchanged; the percentage of non-zero gradients that rounding turned into zero; the largest absolute difference between the final parameters and those of the `f64` run; the sum of the absolute values of all 67 final parameters.

## Read the result {#lowp-read}

- **f32 parameters** matched `f64` to the printed digits, with final parameters at most $1.3\times10^{-6}$ apart, as the spacing argument says.
- **bf16 parameters** lost 47.2% of all updates: the stored value did not move. Training still reached 28 of 30, but the training loss was 0.0826 instead of 0.0659, and the parameters ended up as much as 0.67 away from the `f64` run's, slightly smaller overall (sum 37.20 against 39.31).
- **Truncated bf16** lost fewer updates (34.4%), yet trained worst: training loss 0.1605 and validation loss 0.2127. Fewer lost updates does not mean better training, because the updates that do happen are biased: a small shrinking step overshoots to a whole grid step toward zero, while a small growing step is lost. The last column confirms the drift: the absolute parameter values summed to 24.16, against 39.31 for `f64`. The spacing argument above does not say that truncation would also lose *fewer* updates; the run shows it.
- **The master copy** brought the losses back to `f64`'s within 0.0001, with parameters within 0.0035, although 43.4% of updates still left the stored bfloat16 value unchanged. The updates were not lost; they waited in the master copy. That is the case for master weights in one line of the table.
- **f16 gradients** changed nothing visible at scale 1: no gradient flushed, because the smallest non-zero gradient in the `f64` run was $6.8\times10^{-7}$, above binary16's smallest value $6\times10^{-8}$. The parameters still differ by $7.6\times10^{-5}$, from the 11-bit rounding of every gradient.
- **The small loss** flushed 12.01% of gradients, and moved the parameters 100 times further from `f64` ($7.4\times10^{-3}$). The losses and accuracy did not change at four decimals: the flushed gradients were the smallest ones, and on this problem they mattered little. **Loss scaling** by $2^{10}$ brought the flushed share down to 0.01% and the parameter difference back to $7.7\times10^{-5}$, the same as the unscaled loss: scaling restored what the small loss had lost, and could not do better than the format's 11 bits.

Every run classified 28 of the 30 validation flowers correctly. On this problem, validation accuracy was the least sensitive of the measures; the parameter distance and the update counters showed what accuracy hid.

## Threats to validity {#lowp-threats}

- **Storage, not arithmetic.** All sums and products run in `f64`. Hardware that multiplies in bfloat16 or binary16 rounds inside every dot product as well; those errors are not simulated.
- **One run per policy.** One seed, one split, 60 epochs. Different seeds would give different numbers; the counters' pattern (bfloat16 losing many updates, the master copy recovering) is the claim, not the decimals.
- **Plain SGD.** Adam divides by a running gradient size, so its steps for small gradients are not small, and the share of lost updates would differ ([Adam](/course/part-4/theory/06-optimizers#adam)).
- **A small, well-conditioned problem.** Gradients never came near binary16's limits without the artificial small loss. Deeper networks and other losses produce much smaller gradients in some layers.
- **Platform digits.** The training passes through `tanh` and `exp` from the platform's maths library. The output prints four decimals and two significant digits, so last-bit differences are not expected to show. The outputs were recorded on macOS; CI compares them on Linux.

## Experiments {#lowp-experiments}

1. **Learning rate.** Predict how the bf16 "unchanged" percentage changes with learning rate 0.01 and 1.0, then run. Is there a learning rate at which bfloat16 without a master copy stops training altogether?
2. **Adam.** Write the Adam update inside `SimulatedSgd` (or a second optimizer) and repeat the bf16 rows. Which effect from the threats list do you see?
3. **f16 parameters.** Add a policy that rounds parameters to `F16`. Predict from the spacing near 1 ($2^{-10}$) where it falls between f32 and bf16, then run.
4. **Smaller still.** Try loss × $2^{-24}$ with and without scaling by $2^{16}$. At which scale does the scaled gradient overflow binary16, and what does the program report?

## Common mistakes {#lowp-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| Forgetting to round the initial parameters | Updates in the first step that look like large jumps, when the first rounding happens | Round in `new`, before training. |
| Applying the update to the rounded value in the master policy | Master results identical to bf16 without a master | Subtract from the master copy, then round. |
| Using `f64::round` instead of `round_ties_even` | `f32_rounding_matches_the_hardware_conversion` fails on ties | IEEE round-to-nearest breaks ties to even. |
| Treating the loss scale as part of the learning rate | Flushed gradients are not rescued | Multiply *before* rounding and divide *after*, in `f64`. |
| Reading 28/30 everywhere as "precision does not matter" | A claim the loss and parameter columns contradict | Report the measures that are sensitive enough to show the effect. |

## Completion criteria {#lowp-completion}

- [ ] `cargo test -p deriva-engine --test precision` passes all 14 tests.
- [ ] My run prints the output above.
- [ ] I can explain why bfloat16 parameters without a master copy lose updates, and estimate which updates from the spacing.
- [ ] I can explain why truncation trained worse than rounding to nearest despite losing fewer updates.
- [ ] I can say exactly what this simulation does and does not show about hardware mixed precision.

## Next {#lowp-next}

Return to [Mixed Precision](/course/part-7/theory/07-mixed-precision) and reread its training-policy section with these numbers in hand, or continue with [Sparse Matrix Products](/course/part-8/implementation-experiments/sparse-matrix-products).

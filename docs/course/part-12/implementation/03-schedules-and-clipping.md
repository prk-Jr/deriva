---
track: implementation
lesson: Part XII · Implementation lesson 3
status: available
prerequisites:
  - text: Learning-Rate Schedules
    link: /course/part-12/theory/02-learning-rate-schedules
  - text: Exploding Gradients and Clipping
    link: /course/part-12/theory/03-exploding-gradients-and-clipping
  - text: Optimizers
    link: /course/part-4/implementation/05-optimizers
companions:
  - text: Learning-Rate Schedules
    link: /course/part-12/theory/02-learning-rate-schedules
---

# Schedules and Clipping

<LessonMeta />

Add learning-rate schedules, gradient clipping, and an optimizer wrapper that applies both to Part IV's `Sgd` and `Adam` without changing them. The wrapper takes the inner optimizer's step and then rescales it. The heart of this lesson is why that is exact up to rounding, and how far apart the two can be. Continue in the workspace of [Losses from the New Operations](/course/part-12/implementation/02-losses-from-the-new-operations).

## Learning objective {#l3-objective}

Build `LrSchedule`, `clip_gradient_norm` and `Scheduled<O>`, and test three properties:

- with a constant schedule the wrapper is bit-identical to the bare optimizer;
- with any schedule it matches an optimizer written out with the scheduled rate, to within $10^{-13}$ relative error;
- clipping happens before the inner step and never turns a non-finite gradient into a finite one.

## Before you start {#l3-before}

| Theory | Used for |
| --- | --- |
| [Step decay, cosine and warmup](/course/part-12/theory/02-learning-rate-schedules#t2-formulas) | `LrSchedule::factor`. |
| [Steps, not epochs](/course/part-12/theory/02-learning-rate-schedules#t2-steps) | Counting the first update as step 0. |
| [Rescaling a step](/course/part-12/theory/02-learning-rate-schedules#t2-rescale) | `Scheduled::step`, the $f = 1$ shortcut and the tolerance. |
| [The global norm](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm) and [overflow](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-overflow) | `gradient_norm`. |
| [Clipping before the optimizer](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-order) | The order inside `Scheduled::step`. |

## What you will build {#l3-build}

```text
crates/deriva-train/
  src/schedule.rs               Schedule, LrSchedule
  src/clip.rs                   gradient_norm, clip_gradient_norm
  src/scheduled.rs              RescalableRate, Scheduled
  src/lib.rs                    (replaced)
  tests/schedule.rs, tests/clip.rs, tests/scheduled.rs
  examples/train_schedules.rs
```

**Overview only:**

```rust
pub enum Schedule { Constant, Step { every: usize, gamma: f64 }, Cosine { total: usize, floor: f64 } }
impl LrSchedule {
    pub fn constant() -> Self;
    pub fn new(warmup: usize, main: Schedule) -> Result<Self, NnError>;
    pub fn factor(&self, step: usize) -> f64;
}
pub fn gradient_norm(parameters: &[Var]) -> Result<f64, NnError>;
pub fn clip_gradient_norm(parameters: &[Var], max_norm: f64) -> Result<f64, NnError>;
pub trait RescalableRate: Optimizer {}
impl<O: RescalableRate> Scheduled<O> {
    pub fn new(inner: O, schedule: LrSchedule) -> Self;
    pub fn with_clipping(self, max_norm: f64) -> Result<Self, NnError>;
}
impl<O: RescalableRate> Optimizer for Scheduled<O> { /* … */ }
```

## Step 1 — src/schedule.rs {#l3-schedule}

A schedule answers one question: what multiplier of the base rate applies to update number $t$? Warmup comes first and rises linearly from $1/W$ to 1. Then the main schedule starts again at $t = 0$.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum Schedule` with struct-like variants | A closed set of shapes, each with its own settings. A `match` in `factor` handles all of them, and the compiler checks that none is forgotten. | [Rust: an enum, not a trait](/course/part-12/theory/02-learning-rate-schedules#t2-rust) |
| Private fields in `LrSchedule` | The only way to build one is `new`, which validates. `Step { every: 0 }` cannot reach the division in `factor`. | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |
| `gamma.powi(...)` with `i32::try_from(...).unwrap_or(i32::MAX)` | `powi` takes an `i32`. A step count past $2^{31}$ saturates instead of wrapping, and $\gamma^{\text{huge}}$ underflows to 0. | [Step decay](/course/part-12/theory/02-learning-rate-schedules#t2-formulas) |
| `std::f64::consts::PI` and `cos` | The cosine wave. Its last digits depend on the platform's maths library, so the example prints four decimals. | [Cosine annealing](/course/part-12/theory/02-learning-rate-schedules#t2-formulas) |

**Alternatives not chosen.**

- *A `Schedule` trait with one struct per shape.* That would let users add shapes without editing this file. It would also need trait objects or generics in the wrapper, and three shapes do not justify that.
- *A warmup that starts at 0.* The first update would be wasted, because a rate of 0 changes nothing.

::: code-group

```rust [crates/deriva-train/src/schedule.rs]
//! Learning-rate schedules: a multiplier of the base rate for every step.

use std::f64::consts::PI;

use deriva_nn::NnError;

/// The shape of a schedule after any warmup. `t` counts steps from the end
/// of the warmup, starting at 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Schedule {
    /// Always 1.
    Constant,
    /// `gamma` to the power of the number of whole `every`-step blocks done.
    Step {
        /// Steps per block; at least 1.
        every: usize,
        /// The factor per block, above 0 and at most 1.
        gamma: f64,
    },
    /// Half a cosine wave from 1 down to `floor` over `total` steps, then
    /// `floor` for ever.
    Cosine {
        /// Steps from 1 to `floor`; at least 1.
        total: usize,
        /// The final multiplier, from 0 to 1.
        floor: f64,
    },
}

/// A linear warmup followed by a [`Schedule`]. Built only through
/// [`LrSchedule::new`], so its settings are always valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrSchedule {
    warmup: usize,
    main: Schedule,
}

impl LrSchedule {
    /// No warmup and a constant multiplier of 1: the base rate unchanged.
    pub fn constant() -> Self {
        Self {
            warmup: 0,
            main: Schedule::Constant,
        }
    }

    /// `warmup` steps rising linearly to 1 (0 for none), then `main`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for a step block or cosine length of 0, and
    /// [`NnError::InvalidSetting`] for a `gamma` outside (0, 1] or a `floor`
    /// outside [0, 1].
    pub fn new(warmup: usize, main: Schedule) -> Result<Self, NnError> {
        match main {
            Schedule::Constant => {}
            Schedule::Step { every, gamma } => {
                if every == 0 {
                    return Err(NnError::Zero {
                        what: "steps per block",
                    });
                }
                if !(gamma > 0.0 && gamma <= 1.0) {
                    let name = "gamma";
                    return Err(NnError::InvalidSetting { name, value: gamma });
                }
            }
            Schedule::Cosine { total, floor } => {
                if total == 0 {
                    return Err(NnError::Zero {
                        what: "cosine steps",
                    });
                }
                if !(0.0..=1.0).contains(&floor) {
                    let name = "floor";
                    return Err(NnError::InvalidSetting { name, value: floor });
                }
            }
        }
        Ok(Self { warmup, main })
    }

    /// The number of warmup steps.
    pub fn warmup(&self) -> usize {
        self.warmup
    }

    /// The schedule after the warmup.
    pub fn main(&self) -> Schedule {
        self.main
    }

    /// The multiplier of the base rate for the update numbered `step`,
    /// counting the first update as step 0.
    pub fn factor(&self, step: usize) -> f64 {
        if step < self.warmup {
            // Step 0 gets 1/W, not 0: an update with rate 0 would be wasted.
            return (step + 1) as f64 / self.warmup as f64;
        }
        let t = step - self.warmup;
        match self.main {
            Schedule::Constant => 1.0,
            Schedule::Step { every, gamma } => {
                gamma.powi(i32::try_from(t / every).unwrap_or(i32::MAX))
            }
            Schedule::Cosine { total, floor } => {
                if t >= total {
                    floor
                } else {
                    let wave = 1.0 + (PI * t as f64 / total as f64).cos();
                    floor + 0.5 * (1.0 - floor) * wave
                }
            }
        }
    }
}
```

:::

## Step 2 — src/lib.rs and a first example {#l3-lib-m1}

Declare the new module. Step 6 replaces this file again.

::: code-group

```rust [crates/deriva-train/src/lib.rs (milestone 1)]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod loss;
pub mod schedule;

pub use loss::cross_entropy;
pub use schedule::{LrSchedule, Schedule};
```

:::

Save this first version of the example as `crates/deriva-train/examples/train_schedules.rs`. Step 7 replaces it.

::: code-group

```rust [crates/deriva-train/examples/train_schedules.rs (milestone 1)]
//! Learning-rate multipliers of four schedules.
use deriva_nn::NnError;
use deriva_train::{LrSchedule, Schedule};

fn main() -> Result<(), NnError> {
    let schedules = [
        ("constant", LrSchedule::constant()),
        (
            "step 3, x0.5",
            LrSchedule::new(
                0,
                Schedule::Step {
                    every: 3,
                    gamma: 0.5,
                },
            )?,
        ),
        (
            "cosine 10",
            LrSchedule::new(
                0,
                Schedule::Cosine {
                    total: 10,
                    floor: 0.0,
                },
            )?,
        ),
        (
            "warmup 3 + cosine 8",
            LrSchedule::new(
                3,
                Schedule::Cosine {
                    total: 8,
                    floor: 0.0,
                },
            )?,
        ),
    ];
    print!("{:<20}", "step");
    for t in 0..=10 {
        print!("{t:>7}");
    }
    println!();
    for (name, schedule) in &schedules {
        print!("{name:<20}");
        for t in 0..=10 {
            print!("{:>7.4}", schedule.factor(t));
        }
        println!();
    }

    Ok(())
}
```

:::

### Milestone 1: the schedules by number {#l3-milestone}

```bash
cargo run --quiet --example train_schedules
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example train_schedules]
step                      0      1      2      3      4      5      6      7      8      9     10
constant             1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000
step 3, x0.5         1.0000 1.0000 1.0000 0.5000 0.5000 0.5000 0.2500 0.2500 0.2500 0.1250 0.1250
cosine 10            1.0000 0.9755 0.9045 0.7939 0.6545 0.5000 0.3455 0.2061 0.0955 0.0245 0.0000
warmup 3 + cosine 8  0.3333 0.6667 1.0000 1.0000 0.9619 0.8536 0.6913 0.5000 0.3087 0.1464 0.0381
```

:::

Check against the formulas:

- **Step decay** halves after steps 0 to 2, again after 3 to 5, and so on.
- **Cosine** is 1 at step 0, exactly 0.5 at the midpoint (step 5 of 10) and 0 at step 10.
- **Warmup** gives $1/3$, $2/3$ and 1. The cosine then starts again from 1, so steps 2 and 3 are both 1.0000.

## Step 3 — src/clip.rs {#l3-clip}

`gradient_norm` treats every gradient element of every parameter as one long vector. `clip_gradient_norm` divides all of them by the same number when that vector is longer than the limit. Neither function changes anything if it returns an error.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| The largest magnitude first, then `x / largest` | Squares of $10^{200}$ overflow to infinity. After division every square is at most 1, and the norm is `largest * sqrt(sum)`. | [Overflow](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-overflow) |
| `is_finite` on every element and on the result | A NaN or infinite gradient is an error. Clipping it would divide by infinity and silently produce zeros. | [NaN stays visible](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-nan) |
| `x / norm * max_norm` | `x / norm` is at most 1 in size, so neither step can overflow. A precomputed `norm / max_norm` overflows to infinity for $[3\cdot10^{300}, 4\cdot10^{300}]$ with a limit of $10^{-10}$, and dividing by it would silently give zeros. With $[3, 4]$ and a limit of 1 this gives exactly $0.6$ and $0.8$, while `x * (1/5)` would give `0.6000000000000001` for the 3. | [Clipping by norm](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm) |
| `Var::set_grad` | Replaces each gradient after the norm is known. It was added in lesson 1 for exactly this purpose. | [Why `set_grad`](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-set-grad) |
| `pub(crate) fn gradients` | Part IV's helper of the same name is private to `deriva-nn`, so this crate has its own. | [`pub(crate)`](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#api-surface) |

**Alternatives not chosen.**

- *Clipping each element to $[-c, c]$.* Simpler, but it changes the gradient's direction ([why that matters](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-by-value)).
- *Adding $10^{-6}$ to the norm before dividing*, as some libraries do. That is not needed, because the division only happens when the norm exceeds a positive limit.

::: code-group

```rust [crates/deriva-train/src/clip.rs]
//! The size of all gradients together, and clipping it.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Every parameter's gradient, or the position of the first one missing.
pub(crate) fn gradients(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .enumerate()
        .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
        .collect()
}

/// The Euclidean norm of the gradients of all parameters taken as one long
/// vector: the square root of the sum of every squared element.
///
/// Elements are divided by the largest magnitude before squaring, so
/// gradients near `1e200` do not overflow.
///
/// # Errors
///
/// [`NnError::MissingGradient`], or [`NnError::NotFinite`] if an element or
/// the norm itself is not finite.
pub fn gradient_norm(parameters: &[Var]) -> Result<f64, NnError> {
    norm_of(&gradients(parameters)?)
}

fn norm_of(grads: &[Tensor]) -> Result<f64, NnError> {
    let mut largest = 0.0_f64;
    for x in grads.iter().flat_map(Tensor::iter) {
        if !x.is_finite() {
            return Err(NnError::NotFinite { what: "a gradient" });
        }
        largest = largest.max(x.abs());
    }
    if largest == 0.0 {
        return Ok(0.0);
    }
    let scaled_squares: f64 = grads
        .iter()
        .map(|g| g.map(|x| (x / largest) * (x / largest)).sum())
        .sum();
    let norm = largest * scaled_squares.sqrt();
    if norm.is_finite() {
        Ok(norm)
    } else {
        Err(NnError::NotFinite {
            what: "the gradient norm",
        })
    }
}

/// Scales every gradient by the same factor so that their joint norm is at
/// most `max_norm`, up to rounding. Gradients already within the limit are
/// left untouched. Returns the norm before clipping.
///
/// # Errors
///
/// [`NnError::InvalidSetting`] unless `max_norm` is positive and finite, and
/// as [`gradient_norm`]; on any error no gradient changes.
pub fn clip_gradient_norm(parameters: &[Var], max_norm: f64) -> Result<f64, NnError> {
    if !(max_norm.is_finite() && max_norm > 0.0) {
        let name = "the maximum gradient norm";
        return Err(NnError::InvalidSetting {
            name,
            value: max_norm,
        });
    }
    let grads = gradients(parameters)?;
    let norm = norm_of(&grads)?;
    if norm > max_norm {
        // x / norm is at most 1 in size, so neither step can overflow, and
        // a finite gradient never becomes 0 unless its true value underflows.
        // (A precomputed norm / max_norm could overflow to infinity.)
        for (p, g) in parameters.iter().zip(grads) {
            p.set_grad(g.map(|x| x / norm * max_norm))?;
        }
    }
    Ok(norm)
}
```

:::

## Step 4 — src/scheduled.rs {#l3-scheduled}

The wrapper. It owns an optimizer built with the **base** rate and does four things in each `step`:

1. Checks that every gradient exists, before anything changes.
2. Clips, if asked.
3. Remembers every parameter's value, lets the inner optimizer step, and moves every parameter to `before + f * (after - before)`.
4. Counts the step.

**Why this is the scheduled rate.** Part IV's SGD computes a velocity $v$ from the gradient and the old velocity, then sets $p \leftarrow p - \eta v$. Its Adam computes two moment averages from the gradient, then sets $p \leftarrow p - \eta\,\hat m/(\sqrt{\hat s}+\varepsilon)$. In both, the rate $\eta$ multiplies an update $u$ that was computed **without** it, and the stored state ($v$, or $m$ and $s$) never contains $\eta$. So `after - before` is $-\eta u$, and

$$\text{before} + f\cdot(\text{after} - \text{before}) = p - (f\eta)\,u,$$

which is exactly a step with rate $f\eta$. The next step starts from the same state either way, because the state never saw $\eta$.

**Why only "up to rounding".** The subtraction `after - before` loses digits when the change is much smaller than the parameter. A parameter near 1 that changes by $10^{-4}$ keeps about 12 of its 16 significant digits in the difference. Multiplying by $f$ and adding back each round once more. The test below runs 12 steps of SGD with momentum and weight decay, and of Adam, under a schedule whose factor varies: $\tfrac14, \tfrac12, \tfrac34$, then 1 for two steps, then a cosine down to 0.2. It compares the result with both optimizers written out by hand with rate $f_t\eta$. The largest difference measured was $3.8\times10^{-16}$. The test measures it relative to the parameter's size when that is above 1, and absolutely below 1. The test allows $10^{-13}$, which leaves room for other platforms and longer runs without hiding a real error, since a wrong rate would differ in the second or third digit.

**The $f = 1$ shortcut.** When the factor is exactly 1, the wrapper skips the rescaling and keeps the inner optimizer's result untouched. Without the shortcut, would `before + 1.0 * (after - before)` still give `after`? Almost always, yes. When the step is no larger than the parameter ($|\Delta| \le |p|$), a classical result about floating-point addition (Fast2Sum) shows that `after - before` is computed exactly, so adding it back gives `after` exactly. A mismatch needs a step larger than the parameter together with a rare rounding case. No test in this lesson finds one, and lesson 6's anchors reproduce with or without the shortcut. So the shortcut is not something you can observe in these runs. It is a guarantee that costs one comparison: a constant schedule, the plateau after a warmup and the first block of a step schedule are the bare optimizer, by construction rather than by a property of rounding.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `trait RescalableRate: Optimizer {}` | An empty **marker trait**. Implementing it is a promise that the optimizer meets the contract above. The wrapper accepts only optimizers that made the promise. | [Rust: a marker trait](/course/part-12/theory/02-learning-rate-schedules#t2-rust) |
| `impl RescalableRate for Sgd {}` in this crate | The trait is local and `Sgd` is foreign, which the orphan rule allows. Part IV's files stay untouched. | [Rust: the orphan rule](/course/part-12/theory/02-learning-rate-schedules#t2-rust) |
| `struct Scheduled<O: RescalableRate>` and `impl Optimizer for Scheduled<O>` | The wrapper is itself an `Optimizer`. It works anywhere Part IV's optimizers do: `train_epoch`, `fit`, and Part X's `Transformer::train_step`, which calls `step` itself. | [Optimizers](/course/part-4/theory/06-optimizers) |
| `factor != 1.0` | The shortcut that makes factor 1 the bare optimizer by construction. A direct float comparison is intended: only exactly 1 may skip the rescale. | — |
| `Vec<Tensor>` of values before the step | Cheap, because tensors share their storage. | [Shared storage](/course/part-3/theory/03-memory-layout-and-strides) |

**Alternatives not chosen.**

- *A rate setter on `Sgd` and `Adam`.* Bit-exact and explicit, but it replaces three Part IV files.
- *Scaling the gradients by $f$.* That is right for plain SGD only. Adam divides by the root of its second moment, which cancels the scale.
- *Rebuilding the optimizer at each step with the new rate.* That loses the velocity and the moments.

::: code-group

```rust [crates/deriva-train/src/scheduled.rs]
//! An optimizer that follows a learning-rate schedule and can clip gradients.

use deriva_nn::{Adam, NnError, Optimizer, Sgd};
use deriva_tensor::{Tensor, Var};

use crate::clip::{clip_gradient_norm, gradients};
use crate::schedule::LrSchedule;

/// An optimizer whose step is its learning rate times an update that does
/// not depend on the rate, with internal state (velocity, moment averages)
/// that does not depend on it either. For such an optimizer, scaling the
/// step by `f` is the same as using the rate `f` times the base rate.
///
/// Implement it only after checking that contract against the optimizer's
/// update formula.
pub trait RescalableRate: Optimizer {}

/// Part IV's SGD: `v = momentum v + g + decay p`, then `p -= rate v`.
impl RescalableRate for Sgd {}

/// Part IV's Adam: the moments ignore the rate; `p -= rate m / (sqrt(s) + eps)`.
impl RescalableRate for Adam {}

/// Wraps an optimizer built with the *base* learning rate. Each step:
/// clips the gradients if asked, lets the inner optimizer step, then moves
/// every parameter to `before + factor * (after - before)`, where `factor`
/// comes from the schedule. With a factor of exactly 1 the inner step is
/// left as it is, bit for bit.
///
/// Like Part IV's optimizers, it expects each parameter once: a `Var` listed
/// twice would be moved twice, so its step would be scaled by `factor²`.
pub struct Scheduled<O: RescalableRate> {
    inner: O,
    schedule: LrSchedule,
    max_norm: Option<f64>,
    steps: usize,
    last_factor: Option<f64>,
    last_norm: Option<f64>,
}

impl<O: RescalableRate> Scheduled<O> {
    /// Follows `schedule`, counting steps from 0. No clipping.
    pub fn new(inner: O, schedule: LrSchedule) -> Self {
        Self {
            inner,
            schedule,
            max_norm: None,
            steps: 0,
            last_factor: None,
            last_norm: None,
        }
    }

    /// Also clips the joint gradient norm to `max_norm` before each step.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless `max_norm` is positive and finite.
    pub fn with_clipping(mut self, max_norm: f64) -> Result<Self, NnError> {
        if !(max_norm.is_finite() && max_norm > 0.0) {
            let name = "the maximum gradient norm";
            return Err(NnError::InvalidSetting {
                name,
                value: max_norm,
            });
        }
        self.max_norm = Some(max_norm);
        Ok(self)
    }

    /// The wrapped optimizer.
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// How many steps have been taken.
    pub fn steps_taken(&self) -> usize {
        self.steps
    }

    /// The schedule's factor at the last step, or `None` before the first.
    pub fn last_factor(&self) -> Option<f64> {
        self.last_factor
    }

    /// The gradient norm before clipping at the last step, or `None` before
    /// the first step or without clipping.
    pub fn last_gradient_norm(&self) -> Option<f64> {
        self.last_norm
    }
}

impl<O: RescalableRate> Optimizer for Scheduled<O> {
    fn parameters(&self) -> &[Var] {
        self.inner.parameters()
    }

    fn step(&mut self) -> Result<(), NnError> {
        let parameters = self.inner.parameters().to_vec();
        gradients(&parameters)?; // report a missing gradient before any change
        if let Some(max_norm) = self.max_norm {
            self.last_norm = Some(clip_gradient_norm(&parameters, max_norm)?);
        }
        let factor = self.schedule.factor(self.steps);
        let before: Vec<Tensor> = parameters.iter().map(Var::value).collect();
        self.inner.step()?;
        if factor != 1.0 {
            for (p, old) in parameters.iter().zip(&before) {
                let change = p.value().try_sub(old)?;
                p.set_value(old.try_add(&change.mul_scalar(factor))?)?;
            }
        }
        self.steps += 1;
        self.last_factor = Some(factor);
        Ok(())
    }
}
```

:::

If the inner `step` fails after clipping, the clipped gradients stay clipped. Part IV's optimizers can only fail on a missing gradient, which the wrapper checks first. Like Part IV's optimizers, the wrapper expects each parameter once: a `Var` listed twice would be moved twice, so its step would be scaled by $f^2$.

## Step 5 — Tests {#l3-tests}

`tests/schedule.rs` checks every shape against numbers computed by hand, including warmup into a step schedule and the saturation at `usize::MAX`. `tests/clip.rs` checks seven things:

- the 3-4-5 case;
- a norm between the limit and twice it (1.5 against 1), which is clipped too; afterwards the norm is the limit up to rounding, not always exactly;
- that extreme limits never silently zero finite gradients ($[3\cdot10^{300}, 4\cdot10^{300}]$ with a limit of $10^{-10}$, and the smallest positive `f64` as a limit);
- that gradients under the limit are untouched, bit for bit;
- that $3\cdot10^{200}$ and $4\cdot10^{200}$ do not overflow;
- that `f64::MAX` in two elements is an error, not zeros;
- that NaN and infinity are errors that change nothing.

::: code-group

```rust [crates/deriva-train/tests/schedule.rs]
//! Learning-rate schedules.

use deriva_nn::NnError;
use deriva_train::{LrSchedule, Schedule};

fn factors(schedule: &LrSchedule, steps: usize) -> Vec<f64> {
    (0..steps).map(|t| schedule.factor(t)).collect()
}

#[test]
fn constant_is_always_one() {
    assert_eq!(factors(&LrSchedule::constant(), 4), [1.0; 4]);
}

#[test]
fn step_halves_after_every_block() {
    let s = LrSchedule::new(
        0,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )
    .unwrap();
    assert_eq!(factors(&s, 7), [1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.125]);
    assert_eq!(s.factor(usize::MAX), 0.0, "underflows to 0, no panic");
}

#[test]
fn cosine_falls_from_one_to_the_floor_and_stays() {
    let s = LrSchedule::new(
        0,
        Schedule::Cosine {
            total: 4,
            floor: 0.0,
        },
    )
    .unwrap();
    let f = factors(&s, 6);
    assert_eq!(f[0], 1.0);
    assert!((f[1] - 0.853_553_390_593_273_8).abs() < 1e-15);
    assert!((f[2] - 0.5).abs() < 1e-15);
    assert_eq!(f[4..], [0.0, 0.0]);
    let floored = LrSchedule::new(
        0,
        Schedule::Cosine {
            total: 2,
            floor: 0.25,
        },
    )
    .unwrap();
    assert_eq!(factors(&floored, 4)[2..], [0.25, 0.25]);
}

#[test]
fn warmup_rises_linearly_from_one_over_w_then_starts_the_schedule_at_zero() {
    let s = LrSchedule::new(
        4,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )
    .unwrap();
    assert_eq!(factors(&s, 8), [0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 0.5, 0.5]);
    assert_eq!(s.warmup(), 4);
}

#[test]
fn invalid_settings_are_rejected() {
    let bad = [
        (
            Schedule::Step {
                every: 0,
                gamma: 0.5,
            },
            NnError::Zero {
                what: "steps per block",
            },
        ),
        (
            Schedule::Cosine {
                total: 0,
                floor: 0.0,
            },
            NnError::Zero {
                what: "cosine steps",
            },
        ),
    ];
    for (schedule, error) in bad {
        assert_eq!(LrSchedule::new(0, schedule), Err(error));
    }
    for gamma in [0.0, 1.5, f64::NAN] {
        let result = LrSchedule::new(0, Schedule::Step { every: 1, gamma });
        assert!(matches!(
            result,
            Err(NnError::InvalidSetting { name: "gamma", .. })
        ));
    }
    for floor in [-0.1, 1.1, f64::NAN] {
        let result = LrSchedule::new(0, Schedule::Cosine { total: 1, floor });
        assert!(matches!(
            result,
            Err(NnError::InvalidSetting { name: "floor", .. })
        ));
    }
}
```

:::

::: code-group

```rust [crates/deriva-train/tests/clip.rs]
//! The joint gradient norm and clipping it.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};
use deriva_train::{clip_gradient_norm, gradient_norm};

/// A parameter whose gradient is exactly `grad`.
fn with_gradient(grad: &[f64]) -> Var {
    let p = Var::new(Tensor::zeros(&[grad.len()]).unwrap());
    p.set_grad(Tensor::vector(grad)).unwrap();
    p
}

#[test]
fn the_norm_covers_every_parameter_as_one_vector() {
    let ps = [with_gradient(&[3.0]), with_gradient(&[0.0, 4.0])];
    assert_eq!(gradient_norm(&ps), Ok(5.0));
    assert_eq!(gradient_norm(&[with_gradient(&[0.0])]), Ok(0.0));
}

#[test]
fn clipping_keeps_the_direction_and_sets_the_length() {
    let ps = [with_gradient(&[3.0]), with_gradient(&[4.0])];
    assert_eq!(clip_gradient_norm(&ps, 1.0), Ok(5.0));
    assert_eq!(ps[0].grad().unwrap().to_vec(), [0.6]);
    assert_eq!(ps[1].grad().unwrap().to_vec(), [0.8]);
}

#[test]
fn a_norm_between_the_limit_and_twice_it_is_clipped_too() {
    let ps = [with_gradient(&[0.9]), with_gradient(&[1.2])];
    assert_eq!(clip_gradient_norm(&ps, 1.0), Ok(1.5));
    let g = [
        ps[0].grad().unwrap().to_vec()[0],
        ps[1].grad().unwrap().to_vec()[0],
    ];
    assert!(
        (g[0] - 0.6).abs() < 1e-15 && (g[1] - 0.8).abs() < 1e-15,
        "{g:?}"
    );
    // The new norm is the limit up to rounding, not necessarily exactly.
    assert!((gradient_norm(&ps).unwrap() - 1.0).abs() < 1e-15);
}

#[test]
fn extreme_limits_never_silently_zero_finite_gradients() {
    // norm / max_norm would overflow to infinity here.
    let p = with_gradient(&[3e300, 4e300]);
    clip_gradient_norm(std::slice::from_ref(&p), 1e-10).unwrap();
    let g = p.grad().unwrap().to_vec();
    assert!(
        (g[0] - 6e-11).abs() < 1e-24 && (g[1] - 8e-11).abs() < 1e-24,
        "{g:?}"
    );
    // The smallest positive limit: the results are tiny but not zero.
    let q = with_gradient(&[3.0, 4.0]);
    clip_gradient_norm(std::slice::from_ref(&q), f64::from_bits(1)).unwrap();
    assert!(q.grad().unwrap().iter().all(|x| x > 0.0));
}

#[test]
fn gradients_within_the_limit_are_untouched_bit_for_bit() {
    let g = [0.1, -0.2, 0.3];
    let p = with_gradient(&g);
    let norm = clip_gradient_norm(std::slice::from_ref(&p), 1.0).unwrap();
    assert!(norm < 1.0);
    assert_eq!(p.grad().unwrap().to_vec(), g);
}

#[test]
fn huge_finite_gradients_do_not_overflow() {
    let p = with_gradient(&[3e200, 4e200]);
    let norm = gradient_norm(std::slice::from_ref(&p)).unwrap();
    assert!((norm - 5e200).abs() <= 5e200 * 1e-15);
    clip_gradient_norm(std::slice::from_ref(&p), 1.0).unwrap();
    let g = p.grad().unwrap().to_vec();
    assert!((g[0] - 0.6).abs() < 1e-15 && (g[1] - 0.8).abs() < 1e-15);
}

#[test]
fn a_norm_too_large_to_store_is_an_error_not_zero_gradients() {
    let p = with_gradient(&[f64::MAX, f64::MAX]);
    assert_eq!(
        clip_gradient_norm(std::slice::from_ref(&p), 1.0),
        Err(NnError::NotFinite {
            what: "the gradient norm"
        })
    );
    assert_eq!(p.grad().unwrap().to_vec(), [f64::MAX, f64::MAX]);
}

#[test]
fn nan_or_infinite_gradients_are_errors_and_change_nothing() {
    for bad in [f64::NAN, f64::INFINITY] {
        let ps = [with_gradient(&[1.0]), with_gradient(&[bad])];
        assert_eq!(
            clip_gradient_norm(&ps, 1.0),
            Err(NnError::NotFinite { what: "a gradient" })
        );
        assert_eq!(ps[0].grad().unwrap().to_vec(), [1.0]);
    }
}

#[test]
fn a_missing_gradient_or_a_bad_limit_is_reported() {
    let ps = [
        with_gradient(&[1.0]),
        Var::new(Tensor::zeros(&[1]).unwrap()),
    ];
    assert_eq!(
        gradient_norm(&ps),
        Err(NnError::MissingGradient { parameter: 1 })
    );
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            clip_gradient_norm(&ps[..1], limit),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}
```

:::

`tests/scheduled.rs` contains the exactness tests described in Step 4. `sgd_by_hand` and `adam_by_hand` repeat Part IV's formulas line by line, with the rate multiplied by the schedule's factor, so they are an independent statement of what the wrapper should compute.

::: code-group

```rust [crates/deriva-train/tests/scheduled.rs]
//! The scheduled optimizer: rescaled steps, clipping and its exactness.

use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
use deriva_train::{LrSchedule, Schedule, Scheduled};

const STEPS: usize = 12;

/// A matrix and a vector with irregular starting values.
fn start() -> Vec<Tensor> {
    vec![
        Tensor::from_vec(vec![0.5, -1.0, 2.0, 0.25], &[2, 2]).unwrap(),
        Tensor::vector(&[1.5, -0.75]),
    ]
}

/// The gradient of `sum(W * W) + sum(exp(b))` at the given values.
fn gradient(values: &[Tensor]) -> Vec<Tensor> {
    vec![values[0].mul_scalar(2.0), values[1].exp()]
}

/// Leaves the gradient of the same loss on the parameters.
fn backward(ps: &[Var]) {
    let w = ps[0].try_mul(&ps[0]).unwrap().sum();
    w.try_add(&ps[1].exp().sum()).unwrap().backward().unwrap();
}

fn run(optimizer: &mut dyn Optimizer) -> Vec<Tensor> {
    for _ in 0..STEPS {
        optimizer.zero_grad();
        backward(optimizer.parameters());
        optimizer.step().unwrap();
    }
    optimizer.parameters().iter().map(Var::value).collect()
}

fn vars() -> Vec<Var> {
    start().into_iter().map(Var::new).collect()
}

const SGD: SgdSettings = SgdSettings {
    learning_rate: 0.05,
    momentum: 0.9,
    weight_decay: 0.01,
};

fn adam_settings() -> AdamSettings {
    AdamSettings {
        learning_rate: 0.05,
        ..AdamSettings::default()
    }
}

/// Warmup over 4 steps, then cosine to 0.2 over 6: factors 1/4, 1/2, 3/4,
/// then 1 twice (end of warmup, start of the cosine), then falling to 0.2.
fn schedule() -> LrSchedule {
    LrSchedule::new(
        4,
        Schedule::Cosine {
            total: 6,
            floor: 0.2,
        },
    )
    .unwrap()
}

/// Part IV's SGD written out with the rate `factor(t) * rate` at step t.
fn sgd_by_hand(schedule: &LrSchedule) -> Vec<Tensor> {
    let mut p = start();
    let mut v: Vec<Tensor> = p.iter().map(|t| t.mul_scalar(0.0)).collect();
    for t in 0..STEPS {
        let rate = schedule.factor(t) * SGD.learning_rate;
        for (k, g) in gradient(&p).into_iter().enumerate() {
            let decay = if p[k].rank() >= 2 {
                SGD.weight_decay
            } else {
                0.0
            };
            let direction = g.try_add(&p[k].mul_scalar(decay)).unwrap();
            v[k] = v[k].mul_scalar(SGD.momentum).try_add(&direction).unwrap();
            p[k] = p[k].try_sub(&v[k].mul_scalar(rate)).unwrap();
        }
    }
    p
}

/// Part IV's Adam written out with the rate `factor(t) * rate` at step t.
fn adam_by_hand(schedule: &LrSchedule) -> Vec<Tensor> {
    let s = adam_settings();
    let mut p = start();
    let mut m: Vec<Tensor> = p.iter().map(|t| t.mul_scalar(0.0)).collect();
    let mut q = m.clone();
    let mut powers = (1.0, 1.0);
    for t in 0..STEPS {
        let rate = schedule.factor(t) * s.learning_rate;
        powers = (powers.0 * s.beta1, powers.1 * s.beta2);
        for (k, g) in gradient(&p).into_iter().enumerate() {
            m[k] = m[k]
                .mul_scalar(s.beta1)
                .try_add(&g.mul_scalar(1.0 - s.beta1))
                .unwrap();
            let g2 = g.try_mul(&g).unwrap();
            q[k] = q[k]
                .mul_scalar(s.beta2)
                .try_add(&g2.mul_scalar(1.0 - s.beta2))
                .unwrap();
            let change = m[k]
                .zip_with(&q[k], "adam", |m, q| {
                    rate * (m / (1.0 - powers.0)) / ((q / (1.0 - powers.1)).sqrt() + s.epsilon)
                })
                .unwrap();
            p[k] = p[k].try_sub(&change).unwrap();
        }
    }
    p
}

/// Every element within `tolerance`, measured relative to the element's size
/// when that is above 1 and absolutely below it.
fn close(a: &[Tensor], b: &[Tensor], tolerance: f64) -> f64 {
    let mut worst = 0.0_f64;
    for (x, y) in a
        .iter()
        .flat_map(Tensor::iter)
        .zip(b.iter().flat_map(Tensor::iter))
    {
        let error = (x - y).abs() / x.abs().max(1.0);
        assert!(error <= tolerance, "{x} vs {y}");
        worst = worst.max(error);
    }
    worst
}

#[test]
fn a_constant_schedule_is_bit_identical_to_the_bare_optimizer() {
    let bare = run(&mut Adam::new(vars(), adam_settings()).unwrap());
    let inner = Adam::new(vars(), adam_settings()).unwrap();
    let wrapped = run(&mut Scheduled::new(inner, LrSchedule::constant()));
    assert_eq!(bare, wrapped);
}

#[test]
fn rescaled_sgd_steps_equal_the_scheduled_rate_up_to_rounding() {
    let inner = Sgd::new(vars(), SGD).unwrap();
    let rescaled = run(&mut Scheduled::new(inner, schedule()));
    close(&rescaled, &sgd_by_hand(&schedule()), 1e-13);
}

#[test]
fn rescaled_adam_steps_equal_the_scheduled_rate_up_to_rounding() {
    let inner = Adam::new(vars(), adam_settings()).unwrap();
    let rescaled = run(&mut Scheduled::new(inner, schedule()));
    close(&rescaled, &adam_by_hand(&schedule()), 1e-13);
}

#[test]
fn the_wrapper_counts_steps_and_reports_the_factor_and_norm() {
    let inner = Sgd::new(vars(), SGD).unwrap();
    let mut s = Scheduled::new(inner, schedule())
        .with_clipping(1e9)
        .unwrap();
    assert_eq!((s.steps_taken(), s.last_factor()), (0, None));
    s.zero_grad();
    backward(s.parameters());
    s.step().unwrap();
    assert_eq!(s.steps_taken(), 1);
    assert_eq!(s.last_factor(), Some(0.25));
    let norm = s.last_gradient_norm().unwrap();
    assert!(norm > 0.0);
}

#[test]
fn clipping_happens_before_the_inner_step() {
    // One SGD step without momentum moves p by rate * clipped gradient.
    let settings = SgdSettings {
        learning_rate: 1.0,
        momentum: 0.0,
        weight_decay: 0.0,
    };
    let p = Var::new(Tensor::vector(&[3.0, 4.0]));
    let inner = Sgd::new(vec![p.clone()], settings).unwrap();
    let mut s = Scheduled::new(inner, LrSchedule::constant())
        .with_clipping(1.0)
        .unwrap();
    // Gradient of sum(p * p) / 2 is p itself: norm 5.
    p.try_mul(&p)
        .unwrap()
        .sum()
        .mul_scalar(0.5)
        .backward()
        .unwrap();
    s.step().unwrap();
    assert_eq!(s.last_gradient_norm(), Some(5.0));
    assert_eq!(p.value().to_vec(), [2.4, 3.2]);
}

#[test]
fn a_missing_gradient_changes_nothing() {
    let ps = vars();
    let inner = Sgd::new(ps.clone(), SGD).unwrap();
    let mut s = Scheduled::new(inner, schedule())
        .with_clipping(1.0)
        .unwrap();
    ps[0].try_mul(&ps[0]).unwrap().sum().backward().unwrap();
    let before = ps[0].grad();
    assert_eq!(s.step(), Err(NnError::MissingGradient { parameter: 1 }));
    assert_eq!(ps[0].grad(), before, "the first gradient was not clipped");
    assert_eq!(s.steps_taken(), 0);
}

#[test]
fn invalid_clipping_limits_are_rejected() {
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let inner = Sgd::new(vars(), SGD).unwrap();
        assert!(matches!(
            Scheduled::new(inner, schedule()).with_clipping(limit),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}
```

:::

## Step 6 — src/lib.rs {#l3-lib}

::: code-group

```rust [crates/deriva-train/src/lib.rs]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod clip;
pub mod loss;
pub mod schedule;
pub mod scheduled;

pub use clip::{clip_gradient_norm, gradient_norm};
pub use loss::cross_entropy;
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};
```

:::

Run the tests:

```bash
cargo test -p deriva-train
```

They pass: 4 loss tests, 9 clip tests, 5 schedule tests and 7 wrapper tests.

## Step 7 — The complete example {#l3-example}

The table again, then clipping on its own, then six steps of scheduled, clipped SGD on $(x^2+y^2)/2$ from $(3, 4)$. The gradient of that function is the point itself, so every number can be checked by hand.

::: code-group

```rust [crates/deriva-train/examples/train_schedules.rs]
//! Learning-rate multipliers of four schedules, then a scheduled, clipped
//! SGD run on a two-number problem.
use deriva_nn::{NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
use deriva_train::{LrSchedule, Schedule, Scheduled, clip_gradient_norm};

fn main() -> Result<(), NnError> {
    let schedules = [
        ("constant", LrSchedule::constant()),
        (
            "step 3, x0.5",
            LrSchedule::new(
                0,
                Schedule::Step {
                    every: 3,
                    gamma: 0.5,
                },
            )?,
        ),
        (
            "cosine 10",
            LrSchedule::new(
                0,
                Schedule::Cosine {
                    total: 10,
                    floor: 0.0,
                },
            )?,
        ),
        (
            "warmup 3 + cosine 8",
            LrSchedule::new(
                3,
                Schedule::Cosine {
                    total: 8,
                    floor: 0.0,
                },
            )?,
        ),
    ];
    print!("{:<20}", "step");
    for t in 0..=10 {
        print!("{t:>7}");
    }
    println!();
    for (name, schedule) in &schedules {
        print!("{name:<20}");
        for t in 0..=10 {
            print!("{:>7.4}", schedule.factor(t));
        }
        println!();
    }

    // Clipping on its own: the gradient [3, 4] has norm 5.
    let p = Var::new(Tensor::vector(&[0.0, 0.0]));
    p.set_grad(Tensor::vector(&[3.0, 4.0]))
        .map_err(NnError::from)?;
    let norm = clip_gradient_norm(std::slice::from_ref(&p), 1.0)?;
    println!(
        "clip [3, 4] to norm 1: norm was {norm}, gradient now {:?}",
        p.grad().unwrap().to_vec()
    );

    // Minimize (x^2 + y^2) / 2 from (3, 4): the gradient is the point itself.
    let p = Var::new(Tensor::vector(&[3.0, 4.0]));
    let settings = SgdSettings {
        learning_rate: 1.0,
        momentum: 0.0,
        weight_decay: 0.0,
    };
    let schedule = LrSchedule::new(
        2,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )?;
    let mut sgd =
        Scheduled::new(Sgd::new(vec![p.clone()], settings)?, schedule).with_clipping(1.0)?;
    println!("scheduled SGD with clipping at 1, base rate 1:");
    for step in 0..6 {
        sgd.zero_grad();
        p.try_mul(&p)?.sum().mul_scalar(0.5).backward()?;
        sgd.step()?;
        let point = p.value().to_vec();
        println!(
            "  step {step}: factor {:.4}, norm before {:.4}, point ({:.4}, {:.4})",
            sgd.last_factor().unwrap(),
            sgd.last_gradient_norm().unwrap(),
            point[0],
            point[1]
        );
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet --example train_schedules
```

::: code-group

```text [Output of: cargo run --quiet --example train_schedules]
step                      0      1      2      3      4      5      6      7      8      9     10
constant             1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000
step 3, x0.5         1.0000 1.0000 1.0000 0.5000 0.5000 0.5000 0.2500 0.2500 0.2500 0.1250 0.1250
cosine 10            1.0000 0.9755 0.9045 0.7939 0.6545 0.5000 0.3455 0.2061 0.0955 0.0245 0.0000
warmup 3 + cosine 8  0.3333 0.6667 1.0000 1.0000 0.9619 0.8536 0.6913 0.5000 0.3087 0.1464 0.0381
clip [3, 4] to norm 1: norm was 5, gradient now [0.6, 0.8]
scheduled SGD with clipping at 1, base rate 1:
  step 0: factor 0.5000, norm before 5.0000, point (2.7000, 3.6000)
  step 1: factor 1.0000, norm before 4.5000, point (2.1000, 2.8000)
  step 2: factor 1.0000, norm before 3.5000, point (1.5000, 2.0000)
  step 3: factor 1.0000, norm before 2.5000, point (0.9000, 1.2000)
  step 4: factor 0.5000, norm before 1.5000, point (0.6000, 0.8000)
  step 5: factor 0.5000, norm before 1.0000, point (0.3000, 0.4000)
```

:::

Follow three of the steps by hand:

- **Step 0.** The gradient $(3, 4)$ has norm 5, so it is clipped to $(0.6, 0.8)$. The factor is $1/2$, so the point moves by half of that, to $(2.7, 3.6)$.
- **Step 1.** The norm is 4.5. The clipped gradient is again $(0.6, 0.8)$, and the factor is now 1.
- **Step 5.** The norm is exactly 1, not above the limit, so nothing is clipped. The step-decay factor is 0.5.

## Experiments {#l3-experiments}

- **The shortcut.** Delete the `if factor != 1.0` condition so that the rescaling always runs, and run the tests. None fails. Use the [theory](/course/part-12/theory/02-learning-rate-schedules#t2-rescale) to explain why, and say what kind of step could make `before + 1.0 * (after - before)` differ from `after`.
- **Order.** Move the clipping after `self.inner.step()`. `clipping_happens_before_the_inner_step` fails. Explain the number it reports.
- **A wrong promise.** Write an optimizer whose step is $\eta^2 u$ and implement `RescalableRate` for it. What does the wrapper compute for $f = 0.5$?

## Common mistakes and debugging {#l3-mistakes}

**A warmup off by one.** With `step as f64 / warmup as f64`, step 0 gets factor 0 and the first update does nothing. `warmup_rises_linearly_from_one_over_w_then_starts_the_schedule_at_zero` reports `left: [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 0.5, 0.5]`, and `the_wrapper_counts_steps_and_reports_the_factor_and_norm` fails too.

**Multiplying by the inverse ratio.** `g.map(|x| x * (max_norm / norm))` is mathematically the same, but `clipping_keeps_the_direction_and_sets_the_length` then reports `0.6000000000000001`, and `extreme_limits_never_silently_zero_finite_gradients` fails too, because for extreme limits the ratio `max_norm / norm` underflows, losing digits or becoming zero, before it multiplies. **Dividing by a precomputed ratio**, `x / (norm / max_norm)`, gives exact $0.6$ and $0.8$ here, but `extreme_limits_never_silently_zero_finite_gradients` fails: the ratio overflows to infinity and the gradients become zeros.

## Completion criteria {#l3-completion}

- [ ] `cargo test -p deriva-train` passes all 25 tests.
- [ ] My `train_schedules` output matches the one above.
- [ ] I can explain why rescaling a step is the same as changing the rate for Part IV's optimizers, and why only up to rounding.
- [ ] I can explain why clipping must come before Adam's step.

## Next {#l3-next}

[Training Modes and Dropout](/course/part-12/implementation/04-training-modes-and-dropout) adds the first layer that behaves differently in training and evaluation.

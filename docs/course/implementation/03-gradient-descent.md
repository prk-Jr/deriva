---
track: implementation
lesson: Part I · Implementation lesson 3
status: available
prerequisites:
  - text: Gradients
    link: /course/theory/05-gradients
  - text: Numerical Gradients
    link: /course/implementation/02-numerical-gradients
companions:
  - text: Gradients
    link: /course/theory/05-gradients
  - text: The Chain Rule
    link: /course/theory/03-the-chain-rule
---

# Gradient Descent

<LessonMeta />

You can measure which way is uphill. Now walk the other way until the ground is flat. This lesson builds a small optimizer and then, more importantly, studies how it fails: too slow, oscillating forever, or exploding.

## Learning objective

Add a `descent` module to `deriva-core` that minimises a function by the update $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\nabla f(\mathbf{x})$, stops for a stated reason, and records what happened. Use it to check the theory's predictions about the learning rate.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The update rule | [Gradients §6](/course/theory/05-gradients#gradient-descent) |
| Stopping criteria | [Gradients §6](/course/theory/05-gradients#stopping) |
| Why a rate converges, oscillates or diverges | [Gradients §7](/course/theory/05-gradients#learning-rate) |
| `&mut`, slices, iterators | [Gradients §8](/course/theory/05-gradients#rust) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Overflow, infinity, NaN | [Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |
| `central_gradient`, `norm`, `GradientError` | [Numerical Gradients](/course/implementation/02-numerical-gradients) |

**Tools:** unchanged. There are no new dependencies.

## What you will build

```text
deriva/
├── crates/deriva-core/
│   ├── src/
│   │   ├── lib.rs                  ← step 1: replaced
│   │   └── descent.rs              ← step 2: new
│   └── tests/
│       └── gradient_descent.rs     ← step 3: new
└── examples/
    ├── Cargo.toml                  ← step 4: replaced
    └── 01-foundations/
        └── gradient_descent.rs     ← step 4: new
```

```rust
// Overview only. The full code is in step 2.
pub fn descent_step(point: &mut [f64], gradient: &[f64], learning_rate: f64);
pub fn gradient_descent<F, G>(f: F, gradient: G, start: &[f64], settings: DescentSettings)
    -> Result<DescentReport, DescentError>;
pub struct DescentSettings { pub learning_rate: f64, pub max_steps: usize, pub tolerance: f64 }
pub struct DescentReport { pub point: Vec<f64>, pub stop: StopReason, pub history: Vec<f64> }
pub enum StopReason { Converged, StepLimit, Diverged }
pub enum DescentError { /* four variants, step 2 */ }
```

## Step 1 — The crate root: `lib.rs`

**Why.** Declare and re-export the new module. The earlier items are unchanged. *Alternative not chosen:* a separate `deriva-optim` crate. One file of about 250 lines before its tests does not justify one; Part IV builds tensor optimizers in their own crate.

::: code-group

```rust [crates/deriva-core/src/lib.rs]
//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! - [`differentiation`] estimates derivatives of functions with one input.
//! - [`gradient`] estimates gradients of functions with several inputs.
//! - [`descent`] minimises a function by following its gradient downhill.
//!
//! ```
//! use deriva_core::{central_difference, central_gradient};
//!
//! // The derivative of x² is 2x, so at x = 3 the slope is 6.
//! let slope = central_difference(|x| x * x, 3.0, 1e-5)?;
//! assert!((slope - 6.0).abs() < 1e-8);
//!
//! // The gradient of x² + y² is (2x, 2y), so at (3, 4) it is (6, 8).
//! let gradient = central_gradient(|p| p[0] * p[0] + p[1] * p[1], &[3.0, 4.0], 1e-5)?;
//! assert!((gradient[0] - 6.0).abs() < 1e-8);
//! assert!((gradient[1] - 8.0).abs() < 1e-8);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod descent;
pub mod differentiation;
pub mod gradient;

pub use descent::{
    DescentError, DescentReport, DescentSettings, StopReason, descent_step, gradient_descent,
};
pub use differentiation::{DerivativeError, central_difference, forward_difference};
pub use gradient::{GradientError, central_gradient, forward_gradient, norm};
```

:::

## Step 2 — The implementation: `descent.rs`

### Design notes {#design-notes}

**The gradient is an argument.** `gradient_descent` receives a function that returns the gradient. It does not care whether that is `central_gradient`, a formula you derived, or, later, automatic differentiation. Its return type is `Result`, because a numerical gradient can fail; a formula simply wraps its answer in `Ok`.

**Divergence is a result, not an error.** The caller asked what happens at this learning rate, and "it exploded" is an answer, worth returning with its history. Errors are kept for calls that could not be carried out: invalid settings, or a gradient function that failed or returned the wrong length.

**Checks in execution order.** Before evaluating the objective, validate that the learning rate is finite and positive, then that the tolerance is finite and nonnegative. At each point:

1. Check the objective value and point coordinates for finiteness. A non-finite entry stops with `Diverged`.
2. Evaluate the gradient and propagate a gradient-function error. If the function succeeds, check its result length against the point and report `GradientLength` on a mismatch.
3. Check gradient entries for finiteness. A non-finite entry stops with `Diverged`. A NaN gradient would fail the next comparison because `NaN <= tolerance` is false.
4. Stop with `Converged` if the gradient length is at most the tolerance. A start that is already flat takes no steps.
5. Stop with `StepLimit` if the budget is used. Checking convergence first lets a run that converges on its last permitted step report `Converged`.

**`descent_step` mutates in place.** The old point is not needed again, and the `&mut point` at the call site announces the change ([Gradients §8](/course/theory/05-gradients#borrowing)).

**`descent_step` panics on mismatched lengths; `gradient_descent` returns an error.** The first is a low-level primitive, and calling it with mismatched lengths is a bug in the calling code. The second receives a *function* from the caller, which can misbehave at run time, so it checks and reports. Without either check, `zip` would silently leave some coordinates unmoved.

**The history stores every value.** For $k$ steps that is $k + 1$ numbers. It makes the experiments possible, and `steps()` and `value()` are computed from it, so they can never disagree with it.

### Primitives used in this file

| Code | What it is | Why here | Theory |
| --- | --- | --- | --- |
| `point: &mut [f64]` | An exclusive, modifiable view | Update without allocating | [Borrowing](/course/theory/05-gradients#borrowing) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `.iter_mut().zip(gradient)` | Pairs a writable coordinate with its partial derivative | The update is elementwise | [Iterators](/course/theory/05-gradients#iterators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `*coordinate -= …` | Writes through a reference | `coordinate` is `&mut f64`; `*` reaches the number | [Borrowing](/course/theory/05-gradients#borrowing) |
| `struct DescentSettings` | Named, public fields | Three numbers in a call are easy to swap by accident | [Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `let stop = loop { … break value; }` | A loop that produces a value | Each exit names its reason | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `let DescentSettings { learning_rate, tolerance, .. } = settings;` | Destructuring; `..` ignores the rest | Short names while validating | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `impl DescentReport { pub fn steps(&self) }` | Methods | Derived facts, computed on demand | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `.all(\|value\| …)` | Consumes an iterator and stops at the first `false` | Finite-value check | [Iterators](/course/theory/05-gradients#iterators) |
| `_ => None` | A catch-all match arm | Only one variant has a cause | [Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `assert_eq!(…, "message")` | A panic if two values differ | Catches a programming error early | [Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `..settings(0.1)` (tests) | **Struct update syntax**: take the remaining fields from another value | Change one setting at a time | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `#[should_panic(expected = …)]` | A test that passes only on a matching panic | Pins down the documented panic | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |

### Alternatives not chosen

| Alternative | Why not |
| --- | --- |
| Always using `central_gradient` inside | Simpler signature, but ties the optimizer to finite differences |
| An `Optimizer` trait | One algorithm does not need an abstraction. Part IV has several. |
| `NaN` on divergence, with no reason | The caller could not tell divergence from a bad gradient |
| Line search (testing several step lengths each step) | Hides the learning rate, which is what we are studying |
| Normalising the gradient to length 1 | Steps no longer shrink near the minimum, so it would circle without settling |
| A builder or `Default` for the settings | There is no sensible default learning rate: it depends on the function |
| A callback each step | More flexible than a stored history, and more to explain |

### The file

::: code-group

```rust [crates/deriva-core/src/descent.rs]
//! Gradient descent: minimise a function by stepping against its gradient.
//!
//! Starting from a point `x`, repeat
//!
//! ```text
//! x ← x - learning_rate · ∇f(x)
//! ```
//!
//! until the gradient is nearly zero, the step budget runs out, or the numbers
//! stop being finite. The caller supplies the gradient as a function, so a
//! numerical gradient ([`central_gradient`](crate::central_gradient)), one
//! worked out by hand, or (in Part II) automatic differentiation all fit.
//!
//! Course: `docs/course/implementation/03-gradient-descent.md`.

use std::fmt;

use crate::gradient::{GradientError, norm};

/// Choices the caller makes before a descent starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DescentSettings {
    /// How far to move per unit of gradient. Must be finite and positive.
    pub learning_rate: f64,
    /// The largest number of steps to take.
    pub max_steps: usize,
    /// Stop once the length of the gradient is at most this. Must be finite
    /// and not negative.
    pub tolerance: f64,
}

/// Why a descent stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The gradient's length fell to the tolerance.
    Converged,
    /// The step budget ran out first.
    StepLimit,
    /// A coordinate, the function value or the gradient became NaN or infinite.
    Diverged,
}

/// The outcome of a descent.
#[derive(Debug, Clone, PartialEq)]
pub struct DescentReport {
    /// The last point reached.
    pub point: Vec<f64>,
    /// Why the descent stopped.
    pub stop: StopReason,
    /// The function value at the start and after each step, so its length is
    /// the number of steps plus one.
    pub history: Vec<f64>,
}

impl DescentReport {
    /// Number of steps taken.
    pub fn steps(&self) -> usize {
        self.history.len() - 1
    }

    /// Function value at the last point.
    pub fn value(&self) -> f64 {
        self.history[self.steps()]
    }
}

/// Reasons a descent could not run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DescentError {
    /// The learning rate is not a finite, strictly positive number.
    InvalidLearningRate {
        /// The rejected learning rate.
        learning_rate: f64,
    },
    /// The tolerance is negative, NaN or infinite.
    InvalidTolerance {
        /// The rejected tolerance.
        tolerance: f64,
    },
    /// The gradient function returned the wrong number of entries.
    GradientLength {
        /// Number of coordinates in the point.
        expected: usize,
        /// Number of entries in the gradient.
        found: usize,
    },
    /// The gradient function failed.
    Gradient {
        /// Number of steps already taken.
        step: usize,
        /// Why the gradient failed.
        source: GradientError,
    },
}

impl fmt::Display for DescentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLearningRate { learning_rate } => write!(
                f,
                "learning rate must be finite and greater than zero (got {learning_rate})"
            ),
            Self::InvalidTolerance { tolerance } => write!(
                f,
                "tolerance must be finite and not negative (got {tolerance})"
            ),
            Self::GradientLength { expected, found } => write!(
                f,
                "gradient has {found} entries but the point has {expected} coordinates"
            ),
            Self::Gradient { step, source } => {
                write!(f, "gradient failed after {step} steps: {source}")
            }
        }
    }
}

impl std::error::Error for DescentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gradient { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Moves `point` one step against `gradient`, in place.
///
/// # Panics
///
/// Panics if the two slices have different lengths.
///
/// # Examples
///
/// ```
/// let mut point = [1.0, 2.0];
/// deriva_core::descent_step(&mut point, &[2.0, -4.0], 0.25);
/// assert_eq!(point, [0.5, 3.0]);
/// ```
pub fn descent_step(point: &mut [f64], gradient: &[f64], learning_rate: f64) {
    assert_eq!(
        point.len(),
        gradient.len(),
        "point and gradient must have the same length"
    );
    for (coordinate, partial) in point.iter_mut().zip(gradient) {
        *coordinate -= learning_rate * partial;
    }
}

/// Minimises `f` by gradient descent from `start`.
///
/// `gradient(x)` must return the gradient of `f` at `x`, one entry per
/// coordinate. Divergence is an outcome, reported as
/// [`StopReason::Diverged`], rather than an error.
///
/// # Errors
///
/// Returns a [`DescentError`] when a setting is invalid, or when the gradient
/// function fails or returns the wrong number of entries.
///
/// # Examples
///
/// ```
/// use deriva_core::{DescentSettings, StopReason, central_gradient, gradient_descent};
///
/// let bowl = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
/// let settings = DescentSettings { learning_rate: 0.1, max_steps: 200, tolerance: 1e-6 };
/// let report = gradient_descent(bowl, |p| central_gradient(bowl, p, 1e-5), &[3.0, -4.0], settings)?;
/// assert_eq!(report.stop, StopReason::Converged);
/// assert!(report.value() < 1e-12);
/// # Ok::<(), deriva_core::DescentError>(())
/// ```
pub fn gradient_descent<F, G>(
    f: F,
    gradient: G,
    start: &[f64],
    settings: DescentSettings,
) -> Result<DescentReport, DescentError>
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> Result<Vec<f64>, GradientError>,
{
    validate(settings)?;

    let mut point = start.to_vec();
    let mut history = vec![f(&point)];

    let stop = loop {
        let steps = history.len() - 1;
        if !history[steps].is_finite() || !all_finite(&point) {
            break StopReason::Diverged;
        }

        let slope = gradient(&point).map_err(|source| DescentError::Gradient {
            step: steps,
            source,
        })?;
        if slope.len() != point.len() {
            return Err(DescentError::GradientLength {
                expected: point.len(),
                found: slope.len(),
            });
        }
        if !all_finite(&slope) {
            break StopReason::Diverged;
        }
        if norm(&slope) <= settings.tolerance {
            break StopReason::Converged;
        }
        if steps == settings.max_steps {
            break StopReason::StepLimit;
        }

        descent_step(&mut point, &slope, settings.learning_rate);
        history.push(f(&point));
    };

    Ok(DescentReport {
        point,
        stop,
        history,
    })
}

/// Checks the settings before any work is done.
fn validate(settings: DescentSettings) -> Result<(), DescentError> {
    let DescentSettings {
        learning_rate,
        tolerance,
        ..
    } = settings;
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err(DescentError::InvalidLearningRate { learning_rate });
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(DescentError::InvalidTolerance { tolerance });
    }
    Ok(())
}

/// True when no entry is NaN or infinite.
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    /// f(x) = x², whose update is x ← (1 - 2η)x.
    fn square(p: &[f64]) -> f64 {
        p[0] * p[0]
    }

    fn square_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
        Ok(vec![2.0 * p[0]])
    }

    fn settings(learning_rate: f64) -> DescentSettings {
        DescentSettings {
            learning_rate,
            max_steps: 100,
            tolerance: 1e-6,
        }
    }

    #[test]
    fn step_moves_against_the_gradient() {
        let mut point = [1.0, 2.0];
        descent_step(&mut point, &[2.0, -4.0], 0.25);
        assert_eq!(point, [0.5, 3.0]);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn step_panics_when_lengths_differ() {
        descent_step(&mut [1.0, 2.0], &[1.0], 0.1);
    }

    #[test]
    fn a_rate_of_one_quarter_halves_x_every_step() {
        // x_k = 0.5^k, and 2·0.5^k first falls to 1e-6 or below at k = 21.
        let report = gradient_descent(square, square_gradient, &[1.0], settings(0.25)).unwrap();
        assert_eq!(report.stop, StopReason::Converged);
        assert_eq!(report.steps(), 21);
        assert_eq!(report.point, vec![0.5_f64.powi(21)]);
    }

    #[test]
    fn a_rate_of_one_half_lands_on_the_minimum_in_one_step() {
        let report = gradient_descent(square, square_gradient, &[3.0], settings(0.5)).unwrap();
        assert_eq!(report.stop, StopReason::Converged);
        assert_eq!(report.history, vec![9.0, 0.0]);
    }

    #[test]
    fn a_rate_of_one_bounces_forever() {
        let report = gradient_descent(square, square_gradient, &[3.0], settings(1.0)).unwrap();
        assert_eq!(report.stop, StopReason::StepLimit);
        assert_eq!(report.steps(), 100);
        assert!(report.history.iter().all(|&value| value == 9.0));
    }

    #[test]
    fn a_rate_above_one_diverges() {
        // x doubles in size each step: x² overflows once |x| reaches 2^512.
        let settings = DescentSettings {
            max_steps: 10_000,
            ..settings(1.5)
        };
        let report = gradient_descent(square, square_gradient, &[1.0], settings).unwrap();
        assert_eq!(report.stop, StopReason::Diverged);
        assert_eq!(report.steps(), 512);
        assert_eq!(report.value(), f64::INFINITY);
    }

    #[test]
    fn a_non_finite_gradient_is_divergence() {
        let nan = |_: &[f64]| Ok(vec![f64::NAN]);
        let report = gradient_descent(square, nan, &[1.0], settings(0.1)).unwrap();
        assert_eq!(report.stop, StopReason::Diverged);
        assert_eq!(report.steps(), 0);
    }

    #[test]
    fn starting_at_the_minimum_takes_no_steps() {
        let report = gradient_descent(square, square_gradient, &[0.0], settings(0.1)).unwrap();
        assert_eq!(report.stop, StopReason::Converged);
        assert_eq!(report.steps(), 0);
    }

    #[test]
    fn rejects_invalid_settings() {
        for learning_rate in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                gradient_descent(square, square_gradient, &[1.0], settings(learning_rate)),
                Err(DescentError::InvalidLearningRate { .. })
            ));
        }
        for tolerance in [-1e-6, f64::NAN, f64::INFINITY] {
            let settings = DescentSettings {
                tolerance,
                ..settings(0.1)
            };
            assert!(matches!(
                gradient_descent(square, square_gradient, &[1.0], settings),
                Err(DescentError::InvalidTolerance { .. })
            ));
        }
        // Zero is allowed: stop only when the gradient is exactly zero.
        let exact = DescentSettings {
            tolerance: 0.0,
            ..settings(0.1)
        };
        let report = gradient_descent(square, square_gradient, &[0.0], exact).unwrap();
        assert_eq!(report.stop, StopReason::Converged);
    }

    #[test]
    fn rejects_a_gradient_of_the_wrong_length() {
        let two = |_: &[f64]| Ok(vec![1.0, 1.0]);
        assert_eq!(
            gradient_descent(square, two, &[1.0], settings(0.1)),
            Err(DescentError::GradientLength {
                expected: 1,
                found: 2
            })
        );
    }

    #[test]
    fn gradient_failures_keep_their_cause() {
        let broken = |_: &[f64]| Err(GradientError::EmptyPoint);
        let error = gradient_descent(square, broken, &[1.0], settings(0.1)).unwrap_err();
        assert_eq!(
            error,
            DescentError::Gradient {
                step: 0,
                source: GradientError::EmptyPoint
            }
        );
        assert!(error.source().is_some());
        assert!(error.to_string().contains("after 0 steps"), "{error}");
    }
}
```

:::

### Run the unit tests

```bash
cargo test -p deriva-core --lib descent::
```

```text
running 11 tests
test descent::tests::a_non_finite_gradient_is_divergence ... ok
test descent::tests::a_rate_of_one_quarter_halves_x_every_step ... ok
test descent::tests::rejects_invalid_settings ... ok
test descent::tests::a_rate_of_one_half_lands_on_the_minimum_in_one_step ... ok
test descent::tests::gradient_failures_keep_their_cause ... ok
test descent::tests::rejects_a_gradient_of_the_wrong_length ... ok
test descent::tests::starting_at_the_minimum_takes_no_steps ... ok
test descent::tests::step_moves_against_the_gradient ... ok
test descent::tests::a_rate_of_one_bounces_forever ... ok
test descent::tests::a_rate_above_one_diverges ... ok
test descent::tests::step_panics_when_lengths_differ - should panic ... ok

test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 26 filtered out; finished in 0.00s
```

For $f(x) = x^2$ the curvature is $c = 2$, so $x \leftarrow (1 - 2\eta)x$, and the tests check four of the five rows of the [theory's table](/course/theory/05-gradients#learning-rate); the "overshoots but still converges" row appears for $y$ at rate 0.09 in the integration tests and the example. In these tests every factor is a power of two or a small whole number, so the assertions are exact:

| $\eta$ | Factor | Test asserts |
| --- | --- | --- |
| $0.25$ | $0.5$ | Exactly 21 steps, because $2 \cdot 0.5^{21} \approx 9.5 \times 10^{-7}$ is the first gradient at or below $10^{-6}$ |
| $0.5$ | $0$ | One step, landing exactly on the minimum |
| $1$ | $-1$ | 100 steps, with the value stuck at 9 |
| $1.5$ | $-2$ | Overflow at step 512, because $(2^{512})^2 = 2^{1024}$ is too large for `f64` |

## Step 3 — Integration tests

**Why.** Check the theory through the public API: the stability limit, steady decrease, agreement between gradients, and a genuinely difficult function.

Two functions appear here and in the example. The **bowl** $x^2 + 10y^2$ has constant curvatures 2 and 20. The **Rosenbrock function**

$$
f(x, y) = (1 - x)^2 + 100\,(y - x^2)^2
$$

is a standard test problem that [H. H. Rosenbrock used in his 1960 paper](https://doi.org/10.1093/comjnl/3.3.175). Its minimum is 0 at $(1, 1)$, at the end of a curved valley with steep walls and an almost flat floor. With $s = y - x^2$, the chain rule gives

$$
\frac{\partial f}{\partial x} = -2(1 - x) - 400\,x\,s \qquad\qquad \frac{\partial f}{\partial y} = 200\,s
$$

A formula derived by hand can be wrong, so the first test compares it with `central_gradient`. This is **gradient checking**. It uses a *relative* error,

$$
\frac{\lVert \text{analytic} - \text{numerical} \rVert}{\lVert \text{analytic} \rVert + \lVert \text{numerical} \rVert}
$$

because an absolute error of $10^{-4}$ is excellent for a gradient of length $1000$ and terrible for one of length $10^{-3}$. Where both gradients are exactly zero this ratio is `NaN`, so a gradient check should avoid critical points.

| Primitive | Why here |
| --- | --- |
| `history.windows(2)` | Overlapping pairs `[a, b]`, `[b, c]`, …, to test that each value is below the one before |
| `.unwrap_err()` / `matches!` | Assert on the failure itself |
| A closure capturing nothing, `\|p: &[f64]\| central_gradient(bowl, p, 1e-5)` | Adapts a three-argument function to the one-argument gradient the optimizer expects · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternative not chosen:* asserting exact step counts here. Those would also detect harmless rewrites of the arithmetic; the exact unit tests above already pin the algorithm down.

::: code-group

```rust [crates/deriva-core/tests/gradient_descent.rs]
//! Integration tests for gradient descent, using only the public API.
//!
//! They check the claims of the theory: the convergence condition on the
//! learning rate, the steady decrease of the function, and that a hand-written
//! gradient and a numerical one lead to the same place.
//!
//! Theory: docs/course/theory/05-gradients.md
//! Implementation lesson: docs/course/implementation/03-gradient-descent.md

use deriva_core::{
    DescentError, DescentReport, DescentSettings, GradientError, StopReason, central_gradient,
    gradient_descent, norm,
};

/// f(x, y) = x² + 10y². Its minimum is 0, at (0, 0).
fn bowl(p: &[f64]) -> f64 {
    p[0] * p[0] + 10.0 * p[1] * p[1]
}

fn bowl_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    Ok(vec![2.0 * p[0], 20.0 * p[1]])
}

/// f(x, y) = (1 - x)² + 100(y - x²)². Its minimum is 0, at (1, 1).
fn rosenbrock(p: &[f64]) -> f64 {
    (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2)
}

fn rosenbrock_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    let inner = p[1] - p[0] * p[0];
    Ok(vec![
        -2.0 * (1.0 - p[0]) - 400.0 * p[0] * inner,
        200.0 * inner,
    ])
}

fn descend_bowl(learning_rate: f64, max_steps: usize) -> DescentReport {
    let settings = DescentSettings {
        learning_rate,
        max_steps,
        tolerance: 1e-6,
    };
    gradient_descent(bowl, bowl_gradient, &[10.0, 1.0], settings).unwrap()
}

#[test]
fn analytic_gradients_pass_a_gradient_check() {
    for point in [[10.0, 1.0], [-1.2, 1.0], [0.3, -0.8]] {
        let pairs = [
            (bowl_gradient(&point), central_gradient(bowl, &point, 1e-5)),
            (
                rosenbrock_gradient(&point),
                central_gradient(rosenbrock, &point, 1e-5),
            ),
        ];
        for (analytic, numerical) in pairs {
            let (analytic, numerical) = (analytic.unwrap(), numerical.unwrap());
            let difference: Vec<f64> = analytic
                .iter()
                .zip(&numerical)
                .map(|(a, n)| a - n)
                .collect();
            let relative = norm(&difference) / (norm(&analytic) + norm(&numerical));
            assert!(relative < 1e-6, "at {point:?}: relative error {relative:e}");
        }
    }
}

#[test]
fn small_rates_decrease_the_function_at_every_step() {
    for learning_rate in [0.01, 0.05, 0.09] {
        let report = descend_bowl(learning_rate, 200);
        assert!(
            report.history.windows(2).all(|pair| pair[1] < pair[0]),
            "rate {learning_rate} increased the function"
        );
    }
}

#[test]
fn the_stability_limit_is_where_the_theory_puts_it() {
    // The steepest curvature is 20, so the limit is 2 / 20 = 0.1.
    assert_eq!(descend_bowl(0.099, 10_000).stop, StopReason::Converged);
    let above = descend_bowl(0.101, 10_000);
    assert!(
        above.value() > above.history[0],
        "value was {}",
        above.value()
    );
}

#[test]
fn far_above_the_limit_the_numbers_overflow() {
    let report = descend_bowl(0.2, 10_000);
    assert_eq!(report.stop, StopReason::Diverged);
}

#[test]
fn a_numerical_gradient_reaches_the_same_minimum() {
    let settings = DescentSettings {
        learning_rate: 0.05,
        max_steps: 1000,
        tolerance: 1e-6,
    };
    let numerical = |p: &[f64]| central_gradient(bowl, p, 1e-5);
    let report = gradient_descent(bowl, numerical, &[10.0, 1.0], settings).unwrap();
    assert_eq!(report.stop, StopReason::Converged);
    assert!(norm(&report.point) < 1e-6);
}

#[test]
fn rosenbrock_is_solved_with_patience() {
    let settings = DescentSettings {
        learning_rate: 0.001,
        max_steps: 100_000,
        tolerance: 1e-6,
    };
    let report = gradient_descent(rosenbrock, rosenbrock_gradient, &[-1.2, 1.0], settings).unwrap();
    assert_eq!(report.stop, StopReason::Converged);
    assert!((report.point[0] - 1.0).abs() < 1e-5);
    assert!((report.point[1] - 1.0).abs() < 1e-5);
}

#[test]
fn a_diverging_descent_breaks_the_numerical_gradient_first() {
    // Once |y| is huge, a fixed step of 1e-5 no longer changes it.
    let settings = DescentSettings {
        learning_rate: 0.2,
        max_steps: 10_000,
        tolerance: 1e-6,
    };
    let numerical = |p: &[f64]| central_gradient(bowl, p, 1e-5);
    let result = gradient_descent(bowl, numerical, &[10.0, 1.0], settings);
    assert!(
        matches!(result, Err(DescentError::Gradient { .. })),
        "got {result:?}"
    );
}
```

:::

```bash
cargo test -p deriva-core --test gradient_descent
```

```text
running 7 tests
test a_diverging_descent_breaks_the_numerical_gradient_first ... ok
test analytic_gradients_pass_a_gradient_check ... ok
test far_above_the_limit_the_numbers_overflow ... ok
test a_numerical_gradient_reaches_the_same_minimum ... ok
test small_rates_decrease_the_function_at_every_step ... ok
test the_stability_limit_is_where_the_theory_puts_it ... ok
test rosenbrock_is_solved_with_patience ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

## Step 4 — The runnable experiment

**Why.** To watch convergence, oscillation and divergence. Register the example (the complete file, with one more `[[example]]` section):

::: code-group

```toml [examples/Cargo.toml]
# Runnable learning examples.
#
# Examples live in numbered folders that follow the course order. Because a
# virtual workspace root cannot own examples, this small package registers each
# example so it can be run from the repository root:
#
#     cargo run --example numerical_derivative
#     cargo run --example numerical_gradient
#     cargo run --example gradient_descent
[package]
name = "deriva-examples"
description = "Runnable examples that accompany the Deriva course."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish = false

[lib]
path = "lib.rs"

[dependencies]
deriva-core = { path = "../crates/deriva-core" }

[[example]]
name = "numerical_derivative"
path = "01-foundations/numerical_derivative.rs"

[[example]]
name = "numerical_gradient"
path = "01-foundations/numerical_gradient.rs"

[[example]]
name = "gradient_descent"
path = "01-foundations/gradient_descent.rs"

[lints]
workspace = true
```

:::

::: code-group

```rust [examples/01-foundations/gradient_descent.rs]
//! # Example: gradient descent and the learning rate
//!
//! **Demonstrates:** minimising a quadratic bowl with several learning rates,
//! minimising the Rosenbrock function, and how divergence reaches you with a
//! hand-written gradient and with a numerical one.
//!
//! **Theory:** `docs/course/theory/05-gradients.md`
//!
//! **Implementation lesson:** `docs/course/implementation/03-gradient-descent.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example gradient_descent
//! ```
//!
//! **Experiment:** change the learning rates and predict, before running,
//! which will converge.

use deriva_core::{
    DescentError, DescentSettings, GradientError, StopReason, central_gradient, descent_step,
    gradient_descent,
};

/// f(x, y) = x² + 10y²: a bowl, ten times steeper in y than in x.
fn bowl(p: &[f64]) -> f64 {
    p[0] * p[0] + 10.0 * p[1] * p[1]
}

fn bowl_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    Ok(vec![2.0 * p[0], 20.0 * p[1]])
}

/// f(x, y) = (1 - x)² + 100(y - x²)²: a curved, nearly flat valley.
///
/// Only `*`, `+` and `-` are used, so every platform prints the same digits.
fn rosenbrock(p: &[f64]) -> f64 {
    let along = 1.0 - p[0];
    let across = p[1] - p[0] * p[0];
    along * along + 100.0 * across * across
}

fn rosenbrock_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    let across = p[1] - p[0] * p[0];
    Ok(vec![
        -2.0 * (1.0 - p[0]) - 400.0 * p[0] * across,
        200.0 * across,
    ])
}

fn name(stop: StopReason) -> &'static str {
    match stop {
        StopReason::Converged => "converged",
        StopReason::StepLimit => "step limit",
        StopReason::Diverged => "diverged",
    }
}

fn main() -> Result<(), DescentError> {
    first_steps();
    learning_rates()?;
    valley()?;
    failure_modes()
}

/// Prints y over the first steps for three learning rates.
fn first_steps() {
    println!("1. Bowl x^2 + 10y^2 from (10, 1): the first values of y");
    for learning_rate in [0.04, 0.09, 0.11] {
        let mut point = vec![10.0, 1.0];
        print!("   rate {learning_rate:<5}");
        for _ in 0..6 {
            print!(" {:>8.4}", point[1]);
            let gradient = [2.0 * point[0], 20.0 * point[1]];
            descent_step(&mut point, &gradient, learning_rate);
        }
        println!();
    }
    println!();
}

/// Runs the bowl to completion for a range of learning rates.
fn learning_rates() -> Result<(), DescentError> {
    println!("2. The same bowl, run until |gradient| <= 1e-6 (at most 5000 steps)");
    println!(
        "   {:>6}  {:<10}  {:>5}  {:>10}",
        "rate", "stopped", "steps", "final f"
    );
    for learning_rate in [0.001, 0.01, 0.05, 0.09, 0.099, 0.1, 0.11, 0.2] {
        let settings = DescentSettings {
            learning_rate,
            max_steps: 5000,
            tolerance: 1e-6,
        };
        let report = gradient_descent(bowl, bowl_gradient, &[10.0, 1.0], settings)?;
        println!(
            "   {:>6}  {:<10}  {:>5}  {:>10.2e}",
            learning_rate,
            name(report.stop),
            report.steps(),
            report.value()
        );
    }
    println!();
    Ok(())
}

/// Follows the Rosenbrock valley, sampling the recorded history.
fn valley() -> Result<(), DescentError> {
    println!("3. Rosenbrock from (-1.2, 1), |gradient| <= 1e-6 (at most 100000 steps)");
    for learning_rate in [0.0005, 0.001, 0.002, 0.005] {
        let settings = DescentSettings {
            learning_rate,
            max_steps: 100_000,
            tolerance: 1e-6,
        };
        let report = gradient_descent(rosenbrock, rosenbrock_gradient, &[-1.2, 1.0], settings)?;
        println!(
            "   rate {:<6}  {:<10} after {:>6} steps, f = {:.3e}",
            learning_rate,
            name(report.stop),
            report.steps(),
            report.value()
        );
        if learning_rate == 0.001 {
            for step in [0, 10, 100, 1000, 10_000, report.steps()] {
                println!("      step {:>6}  f = {:.6e}", step, report.history[step]);
            }
            println!(
                "      final point ({:.9}, {:.9})",
                report.point[0], report.point[1]
            );
        }
    }
    println!();
    Ok(())
}

/// Shows the same divergence through two kinds of gradient.
fn failure_modes() -> Result<(), DescentError> {
    println!("4. Rate 0.2 on the bowl, seen through two gradients");
    let settings = DescentSettings {
        learning_rate: 0.2,
        max_steps: 5000,
        tolerance: 1e-6,
    };
    let report = gradient_descent(bowl, bowl_gradient, &[10.0, 1.0], settings)?;
    println!(
        "   by hand:   {} after {} steps, f = {}",
        name(report.stop),
        report.steps(),
        report.value()
    );
    let numerical = |p: &[f64]| central_gradient(bowl, p, 1e-5);
    match gradient_descent(bowl, numerical, &[10.0, 1.0], settings) {
        Ok(report) => println!("   numerical: {}", name(report.stop)),
        Err(error) => println!("   numerical: {error}"),
    }
    Ok(())
}
```

:::

- The example uses `descent_step` directly in part 1, to print each intermediate point, and the full optimizer in parts 2–4.
- It squares by multiplying and uses no library functions such as `sin`, so the results do not depend on a platform's maths library.
- *Alternative not chosen:* measuring time. Step counts are deterministic and answer the question; timing belongs in Part V.

```bash
cargo run --example gradient_descent
```

::: code-group

```text [Output of: cargo run --quiet --example gradient_descent]
1. Bowl x^2 + 10y^2 from (10, 1): the first values of y
   rate 0.04    1.0000   0.2000   0.0400   0.0080   0.0016   0.0003
   rate 0.09    1.0000  -0.8000   0.6400  -0.5120   0.4096  -0.3277
   rate 0.11    1.0000  -1.2000   1.4400  -1.7280   2.0736  -2.4883

2. The same bowl, run until |gradient| <= 1e-6 (at most 5000 steps)
     rate  stopped     steps     final f
    0.001  step limit   5000     2.02e-7
     0.01  converged     833    2.41e-13
     0.05  converged     160    2.28e-13
     0.09  converged      85    2.23e-13
    0.099  converged     833    2.41e-14
      0.1  step limit   5000      1.00e1
     0.11  diverged     1941         inf
      0.2  diverged      322         inf

3. Rosenbrock from (-1.2, 1), |gradient| <= 1e-6 (at most 100000 steps)
   rate 0.0005  converged  after  64166 steps, f = 1.252e-12
   rate 0.001   converged  after  32076 steps, f = 1.252e-12
      step      0  f = 2.420000e1
      step     10  f = 4.092474e0
      step    100  f = 3.801889e0
      step   1000  f = 4.535290e-1
      step  10000  f = 5.852761e-5
      step  32076  f = 1.251724e-12
      final point (0.999998882, 0.999997760)
   rate 0.002   step limit after 100000 steps, f = 1.250e-3
   rate 0.005   step limit after 100000 steps, f = 7.880e-1

4. Rate 0.2 on the bowl, seen through two gradients
   by hand:   diverged after 322 steps, f = inf
   numerical: gradient failed after 24 steps: coordinate 1: step h = 1e-5 is too small to change x = 3.329672067427097e11 in f64 arithmetic
```

:::

### Reading part 1: three behaviours

The factor for $y$ is $1 - 20\eta$. At $\eta = 0.04$ it is $0.2$: a smooth slide. At $0.09$ it is $-0.8$: the sign flips each step, but the size shrinks. At $0.11$ it is $-1.2$: **each overshoot lands farther away than it started**. The printed values are the powers of those factors.

### Reading part 2: the limit at 0.1

- **Too small.** `0.001` uses all 5000 steps and is still not there.
- **Best.** Among these rates, `0.09` needs the fewest steps. Theory: the slowest of the two factors, $|1 - 2\eta|$ and $|1 - 20\eta|$, decides. They are equal when $1 - 2\eta = 20\eta - 1$, giving $\eta = 1/11 \approx 0.0909$ and a factor of $9/11$.
- **`0.05`** kills $y$ in one step (factor essentially 0), yet takes 160 steps, because $x$ shrinks by only $0.9$ per step.
- **`0.099`** converges, slowly, because $y$'s factor is $-0.98$.
- **`0.1`** is the limit. $y$ bounces between about $1$ and $-1$ forever, so $f$ stays at about 10.
- **`0.11` and `0.2`** diverge. The values grow until `f64` overflows to infinity. At `0.2` the factor is $-3$, so overflow arrives sooner.

### Reading part 3: the valley

From $f = 24.2$ the first ten steps fall to about $4.1$: down the valley wall. The following thousands crawl along the floor. With rate 0.001 it takes 32,076 steps, and half the rate takes almost exactly twice as many.

**Why `0.002` fails.** At $(1, 1)$ the largest curvature is about $1001.6$, so the local limit is $2 / 1001.6 \approx 0.001997$. At `0.002` the point approaches, but cannot settle: the last recorded values alternate between `1.255e-3` and `1.250e-3`. At `0.005` they alternate between `0.717` and `0.788`. These are two-step cycles across the valley. Neither explodes, which a quadratic could not do above its limit: here the curvature varies with position. So divergence is not the only failure. **"Step limit" with a value that no longer improves also means the rate is too large.**

**The final point** is about $(0.9999989, 0.9999978)$, not $(1, 1)$. The *gradient* is below $10^{-6}$ there, but along an almost flat floor a tiny gradient is compatible with a noticeably larger distance from the minimum. Convergence means the stopping test passed, no more.

### Reading part 4: divergence seen through a numerical gradient {#numerical-divergence}

Both runs diverge identically at first. The hand-written gradient keeps working until $f$ overflows, after 322 steps. The numerical gradient gives up after 24 steps: by then $|y| \approx 3.3 \times 10^{11}$, and a step of $10^{-5}$ no longer changes such a number, so lesson 1's `StepTooSmall` check fires. The message looks like a problem with `h`. The real cause is the learning rate. **When a numerical check complains during optimization, look at the size of the point first.**

## Step 5 — Check everything

```bash
scripts/check.sh
```

It must end with `All Rust checks passed.` The library now has 37 unit tests, 23 integration tests (9 + 7 + 7) and 8 doc tests.

## Experiments

1. **Find the best rate** for $x^2 + 10y^2$ by trying several values near $1/11$.
2. **Condition number.** Replace 10 with 100, and choose $\eta = 1/(1 + 100)$. How many steps ([experiment 10](/course/practice/numerical-accuracy-experiments#experiment-10))?
3. **Biased gradients.** Descend with `forward_gradient` and $h = 0.1$. Predict where it stops ([experiment 11](/course/practice/numerical-accuracy-experiments#experiment-11)).
4. **Two valleys.** Minimise $x^4 - 2x^2 + 0.3x$ from several starts ([experiment 12](/course/practice/numerical-accuracy-experiments#experiment-12)).
5. **A saddle.** Run $x^2 - y^2$ from $(1, 0)$ and from $(1, 10^{-10})$ with $\eta = 0.1$. Explain the difference.

## Common mistakes and debugging

The compiler messages were captured from real attempts.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| ``error[E0594]: cannot assign to `*c`, which is behind a `&` reference`` | `iter()` used where elements are modified | Use `iter_mut()` |
| ``error[E0596]: cannot borrow `p` as mutable, as it is not declared as mutable`` | Missing `mut` on the variable | `let mut p = …` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| ``error[E0502]: cannot borrow `p` as mutable because it is also borrowed as immutable`` | A reference into the point is still in use after the step | Copy the number: `let first = p[0];` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| The value *rises* every step, even with a tiny rate | `+=` instead of `-=` | `step_moves_against_the_gradient` catches this |
| `diverged`, or a value stuck high | Learning rate above the local $2/c$ | Reduce it, for example by 10 |
| `step limit`, still falling slowly | Rate too small, or a large condition number | Raise the rate, or allow more steps |
| `coordinate …: step h = … is too small` mid-run | Often divergence, not a bad `h` | See [part 4](#numerical-divergence) |
| Converges immediately at a point that is not a minimum | A saddle, a maximum or a plateau: the gradient is zero there | Start elsewhere |

## Completion criteria

- [ ] `scripts/check.sh` passes, and the example's output matches.
- [ ] You can derive the limit $\eta < 0.1$ for the bowl without notes.
- [ ] You can explain why `0.05` is slower than `0.09` although it solves $y$ instantly.
- [ ] You can explain each `StopReason`, and why divergence is not an error.
- [ ] You can explain why the numerical run failed with `StepTooSmall`.
- [ ] You can say why "converged" does not mean "at the minimum".

## Next

- Explore the same behaviour visually: [Gradient Explorer](/visual-lab/gradient-explorer).
- Continue to [Foundations Exercises](/course/practice/foundations-exercises).
- Then Part II, Automatic Differentiation, computes exact gradients without any step $h$.

New terms from this lesson: [gradient checking](/glossary/g-m#gradient-checking), [Rosenbrock function](/glossary/n-r#rosenbrock-function), [struct update syntax](/glossary/s-z#struct-update-syntax), [optimizer](/glossary/n-r#optimizer).

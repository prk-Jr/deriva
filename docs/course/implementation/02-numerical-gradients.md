---
track: implementation
lesson: Part I · Implementation lesson 2
status: available
prerequisites:
  - text: Partial Derivatives
    link: /course/theory/04-partial-derivatives
  - text: Gradients
    link: /course/theory/05-gradients
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
companions:
  - text: The Chain Rule
    link: /course/theory/03-the-chain-rule
  - text: Partial Derivatives
    link: /course/theory/04-partial-derivatives
  - text: Gradients
    link: /course/theory/05-gradients
---

# Numerical Gradients

<LessonMeta />

Lesson 1 built a tool that finds the slope of a function of one number. Here you extend it to functions of any number of inputs. The central idea needs almost no new numerical code: **a partial derivative is an ordinary derivative of a slice of the function**, so the functions you already have do the work.

## Learning objective

Add a `gradient` module to `deriva-core` that:

- estimates every partial derivative of `f: &[f64] -> f64`, with forward or central differences,
- reuses lesson 1's formulas and validation rather than repeating them, and
- says *which* input failed, and why, when an estimate is impossible.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Partial derivatives and "hold the others fixed" | [Partial Derivatives §2–3](/course/theory/04-partial-derivatives#holding-fixed) |
| Estimating a partial derivative | [Partial Derivatives §7](/course/theory/04-partial-derivatives#numerical) |
| The gradient, its length, steepest ascent | [Gradients §2–4](/course/theory/05-gradients#the-gradient) |
| Slices, `Vec`, borrowing, iterators | [Gradients §8](/course/theory/05-gradients#rust) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Closures, generics, `Result`, tests | [Rust Building Blocks](/course/theory/08-rust-building-blocks) |
| The existing library | [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives), finished, with `scripts/check.sh` passing |

**Tools:** the same as lesson 1. There are no new dependencies. The output below was produced with Rust 1.99.1 on macOS (Apple Silicon).

## What you will build

```text
deriva/
├── crates/deriva-core/
│   ├── src/
│   │   ├── lib.rs                     ← step 1: replaced
│   │   └── gradient.rs                ← step 2: new
│   └── tests/
│       └── numerical_gradients.rs     ← step 3: new
└── examples/
    ├── Cargo.toml                     ← step 4: replaced
    └── 01-foundations/
        └── numerical_gradient.rs      ← step 4: new
```

```rust
// Overview only. The full code is in step 2.
pub fn forward_gradient<F: Fn(&[f64]) -> f64>(f: F, x: &[f64], h: f64) -> Result<Vec<f64>, GradientError>;
pub fn central_gradient<F: Fn(&[f64]) -> f64>(f: F, x: &[f64], h: f64) -> Result<Vec<f64>, GradientError>;
pub fn norm(vector: &[f64]) -> f64;
pub enum GradientError { EmptyPoint, Coordinate { index: usize, source: DerivativeError } }
```

## Step 1 — The crate root: `lib.rs`

**Why.** The crate root must declare the new module and re-export its public items. Everything lesson 1 exported is unchanged, so existing code keeps compiling.

::: code-group

```rust [crates/deriva-core/src/lib.rs]
//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! - [`differentiation`] estimates derivatives of functions with one input.
//! - [`gradient`] estimates gradients of functions with several inputs.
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

pub mod differentiation;
pub mod gradient;

pub use differentiation::{DerivativeError, central_difference, forward_difference};
pub use gradient::{GradientError, central_gradient, forward_gradient, norm};
```

:::

- The doc test now uses two error types (`DerivativeError` and `GradientError`), so its hidden last line names `Box<dyn std::error::Error>`, which can hold either. That suits a small example; the library itself keeps typed errors ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)).
- `pub use` gives short paths: callers write `deriva_core::central_gradient`.

*Alternative not chosen:* putting the new functions inside `differentiation.rs`. That file already has one job (one input), and its private helpers do not need to be shared, because the new module calls only public functions.

As in lesson 1, the crate does not compile until the next step supplies the file.

## Step 2 — The implementation: `gradient.rs`

### Design notes {#design-notes}

**Reuse through composition.** For input $i$ define $g(t) = f(x_1, \dots, t, \dots, x_n)$. Then $\frac{\partial f}{\partial x_i} = g'(x_i)$ ([Partial Derivatives §2](/course/theory/04-partial-derivatives#holding-fixed)). In code, `g` is the closure `along_axis`, and `g'` comes from `forward_difference` or `central_difference`. Five of the six lesson 1 error checks apply with no extra code, and the sixth (`NonFinitePoint`) is repeated up front for a reason explained below.

**The function takes `&[f64]`.** A slice accepts arrays and vectors of any length ([Gradients §8](/course/theory/05-gradients#slices)).

**The result is a new `Vec<f64>`.** A gradient is a fresh result the caller usually wants to keep, and its length is known only at run time.

**A copy for every evaluation.** `with_coordinate` allocates a new vector for each sample. A gradient with $n$ coordinates uses $2n$ calls and copies $n$ numbers per call, for $2n^2$ numbers copied. The caller’s point can stay borrowed immutably, so there is no need to restore a coordinate after the call.

**`2n` evaluations, even for the forward scheme.** `forward_difference` evaluates $f(\mathbf{x})$ itself every time, although that value is the same for every input. A specialised version needs only `n + 1` evaluations. We pay the difference to keep a single copy of the formula. Either way numerical gradients are for *checking* other gradients, not for training large models.

**Checking every coordinate first.** Without `check_point`, a `NaN` in input 1 would show up as a `NaN` *function value* while differentiating with respect to input 0, and the error would blame the wrong input.

**A nested error.** `GradientError::Coordinate` holds the original `DerivativeError` along with the index ([Gradients §8](/course/theory/05-gradients#error-source)).

### Primitives used in this file

| Code | What it is | Why here | Theory |
| --- | --- | --- | --- |
| `x: &[f64]` | A borrowed view of numbers | Accepts arrays and `Vec`s; cannot modify them | [Slices](/course/theory/05-gradients#slices) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `F: Fn(&[f64]) -> f64` | A generic bound on the callable | Any function of a slice; no mutation of captures | [Building Blocks §3–4](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `Vec::with_capacity(n)` | An empty vector with room for `n` items | We know the final length, so it never needs to grow | [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `x.to_vec()` | An owned copy of a slice | A scratch point we may modify | [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `x.iter().enumerate()` | Pairs of index and reference | We need the index for the error and for `with_coordinate` | [Iterators](/course/theory/05-gradients#iterators) |
| `&coordinate` in the pattern | Copies the number out of the reference | `f64` is `Copy`, so we get an `f64` rather than an `&f64` | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `let along_axis = \|t: f64\| …` | A closure capturing `f`, `x` and `index` | Captured means held fixed | [Partial Derivatives §7](/course/theory/04-partial-derivatives#numerical) |
| `map_err(…)?` | Converts the error, then returns early | Adds the index to the cause | [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `enum Scheme` (private) | A choice between two formulas | One loop serves both public functions | [Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `.map(…).sum::<f64>()` | A lazy transformation, then a total | The sum of squares in `norm` | [Iterators](/course/theory/05-gradients#iterators) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `fn source(&self)` | A method of `std::error::Error` | Lets tools print the chain of causes | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |

### Alternatives not chosen

| Alternative | Why not |
| --- | --- |
| One scratch `Vec`, changed and restored around each call | Faster, but the `Fn` closure given to `central_difference` may not mutate what it captures. It would need a `RefCell` or a second copy of the formula. |
| Writing into a caller's `&mut [f64]` | Avoids one allocation per gradient, but every caller must prepare a buffer of the right length · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `[f64; N]` with a const generic | Compile-time dimension checks, but most model sizes are known only at run time |
| Passing the method as a generic function argument | A generic function such as `central_difference` cannot be passed for *every* closure type at once; a two-variant enum is simpler |
| `Vec<Result<f64, DerivativeError>>` | Reports every failure, but every caller must unpack it. The first failure is enough. |
| Choosing `h` per coordinate | Better when inputs differ greatly in size, but hides the choice of `h`. [Experiment 9](/course/practice/numerical-accuracy-experiments#experiment-9) measures the cost. |

### The file

::: code-group

```rust [crates/deriva-core/src/gradient.rs]
//! Numerical gradients of functions with several inputs.
//!
//! A function of several inputs, `f(x₁, …, xₙ)`, has one *partial derivative*
//! per input: the rate of change of `f` when that input moves and every other
//! input is held fixed. The list of all of them is the **gradient**.
//!
//! Holding every input but one fixed leaves an ordinary function of one
//! number:
//!
//! ```text
//! g(t) = f(x₁, …, t, …, xₙ)        (t replaces the input at one index)
//! ```
//!
//! and the partial derivative at that index is simply `g'(xᵢ)`. This module
//! therefore builds `g` for each index and hands it to the one-input functions
//! in [`differentiation`](crate::differentiation), so their formulas and
//! their validation exist in one place only.
//!
//! | Function | Built on | `f` evaluations for `n` inputs |
//! | --- | --- | --- |
//! | [`forward_gradient`] | [`forward_difference`] | `2n` |
//! | [`central_gradient`] | [`central_difference`] | `2n` |
//!
//! A specialised forward gradient could evaluate `f(x)` once and reuse it,
//! needing only `n + 1` evaluations. This version favours reuse over speed.
//!
//! Course: `docs/course/implementation/02-numerical-gradients.md`.

use std::fmt;

use crate::differentiation::{DerivativeError, central_difference, forward_difference};

/// Reasons a numerical gradient cannot be computed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientError {
    /// The point has no coordinates, so there is nothing to differentiate
    /// with respect to.
    EmptyPoint,
    /// The partial derivative for one coordinate could not be estimated.
    Coordinate {
        /// Position of the coordinate in the point, counting from 0.
        index: usize,
        /// Why the one-input derivative failed.
        source: DerivativeError,
    },
}

impl fmt::Display for GradientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPoint => write!(f, "cannot take a gradient at a point with no coordinates"),
            Self::Coordinate { index, source } => write!(f, "coordinate {index}: {source}"),
        }
    }
}

impl std::error::Error for GradientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::EmptyPoint => None,
            Self::Coordinate { source, .. } => Some(source),
        }
    }
}

/// Estimates the gradient of `f` at `x` with a forward difference per input.
///
/// The result has one entry per input: entry `i` estimates `∂f/∂xᵢ`. Each
/// entry's truncation error is proportional to `h`.
///
/// # Errors
///
/// Returns [`GradientError::EmptyPoint`] when `x` is empty, and
/// [`GradientError::Coordinate`] naming the first input whose one-input
/// derivative fails (see [`forward_difference`]).
///
/// # Examples
///
/// ```
/// use deriva_core::forward_gradient;
///
/// // f(x, y) = 2x + 3y has gradient (2, 3) everywhere.
/// let gradient = forward_gradient(|p| 2.0 * p[0] + 3.0 * p[1], &[1.0, 4.0], 0.5)?;
/// assert_eq!(gradient, vec![2.0, 3.0]);
/// # Ok::<(), deriva_core::GradientError>(())
/// ```
pub fn forward_gradient<F>(f: F, x: &[f64], h: f64) -> Result<Vec<f64>, GradientError>
where
    F: Fn(&[f64]) -> f64,
{
    gradient_with(&f, x, h, Scheme::Forward)
}

/// Estimates the gradient of `f` at `x` with a central difference per input.
///
/// The result has one entry per input: entry `i` estimates `∂f/∂xᵢ`. Each
/// entry's truncation error is proportional to `h²`.
///
/// # Errors
///
/// Returns [`GradientError::EmptyPoint`] when `x` is empty, and
/// [`GradientError::Coordinate`] naming the first input whose one-input
/// derivative fails (see [`central_difference`]).
///
/// # Examples
///
/// ```
/// use deriva_core::central_gradient;
///
/// // f(x, y) = x² + xy has gradient (2x + y, x) = (8, 3) at (3, 2).
/// let gradient = central_gradient(|p| p[0] * p[0] + p[0] * p[1], &[3.0, 2.0], 0.5)?;
/// assert_eq!(gradient, vec![8.0, 3.0]);
/// # Ok::<(), deriva_core::GradientError>(())
/// ```
pub fn central_gradient<F>(f: F, x: &[f64], h: f64) -> Result<Vec<f64>, GradientError>
where
    F: Fn(&[f64]) -> f64,
{
    gradient_with(&f, x, h, Scheme::Central)
}

/// Euclidean length of a vector: the square root of the sum of its squares.
///
/// Gradient descent uses it to ask "how steep is it here?".
///
/// Squaring is not rescaled, so extreme entries are mishandled. An entry
/// above about `1.3e154` squares to infinity, so the norm is infinite and
/// never meets a descent tolerance, although the gradient is finite. Entries
/// below about `1.5e-154` square to subnormals and lose precision, and below
/// about `1.6e-162` they square to `0`: a gradient made only of such entries
/// has norm `0`, which meets every tolerance, even `0`.
///
/// # Examples
///
/// ```
/// assert_eq!(deriva_core::norm(&[3.0, 4.0]), 5.0);
/// ```
pub fn norm(vector: &[f64]) -> f64 {
    vector.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Which one-input formula estimates each partial derivative.
#[derive(Clone, Copy)]
enum Scheme {
    Forward,
    Central,
}

/// Estimates every partial derivative of `f` at `x`.
fn gradient_with<F>(f: &F, x: &[f64], h: f64, scheme: Scheme) -> Result<Vec<f64>, GradientError>
where
    F: Fn(&[f64]) -> f64,
{
    check_point(x)?;

    let mut gradient = Vec::with_capacity(x.len());
    for (index, &coordinate) in x.iter().enumerate() {
        // g(t) = f(x with the input at `index` replaced by t)
        let along_axis = |t: f64| f(&with_coordinate(x, index, t));

        let estimate = match scheme {
            Scheme::Forward => forward_difference(along_axis, coordinate, h),
            Scheme::Central => central_difference(along_axis, coordinate, h),
        };
        let partial = estimate.map_err(|source| GradientError::Coordinate { index, source })?;
        gradient.push(partial);
    }
    Ok(gradient)
}

/// Rejects empty points, and NaN or infinite coordinates.
///
/// Every coordinate is checked before any derivative is computed. Otherwise a
/// NaN in coordinate 1 would first show up as a NaN *function value* while
/// differentiating coordinate 0, and the wrong coordinate would be blamed.
fn check_point(x: &[f64]) -> Result<(), GradientError> {
    if x.is_empty() {
        return Err(GradientError::EmptyPoint);
    }
    for (index, &coordinate) in x.iter().enumerate() {
        if !coordinate.is_finite() {
            return Err(GradientError::Coordinate {
                index,
                source: DerivativeError::NonFinitePoint { x: coordinate },
            });
        }
    }
    Ok(())
}

/// Returns a copy of `x` with the coordinate at `index` replaced by `value`.
fn with_coordinate(x: &[f64], index: usize, value: f64) -> Vec<f64> {
    let mut point = x.to_vec();
    point[index] = value;
    point
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    /// f(x, y) = x² + 3xy + 2y², with gradient (2x + 3y, 3x + 4y).
    fn quadratic(p: &[f64]) -> f64 {
        p[0] * p[0] + 3.0 * p[0] * p[1] + 2.0 * p[1] * p[1]
    }

    // ----- exactness ----------------------------------------------------
    // h = 0.5 and small integers keep every value exactly representable.

    #[test]
    fn central_gradient_is_exact_for_a_quadratic() {
        let gradient = central_gradient(quadratic, &[1.0, 2.0], 0.5).unwrap();
        assert_eq!(gradient, vec![8.0, 11.0]);
    }

    #[test]
    fn forward_gradient_overshoots_a_quadratic_in_each_coordinate() {
        // Forward in x: 2x + 3y + h = 8.5. Forward in y: 3x + 4y + 2h = 12.
        let gradient = forward_gradient(quadratic, &[1.0, 2.0], 0.5).unwrap();
        assert_eq!(gradient, vec![8.5, 12.0]);
    }

    #[test]
    fn gradient_has_one_entry_per_input() {
        let plane = |p: &[f64]| p[0] + 2.0 * p[1] + 3.0 * p[2] - 7.0;
        let point = [5.0, -1.0, 0.0];
        assert_eq!(
            forward_gradient(plane, &point, 0.5).unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            central_gradient(plane, &point, 0.5).unwrap(),
            vec![1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn other_inputs_are_held_fixed() {
        // ∂(xy)/∂x = y and ∂(xy)/∂y = x: swap the inputs, swap the gradient.
        let product = |p: &[f64]| p[0] * p[1];
        assert_eq!(
            central_gradient(product, &[2.0, 7.0], 0.5).unwrap(),
            vec![7.0, 2.0]
        );
        assert_eq!(
            central_gradient(product, &[7.0, 2.0], 0.5).unwrap(),
            vec![2.0, 7.0]
        );
    }

    #[test]
    fn with_coordinate_changes_one_entry_of_a_copy() {
        let original = [1.0, 2.0, 3.0];
        assert_eq!(with_coordinate(&original, 1, 9.0), vec![1.0, 9.0, 3.0]);
        assert_eq!(original, [1.0, 2.0, 3.0]);
    }

    // ----- validation ---------------------------------------------------

    #[test]
    fn rejects_an_empty_point() {
        let zero = |_: &[f64]| 0.0;
        assert_eq!(
            central_gradient(zero, &[], 1e-3),
            Err(GradientError::EmptyPoint)
        );
        assert_eq!(
            forward_gradient(zero, &[], 1e-3),
            Err(GradientError::EmptyPoint)
        );
    }

    #[test]
    fn names_the_non_finite_coordinate_even_when_it_is_not_first() {
        let result = central_gradient(quadratic, &[1.0, f64::NAN], 1e-3);
        assert!(
            matches!(
                result,
                Err(GradientError::Coordinate {
                    index: 1,
                    source: DerivativeError::NonFinitePoint { .. }
                })
            ),
            "got {result:?}"
        );
    }

    #[test]
    fn names_the_coordinate_whose_step_is_too_small() {
        // The same step suits 1.0 but vanishes next to 1e20.
        assert_eq!(
            central_gradient(|p| p[0] + p[1], &[1.0, 1e20], 1e-3),
            Err(GradientError::Coordinate {
                index: 1,
                source: DerivativeError::StepTooSmall { x: 1e20, h: 1e-3 }
            })
        );
    }

    #[test]
    fn names_the_coordinate_that_leaves_the_domain() {
        // √x + √y at (1, 0): the left sample in y is √(-h), which is NaN.
        let roots = |p: &[f64]| p[0].sqrt() + p[1].sqrt();
        let result = central_gradient(roots, &[1.0, 0.0], 1e-3);
        assert!(
            matches!(
                result,
                Err(GradientError::Coordinate {
                    index: 1,
                    source: DerivativeError::NonFiniteEvaluation { .. }
                })
            ),
            "got {result:?}"
        );
    }

    #[test]
    fn rejects_invalid_steps() {
        for h in [0.0, -1e-3] {
            assert_eq!(
                central_gradient(quadratic, &[1.0, 2.0], h),
                Err(GradientError::Coordinate {
                    index: 0,
                    source: DerivativeError::InvalidStep { h }
                })
            );
        }
    }

    #[test]
    fn errors_name_the_coordinate_and_expose_their_cause() {
        let error = GradientError::Coordinate {
            index: 2,
            source: DerivativeError::InvalidStep { h: 0.0 },
        };
        assert!(error.to_string().starts_with("coordinate 2: step"));
        assert!(error.source().is_some());
        assert!(GradientError::EmptyPoint.source().is_none());
    }

    // ----- norm ---------------------------------------------------------

    #[test]
    fn norm_is_the_euclidean_length() {
        assert_eq!(norm(&[3.0, 4.0]), 5.0);
        assert_eq!(norm(&[-2.0]), 2.0);
        assert_eq!(norm(&[0.0, 0.0, 0.0]), 0.0);
    }
}
```

:::

`norm` squares each entry, so it overflows to infinity once an entry exceeds about $10^{154}$, and an entry below about $10^{-162}$ squares to $0$. Its doc comment says what that means for gradient descent's tolerance check. That is fine for this course; a production library would rescale first.

### Run the unit tests

```bash
cargo test -p deriva-core --lib gradient::
```

The text `gradient::` is a **filter**: only tests whose full path contains it run. Expected output after the `Compiling` lines. The order of the `test` lines can vary:

```text
running 12 tests
test gradient::tests::names_the_coordinate_whose_step_is_too_small ... ok
test gradient::tests::names_the_coordinate_that_leaves_the_domain ... ok
test gradient::tests::forward_gradient_overshoots_a_quadratic_in_each_coordinate ... ok
test gradient::tests::central_gradient_is_exact_for_a_quadratic ... ok
test gradient::tests::gradient_has_one_entry_per_input ... ok
test gradient::tests::errors_name_the_coordinate_and_expose_their_cause ... ok
test gradient::tests::norm_is_the_euclidean_length ... ok
test gradient::tests::names_the_non_finite_coordinate_even_when_it_is_not_first ... ok
test gradient::tests::other_inputs_are_held_fixed ... ok
test gradient::tests::rejects_an_empty_point ... ok
test gradient::tests::rejects_invalid_steps ... ok
test gradient::tests::with_coordinate_changes_one_entry_of_a_copy ... ok

test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 14 filtered out; finished in 0.00s
```

| Test | Claim it proves |
| --- | --- |
| `central_gradient_is_exact_for_a_quadratic` | No truncation error on quadratics, in any input |
| `forward_gradient_overshoots_…` | The forward error is $h$ times the coefficient of the squared term: $1 \cdot h$ in $x$ and $2 \cdot h$ in $y$ |
| `gradient_has_one_entry_per_input` | Three inputs give three entries, in order |
| `other_inputs_are_held_fixed` | $\partial(xy)/\partial x = y$, and the reverse |
| `with_coordinate_changes_one_entry_of_a_copy` | The original is untouched |
| `rejects_an_empty_point`, `rejects_invalid_steps` | Bad calls are refused |
| `names_the_…` (three tests) | Errors blame the right coordinate |
| `errors_name_the_coordinate_and_expose_their_cause` | The message and `source()` work |
| `norm_is_the_euclidean_length` | $\lVert(3, 4)\rVert = 5$ |

The exactness tests use $h = 0.5$ and small whole numbers, so every intermediate value is exactly representable.

## Step 3 — Integration tests

**Why.** Through the public API only, check agreement with hand-derived gradients, the order of accuracy, consistency with lesson 1, and the geometric claim that the gradient points uphill ([Gradients §4](/course/theory/05-gradients#steepest-ascent)).

| Primitive | Why here |
| --- | --- |
| `fn(&[f64]) -> Vec<f64>` | Function pointers let each `Case` store its own gradient · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `a.iter().zip(b)` | Walks two vectors together. `zip` stops at the shorter one, so `distance` asserts equal lengths first. |
| `.collect()` | Turns a lazy iterator into a `Vec<f64>` |
| `let case = &cases()[2]` | Borrows one case out of a temporary; Rust keeps the temporary alive as long as `case` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternative not chosen:* random points from a property-testing crate. Fixed points make a failure reproducible and need no dependency.

::: code-group

```rust [crates/deriva-core/tests/numerical_gradients.rs]
//! Integration tests for numerical gradients.
//!
//! These tests use only the public API of `deriva-core`. They check that:
//!
//! 1. **Estimates agree with calculus** for functions of one to three inputs.
//! 2. **The order of accuracy carries over** from one input to many.
//! 3. **The two modules agree:** a one-input gradient is the derivative.
//! 4. **The gradient points uphill**, and its negation downhill.
//!
//! Theory: docs/course/theory/04-partial-derivatives.md,
//! docs/course/theory/05-gradients.md
//! Implementation lesson: docs/course/implementation/02-numerical-gradients.md

use deriva_core::{
    DerivativeError, GradientError, central_difference, central_gradient, forward_gradient, norm,
};

/// A function, its analytic gradient, and a point to test at.
struct Case {
    name: &'static str,
    f: fn(&[f64]) -> f64,
    gradient: fn(&[f64]) -> Vec<f64>,
    point: Vec<f64>,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "x^2 y + y^3",
            f: |p| p[0] * p[0] * p[1] + p[1].powi(3),
            gradient: |p| vec![2.0 * p[0] * p[1], p[0] * p[0] + 3.0 * p[1] * p[1]],
            point: vec![1.0, 2.0],
        },
        Case {
            name: "Rosenbrock",
            f: |p| (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2),
            gradient: |p| {
                let inner = p[1] - p[0] * p[0];
                vec![-2.0 * (1.0 - p[0]) - 400.0 * p[0] * inner, 200.0 * inner]
            },
            point: vec![-1.2, 1.0],
        },
        Case {
            name: "sin(x) exp(y) + z^2",
            f: |p| p[0].sin() * p[1].exp() + p[2] * p[2],
            gradient: |p| vec![p[0].cos() * p[1].exp(), p[0].sin() * p[1].exp(), 2.0 * p[2]],
            point: vec![0.7, -0.3, 1.5],
        },
        Case {
            name: "sin(3x^2 + 1), a composition of one input",
            f: |p| (3.0 * p[0] * p[0] + 1.0).sin(),
            gradient: |p| vec![(3.0 * p[0] * p[0] + 1.0).cos() * 6.0 * p[0]],
            point: vec![0.5],
        },
    ]
}

/// Length of the difference between two vectors of equal length.
fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "vectors must have the same length");
    let difference: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    norm(&difference)
}

#[test]
fn central_gradient_agrees_with_analytic_gradients() {
    for case in cases() {
        let estimate = central_gradient(case.f, &case.point, 1e-5).unwrap();
        let error = distance(&estimate, &(case.gradient)(&case.point));
        assert!(error < 1e-6, "{}: error {error:e}", case.name);
    }
}

#[test]
fn forward_gradient_agrees_with_analytic_gradients() {
    for case in cases() {
        let estimate = forward_gradient(case.f, &case.point, 1e-8).unwrap();
        let error = distance(&estimate, &(case.gradient)(&case.point));
        assert!(error < 1e-4, "{}: error {error:e}", case.name);
    }
}

#[test]
fn halving_the_step_reveals_the_order_of_accuracy() {
    let case = &cases()[2];
    let exact = (case.gradient)(&case.point);
    let forward = |h| distance(&forward_gradient(case.f, &case.point, h).unwrap(), &exact);
    let central = |h| distance(&central_gradient(case.f, &case.point, h).unwrap(), &exact);

    let forward_ratio = forward(1e-3) / forward(5e-4);
    let central_ratio = central(1e-2) / central(5e-3);
    assert!(
        (1.8..2.2).contains(&forward_ratio),
        "first order: ratio was {forward_ratio}"
    );
    assert!(
        (3.8..4.2).contains(&central_ratio),
        "second order: ratio was {central_ratio}"
    );
}

#[test]
fn a_one_input_gradient_is_exactly_the_derivative() {
    // Both run the same arithmetic, so the results are identical bit for bit.
    let gradient = central_gradient(|p| p[0].sin(), &[1.0], 1e-5).unwrap();
    let derivative = central_difference(f64::sin, 1.0, 1e-5).unwrap();
    assert_eq!(gradient, vec![derivative]);
}

#[test]
fn a_small_step_along_the_gradient_goes_up_and_against_it_goes_down() {
    for case in cases() {
        let gradient = central_gradient(case.f, &case.point, 1e-5).unwrap();
        let step = 1e-4 / norm(&gradient);
        let moved = |sign: f64| -> Vec<f64> {
            case.point
                .iter()
                .zip(&gradient)
                .map(|(x, g)| x + sign * step * g)
                .collect()
        };
        let here = (case.f)(&case.point);
        assert!((case.f)(&moved(1.0)) > here, "{}: uphill", case.name);
        assert!((case.f)(&moved(-1.0)) < here, "{}: downhill", case.name);
    }
}

#[test]
fn the_caller_keeps_its_point() {
    // The functions borrow the point; they cannot change or consume it.
    let point = vec![1.0, 2.0];
    let first = central_gradient(|p| p[0] * p[1], &point, 1e-3).unwrap();
    let second = central_gradient(|p| p[0] * p[1], &point, 1e-3).unwrap();
    assert_eq!(first, second);
    assert_eq!(point, vec![1.0, 2.0]);
}

#[test]
fn failures_name_the_coordinate() {
    let result = forward_gradient(|p| p[0] + (p[1] - 1.0).ln(), &[0.0, 1.0], 1e-3);
    // f is -infinity at the point itself, so the first coordinate reports it.
    assert!(
        matches!(
            result,
            Err(GradientError::Coordinate {
                index: 0,
                source: DerivativeError::NonFiniteEvaluation { .. }
            })
        ),
        "got {result:?}"
    );
}
```

:::

```bash
cargo test -p deriva-core --test numerical_gradients
```

```text
running 7 tests
test a_one_input_gradient_is_exactly_the_derivative ... ok
test failures_name_the_coordinate ... ok
test a_small_step_along_the_gradient_goes_up_and_against_it_goes_down ... ok
test forward_gradient_agrees_with_analytic_gradients ... ok
test the_caller_keeps_its_point ... ok
test central_gradient_agrees_with_analytic_gradients ... ok
test halving_the_step_reveals_the_order_of_accuracy ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

The tolerances are comfortably above the errors we expect. They are not bounds derived from theory.

## Step 4 — The runnable experiment

**Why.** To see the numbers. The function $f(x, y) = x^2 y + y^3$ at $(1, 2)$ was chosen because every error can be predicted by algebra:

- Forward in $x$: $2xy + hy$, so the error is $2h$. Forward in $y$: the error is $3yh + h^2 = 6h + h^2$.
- Central in $x$: exact (the slice is quadratic). Central in $y$: the error is $h^2$ (the slice is cubic).

At $h = 0.1$ the forward error vector is $(0.2, 0.61)$, with length $0.642$, and the central one is $(0, 0.01)$.

**Register the example.** This is the complete new `examples/Cargo.toml`. The only code change is one more `[[example]]` section:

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

[lints]
workspace = true
```

:::

**Create the example:**

::: code-group

```rust [examples/01-foundations/numerical_gradient.rs]
//! # Example: numerical gradients
//!
//! **Demonstrates:** estimating the gradient of `f(x, y) = x²y + y³` at
//! `(1, 2)`, how the error of each scheme changes with the step `h`, what the
//! gradient's direction means, and how errors name a coordinate.
//!
//! **Theory:** `docs/course/theory/04-partial-derivatives.md`,
//! `docs/course/theory/05-gradients.md`
//!
//! **Implementation lesson:** `docs/course/implementation/02-numerical-gradients.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example numerical_gradient
//! ```
//!
//! **Experiment:** change `f` (and `exact`), or the point, and predict which
//! scheme's error changes.

use deriva_core::{GradientError, central_gradient, forward_gradient, norm};

/// f(x, y) = x²y + y³.
fn f(p: &[f64]) -> f64 {
    let (x, y) = (p[0], p[1]);
    x * x * y + y * y * y
}

/// Its gradient, worked out by hand: (2xy, x² + 3y²).
fn exact(p: &[f64]) -> Vec<f64> {
    let (x, y) = (p[0], p[1]);
    vec![2.0 * x * y, x * x + 3.0 * y * y]
}

/// Length of `estimate - truth`.
fn error(estimate: &[f64], truth: &[f64]) -> f64 {
    let difference: Vec<f64> = estimate.iter().zip(truth).map(|(a, b)| a - b).collect();
    norm(&difference)
}

/// Moves `point` by `distance` along the unit vector in `direction`.
fn moved(point: &[f64], direction: &[f64], distance: f64) -> Vec<f64> {
    let length = norm(direction);
    point
        .iter()
        .zip(direction)
        .map(|(p, d)| p + distance * d / length)
        .collect()
}

fn main() -> Result<(), GradientError> {
    let point = [1.0, 2.0];
    let truth = exact(&point);

    println!("f(x, y) = x^2 y + y^3 at (1, 2): value {}", f(&point));
    println!("Exact gradient: ({}, {})", truth[0], truth[1]);
    println!();

    println!(
        "{:>6}  {:>25}  {:>8}  {:>25}  {:>8}",
        "h", "forward gradient", "error", "central gradient", "error"
    );
    for exponent in [1, 2, 3, 4, 5, 6, 8, 10, 12] {
        let h = 10f64.powi(-exponent);
        let forward = forward_gradient(f, &point, h)?;
        let central = central_gradient(f, &point, h)?;
        println!(
            "{:>6.0e}  ({:>10.7}, {:>11.7})  {:>8.2e}  ({:>10.7}, {:>11.7})  {:>8.2e}",
            h,
            forward[0],
            forward[1],
            error(&forward, &truth),
            central[0],
            central[1],
            error(&central, &truth),
        );
    }
    println!();

    // The gradient points uphill. Compare a small move in three directions.
    let gradient = central_gradient(f, &point, 1e-5)?;
    let distance = 0.01;
    println!("Steepness |gradient| = {:.6}", norm(&gradient));
    println!("Moving {distance} from (1, 2) changes f by:");
    let downhill: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let sideways = [gradient[1], -gradient[0]];
    for (label, direction) in [
        ("along the gradient", &gradient[..]),
        ("along x only", &[1.0, 0.0][..]),
        ("along y only", &[0.0, 1.0][..]),
        ("at a right angle to it", &sideways[..]),
        ("against the gradient", &downhill[..]),
    ] {
        let change = f(&moved(&point, direction, distance)) - f(&point);
        println!("  {label:<24} {change:>+10.6}");
    }
    println!();

    // Errors say which coordinate failed, and why.
    let root = |p: &[f64]| p[0] + p[1].sqrt();
    match central_gradient(root, &[1.0, 0.0], 1e-5) {
        Ok(gradient) => println!("Unexpectedly succeeded: {gradient:?}"),
        Err(error) => println!("x + sqrt(y) at (1, 0): {error}"),
    }
    match central_gradient(f, &[], 1e-5) {
        Ok(gradient) => println!("Unexpectedly succeeded: {gradient:?}"),
        Err(error) => println!("Empty point: {error}"),
    }

    Ok(())
}
```

:::

- `&gradient[..]` takes a slice of a whole `Vec`. The array in the `for` loop needs all its entries to have the same type, so vectors and arrays alike are converted to `&[f64]`.
- `{change:>+10.6}` right-aligns in 10 columns, always prints a sign (`+`), and shows 6 decimals.
- *Alternative not chosen:* a function using $\sin$ or $\exp$. Their last digits vary between platforms ([Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits)); this one only multiplies and adds.

```bash
cargo run --example numerical_gradient
```

::: code-group

```text [Output of: cargo run --quiet --example numerical_gradient]
f(x, y) = x^2 y + y^3 at (1, 2): value 10
Exact gradient: (4, 13)

     h           forward gradient     error           central gradient     error
  1e-1  ( 4.2000000,  13.6100000)   6.42e-1  ( 4.0000000,  13.0100000)   1.00e-2
  1e-2  ( 4.0200000,  13.0601000)   6.33e-2  ( 4.0000000,  13.0001000)   1.00e-4
  1e-3  ( 4.0020000,  13.0060010)   6.33e-3  ( 4.0000000,  13.0000010)   1.00e-6
  1e-4  ( 4.0002000,  13.0006000)   6.32e-4  ( 4.0000000,  13.0000000)   1.00e-8
  1e-5  ( 4.0000200,  13.0000600)   6.32e-5  ( 4.0000000,  13.0000000)  2.20e-10
  1e-6  ( 4.0000020,  13.0000060)   6.33e-6  ( 4.0000000,  13.0000000)   1.08e-9
  1e-8  ( 4.0000000,  13.0000000)   2.62e-8  ( 4.0000000,  13.0000000)   2.62e-8
 1e-10  ( 4.0000003,  13.0000011)   1.13e-6  ( 4.0000003,  13.0000011)   1.13e-6
 1e-12  ( 4.0003556,  13.0011557)   1.21e-3  ( 4.0003556,  13.0011557)   1.21e-3

Steepness |gradient| = 13.601471
Moving 0.01 from (1, 2) changes f by:
  along the gradient        +0.136637
  along x only              +0.040200
  along y only              +0.130601
  at a right angle to it    +0.000178
  against the gradient      -0.135394

x + sqrt(y) at (1, 0): coordinate 1: function returned a non-finite value NaN at -0.00001
Empty point: cannot take a gradient at a point with no coordinates
```

:::

**How to read it.**

- **Forward errors** start at the predicted $0.642$ and fall about tenfold per row. **Central errors** are $h^2$: $10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}$.
- **Below about `1e-5`** rounding takes over and the central error grows again. At `1e-10` both schemes print the same noise. As in lesson 1, the familiar step sizes are order-of-magnitude guides, and the best row depends on the function.
- **Directions.** A slope of $13.60$ times a distance of $0.01$ predicts $\pm 0.136$, and the program measures $+0.1366$ and $-0.1354$. At a right angle the change is almost zero, as [Gradients §4](/course/theory/05-gradients#steepest-ascent) says. What is left in each case is a second-order effect of the step not being infinitesimal.
- **Errors** name coordinate 1 for $x + \sqrt{y}$ at $y = 0$, where the left sample is $\sqrt{-h}$.

## Step 5 — Check everything

`scripts/check.sh` from lesson 1 needs no change: it covers the whole workspace.

```bash
scripts/check.sh
```

It must end with `All Rust checks passed.` You now have 26 unit tests, 16 integration tests (9 + 7) and 6 doc tests.

## Experiments

1. **Three inputs.** Add $z$: use $x^2 y + y^3 + \sin z$. Predict the third component at $z = 0$ before running.
2. **A chain.** Use $f(x, y) = (3x + y)^2$. Work out its gradient with the [chain rule](/course/theory/03-the-chain-rule#chain-rule-statement), then compare.
3. **Count evaluations.** Capture a `Cell<u32>` and count the calls for $n = 1, 2, 10, 100$ ([experiment 8](/course/practice/numerical-accuracy-experiments#experiment-8)).
4. **Mixed scales.** Use $\sin x + \sin y$ at $(1, 10^8)$. Which component suffers ([experiment 9](/course/practice/numerical-accuracy-experiments#experiment-9))?
5. **Directions.** Increase the distance from $0.01$ to $1$. Does moving along the gradient still change $f$ the most? Explain.

## Common mistakes and debugging

These compiler messages were captured from real attempts.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `error[E0282]: type annotations needed`, pointing at `\|p\|` | The closure was stored in a variable first, so its parameter type is unknown | Write `\|p: &[f64]\|`. Passed directly to `central_gradient`, the annotation is optional. |
| `error[E0308]: mismatched types`, ``expected `&[f64]`, found `[{float}; 1]` `` | A point passed by value | Borrow it: `&[1.0]` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| ``error[E0594]: cannot assign to `n`, as it is a captured variable in a `Fn` closure`` | The closure counts its own calls | Use a `Cell` ([Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do)) |
| ``error[E0308]``: ``expected `Vec<f64>`, found `Map<…>` `` | An iterator was never consumed | Add `.collect()` |
| Panic: index out of bounds | `f` reads more inputs than the point has | Check the point's length |
| The error names a coordinate you did not suspect | A domain edge or a huge input there | Read the nested cause, then adjust the point or `h` |
| Every component equals the wrong input's partial | `with_coordinate` ignores `index` | `other_inputs_are_held_fixed` catches this |

## Completion criteria

- [ ] `scripts/check.sh` passes with the new module.
- [ ] You can explain why `along_axis` is a partial derivative's definition in code.
- [ ] You can explain why all coordinates are checked before any derivative is taken.
- [ ] You can say why the function takes `&[f64]` but returns `Vec<f64>`.
- [ ] You predicted two rows of the error table by algebra.
- [ ] You can state the cost, $2n$ evaluations, and one way to lower it.

## Next

Continue to [Gradient Descent](/course/implementation/03-gradient-descent), which follows these gradients downhill.

New terms from this lesson: [numerical gradient](/glossary/n-r#numerical-gradient), [test filter](/glossary/s-z#test-filter), [error source](/glossary/d-f#error-source).

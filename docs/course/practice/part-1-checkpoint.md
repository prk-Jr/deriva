---
title: Part I Checkpoint
---

# Part I Checkpoint

A checkpoint asks whether you can work **without the course open**. Do it from memory first, then use the answers to find gaps. Revisit the lessons for any section you cannot complete.

::: info Scope
This checkpoint covers all of Part I: functions, derivatives, the chain rule, partial derivatives, gradients, floating point, Rust building blocks, numerical derivatives and gradients, and gradient descent.
:::

## 1. Explain without the documentation

Write a short answer to each, or say it aloud as if teaching someone.

1. What is a function? Why does its domain matter for numerical code?
2. What does $f'(x)$ mean geometrically, and how is it defined?
3. Why can't a computer compute a derivative by setting $h = 0$?
4. Why is the central difference usually more accurate than the forward difference?
5. Why does an extremely small $h$ make the estimate worse?
6. What is machine epsilon, and why does the spacing of `f64` values grow with their size?
7. Why does the implementation require `Fn` rather than `FnMut`, and why is that not a guarantee of purity?

::: details What a good answer includes
1. Exactly one output for each allowed input. Evaluating outside the domain can give a non-finite value. For example, Rust’s `f64::sqrt` returns NaN for negative inputs, so the finite-difference code checks each sample.
2. The slope of the tangent line; $\lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$.
3. $\frac{0}{0}$ is undefined. A limit describes a trend, which a single evaluation cannot capture.
4. Its symmetric samples cancel the error term proportional to $h$, leaving error proportional to $h^2$.
5. Catastrophic cancellation: $f(x+h)$ and $f(x)$ share most digits, so their difference is mostly rounding noise, which dividing by $h$ magnifies.
6. The gap between $1$ and the next `f64`, $2^{-52}$. A fixed number of significant bits means the absolute gap scales with the exponent.
7. A finite difference samples the function several times as if it were pure; `Fn` rejects closures that directly mutate their captures. Interior mutability (`Cell`, `RefCell`) and I/O still compile.
:::

Continue with the second half of Part I:

8. State the chain rule in words. Where is each local derivative evaluated?
9. Why do contributions from several paths add?
10. What does $\frac{\partial f}{\partial x}$ hold fixed, and how does a Rust closure express that?
11. What is the gradient, and why does it point in the direction of steepest ascent?
12. Write the gradient descent update and explain each symbol.
13. For $f(x) = \frac{c}{2}x^2$, which learning rates converge, and why?
14. Why does a large condition number slow gradient descent?
15. Why does backpropagation beat numerical gradients for large models?

::: details What a good answer includes
8. The slope of the outside, at the inside's value, times the slope of the inside. Each is evaluated at the value flowing into its own piece.
9. Moving the shared input moves every intermediate, and for small changes the output's change is the sum of their separate effects.
10. Every other input, at its current value. A captured variable is a held-fixed input.
11. The vector of partial derivatives. The slope along a unit vector $\mathbf{u}$ is $\nabla f \cdot \mathbf{u} = \lVert \nabla f\rVert\cos\theta$, largest at $\theta = 0$.
12. $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)$: the next point, the current point, the learning rate, and the gradient at the current point.
13. $0 < \eta < 2/c$, because each step multiplies $x$ by $1 - \eta c$, whose size must be below 1.
14. The steepest direction limits the rate, and that rate barely moves the shallow direction.
15. It reuses intermediate slopes, so all $n$ components cost a small constant multiple of one evaluation, against about $2n$ evaluations. It also has no step $h$, and so no truncation error.
:::

## 2. Implement independently

Each task comes with an **acceptance test file**: a complete integration test that calls the function through the signature stated in the task and checks the behaviour the task asks for. Write your solution first, save the test file under `crates/deriva-core/tests/`, and run the command under it. The tests call only the public function, so they pass for any correct solution and do not reveal the reference one.

**Task A.** Without looking at the lesson, write a backward difference:

$$
f'(x) \approx \frac{f(x) - f(x - h)}{h}
$$

The acceptance tests call it as `deriva_core::backward_difference`, with this signature:

```rust
pub fn backward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
```

Requirements:

- The same validation and errors as `forward_difference`, with the sample point at `x - h`.
- A documentation comment, so `missing_docs` stays quiet.
- Unit tests proving: (a) the exact result on $x^2$ at $x = 3$, $h = 0.5$ (work it out first); (b) first-order accuracy; (c) rejection of a step that does not change `x - h`.
- `scripts/check.sh` passes.

You can write it in `differentiation.rs`, next to the private checks it could reuse, or in a new module. Either way, re-export it from `lib.rs` (`pub use …::backward_difference;`) so that the tests can call `deriva_core::backward_difference`.

::: code-group

```rust [crates/deriva-core/tests/checkpoint_backward_difference.rs]
//! Acceptance tests for the Part I checkpoint, task A: `backward_difference`.
//!
//! They call `deriva_core::backward_difference(f, x, h)` and check only what
//! the task asks for, so any correct solution passes.

use deriva_core::{DerivativeError, backward_difference, forward_difference};

#[test]
fn a_line_has_its_exact_slope() {
    let line = |x: f64| 3.0 * x + 1.0;
    assert_eq!(backward_difference(line, 2.0, 0.5), Ok(3.0));
}

#[test]
fn only_x_and_the_point_to_its_left_are_sampled() {
    // Undefined to the right of 1: a correct backward difference never looks there.
    let left_only = |t: f64| if t > 1.0 { f64::NAN } else { 2.0 * t };
    assert_eq!(backward_difference(left_only, 1.0, 0.5), Ok(2.0));
    assert!(forward_difference(left_only, 1.0, 0.5).is_err());
}

#[test]
fn halving_the_step_roughly_halves_the_error() {
    let exact = 0.5_f64.exp();
    let e1 = (backward_difference(f64::exp, 0.5, 1e-2).unwrap() - exact).abs();
    let e2 = (backward_difference(f64::exp, 0.5, 5e-3).unwrap() - exact).abs();
    let ratio = e1 / e2;
    assert!((1.8..2.2).contains(&ratio), "ratio was {ratio}");
}

#[test]
fn invalid_points_and_steps_are_rejected() {
    let square = |x: f64| x * x;
    assert!(matches!(
        backward_difference(square, f64::NAN, 0.1),
        Err(DerivativeError::NonFinitePoint { .. })
    ));
    for h in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                backward_difference(square, 1.0, h),
                Err(DerivativeError::InvalidStep { .. })
            ),
            "h = {h} was accepted"
        );
    }
}

#[test]
fn a_step_that_does_not_change_x_minus_h_is_too_small() {
    // 1e-17 is far below the spacing of f64 values near 1.
    assert_eq!(
        backward_difference(|x| x * x, 1.0, 1e-17),
        Err(DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 })
    );
}

#[test]
fn a_step_that_overflows_x_minus_h_is_too_large() {
    assert_eq!(
        backward_difference(|x| x, -f64::MAX, f64::MAX),
        Err(DerivativeError::StepTooLarge {
            x: -f64::MAX,
            h: f64::MAX
        })
    );
}

#[test]
fn a_non_finite_function_value_is_reported_where_it_happened() {
    // sqrt is NaN to the left of 0, so only the sample at x - h = -1 fails.
    assert!(matches!(
        backward_difference(f64::sqrt, 0.0, 1.0),
        Err(DerivativeError::NonFiniteEvaluation { at, .. }) if at == -1.0
    ));
}

#[test]
fn an_overflowing_quotient_is_reported() {
    let cliff = |x: f64| if x < 0.0 { -f64::MAX } else { f64::MAX };
    assert!(matches!(
        backward_difference(cliff, 0.0, 1.0),
        Err(DerivativeError::NonFiniteResult { .. })
    ));
}
```

:::

```bash
cargo test -p deriva-core --test checkpoint_backward_difference
```

:::: details Reference solution
The reference is a new module, so that it can be checked on its own. The checks in `differentiation.rs` are private to that module, so it repeats them with the public `DerivativeError` variants.

::: code-group

```rust [crates/deriva-core/src/backward_difference.rs]
//! The backward difference: the Part I checkpoint's first task.
//!
//! The checks in `differentiation.rs` are private to that module, so this
//! file repeats them with the same public error variants.

use crate::DerivativeError;

/// Estimates `f'(x)` with the **backward difference** `(f(x) - f(x - h)) / h`.
///
/// The mirror image of [`forward_difference`](crate::forward_difference): the
/// secant through `(x - h, f(x - h))` and `(x, f(x))`. First-order accurate.
/// Useful at the right edge of a domain, because it never evaluates `f` to the
/// right of `x`.
///
/// # Errors
///
/// The same conditions as [`forward_difference`](crate::forward_difference),
/// checked at `x - h`: a non-finite `x`, a step that is not a finite positive
/// number, an `x - h` that rounds to `x` or overflows, a non-finite function
/// value, or an overflowing quotient.
pub fn backward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    if !x.is_finite() {
        return Err(DerivativeError::NonFinitePoint { x });
    }
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidStep { h });
    }
    let left = x - h;
    if !left.is_finite() {
        return Err(DerivativeError::StepTooLarge { x, h });
    }
    if left == x {
        return Err(DerivativeError::StepTooSmall { x, h });
    }

    let f_here = evaluate(&f, x)?;
    let f_left = evaluate(&f, left)?;
    let value = (f_here - f_left) / h;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DerivativeError::NonFiniteResult { value })
    }
}

/// Evaluates `f(at)` and rejects NaN or infinite results.
fn evaluate<F>(f: &F, at: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    let value = f(at);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DerivativeError::NonFiniteEvaluation { at, value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64) -> f64 {
        x * x
    }

    #[test]
    fn backward_difference_on_a_parabola_undershoots_by_exactly_h() {
        // (x² - (x-h)²) / h = 2x - h.
        assert_eq!(backward_difference(square, 3.0, 0.5).unwrap(), 5.5);
    }

    #[test]
    fn backward_difference_is_first_order_accurate() {
        let exact = 1.0_f64.cos();
        let e1 = (backward_difference(f64::sin, 1.0, 1e-2).unwrap() - exact).abs();
        let e2 = (backward_difference(f64::sin, 1.0, 5e-3).unwrap() - exact).abs();
        let ratio = e1 / e2;
        assert!((1.8..2.2).contains(&ratio), "ratio was {ratio}");
    }

    #[test]
    fn backward_difference_rejects_a_vanishing_left_step() {
        // At x = -2 a step of 1.5e-16 does not change x - h.
        assert!(matches!(
            backward_difference(square, -2.0, 1.5e-16),
            Err(DerivativeError::StepTooSmall { .. })
        ));
    }
}
```

:::

`lib.rs` declares the module and re-exports the function. The other lines are unchanged from [Gradient Descent](/course/implementation/03-gradient-descent):

::: code-group

```rust [crates/deriva-core/src/lib.rs]
//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! - [`differentiation`] estimates derivatives of functions with one input.
//! - [`gradient`] estimates gradients of functions with several inputs.
//! - [`descent`] minimises a function by following its gradient downhill.
//! - [`backward_difference()`] is the Part I checkpoint's first exercise.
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

mod backward_difference;
pub mod descent;
pub mod differentiation;
pub mod gradient;

pub use backward_difference::backward_difference;
pub use descent::{
    DescentError, DescentReport, DescentSettings, StopReason, descent_step, gradient_descent,
};
pub use differentiation::{DerivativeError, central_difference, forward_difference};
pub use gradient::{GradientError, central_gradient, forward_gradient, norm};
```

:::

Its three unit tests are the ones the task asks for; (a) is $2x - h = 5.5$, because $(x^2 - (x-h)^2)/h = 2x - h$.
::::

**Task B.** Write a `directional_derivative` that estimates the slope of `f` at `x` along a direction, whatever the direction's length:

$$
\left.\frac{d}{dt}\, f\!\left(\mathbf{x} + t\,\frac{\mathbf{d}}{\lVert\mathbf{d}\rVert}\right)\right|_{t=0}
$$

(The bar with $t = 0$ means "evaluated at $t = 0$".) The acceptance tests call it as `deriva_core::directional_derivative`, with this signature:

```rust
pub fn directional_derivative<F>(f: F, x: &[f64], direction: &[f64], h: f64) -> Option<f64>
where
    F: Fn(&[f64]) -> f64,
```

Requirements:

- One call to `central_difference`. Do **not** compute the whole gradient.
- Return `None` for unusable input: mismatched lengths, a zero or non-finite direction, a non-finite point, or a failed difference. (`Option` keeps the exercise short. The library itself would use an error enum, to say why.)
- Tests showing that the slope along an axis is the partial derivative, along the gradient is the gradient's length, and along $(3, 4)$ is the dot product with $(0.6, 0.8)$.

Write it in `gradient.rs` or in a new module, and re-export it from `lib.rs`.

::: code-group

```rust [crates/deriva-core/tests/checkpoint_directional_derivative.rs]
//! Acceptance tests for the Part I checkpoint, task B: `directional_derivative`.
//!
//! They call `deriva_core::directional_derivative(f, x, direction, h)` and
//! compare it with `central_gradient`, so any correct solution passes.

use std::cell::Cell;

use deriva_core::{central_gradient, directional_derivative, norm};

/// f(x, y, z) = x·y + sin(z) + y³: three inputs that all matter.
fn f(p: &[f64]) -> f64 {
    p[0] * p[1] + p[2].sin() + p[1].powi(3)
}

const POINT: [f64; 3] = [0.5, -1.0, 2.0];
const H: f64 = 1e-5;

fn gradient() -> Vec<f64> {
    central_gradient(f, &POINT, H).unwrap()
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-6
}

#[test]
fn along_each_axis_it_is_that_partial_derivative() {
    let gradient = gradient();
    for axis in 0..3 {
        let mut direction = [0.0; 3];
        direction[axis] = 5.0;
        let slope = directional_derivative(f, &POINT, &direction, H).unwrap();
        assert!(close(slope, gradient[axis]), "axis {axis}: {slope}");
    }
}

#[test]
fn it_is_the_gradient_dotted_with_the_unit_direction() {
    let gradient = gradient();
    let direction = [1.0, 2.0, -2.0]; // length 3
    let expected: f64 = gradient
        .iter()
        .zip(direction)
        .map(|(g, d)| g * d / 3.0)
        .sum();
    let slope = directional_derivative(f, &POINT, &direction, H).unwrap();
    assert!(close(slope, expected), "{slope} vs {expected}");
}

#[test]
fn only_where_the_direction_points_matters() {
    let short = directional_derivative(f, &POINT, &[1.0, 2.0, -2.0], H).unwrap();
    let long = directional_derivative(f, &POINT, &[100.0, 200.0, -200.0], H).unwrap();
    let reversed = directional_derivative(f, &POINT, &[-1.0, -2.0, 2.0], H).unwrap();
    assert!(close(short, long), "{short} vs {long}");
    assert!(close(short, -reversed), "{short} vs {reversed}");
}

#[test]
fn along_the_gradient_it_is_the_gradients_length() {
    let gradient = gradient();
    let slope = directional_derivative(f, &POINT, &gradient, H).unwrap();
    assert!(close(slope, norm(&gradient)), "{slope}");
}

#[test]
fn it_uses_one_central_difference_not_a_whole_gradient() {
    let calls = Cell::new(0);
    let counted = |p: &[f64]| {
        calls.set(calls.get() + 1);
        f(p)
    };
    directional_derivative(counted, &POINT, &[1.0, 2.0, -2.0], H).unwrap();
    assert_eq!(calls.get(), 2, "a central difference evaluates f twice");
}

#[test]
fn unusable_input_gives_none() {
    let direction = [1.0, 2.0, -2.0];
    let cases: [(&[f64], &[f64], f64); 7] = [
        (&POINT, &[1.0, 2.0], H),                // lengths differ
        (&POINT, &[0.0, 0.0, 0.0], H),           // zero direction
        (&POINT, &[f64::NAN, 0.0, 1.0], H),      // NaN direction
        (&POINT, &[f64::INFINITY, 0.0, 1.0], H), // infinite direction
        (&[0.5, f64::NAN, 2.0], &direction, H),  // NaN point
        (&POINT, &direction, 0.0),               // invalid step
        (&POINT, &direction, f64::NAN),          // invalid step
    ];
    for (point, direction, h) in cases {
        assert_eq!(
            directional_derivative(f, point, direction, h),
            None,
            "point {point:?}, direction {direction:?}, h {h}"
        );
    }
    // A function that ignores the NaN coordinate would still give a number,
    // so the point itself must be checked.
    let first = |p: &[f64]| p[0];
    assert_eq!(
        directional_derivative(first, &[1.0, f64::NAN], &[1.0, 0.0], H),
        None
    );
}

#[test]
fn a_function_that_fails_near_the_point_gives_none() {
    // ln is NaN for negative inputs; the point sits at 0 on the second axis.
    let log = |p: &[f64]| p[1].ln();
    assert_eq!(
        directional_derivative(log, &[1.0, 0.0], &[0.0, 1.0], 0.1),
        None
    );
}
```

:::

```bash
cargo test -p deriva-core --test checkpoint_directional_derivative
```

:::: details Reference solution
Again a new module. It uses only public items of the crate: `central_difference`, `norm`, and a finiteness check on the point in place of the private `check_point`.

::: code-group

```rust [crates/deriva-core/src/directional.rs]
//! The directional derivative: the Part I checkpoint's second task.

use crate::{central_difference, norm};

/// Estimates the rate of change of `f` at `x` along `direction`.
///
/// The direction is scaled to length 1 first, so only where it points matters.
/// This is the one-input derivative of `g(t) = f(x + t·u)` at `t = 0`,
/// estimated with one central difference.
///
/// # Returns
///
/// `None` when the lengths differ, a coordinate of `x` is not finite,
/// the direction has no usable length, or the central difference fails.
pub fn directional_derivative<F>(f: F, x: &[f64], direction: &[f64], h: f64) -> Option<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let length = norm(direction);
    let usable = length.is_finite() && length > 0.0;
    if x.len() != direction.len() || !x.iter().all(|c| c.is_finite()) || !usable {
        return None;
    }
    let along = |t: f64| {
        let point: Vec<f64> = x
            .iter()
            .zip(direction)
            .map(|(x, d)| x + t * d / length)
            .collect();
        f(&point)
    };
    central_difference(along, 0.0, h).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::central_gradient;

    /// f(x, y) = x² + 3xy + 2y², with gradient (2x + 3y, 3x + 4y).
    fn quadratic(p: &[f64]) -> f64 {
        p[0] * p[0] + 3.0 * p[0] * p[1] + 2.0 * p[1] * p[1]
    }

    #[test]
    fn directional_derivative_along_an_axis_is_the_partial() {
        let along_x = directional_derivative(quadratic, &[1.0, 2.0], &[2.0, 0.0], 0.5);
        assert_eq!(along_x, Some(8.0));
    }

    #[test]
    fn directional_derivative_is_the_gradient_dot_the_unit_direction() {
        // Gradient (8, 11), unit direction (0.6, 0.8): 4.8 + 8.8 = 13.6.
        let slope = directional_derivative(quadratic, &[1.0, 2.0], &[3.0, 4.0], 1e-4).unwrap();
        assert!((slope - 13.6).abs() < 1e-8, "slope was {slope}");
    }

    #[test]
    fn directional_derivative_along_the_gradient_is_its_length() {
        let point = [1.0, 2.0];
        let gradient = central_gradient(quadratic, &point, 0.5).unwrap();
        let slope = directional_derivative(quadratic, &point, &gradient, 1e-4).unwrap();
        assert!((slope - norm(&gradient)).abs() < 1e-8, "slope was {slope}");
    }

    #[test]
    fn directional_derivative_rejects_unusable_directions() {
        let point = [1.0, 2.0];
        for direction in [&[0.0, 0.0][..], &[1.0][..], &[f64::NAN, 1.0][..]] {
            assert_eq!(
                directional_derivative(quadratic, &point, direction, 1e-4),
                None
            );
        }
    }
}
```

:::

`lib.rs`, now with both checkpoint modules:

::: code-group

```rust [crates/deriva-core/src/lib.rs]
//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! - [`differentiation`] estimates derivatives of functions with one input.
//! - [`gradient`] estimates gradients of functions with several inputs.
//! - [`descent`] minimises a function by following its gradient downhill.
//! - [`backward_difference()`] and [`directional_derivative()`] are the Part I checkpoint's exercises.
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

mod backward_difference;
pub mod descent;
pub mod differentiation;
mod directional;
pub mod gradient;

pub use backward_difference::backward_difference;
pub use descent::{
    DescentError, DescentReport, DescentSettings, StopReason, descent_step, gradient_descent,
};
pub use differentiation::{DerivativeError, central_difference, forward_difference};
pub use directional::directional_derivative;
pub use gradient::{GradientError, central_gradient, forward_gradient, norm};
```

:::

`t * d / length` rescales the direction, and the point is checked before `f` is ever called, so a NaN coordinate is rejected rather than evaluated.

Both reference modules and both acceptance files are checked in CI against the code of Part I: `scripts/check.sh` passes (rustfmt, clippy with `-D warnings`, and every test, including the 7 unit tests of the two modules and the 8 + 7 acceptance tests).
::::

## 3. Debug an incorrect implementation

Each snippet below changes **one line** of the lesson's `differentiation.rs`. For each, say what is wrong and which kind of test should catch it. Then try it: make the change, run `cargo test --workspace --no-fail-fast`, compare, and revert. The counts in the answers are for the lesson files alone: move your section 2 files and `lib.rs` lines aside first, or expect extra failures in them.

**Bug A**, in `central_difference`:

```rust
finite_result((f_right - f_left) / h)
```

**Bug B**, in `forward_difference`:

```rust
finite_result((f_here - f_right) / h)
```

**Bug C**, in `validate`:

```rust
if h < 0.0 {
```

::: details Answers
**A. Missing the halving.** The estimate is twice the true derivative. Caught by 6 tests: the exactness and huge-step unit tests, plus the agreement, comparison, second-order and closure integration tests.

**B. Sign flipped.** The estimate is $-f'(x)$. Caught by 6 tests: the line and parabola unit tests, plus four integration tests, including first-order accuracy (the error stops shrinking with $h$).

**C. Validation too weak.** `h = 0`, `-0.0` and NaN pass, because `NaN < 0.0` is false. Caught only by the 2 validation tests (`rejects_zero_negative_and_non_finite_steps` and `invalid_inputs_are_rejected_by_both_methods`). No accuracy test notices, which is why validation needs tests of its own.

These counts come from running each change against the code of implementation lesson 1 with `--no-fail-fast`, which keeps running after the first failing test file. They count unit and integration tests, not doc tests. The later lessons reuse these functions, so with all of Part I in place more tests fail: 13, 10 and 3.
:::

Now four bugs in the code of lessons 2 and 3, each again a single changed line.

**Bug D**, in `with_coordinate` (`gradient.rs`):

```rust
point[0] = value;
```

**Bug E**, in `norm` (`gradient.rs`):

```rust
vector.iter().map(|v| v * v).sum::<f64>()
```

**Bug F**, in `descent_step` (`descent.rs`):

```rust
*coordinate += learning_rate * partial;
```

**Bug G**, in `gradient_descent` (`descent.rs`):

```rust
if slope[0].abs() <= settings.tolerance {
```

Finally, **bug H** weakens the check in `check_point` (`gradient.rs`):

```rust
if index == 0 && !coordinate.is_finite() {
```

::: details Answers
**D. The wrong input is moved.** Every component is computed by moving input 0. Caught by 10 tests, among them `with_coordinate_changes_one_entry_of_a_copy`, `other_inputs_are_held_fixed` and `analytic_gradients_pass_a_gradient_check`. One-input tests cannot see it.

**E. The square root is missing.** `norm` returns the squared length. Caught by 4 tests: `norm_is_the_euclidean_length`, `a_rate_of_one_quarter_halves_x_every_step` (descent stops too early), `halving_the_step_reveals_the_order_of_accuracy` (the ratio is squared) and `rosenbrock_is_solved_with_patience`.

**F. Climbing instead of descending.** Caught by 9 tests, including `step_moves_against_the_gradient` and `small_rates_decrease_the_function_at_every_step`.

**G. Convergence looks at input 0 only.** Caught by just 2 tests, both about divergence (`far_above_the_limit_the_numbers_overflow` and `a_diverging_descent_breaks_the_numerical_gradient_first`), and indirectly: $x$ settles while $y$ is still exploding, so the run claims convergence. No test aims at this bug. A direct one starts with input 0 already at its minimum:

```rust
    #[test]
    fn convergence_looks_at_every_coordinate() {
        // x starts at its minimum; only y still has somewhere to go.
        let gradient = |p: &[f64]| Ok(vec![0.0, 2.0 * p[1]]);
        let report = gradient_descent(|p| p[1] * p[1], gradient, &[0.0, 1.0], settings(0.25));
        assert_eq!(report.unwrap().steps(), 21);
    }
```

With the correct code it passes. With bug G it fails, reporting 0 steps instead of 21.

**H. Later coordinates are not checked.** Caught by exactly 1 test, `names_the_non_finite_coordinate_even_when_it_is_not_first`. The code still returns an error, but blames the wrong input.

These counts were observed the same way, against the code of lesson 3, with a clean build for each bug, and again exclude doc tests.
:::

## 4. Explain the architectural decisions

16. Why is Deriva a Cargo workspace already, when one crate would do for now?
17. Why does the library return `Result` instead of NaN or panicking?
18. Why does the caller choose `h`, instead of the library picking a default?
19. Why is there no `thiserror`, `approx` or `proptest` dependency?
20. Why does the central difference compute `/ h * 0.5` instead of `/ (2.0 * h)`?

::: details What a good answer includes
16. Later crates (autograd, tensors, neural networks) will depend on `deriva-core`; starting as a workspace avoids moving files later ([decision 0001](/architecture/decisions#_0001-workspace-layout-and-initial-crate-set)).
17. NaN spreads silently, and a panic takes the decision away from the caller. `Result` forces the caller to handle failure and says why ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)).
18. Choosing $h$ is the central experiment of the module; a hidden default would hide the trade-off ([decision 0002](/architecture/decisions#_0002-numerical-differentiation-api)).
19. Each would save a little code, but none is needed yet, and every dependency must be justified (PRD §6.6).
20. `2.0 * h` overflows when $h$ is near `f64::MAX`. Where `2.0 * h` is finite, the two forms give identical results, with two exceptions: when the result is subnormal (halving then rounds a second time, so `5e-324 * 2 / 1.5` halved gives `0` where dividing by `3` gives `5e-324`), and when the division by `h` itself overflows, where the halved form is infinite (and reported as `NonFiniteResult`) although the true answer may be finite.
:::

And for the second half of Part I:

21. Why does `gradient.rs` call `central_difference` through a closure instead of containing its own formula?
22. Why does `central_gradient` take `&[f64]` and return `Vec<f64>`?
23. Why does `gradient_descent` receive the gradient as a function?
24. Why is divergence a `StopReason` rather than a `DescentError`?
25. Why does `descent_step` use `&mut [f64]`, and why does it panic where `gradient_descent` returns an error?

::: details What a good answer includes
21. A partial derivative *is* an ordinary derivative of a one-input slice. Reuse keeps the formula and its validation in one place, at the price of $2n$ evaluations and one allocation per evaluation ([design notes](/course/implementation/02-numerical-gradients#design-notes)).
22. A slice accepts arrays and vectors without copying and cannot be modified; the result is new, and its length is known only at run time.
23. So numerical, hand-written and (later) automatic gradients all work, without changing the optimizer.
24. It is a legitimate outcome of the experiment, worth returning with its history. Errors mean the request could not be carried out.
25. The old point is not needed, so it updates in place without allocating. Mismatched lengths in a direct call are a programming bug; a gradient *function* supplied by the caller can misbehave at run time, so that is reported.
:::

## Completion criteria

- [ ] You answered sections 1 and 4 before opening the answers, and can now fill any gaps from memory.
- [ ] Your `backward_difference` and `directional_derivative` pass your own tests, the acceptance tests and `scripts/check.sh`.
- [ ] You correctly predicted what each bug in section 3 does.

## Next {#next}

Continue to [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

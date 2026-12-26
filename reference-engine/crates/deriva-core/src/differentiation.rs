//! Numerical differentiation with finite differences.
//!
//! A *derivative* measures how fast a function's output changes as its input
//! changes. Calculus defines it as a limit:
//!
//! ```text
//! f'(x) = lim_{h → 0} (f(x + h) - f(x)) / h
//! ```
//!
//! A computer cannot take a true limit, but it can pick a small, finite step
//! `h` and evaluate the fraction directly. That is a *finite-difference*
//! approximation. This module provides two of them:
//!
//! | Method | Formula | Error shrinks like |
//! | --- | --- | --- |
//! | [`forward_difference`] | `(f(x + h) - f(x)) / h` | `h` (first order) |
//! | [`central_difference`] | `(f(x + h) - f(x - h)) / (2h)` | `h²` (second order) |
//!
//! ## Choosing `h`
//!
//! Two kinds of error pull in opposite directions:
//!
//! - **Truncation error** comes from using a finite `h` instead of a limit.
//!   It gets *smaller* as `h` shrinks.
//! - **Rounding error** comes from `f64` storing only about 16 significant
//!   digits. Subtracting two nearly equal numbers (`f(x + h) - f(x)`) cancels
//!   most of those digits, and dividing by a tiny `h` magnifies what is left.
//!   It gets *larger* as `h` shrinks.
//!
//! For values of `x` near 1, a step around `1e-8` works well for the forward
//! difference and around `1e-5` for the central difference. Run the example
//! `cargo run --example numerical_derivative` to see the trade-off.
//!
//! ## Validation
//!
//! Both functions reject inputs that would silently produce meaningless
//! numbers, and return a [`DerivativeError`] explaining why. Validation
//! cannot catch every precision problem: a step that is accepted can still be
//! far too small for an accurate answer. Choosing `h` remains the caller's job.
//!
//! Course: `docs/course/implementation/01-numerical-derivatives.md`.

use std::fmt;

/// Reasons a finite-difference estimate cannot be computed.
///
/// Each variant carries the offending values so a caller can report them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DerivativeError {
    /// The point `x` is NaN or infinite, so there is nothing to differentiate at.
    NonFinitePoint {
        /// The rejected point.
        x: f64,
    },
    /// The step `h` is not a finite, strictly positive number.
    ///
    /// A zero step divides by zero; a negative step is valid mathematics but
    /// would make the names "forward" and "central" misleading, so the API
    /// requires `h > 0`.
    InvalidStep {
        /// The rejected step.
        h: f64,
    },
    /// The step is so small relative to `x` that `x + h` (or `x - h`) rounds
    /// back to exactly `x` in `f64` arithmetic.
    ///
    /// Without this check both samples would be taken at the same point, the
    /// numerator would be exactly zero, and every function would appear to
    /// have slope `0.0`.
    StepTooSmall {
        /// The point.
        x: f64,
        /// The step that had no effect.
        h: f64,
    },
    /// The step is so large that `x + h` (or `x - h`) overflows to infinity.
    StepTooLarge {
        /// The point.
        x: f64,
        /// The step that overflowed.
        h: f64,
    },
    /// The function returned NaN or infinity at one of the sample points,
    /// typically because the point lies outside the function's domain
    /// (for example `sqrt` of a negative number).
    NonFiniteEvaluation {
        /// The input at which the function was evaluated.
        at: f64,
        /// The non-finite value it returned.
        value: f64,
    },
    /// Every sample was finite, but the estimate is not.
    ///
    /// Either the quotient overflowed, or the difference of the two samples
    /// did before the division. The second can happen even when the true
    /// quotient fits: with samples `f64::MAX` and `-f64::MAX` and `h = 1`, the
    /// central difference is `f64::MAX`, but their difference is infinite.
    NonFiniteResult {
        /// The non-finite estimate.
        value: f64,
    },
}

impl fmt::Display for DerivativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePoint { x } => {
                write!(f, "cannot differentiate at a non-finite point (x = {x})")
            }
            Self::InvalidStep { h } => {
                write!(f, "step must be finite and greater than zero (h = {h})")
            }
            Self::StepTooSmall { x, h } => write!(
                f,
                "step h = {h:e} is too small to change x = {x:e} in f64 arithmetic"
            ),
            Self::StepTooLarge { x, h } => write!(
                f,
                "step h = {h:e} is so large that x ± h overflows (x = {x:e})"
            ),
            Self::NonFiniteEvaluation { at, value } => {
                write!(f, "function returned a non-finite value {value} at {at}")
            }
            Self::NonFiniteResult { value } => {
                write!(f, "finite-difference estimate is not finite ({value})")
            }
        }
    }
}

impl std::error::Error for DerivativeError {}

/// Estimates `f'(x)` with the **forward difference** `(f(x + h) - f(x)) / h`.
///
/// This is the slope of the *secant line* through `(x, f(x))` and
/// `(x + h, f(x + h))`. It needs two function evaluations and its truncation
/// error is proportional to `h`.
///
/// # Errors
///
/// Returns a [`DerivativeError`] when `x` is not finite, `h` is not a finite
/// positive number, `x + h` rounds to `x` or overflows, the function returns
/// a non-finite value, or the quotient overflows.
///
/// # Examples
///
/// ```
/// use deriva_core::forward_difference;
///
/// // d/dx sin(x) = cos(x)
/// let estimate = forward_difference(f64::sin, 1.0, 1e-8)?;
/// assert!((estimate - 1.0_f64.cos()).abs() < 1e-7);
/// # Ok::<(), deriva_core::DerivativeError>(())
/// ```
pub fn forward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate(x, h)?;
    let right = sample_point(x, h, x + h)?;

    let f_right = evaluate(&f, right)?;
    let f_here = evaluate(&f, x)?;
    finite_result((f_right - f_here) / h)
}

/// Estimates `f'(x)` with the **central difference** `(f(x + h) - f(x - h)) / (2h)`.
///
/// This is the slope of the secant line through the points one step on
/// either side of `x`. The symmetric placement cancels the leading error
/// term, so its truncation error is proportional to `h²`: halving `h`
/// roughly quarters the error. It also needs two function evaluations.
///
/// # Errors
///
/// Returns a [`DerivativeError`] when `x` is not finite, `h` is not a finite
/// positive number, `x + h` or `x - h` rounds to `x` or overflows, the
/// function returns a non-finite value, or the quotient overflows.
/// [`DerivativeError::NonFiniteResult`] is also returned when
/// `f(x + h) - f(x - h)` overflows, even if the true quotient would fit.
///
/// # Examples
///
/// ```
/// use deriva_core::central_difference;
///
/// // d/dx eˣ = eˣ
/// let estimate = central_difference(f64::exp, 0.0, 1e-5)?;
/// assert!((estimate - 1.0).abs() < 1e-9);
/// # Ok::<(), deriva_core::DerivativeError>(())
/// ```
pub fn central_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate(x, h)?;
    let right = sample_point(x, h, x + h)?;
    let left = sample_point(x, h, x - h)?;

    let f_right = evaluate(&f, right)?;
    let f_left = evaluate(&f, left)?;
    // Mathematically (f_right - f_left) / (2h). Halving last avoids computing
    // 2h, which overflows when h is near f64::MAX. Where 2h is finite, the two
    // forms are identical unless the result is subnormal (halving then rounds
    // a second time) or the division by h itself overflows.
    finite_result((f_right - f_left) / h * 0.5)
}

/// Checks the inputs shared by every finite-difference method.
fn validate(x: f64, h: f64) -> Result<(), DerivativeError> {
    if !x.is_finite() {
        return Err(DerivativeError::NonFinitePoint { x });
    }
    // `is_finite` is checked first because ordered comparisons with NaN are false:
    // `NaN <= 0.0` is false, so the comparison alone would let NaN through.
    // `-0.0 <= 0.0` is true, so negative zero is rejected too.
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidStep { h });
    }
    Ok(())
}

/// Checks that a sample point `at` (computed as `x + h` or `x - h`) is a
/// usable, distinct point.
fn sample_point(x: f64, h: f64, at: f64) -> Result<f64, DerivativeError> {
    if !at.is_finite() {
        return Err(DerivativeError::StepTooLarge { x, h });
    }
    if at == x {
        return Err(DerivativeError::StepTooSmall { x, h });
    }
    Ok(at)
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

/// Rejects an overflowed quotient.
fn finite_result(value: f64) -> Result<f64, DerivativeError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DerivativeError::NonFiniteResult { value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64) -> f64 {
        x * x
    }

    // ----- exactness on simple functions -------------------------------
    // Most of these tests use h = 0.5, a power of two, so every intermediate
    // value is exactly representable and the results can be compared with
    // `==`. The constant-function test is exact for any step: 7 - 7 = 0.

    #[test]
    fn forward_difference_is_exact_for_a_line() {
        let slope = forward_difference(|x| 2.0 * x + 1.0, 3.0, 0.5).unwrap();
        assert_eq!(slope, 2.0);
    }

    #[test]
    fn central_difference_is_exact_for_a_parabola() {
        // For f(x) = x², (f(x+h) - f(x-h)) / 2h = 4xh / 2h = 2x exactly:
        // the central difference has no truncation error on quadratics.
        let slope = central_difference(square, 3.0, 0.5).unwrap();
        assert_eq!(slope, 6.0);
    }

    #[test]
    fn forward_difference_on_a_parabola_overshoots_by_exactly_h() {
        // ((x+h)² - x²) / h = 2x + h. This is truncation error made visible.
        let slope = forward_difference(square, 3.0, 0.5).unwrap();
        assert_eq!(slope, 6.5);
    }

    #[test]
    fn derivative_of_a_constant_is_zero() {
        assert_eq!(forward_difference(|_| 7.0, 2.0, 1e-3).unwrap(), 0.0);
        assert_eq!(central_difference(|_| 7.0, 2.0, 1e-3).unwrap(), 0.0);
    }

    // ----- validation --------------------------------------------------

    #[test]
    fn rejects_non_finite_points() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                forward_difference(square, x, 1e-3),
                Err(DerivativeError::NonFinitePoint { .. })
            ));
            assert!(matches!(
                central_difference(square, x, 1e-3),
                Err(DerivativeError::NonFinitePoint { .. })
            ));
        }
    }

    #[test]
    fn rejects_zero_negative_and_non_finite_steps() {
        for h in [0.0, -0.0, -1e-3, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    forward_difference(square, 1.0, h),
                    Err(DerivativeError::InvalidStep { .. })
                ),
                "forward should reject h = {h}"
            );
            assert!(
                matches!(
                    central_difference(square, 1.0, h),
                    Err(DerivativeError::InvalidStep { .. })
                ),
                "central should reject h = {h}"
            );
        }
    }

    #[test]
    fn rejects_steps_that_do_not_change_x() {
        // 1.0 + 1e-17 == 1.0 in f64: the step is below half the spacing.
        assert_eq!(
            forward_difference(square, 1.0, 1e-17),
            Err(DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 })
        );
        assert_eq!(
            central_difference(square, 1.0, 1e-17),
            Err(DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 })
        );
    }

    #[test]
    fn central_rejects_when_only_the_left_step_vanishes() {
        // f64 values are not evenly spaced. At x = -2 the gap to the next
        // value toward zero (-2 + 2.2e-16) is half the gap away from zero
        // (-2 - 4.4e-16). A step of 1.5e-16 is more than half the small gap,
        // so x + h moves, but less than half the large gap, so x - h rounds
        // back to x. The forward difference accepts this step (its answer is
        // inaccurate, but it is computed from two distinct points); the
        // central difference must refuse, because its left sample would be x.
        let x = -2.0_f64;
        let h = 1.5e-16;
        assert!(x + h != x, "test setup: right step should move");
        assert!(x - h == x, "test setup: left step should vanish");

        assert!(forward_difference(square, x, h).is_ok());
        assert_eq!(
            central_difference(square, x, h),
            Err(DerivativeError::StepTooSmall { x, h })
        );
    }

    #[test]
    fn rejects_steps_that_overflow() {
        // f64::MAX + 1e300 overflows to infinity.
        assert_eq!(
            forward_difference(f64::atan, f64::MAX, 1e300),
            Err(DerivativeError::StepTooLarge {
                x: f64::MAX,
                h: 1e300
            })
        );
        // For the central difference the *left* point overflows here.
        assert!(matches!(
            central_difference(f64::atan, -f64::MAX, 1e300),
            Err(DerivativeError::StepTooLarge { .. })
        ));
    }

    #[test]
    fn central_difference_handles_huge_steps_without_overflow() {
        // 2h would overflow; the implementation never computes it.
        let slope = central_difference(|x| x * 1e-10, 0.0, f64::MAX).unwrap();
        assert!((slope - 1e-10).abs() < 1e-24, "slope was {slope}");
    }

    #[test]
    fn rejects_non_finite_function_values_at_x() {
        let result = forward_difference(|x: f64| 1.0 / x, 0.0, 1e-3);
        assert_eq!(
            result,
            Err(DerivativeError::NonFiniteEvaluation {
                at: 0.0,
                value: f64::INFINITY
            })
        );
    }

    #[test]
    fn rejects_non_finite_function_values_at_the_right_sample() {
        // x + h = -1e-3 + 1e-3 = 0 exactly, where 1/x is infinite.
        let reciprocal = |x: f64| 1.0 / x;
        let expected = Err(DerivativeError::NonFiniteEvaluation {
            at: 0.0,
            value: f64::INFINITY,
        });
        assert_eq!(forward_difference(reciprocal, -1e-3, 1e-3), expected);
        assert_eq!(central_difference(reciprocal, -1e-3, 1e-3), expected);
    }

    #[test]
    fn rejects_overflowing_quotients() {
        // Both samples are finite, but their difference overflows f64.
        let step = |x: f64| if x > 0.0 { f64::MAX } else { -f64::MAX };
        assert!(matches!(
            central_difference(step, 0.0, 1.0),
            Err(DerivativeError::NonFiniteResult { .. })
        ));
    }

    #[test]
    fn error_messages_explain_the_problem() {
        let message = DerivativeError::InvalidStep { h: 0.0 }.to_string();
        assert!(message.contains("greater than zero"), "{message}");

        let message = DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 }.to_string();
        assert!(message.contains("too small"), "{message}");

        let message = DerivativeError::StepTooLarge { x: 1.0, h: 1e300 }.to_string();
        assert!(message.contains("overflows"), "{message}");

        let message = DerivativeError::NonFiniteEvaluation {
            at: -1.0,
            value: f64::NAN,
        }
        .to_string();
        assert!(message.contains("non-finite"), "{message}");
    }
}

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

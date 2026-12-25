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

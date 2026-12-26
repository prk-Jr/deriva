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

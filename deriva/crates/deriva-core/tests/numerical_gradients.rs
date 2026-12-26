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

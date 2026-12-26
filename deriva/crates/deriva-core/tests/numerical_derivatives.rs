//! Integration tests for numerical differentiation.
//!
//! These tests use only the public API of `deriva-core`, exactly as a learner's
//! program would. They check three kinds of claims made in the course:
//!
//! 1. **Agreement with calculus.** Numerical estimates match derivatives that
//!    we know analytically (worked out by hand with differentiation rules).
//! 2. **Order of accuracy.** Forward difference error shrinks roughly in
//!    proportion to `h`; central difference error shrinks roughly with `h²`.
//! 3. **Floating-point limits.** Making `h` extremely small eventually makes
//!    the estimate *worse*, because of cancellation in `f(x + h) - f(x)`.
//!
//! Theory: docs/course/theory/02-derivatives.md,
//! docs/course/theory/07-floating-point-precision.md
//! Implementation lesson: docs/course/implementation/01-numerical-derivatives.md

use deriva_core::{DerivativeError, central_difference, forward_difference};

/// A test case: a function, its analytic derivative, and a point to test at.
struct Case {
    name: &'static str,
    f: fn(f64) -> f64,
    df: fn(f64) -> f64,
    x: f64,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "x^2",
            f: |x| x * x,
            df: |x| 2.0 * x,
            x: 3.0,
        },
        Case {
            name: "x^3 - 2x",
            f: |x| x.powi(3) - 2.0 * x,
            df: |x| 3.0 * x * x - 2.0,
            x: -1.5,
        },
        Case {
            name: "sin(x)",
            f: f64::sin,
            df: f64::cos,
            x: 1.0,
        },
        Case {
            name: "exp(x)",
            f: f64::exp,
            df: f64::exp,
            x: 0.5,
        },
    ]
}

#[test]
fn forward_difference_agrees_with_analytic_derivatives() {
    let h = 1e-6;
    for case in cases() {
        let estimate = forward_difference(case.f, case.x, h).unwrap();
        let exact = (case.df)(case.x);
        let error = (estimate - exact).abs();
        assert!(
            error < 1e-4,
            "{}: forward estimate {estimate} vs exact {exact} (error {error:e})",
            case.name
        );
    }
}

#[test]
fn central_difference_agrees_with_analytic_derivatives() {
    let h = 1e-5;
    for case in cases() {
        let estimate = central_difference(case.f, case.x, h).unwrap();
        let exact = (case.df)(case.x);
        let error = (estimate - exact).abs();
        assert!(
            error < 1e-8,
            "{}: central estimate {estimate} vs exact {exact} (error {error:e})",
            case.name
        );
    }
}

#[test]
fn central_difference_beats_forward_difference_at_the_same_step() {
    let h = 1e-3;
    for case in cases() {
        let exact = (case.df)(case.x);
        let forward_error = (forward_difference(case.f, case.x, h).unwrap() - exact).abs();
        let central_error = (central_difference(case.f, case.x, h).unwrap() - exact).abs();
        assert!(
            central_error < forward_error,
            "{}: central error {central_error:e} should be below forward error {forward_error:e}",
            case.name
        );
    }
}

/// A finite-difference method applied to a plain function pointer, so the
/// forward and central methods can be passed to the same helper.
type Method = fn(fn(f64) -> f64, f64, f64) -> Result<f64, DerivativeError>;

/// Ratio `error(h) / error(h / 2)` measured on `sin` at `x = 1`.
///
/// For a method whose error behaves like `C * h^p`, halving `h` divides the
/// error by `2^p`. We use moderately sized steps so that truncation error,
/// not floating-point rounding, dominates.
fn halving_ratio(method: Method) -> f64 {
    let x: f64 = 1.0;
    let exact = x.cos();
    let h = 1e-2;
    let error_h = (method(f64::sin, x, h).unwrap() - exact).abs();
    let error_half = (method(f64::sin, x, h / 2.0).unwrap() - exact).abs();
    error_h / error_half
}

#[test]
fn forward_difference_is_first_order_accurate() {
    let ratio = halving_ratio(forward_difference);
    assert!(
        (1.8..2.2).contains(&ratio),
        "halving h should roughly halve forward error; ratio was {ratio}"
    );
}

#[test]
fn central_difference_is_second_order_accurate() {
    let ratio = halving_ratio(central_difference);
    assert!(
        (3.8..4.2).contains(&ratio),
        "halving h should roughly quarter central error; ratio was {ratio}"
    );
}

#[test]
fn extremely_small_steps_lose_accuracy_to_rounding() {
    let x: f64 = 1.0;
    let exact = x.cos();
    let good = (forward_difference(f64::sin, x, 1e-8).unwrap() - exact).abs();
    let tiny = (forward_difference(f64::sin, x, 1e-15).unwrap() - exact).abs();
    assert!(
        tiny > 100.0 * good,
        "h = 1e-15 should be far worse than h = 1e-8 (got {tiny:e} vs {good:e})"
    );
}

#[test]
fn closures_that_capture_their_environment_are_supported() {
    let a = 4.0;
    let b = -1.0;
    let line = |x: f64| a * x + b;
    let slope = central_difference(line, 10.0, 1e-3).unwrap();
    assert!(
        (slope - a).abs() < 1e-9,
        "slope of a line is a; got {slope}"
    );
}

#[test]
fn evaluation_outside_the_domain_is_reported_not_returned_as_nan() {
    // sqrt is undefined for negative inputs. Central difference at x = 0
    // must evaluate sqrt(-h), which produces NaN.
    let result = central_difference(f64::sqrt, 0.0, 1e-4);
    match result {
        Err(DerivativeError::NonFiniteEvaluation { at, value }) => {
            assert_eq!(at, -1e-4);
            assert!(value.is_nan());
        }
        other => panic!("expected NonFiniteEvaluation, got {other:?}"),
    }

    // Forward difference at a point inside the domain still works.
    let slope = forward_difference(f64::sqrt, 1.0, 1e-7).unwrap();
    assert!((slope - 0.5).abs() < 1e-6);
}

#[test]
fn invalid_inputs_are_rejected_by_both_methods() {
    let square = |x: f64| x * x;
    for method in [forward_difference::<fn(f64) -> f64>, central_difference] {
        assert!(matches!(
            method(square, 1.0, 0.0),
            Err(DerivativeError::InvalidStep { .. })
        ));
        assert!(matches!(
            method(square, f64::NAN, 1e-3),
            Err(DerivativeError::NonFinitePoint { .. })
        ));
        assert!(matches!(
            method(square, 1e20, 1e-3),
            Err(DerivativeError::StepTooSmall { .. })
        ));
    }
}

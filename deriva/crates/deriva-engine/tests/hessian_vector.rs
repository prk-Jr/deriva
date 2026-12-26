//! Hessian–vector products: exact fixtures, the central-difference
//! approximation and its argument checks.

#[path = "../examples/support/hvp.rs"]
mod hvp;

use deriva_tensor::{Tensor, TensorError, Var};
use hvp::{HvpError, central_hvp, gradient, max_abs_diff, quartic, quartic_hvp, theory_cubic};

#[test]
fn gradients_match_the_hand_derivatives() {
    // g(a, b) = (2ab, a² + 3b²) and gᵢ = xᵢ³ + (A x)ᵢ.
    assert_eq!(gradient(theory_cubic, &[2.0, 1.0]).unwrap(), [4.0, 7.0]);
    assert_eq!(gradient(theory_cubic, &[-1.0, 3.0]).unwrap(), [-6.0, 28.0]);
    let x = [0.5, -1.0, 2.0];
    let expected = [0.125 + 0.0, -1.0 - 4.5, 8.0 + 3.0];
    assert_eq!(gradient(quartic, &x).unwrap(), expected);
}

#[test]
fn the_theory_example_gives_the_products_on_the_page() {
    let h = hvp::theory_cubic_hessian(2.0, 1.0);
    assert_eq!(h, [[2.0, 4.0], [4.0, 6.0]]);
    assert_eq!(
        hvp::theory_cubic_hessian(-1.0, 3.0),
        [[6.0, -2.0], [-2.0, 18.0]]
    );
    // A quadratic gradient has no truncation error, so h = 0.5 is exact.
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0, -1.0], 0.5).unwrap();
    assert_eq!(product, [-2.0, -2.0]);
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[0.0, 1.0], 0.5).unwrap();
    assert_eq!(product, [4.0, 6.0]);
}

#[test]
fn the_quartic_truncation_error_is_h_squared_v_cubed() {
    // (x + hv)³ - (x - hv)³ = 6x²hv + 2h³v³, so the error is h² vᵢ³ exactly
    // in real arithmetic; with h = 0.5 and these values, also in f64.
    let (x, v) = ([0.5, -1.0, 2.0], [1.0, -0.5, 0.25]);
    let exact = quartic_hvp(&x, &v);
    assert_eq!(exact, [2.25, -2.25, 3.75]);
    let approx = central_hvp(quartic, &x, &v, 0.5).unwrap();
    let errors: Vec<f64> = approx.iter().zip(exact).map(|(a, e)| a - e).collect();
    assert_eq!(errors, [0.25, -0.03125, 0.00390625]);
}

#[test]
fn a_moderate_step_is_accurate_and_extreme_steps_are_not() {
    let (x, v) = ([0.5, -1.0, 2.0], [1.0, -0.5, 0.25]);
    let exact = quartic_hvp(&x, &v);
    let error = |h| max_abs_diff(&central_hvp(quartic, &x, &v, h).unwrap(), &exact);
    assert!(error(1e-5) < 1e-9);
    assert!(error(1e-1) > 1e-3);
    assert!(error(1e-12) > 1e-6);
}

#[test]
fn quartic_hvp_uses_the_whole_hessian() {
    // Unit directions return the Hessian's columns: diag(3xᵢ²) + A.
    let x = [1.0, 2.0, -1.0];
    assert_eq!(quartic_hvp(&x, &[1.0, 0.0, 0.0]), [5.0, 1.0, 0.0]);
    assert_eq!(quartic_hvp(&x, &[0.0, 1.0, 0.0]), [1.0, 15.0, -1.0]);
    assert_eq!(quartic_hvp(&x, &[0.0, 0.0, 1.0]), [0.0, -1.0, 4.0]);
}

#[test]
fn each_gradient_starts_from_fresh_state() {
    let first = gradient(theory_cubic, &[2.0, 1.0]).unwrap();
    let second = gradient(theory_cubic, &[2.0, 1.0]).unwrap();
    assert_eq!(first, second);
}

#[test]
fn rejects_bad_steps_and_lengths() {
    for h in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
        let result = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0, 0.0], h);
        assert!(matches!(result, Err(HvpError::Step(_))), "{h}");
    }
    let result = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0], 1e-3);
    let expected = HvpError::Length {
        point: 2,
        direction: 1,
    };
    assert_eq!(result.unwrap_err(), expected);
    let empty = central_hvp(theory_cubic, &[], &[], 1e-3).unwrap_err();
    let expected = HvpError::Length {
        point: 0,
        direction: 0,
    };
    assert_eq!(empty, expected);
    assert_eq!(gradient(theory_cubic, &[]).unwrap_err(), expected);
    // The wrong width reaches the matrix product, which reports it.
    let wrong = gradient(theory_cubic, &[1.0, 2.0, 3.0]).unwrap_err();
    assert!(matches!(
        wrong,
        HvpError::Tensor(TensorError::ShapeMismatch { .. })
    ));
}

fn not_scalar(x: &Var) -> Result<Var, TensorError> {
    Ok(x.mul_scalar(2.0))
}

fn constant(_: &Var) -> Result<Var, TensorError> {
    Ok(Var::constant(Tensor::scalar(3.0)))
}

#[test]
fn rejects_a_vector_output_and_handles_a_constant_one() {
    assert_eq!(
        gradient(not_scalar, &[1.0, 2.0]).unwrap_err(),
        HvpError::NotScalar(vec![1, 2])
    );
    assert_eq!(gradient(constant, &[1.0, 2.0]).unwrap(), [0.0, 0.0]);
}

#[test]
fn nan_stays_visible() {
    let gradient = gradient(theory_cubic, &[f64::NAN, 1.0]).unwrap();
    assert!(gradient[0].is_nan());
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[f64::NAN, 0.0], 1e-3).unwrap();
    assert!(product.iter().all(|p| p.is_nan()));
    assert!(max_abs_diff(&[f64::NAN, 0.0], &[0.0, 0.0]).is_nan());
    assert!(max_abs_diff(&[0.0, f64::NAN], &[0.0, 0.0]).is_nan());
    assert!(max_abs_diff(&[f64::NAN, 5.0], &[0.0, 0.0]).is_nan());
    assert_eq!(max_abs_diff(&[1.0, -3.0], &[0.5, 0.0]), 3.0);
}

#[test]
fn errors_explain_themselves() {
    assert_eq!(
        HvpError::Step(0.0).to_string(),
        "the step must be finite and positive, not 0"
    );
    let length = HvpError::Length {
        point: 2,
        direction: 1,
    };
    assert_eq!(length.to_string(), "point has 2 entries, direction 1");
    assert_eq!(
        HvpError::NotScalar(vec![1, 2]).to_string(),
        "the function returned shape [1, 2]"
    );
}

//! Activation functions: values, gradients, extremes and NaN.

mod support;

use deriva_nn::{Activation, Layer};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

const ALL: [Activation; 5] = [
    Activation::Identity,
    Activation::Relu,
    Activation::LeakyRelu(0.1),
    Activation::Tanh,
    Activation::Sigmoid,
];

fn at(f: Activation, z: f64) -> f64 {
    let y = f.forward(&Var::constant(Tensor::scalar(z))).unwrap();
    y.value().item().unwrap()
}

/// The input gradient (local slope) at one point, after backpropagation.
fn slope(f: Activation, z: f64) -> f64 {
    let z = Var::new(Tensor::scalar(z));
    f.apply(&z).unwrap().backward().unwrap();
    z.grad().unwrap().item().unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn values_match_the_definitions() {
    for z in [-3.0, -0.5, 0.0, 0.25, 2.0] {
        assert_eq!(at(Activation::Identity, z), z);
        assert_eq!(at(Activation::Relu, z), if z > 0.0 { z } else { 0.0 });
        let leaky = if z > 0.0 { z } else { 0.1 * z };
        assert!(close(at(Activation::LeakyRelu(0.1), z), leaky));
        assert_eq!(at(Activation::Tanh, z), z.tanh());
        let sigmoid = 1.0 / (1.0 + (-z).exp());
        assert!(close(at(Activation::Sigmoid, z), sigmoid));
    }
}

#[test]
fn gradients_match_finite_differences() {
    for f in ALL {
        let z = Var::new(mixed(&[2, 3]));
        let variables = [z.clone()];
        check_gradients(&f.describe(), &variables, || weighted_sum(&f.forward(&z)?));
    }
}

#[test]
fn slopes_at_zero() {
    let expected = [1.0, 0.0, 0.0, 1.0, 0.25];
    for (f, expected) in ALL.into_iter().zip(expected) {
        assert_eq!(slope(f, 0.0), expected, "{f:?}");
    }
}

#[test]
fn extreme_inputs_stay_finite_and_saturate() {
    assert_eq!(at(Activation::Sigmoid, 1000.0), 1.0);
    assert_eq!(at(Activation::Sigmoid, -1000.0), 0.0);
    assert_eq!(slope(Activation::Sigmoid, 1000.0), 0.0);
    assert_eq!(slope(Activation::Tanh, -1000.0), 0.0);
    assert_eq!(slope(Activation::Relu, -1000.0), 0.0);
    assert_eq!(slope(Activation::LeakyRelu(0.1), -1000.0), 0.1);
}

#[test]
fn nan_stays_visible() {
    for f in ALL {
        assert!(at(f, f64::NAN).is_nan(), "{f:?}");
    }
    for f in [Activation::Tanh, Activation::Sigmoid] {
        assert!(slope(f, f64::NAN).is_nan(), "{f:?}");
    }
}

#[test]
fn activations_have_no_parameters() {
    assert!(ALL.iter().all(|f| f.parameters().is_empty()));
    assert_eq!(Activation::Relu.describe(), "Relu");
}

#[test]
fn invalid_leaky_slopes_are_reported() {
    let z = Var::new(Tensor::scalar(2.0));
    for slope in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -0.1] {
        assert!(Activation::LeakyRelu(slope).apply(&z).is_err());
    }
}

#[test]
fn relu_family_preserves_nonfinite_gradient_failures() {
    for activation in [Activation::Relu, Activation::LeakyRelu(0.1)] {
        assert!(slope(activation, f64::NAN).is_nan());
        for upstream in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let x = Var::new(Tensor::scalar(-2.0));
            activation
                .apply(&x)
                .unwrap()
                .mul_scalar(upstream)
                .backward()
                .unwrap();
            assert!(
                x.grad().unwrap().item().unwrap().is_nan(),
                "{activation:?} {upstream}"
            );
        }
    }
}

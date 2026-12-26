//! Compares gradients with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

/// Runs `loss` and checks every element of every variable's gradient.
pub fn check_gradients(name: &str, variables: &[Var], loss: impl Fn() -> Result<Var, NnError>) {
    for v in variables {
        v.zero_grad();
    }
    loss().unwrap().backward().unwrap();
    for (which, variable) in variables.iter().enumerate() {
        let grad = variable.grad().expect("every variable affects the loss");
        assert_eq!(grad.shape(), variable.shape(), "{name}: variable {which}");
        let original = variable.value();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let loss_at = |x: f64| {
                let mut values = original.to_vec();
                values[position] = x;
                let changed = Tensor::from_vec(values, original.shape()).unwrap();
                variable.set_value(changed).unwrap();
                loss().unwrap().value().item().unwrap()
            };
            let at = original.to_vec()[position];
            let estimate = central_difference(loss_at, at, H).unwrap();
            variable.set_value(original.clone()).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: variable {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// Reduces any output to one number, weighting each element differently so
/// that errors in position cannot cancel.
pub fn weighted_sum(output: &Var) -> Result<Var, NnError> {
    let weights = Tensor::arange(output.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&output.shape())?;
    Ok(output.try_mul(&Var::constant(weights))?.sum())
}

/// Values of both signs, away from 0.
pub fn mixed(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| {
        let size = 0.4 + (i * 7 % 11) as f64 * 0.17;
        if i % 2 == 0 { size } else { -size }
    });
    Tensor::from_vec(values.collect(), shape).unwrap()
}

//! The linear layer: values, shapes, gradients and errors.

mod support;

use deriva_nn::{Init, Layer, Linear, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn every_output_is_a_weighted_sum_plus_a_bias() {
    let w = matrix(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let layer = Linear::from_tensors(w, Tensor::vector(&[10.0, 20.0, 30.0])).unwrap();
    let x = Var::constant(matrix(&[1.0, 0.0, 2.0, -1.0], &[2, 2]));
    let y = layer.forward(&x).unwrap().value();
    let expected = matrix(&[11.0, 22.0, 33.0, 8.0, 19.0, 30.0], &[2, 3]);
    assert_eq!(y, expected);
}

#[test]
fn gradients_match_finite_differences() {
    let layer = Linear::from_tensors(mixed(&[3, 4]), mixed(&[4])).unwrap();
    let x = Var::new(mixed(&[2, 3]));
    let variables = [x.clone(), layer.weight().clone(), layer.bias().clone()];
    check_gradients("linear", &variables, || weighted_sum(&layer.forward(&x)?));
}

#[test]
fn parameters_are_handles_to_the_layer_itself() {
    let layer = Linear::from_tensors(mixed(&[1, 1]), mixed(&[1])).unwrap();
    layer.parameters()[0]
        .set_value(matrix(&[7.0], &[1, 1]))
        .unwrap();
    layer.parameters()[1]
        .set_value(Tensor::vector(&[1.0]))
        .unwrap();
    let x = Var::constant(matrix(&[2.0], &[1, 1]));
    assert_eq!(layer.forward(&x).unwrap().value().item(), Some(15.0));
}

#[test]
fn a_new_layer_is_reproducible_and_starts_with_zero_biases() {
    let make = |seed| Linear::new(3, 2, Init::Xavier, &mut Random::new(seed)).unwrap();
    let (a, b, c) = (make(1), make(1), make(2));
    assert_eq!(a.weight().value(), b.weight().value());
    assert_ne!(a.weight().value(), c.weight().value());
    assert_eq!(a.bias().value().to_vec(), [0.0, 0.0]);
    assert_eq!(a.parameter_count(), 8);
    assert_eq!(a.describe(), "Linear 3 -> 2");
}

#[test]
fn wrong_shapes_are_reported() {
    let rank = Linear::from_tensors(Tensor::vector(&[1.0]), Tensor::vector(&[1.0]));
    assert_eq!(
        rank.err(),
        Some(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: 1
        }))
    );
    // A bias of shape [1] would broadcast silently, so it is refused.
    let bias = Linear::from_tensors(mixed(&[2, 3]), Tensor::vector(&[0.0]));
    let expected = NnError::Shape {
        op: "linear bias",
        expected: vec![3],
        actual: vec![1],
    };
    assert_eq!(bias.err(), Some(expected));
    let layer = Linear::from_tensors(mixed(&[2, 3]), Tensor::zeros(&[3]).unwrap()).unwrap();
    let error = layer.forward(&Var::constant(mixed(&[4, 5]))).err();
    let error: &dyn std::error::Error = &error.unwrap();
    assert!(error.source().is_some());
    assert!(Linear::new(0, 2, Init::He, &mut Random::new(1)).is_err());
}

#[test]
fn nan_stays_visible_in_values_and_gradients() {
    let layer = Linear::from_tensors(mixed(&[2, 1]), mixed(&[1])).unwrap();
    let x = Var::new(matrix(&[f64::NAN, 1.0, 1.0, 1.0], &[2, 2]));
    let y = layer.forward(&x).unwrap();
    assert!(y.value().to_vec()[0].is_nan() && y.value().to_vec()[1].is_finite());
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    for p in layer.parameters() {
        assert!(p.grad().unwrap().iter().all(f64::is_nan));
    }
}

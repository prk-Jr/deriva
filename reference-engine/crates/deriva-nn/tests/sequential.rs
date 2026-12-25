//! Networks: order of layers, shapes, parameters and gradients.

mod support;

use deriva_nn::{Activation, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn mlp(sizes: &[usize], activation: Activation) -> Sequential {
    Sequential::mlp(sizes, activation, Init::Xavier, &mut Random::new(7)).unwrap()
}

#[test]
fn layers_are_applied_in_order() {
    let w = Tensor::from_vec(vec![2.0], &[1, 1]).unwrap();
    let double = || Linear::from_tensors(w.clone(), Tensor::vector(&[-6.0])).unwrap();
    let x = Var::constant(Tensor::from_vec(vec![1.0], &[1, 1]).unwrap());
    // relu(2x - 6) and 2 relu(x) - 6 differ at x = 1.
    let before = Sequential::new(vec![Box::new(double()), Box::new(Activation::Relu)]);
    let after = Sequential::new(vec![Box::new(Activation::Relu), Box::new(double())]);
    assert_eq!(before.forward(&x).unwrap().value().item(), Some(0.0));
    assert_eq!(after.forward(&x).unwrap().value().item(), Some(-4.0));
}

#[test]
fn an_mlp_has_activations_only_between_linear_layers() {
    let network = mlp(&[2, 8, 4, 3], Activation::Tanh);
    assert_eq!(
        network.describe(),
        "Linear 2 -> 8, Tanh, Linear 8 -> 4, Tanh, Linear 4 -> 3"
    );
    // (2*8 + 8) + (8*4 + 4) + (4*3 + 3)
    assert_eq!(network.parameter_count(), 75);
    assert_eq!(network.parameters().len(), 6);
}

#[test]
fn forward_all_ends_with_forward() {
    let network = mlp(&[2, 4, 3], Activation::Sigmoid);
    let x = Var::constant(mixed(&[5, 2]));
    let all = network.forward_all(&x).unwrap();
    let shapes: Vec<_> = all.iter().map(Var::shape).collect();
    assert_eq!(shapes, [[5, 4], [5, 4], [5, 3]]);
    assert_eq!(all[2].value(), network.forward(&x).unwrap().value());
}

#[test]
fn gradients_match_finite_differences_for_every_activation() {
    for activation in [
        Activation::Identity,
        Activation::Relu,
        Activation::LeakyRelu(0.2),
        Activation::Tanh,
        Activation::Sigmoid,
    ] {
        let network = mlp(&[3, 4, 4, 2], activation);
        let x = Var::new(mixed(&[2, 3]));
        let mut variables = network.parameters();
        variables.push(x.clone());
        check_gradients(&network.describe(), &variables, || {
            weighted_sum(&network.forward(&x)?)
        });
    }
}

#[test]
fn without_activations_depth_adds_nothing() {
    let network = mlp(&[2, 5, 3], Activation::Identity);
    let p: Vec<Tensor> = network.parameters().iter().map(Var::value).collect();
    let w = p[0].matmul(&p[2]).unwrap();
    let b = p[1].reshape(&[1, 5]).unwrap().matmul(&p[2]).unwrap();
    let b = b.reshape(&[3]).unwrap().try_add(&p[3]).unwrap();
    let single = Linear::from_tensors(w, b).unwrap();
    let x = Var::constant(mixed(&[4, 2]));
    let deep = network.forward(&x).unwrap().value().to_vec();
    let flat = single.forward(&x).unwrap().value().to_vec();
    assert!(deep.iter().zip(&flat).all(|(a, b)| (a - b).abs() < 1e-12));
}

#[test]
fn equal_hidden_weights_receive_equal_gradients_in_one_pass() {
    let w = |n, m| Tensor::full(&[n, m], 0.5).unwrap();
    let zeros = |n| Tensor::zeros(&[n]).unwrap();
    let hidden = Linear::from_tensors(w(2, 3), zeros(3)).unwrap();
    let hidden_weight = hidden.weight().clone();
    let output = Linear::from_tensors(w(3, 1), zeros(1)).unwrap();
    let network = Sequential::new(vec![
        Box::new(hidden),
        Box::new(Activation::Tanh),
        Box::new(output),
    ]);
    let y = network.forward(&Var::constant(mixed(&[4, 2]))).unwrap();
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    let grad = hidden_weight.grad().unwrap().to_vec();
    for input in 0..2 {
        assert_eq!(grad[3 * input], grad[3 * input + 1]);
        assert_eq!(grad[3 * input], grad[3 * input + 2]);
    }
    assert_ne!(grad[0], 0.0);
}

#[test]
fn impossible_sizes_are_reported() {
    let make = |sizes: &[usize]| {
        Sequential::mlp(sizes, Activation::Relu, Init::He, &mut Random::new(1)).err()
    };
    assert_eq!(make(&[]), Some(NnError::Zero { what: "layers" }));
    assert_eq!(make(&[3]), Some(NnError::Zero { what: "layers" }));
    assert_eq!(make(&[3, 0]), Some(NnError::Zero { what: "outputs" }));
}

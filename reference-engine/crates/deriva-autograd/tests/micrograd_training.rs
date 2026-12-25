//! End-to-end checks: a network's gradients, and a network that learns.
//!
//! Course: docs/course/part-2/implementation/07-micrograd-style-experiments.md

#[path = "../examples/support/mlp.rs"]
mod mlp;

use deriva_core::central_difference;
use mlp::{Mlp, XOR, train_step};

#[test]
fn every_parameter_gradient_matches_a_finite_difference() {
    let network = Mlp::new(&[2, 4, 1], 7);
    network.loss(&XOR).backward();

    for (index, parameter) in network.parameters().iter().enumerate() {
        let original = parameter.data();
        let loss_at = |x: f64| {
            parameter.set_data(x);
            network.loss(&XOR).data()
        };
        let numerical = central_difference(loss_at, original, 1e-5).unwrap();
        parameter.set_data(original);
        let automatic = parameter.grad();
        assert!(
            (automatic - numerical).abs() < 1e-8,
            "parameter {index}: automatic {automatic}, numerical {numerical}"
        );
    }
}

#[test]
fn the_network_learns_xor() {
    let network = Mlp::new(&[2, 4, 1], 7);
    let before = network.loss(&XOR).data();
    for _ in 0..200 {
        train_step(&network, &XOR, 0.5);
    }
    let after = network.loss(&XOR).data();
    assert!(after < before / 10.0, "loss went from {before} to {after}");
    for (inputs, target) in &XOR {
        let output = network.forward(inputs).data();
        assert_eq!(output.signum(), *target, "wrong sign for {inputs:?}");
    }
}

#[test]
fn training_is_deterministic() {
    let run = || {
        let network = Mlp::new(&[2, 4, 1], 7);
        (0..20)
            .map(|_| train_step(&network, &XOR, 0.5))
            .collect::<Vec<f64>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn old_graphs_are_freed_and_parameters_survive() {
    let network = Mlp::new(&[2, 4, 1], 7);
    let parameter = network.parameters().remove(0);
    let before = parameter.handle_count();
    train_step(&network, &XOR, 0.5);
    assert_eq!(parameter.handle_count(), before);
}

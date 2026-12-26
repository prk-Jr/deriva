//! # Example: training a tiny network on XOR
//!
//! **Demonstrates:** forward pass, backward pass and parameter update, repeated
//! until a 2-4-1 network of tanh neurons has learned a function that no single
//! neuron can represent.
//!
//! **Theory:** `docs/course/part-2/theory/09-gradient-accumulation.md`
//!
//! **Run:** `cargo run --example micrograd_mlp`
//!
//! **Experiment:** change the learning rate, the seed or the number of hidden
//! neurons.

#[path = "support/mlp.rs"]
mod mlp;

use deriva_autograd::graph::reachable;
use mlp::{Mlp, XOR, train_step};

fn main() {
    let network = Mlp::new(&[2, 4, 1], 7);
    println!("parameters = {}", network.parameters().len());
    println!(
        "nodes in one loss graph = {}",
        reachable(&network.loss(&XOR)).len()
    );

    println!();
    println!("step  loss");
    for step in 0..200 {
        let loss = train_step(&network, &XOR, 0.5);
        if step % 25 == 0 {
            println!("{step:>4}  {loss:.6}");
        }
    }
    println!(" 200  {:.6}", network.loss(&XOR).data());

    println!();
    for (inputs, target) in &XOR {
        println!(
            "{inputs:?} -> {:>9.6}  (target {target})",
            network.forward(inputs).data()
        );
    }
}

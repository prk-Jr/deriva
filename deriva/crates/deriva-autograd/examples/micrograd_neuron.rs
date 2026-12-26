//! # Example: one neuron, differentiated and trained
//!
//! **Demonstrates:** the gradients of a single tanh neuron, then 20 steps of
//! gradient descent on its three parameters.
//!
//! **Theory:** `docs/course/part-2/theory/07-backpropagation.md`,
//! `docs/course/part-2/theory/09-gradient-accumulation.md`
//!
//! **Run:** `cargo run --example micrograd_neuron`
//!
//! **Experiment:** delete the `loss.zero_grad()` line and compare the losses.

use deriva_autograd::Value;

fn main() {
    let x1 = Value::new(2.0).with_name("x1");
    let x2 = Value::new(0.0).with_name("x2");
    let w1 = Value::new(-3.0).with_name("w1");
    let w2 = Value::new(1.0).with_name("w2");
    let bias = Value::new(6.7).with_name("bias");

    let sum = &x1 * &w1 + &x2 * &w2 + &bias;
    let output = sum.tanh();
    output.backward();

    println!("sum = {:.6}, output = {:.6}", sum.data(), output.data());
    for value in [&x1, &w1, &x2, &w2, &bias] {
        println!(
            "{:<4} = {:>4}  d output / d {:<4} = {:>9.6}",
            value.name().unwrap_or_default(),
            value.data(),
            value.name().unwrap_or_default(),
            value.grad()
        );
    }

    let target = -0.5;
    println!();
    println!("training toward {target}");
    println!("step  output     loss");
    for step in 0..=20 {
        let output = (&x1 * &w1 + &x2 * &w2 + &bias).tanh();
        let loss = (&output - target).pow(2.0);
        if step % 5 == 0 {
            println!("{step:>4}  {:>9.6}  {:.6}", output.data(), loss.data());
        }
        loss.zero_grad();
        loss.backward();
        for parameter in [&w1, &w2, &bias] {
            parameter.set_data(parameter.data() - 0.1 * parameter.grad());
        }
    }
}

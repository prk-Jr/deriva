//! # Example: a backward pass, step by step
//!
//! **Demonstrates:** seeding, propagation and accumulation in `d = (a * b) + a`.
//!
//! **Theory:** `docs/course/part-2/theory/07-backpropagation.md`
//!
//! **Run:** `cargo run --example backward_pass`
//!
//! **Experiment:** change `d` to `&n * &a`. Work out every line before running.

use deriva_autograd::{BackwardStep, Value};

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let n = (&a * &b).with_name("n");
    let d = (&n + &a).with_name("d");

    for step in d.backward_with_trace() {
        match step {
            BackwardStep::Seed { node, grad_after } => {
                println!("seed   {}: grad = {grad_after}", name(&node));
            }
            BackwardStep::Propagate {
                node,
                target,
                local_derivative,
                contribution,
                grad_before,
                grad_after,
            } => println!(
                "{} -> {}: {} * {local_derivative} = {contribution},  grad {grad_before} -> {grad_after}",
                name(&node),
                name(&target),
                node.grad(),
            ),
        }
    }

    println!();
    for value in [&a, &b, &n, &d] {
        println!("{value:?}");
    }

    d.backward();
    println!();
    println!("after a second backward: {a:?}");
    d.zero_grad();
    println!("after zero_grad:         {a:?}");
}

fn name(value: &Value) -> String {
    value.name().unwrap_or_else(|| format!("#{}", value.id()))
}

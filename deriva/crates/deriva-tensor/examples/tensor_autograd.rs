//! Gradients of a linear layer, and a few steps of gradient descent.
//!
//! Theory: Part III theory lesson 10.
//! Run with: `cargo run --example tensor_autograd`
//! Experiment: change the learning rate, or initialise W differently.

use deriva_tensor::{Tensor, TensorError, Var};

/// Mean squared error of the linear layer X W + b.
fn loss(x: &Var, w: &Var, b: &Var, y: &Var) -> Result<Var, TensorError> {
    let error = x.matmul(w)?.try_add(b)?.try_sub(y)?;
    error.try_mul(&error)?.mean()
}

fn main() -> Result<(), TensorError> {
    // Three examples with two inputs; targets follow y = 2 x0 - x1 + 1.
    let x = Var::constant(Tensor::from_vec(
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        &[3, 2],
    )?);
    let y = Var::constant(Tensor::from_vec(vec![3.0, 0.0, 2.0], &[3, 1])?);
    let w = Var::new(Tensor::zeros(&[2, 1])?);
    let b = Var::new(Tensor::zeros(&[1])?);

    let first = loss(&x, &w, &b, &y)?;
    first.backward()?;
    println!("loss = {:.4}", first.value());
    for (name, var) in [("W", &w), ("b", &b)] {
        if let Some(grad) = var.grad() {
            println!("gradient of {name}, shape {:?} =\n{grad:.4}", grad.shape());
        }
    }
    println!("x needs a gradient: {}", x.requires_grad());

    println!("\nstep      loss");
    for step in 0..=200 {
        w.zero_grad();
        b.zero_grad();
        let current = loss(&x, &w, &b, &y)?;
        current.backward()?;
        if step % 40 == 0 {
            println!("{step:>4}  {:.6}", current.value());
        }
        for parameter in [&w, &b] {
            if let Some(grad) = parameter.grad() {
                parameter.set_value(&parameter.value() - &grad.mul_scalar(0.3))?;
            }
        }
    }
    println!("W =\n{:.3}", w.value());
    println!("b = {:.3}", b.value());

    if let Err(error) = x.matmul(&w)?.backward() {
        println!("\nbackward on a matrix: {error}");
    }
    Ok(())
}

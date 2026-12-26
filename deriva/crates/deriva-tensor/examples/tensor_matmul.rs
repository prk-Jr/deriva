//! Matrix multiplication, its laws, and a linear layer.
//!
//! Theory: Part III theory lesson 8.
//! Run with: `cargo run --example tensor_matmul`
//! Experiment: change the batch size and predict which shapes change.

use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])?;
    let c = a.matmul(&b)?;
    println!("A B =\n{c}");
    println!("B A =\n{}", b.matmul(&a)?);

    let left = c.transpose(0, 1)?;
    let right = b.transpose(0, 1)?.matmul(&a.transpose(0, 1)?)?;
    println!("(A B)^T == B^T A^T: {}", left == right);

    match a.matmul(&a) {
        Ok(_) => println!("unexpectedly multiplied"),
        Err(error) => println!("A A: {error}"),
    }

    // A linear layer: a batch of 4 examples, 3 inputs each, 2 outputs.
    let x = Tensor::arange(12).reshape(&[4, 3])?;
    let w = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2])?;
    let bias = Tensor::vector(&[0.5, -0.5]);
    println!("X W + b =\n{}", &x.matmul(&w)? + &bias);
    Ok(())
}

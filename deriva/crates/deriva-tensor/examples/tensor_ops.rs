//! Element-wise operations and reductions on one small matrix.
//!
//! Theory: Part III theory lessons 6 and 7.
//! Run with: `cargo run --example tensor_ops`
//! Experiment: predict each result's shape before reading the output.

use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let a = Tensor::from_vec(vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3])?;
    let b = Tensor::full(&[2, 3], 10.0)?;

    println!("a =\n{a}");
    println!("a + b =\n{}", &a + &b);
    println!("a * a =\n{}", &a * &a);
    println!("relu(a) =\n{}", a.relu());
    println!("tanh(a) =\n{:.3}", a.tanh());

    println!(
        "sum = {}, mean = {}, max = {}",
        a.sum(),
        a.mean()?,
        a.max()?
    );
    println!("sum over axis 0 = {}", a.sum_axis(0, false)?);
    println!("sum over axis 1 = {}", a.sum_axis(1, false)?);
    println!("sum over axis 1, keep_dim =\n{}", a.sum_axis(1, true)?);

    if let Err(error) = a.try_add(&Tensor::arange(2)) {
        println!("a + [0, 1]: {error}");
    }
    if let Err(error) = Tensor::vector(&[]).mean() {
        println!("mean of []: {error}");
    }
    Ok(())
}

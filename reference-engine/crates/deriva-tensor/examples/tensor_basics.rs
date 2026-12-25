//! Builds tensors of several ranks and prints how each is described.
//!
//! Theory: Part III theory lessons 1 to 3.
//! Run with: `cargo run --example tensor_basics`
//! Experiment: change a shape and predict the strides before running.

use deriva_tensor::{Tensor, TensorError};

fn describe(name: &str, t: &Tensor) {
    println!(
        "{name}: rank {}, shape {:?}, strides {:?}, {} element(s)",
        t.rank(),
        t.shape(),
        t.strides(),
        t.len()
    );
    println!("{t}\n");
}

fn main() -> Result<(), TensorError> {
    describe("scalar", &Tensor::scalar(5.0));
    describe("vector", &Tensor::vector(&[1.0, 2.0, 3.0]));

    let values: Vec<f64> = (1..=6).map(f64::from).collect();
    describe("matrix", &Tensor::from_vec(values.clone(), &[2, 3])?);
    describe("same data", &Tensor::from_vec(values, &[3, 2])?);
    describe("rank 3", &Tensor::full(&[2, 2, 2], 0.5)?);

    match Tensor::from_vec(vec![1.0, 2.0, 3.0], &[2, 2]) {
        Ok(t) => println!("unexpectedly built {t}"),
        Err(error) => println!("rejected: {error}"),
    }
    match Tensor::zeros(&[usize::MAX, 2]) {
        Ok(_) => println!("unexpectedly allocated"),
        Err(error) => println!("rejected: {error}"),
    }
    Ok(())
}

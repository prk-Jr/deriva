//! Broadcasting as zero-stride views, and its mirror image, summing back.
//!
//! Theory: Part III theory lesson 5.
//! Run with: `cargo run --example tensor_broadcasting`
//! Experiment: try other pairs of shapes and predict which are rejected.

use deriva_tensor::{Tensor, TensorError, broadcast_shapes};

fn main() -> Result<(), TensorError> {
    let pairs: [(&[usize], &[usize]); 6] = [
        (&[2, 3], &[3]),
        (&[2, 3], &[2, 1]),
        (&[2, 1], &[1, 3]),
        (&[3, 1], &[3]),
        (&[2, 3], &[]),
        (&[2, 3], &[2]),
    ];
    for (a, b) in pairs {
        match broadcast_shapes("add", a, b) {
            Ok(shape) => println!("{a:?} with {b:?} -> {shape:?}"),
            Err(error) => println!("{a:?} with {b:?} -> error: {error}"),
        }
    }

    let x = Tensor::arange(6).reshape(&[2, 3])?;
    let bias = Tensor::vector(&[10.0, 20.0, 30.0]);
    println!("\nx =\n{x}");
    println!("x + [10, 20, 30] =\n{}", &x + &bias);
    let column = Tensor::vector(&[100.0, 200.0]).reshape(&[2, 1])?;
    println!("x + [[100], [200]] =\n{}", &x + &column);

    let wide = bias.broadcast_to(&[2, 3])?;
    println!(
        "\nbias stretched to {:?}: strides {:?}, shared {}",
        wide.shape(),
        wide.strides(),
        wide.shares_storage_with(&bias)
    );
    println!("{wide}");
    println!("summed back to [3]: {}", wide.sum_to_shape(&[3])?);

    let predictions = Tensor::vector(&[1.0, 2.0, 3.0]);
    let targets = predictions.reshape(&[3, 1])?;
    println!("\nA silent surprise, [3] - [3, 1]:");
    println!("{}", &predictions - &targets);
    Ok(())
}

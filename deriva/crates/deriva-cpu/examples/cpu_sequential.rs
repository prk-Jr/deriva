//! The sequential reference, and why the grouping of a sum is visible.
//!
//! Theory: Part V theory lessons 1, 5, 7 and 8.
//! Run with: `cargo run --example cpu_sequential`
//! Experiment: change the number of copies and predict which sums agree.

use deriva_cpu::{kernels, layout::CHUNK, sequential};
use deriva_tensor::summation::{naive_sum, pairwise_sum};
use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let t = Tensor::arange(6).reshape(&[2, 3])?;
    println!("t =\n{t}");
    println!("t * t =\n{}", sequential::map(&t, |x| x * x));
    let row = Tensor::vector(&[10.0, 20.0, 30.0]);
    let shifted = sequential::zip_with(&t, &row, "add", |x, y| x + y)?;
    println!("t + [10, 20, 30] =\n{shifted}");
    println!("sum of columns = {}", sequential::sum_axis(&t, 0)?);
    println!(
        "sum {}, mean {}, max {}",
        sequential::sum(&t),
        sequential::mean(&t)?,
        sequential::max(&t)?
    );

    let n = 1_000_000;
    let tenths = vec![0.1; n];
    println!("\none million times 0.1, chunk = {CHUNK}");
    println!("left to right  {}", naive_sum(&tenths));
    println!("eight lanes    {}", kernels::sum_lanes(&tenths));
    println!("pairwise       {}", pairwise_sum(&tenths));
    println!(
        "chunked        {}",
        sequential::sum(&Tensor::vector(&tenths))
    );

    let hidden = Tensor::vector(&[1.0, f64::NAN, 2.0]);
    println!("\nsum with a NaN: {}", sequential::sum(&hidden));
    println!("max with a NaN: {}", sequential::max(&hidden)?);
    println!(
        "f64::max folds it away: {}",
        hidden.iter().fold(0.0, f64::max)
    );
    Ok(())
}

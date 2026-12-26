//! Why a parallel sum can change, and how fixed chunks stop it.
//!
//! Theory: Part V theory lessons 7, 8 and 10.
//! Run with: `cargo run --example cpu_reductions`
//! Experiment: change the length and predict which lines still agree.

use deriva_cpu::{kernels, reductions, sequential};
use deriva_tensor::summation::naive_sum;
use deriva_tensor::{Tensor, TensorError};

/// What a sum split evenly between `threads` threads would compute.
fn sum_in_parts(values: &[f64], threads: usize) -> f64 {
    let piece = values.len().div_ceil(threads);
    let partials: Vec<f64> = values.chunks(piece).map(naive_sum).collect();
    naive_sum(&partials)
}

fn main() -> Result<(), TensorError> {
    let (a, b, c) = (1e16, -1e16, 1.0);
    println!("(a + b) + c = {}", (a + b) + c);
    println!("a + (b + c) = {}", a + (b + c));

    let values: Vec<f64> = (1..=1_000_000).map(|i| 1.0 / f64::from(i)).collect();
    let t = Tensor::vector(&values);
    println!("\n1 + 1/2 + ... + 1/1000000, one part per thread:");
    for threads in [1, 2, 4, 8] {
        println!("  {threads} parts: {}", sum_in_parts(&values, threads));
    }

    println!("fixed chunks:");
    println!("  sequential: {}", sequential::sum(&t));
    for threads in [1, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("the operating system can start a few threads");
        println!(
            "  {threads} threads:  {}",
            pool.install(|| reductions::sum(&t))
        );
    }

    let grid = t.reshape(&[1000, 1000])?;
    let columns = reductions::sum_axis(&grid, 0)?;
    println!("\ncolumn sums: shape {:?}", columns.shape());
    println!(
        "equal to the reference: {}",
        columns == sequential::sum_axis(&grid, 0)?
    );

    let mut with_nan = values;
    with_nan[777_777] = f64::NAN;
    println!(
        "\nmax by f64::max  = {}",
        with_nan.iter().fold(0.0, |m, &x| f64::max(m, x))
    );
    println!(
        "max by reductions = {}",
        reductions::max(&Tensor::vector(&with_nan))?
    );
    println!(
        "max by larger     = {}",
        with_nan.iter().fold(0.0, |m, &x| kernels::larger(m, x))
    );
    Ok(())
}

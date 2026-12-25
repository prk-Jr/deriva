//! Measures how the order of memory accesses affects running time.
//!
//! Theory: Part III theory lessons 3, 4 and 8.
//! Run with: `cargo run --release --example tensor_layout_timing`
//! Timings differ between machines and runs; only compare rows of one run.
//! Experiment: change the sizes and watch where the ratios change.

use std::hint::black_box;
use std::time::{Duration, Instant};

use deriva_tensor::{Tensor, TensorError};

const RUNS: usize = 7;

/// Runs `work` several times and prints the fastest, median and slowest run.
fn time(name: &str, mut work: impl FnMut() -> f64) {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            black_box(work());
            start.elapsed()
        })
        .collect();
    times.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "{name:<28} {:>10.2} {:>10.2} {:>10.2}",
        ms(times[0]),
        ms(times[RUNS / 2]),
        ms(times[RUNS - 1])
    );
}

/// Adds all elements of a row-major `n` by `n` matrix, row after row.
fn sum_by_rows(data: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            sum += data[i * n + j];
        }
    }
    sum
}

/// The same additions, column after column: each step jumps `n` elements.
fn sum_by_columns(data: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for j in 0..n {
        for i in 0..n {
            sum += data[i * n + j];
        }
    }
    sum
}

/// Square matrix product with loop order i, j, p.
fn product_ijp(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            for p in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

/// Square matrix product with loop order i, p, j.
fn product_ipj(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for p in 0..n {
            for j in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

/// Square matrix product with loop order j, p, i.
fn product_jpi(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        for p in 0..n {
            for i in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

fn main() -> Result<(), TensorError> {
    if cfg!(debug_assertions) {
        println!("Debug build: these timings mean little. Add --release.\n");
    }
    println!("milliseconds, {RUNS} runs each");
    println!(
        "{:<28} {:>10} {:>10} {:>10}",
        "", "fastest", "median", "slowest"
    );

    for n in [128, 1024, 4096] {
        let data = vec![1.0; n * n];
        println!("sum of {n} x {n}");
        time("  by rows", || sum_by_rows(black_box(&data), n));
        time("  by columns", || sum_by_columns(black_box(&data), n));
    }

    let n = 1024;
    let t = Tensor::ones(&[n, n])?;
    let view = t.transpose(0, 1)?;
    println!("copy a {n} x {n} tensor to a Vec");
    time("  contiguous", || black_box(&t).to_vec()[0]);
    time("  transposed view", || black_box(&view).to_vec()[0]);
    println!("add two {n} x {n} tensors");
    time("  contiguous + contiguous", || {
        (&t + &t).item().unwrap_or(0.0)
    });
    time("  contiguous + transposed", || {
        (&t + &view).item().unwrap_or(0.0)
    });

    for n in [128, 500, 512] {
        let a = vec![1.0; n * n];
        let b = vec![2.0; n * n];
        println!("product of {n} x {n} matrices");
        time("  order i, j, p", || {
            product_ijp(black_box(&a), black_box(&b), n)
        });
        time("  order i, p, j", || {
            product_ipj(black_box(&a), black_box(&b), n)
        });
        time("  order j, p, i", || {
            product_jpi(black_box(&a), black_box(&b), n)
        });
    }
    Ok(())
}

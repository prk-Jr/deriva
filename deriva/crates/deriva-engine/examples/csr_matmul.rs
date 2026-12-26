//! Compares a CSR × dense product with the dense `Tensor::matmul` result.
//!
//! `cargo run --example csr_matmul` checks correctness and counts storage and
//! work. `cargo run --release --example csr_matmul -- time` also measures
//! time; those numbers depend on the machine and are not part of the check.

#[path = "support/csr.rs"]
mod csr;

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;
use std::{env, process};

use csr::Csr;
use deriva_nn::Random;
use deriva_tensor::Tensor;

const ROWS: usize = 64;
const INNER: usize = 256;
const COLS: usize = 64;
const SEED: u64 = 2024;
const DENSITIES: [f64; 7] = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0];
const SAMPLES: usize = 15;

/// Median, minimum and maximum of one operation's run time in microseconds.
fn time(mut run: impl FnMut()) -> [f64; 3] {
    run(); // warm-up
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    [samples[SAMPLES / 2], samples[0], samples[SAMPLES - 1]]
}

fn check(density: f64, sparse: &Tensor, dense: &Tensor) -> Result<(), Box<dyn Error>> {
    let a = Csr::from_dense(sparse)?;
    let reference = sparse.matmul(dense)?;
    let product = a.matmul(dense)?;
    let stored = a.stored();
    let [rows, inner] = a.shape();
    println!(
        "{density:>7.2} {:>7.4} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>10}",
        stored as f64 / (rows * inner) as f64,
        stored,
        a.bytes(),
        8 * rows * inner,
        stored * COLS,
        rows * inner * COLS,
        csr::same_bits(&product, &reference),
        a.to_dense() == *sparse,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let timing = match env::args().nth(1).as_deref() {
        None => false,
        Some("time") => true,
        Some(other) => {
            eprintln!("unknown argument {other:?}; the only option is \"time\"");
            process::exit(2);
        }
    };
    let mut random = Random::new(SEED);
    let dense = csr::random_matrix(INNER, COLS, 1.0, &mut random);
    println!("A: [{ROWS}, {INNER}] at each density, B: dense [{INNER}, {COLS}], seed {SEED}");
    println!(
        "{:>7} {:>7} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>10}",
        "target",
        "actual",
        "stored",
        "CSR B",
        "dense B",
        "CSR mul",
        "dense mul",
        "same bits",
        "round trip"
    );
    let mut cases = Vec::new();
    for density in DENSITIES {
        let sparse = csr::random_matrix(ROWS, INNER, density, &mut random);
        check(density, &sparse, &dense)?;
        cases.push((density, sparse));
    }
    if timing {
        println!("time in microseconds: median [min, max] of {SAMPLES} runs");
        for (density, sparse) in &cases {
            let a = Csr::from_dense(sparse)?;
            let dense_time = time(|| drop(black_box(sparse.matmul(&dense))));
            let csr_time = time(|| drop(black_box(a.matmul(&dense))));
            let convert = time(|| drop(black_box(Csr::from_dense(sparse))));
            println!(
                "{density:>5.2}: dense {:>8.1} [{:.1}, {:.1}]  csr {:>8.1} [{:.1}, {:.1}]  convert {:>7.1}",
                dense_time[0],
                dense_time[1],
                dense_time[2],
                csr_time[0],
                csr_time[1],
                csr_time[2],
                convert[0]
            );
        }
    }
    Ok(())
}

//! Compares three summation algorithms on lists whose exact sum is known.
//!
//! Theory: Part III theory lesson 9.
//! Run with: `cargo run --example tensor_summation`
//! Experiment: reverse the order of the values, or use `f32`.

use deriva_tensor::summation::{kahan_sum, naive_sum, pairwise_sum};

fn main() {
    println!("n copies of 0.1: absolute error of the sum, compared with n / 10");
    println!(
        "{:>9}  {:>9}  {:>9}  {:>9}",
        "n", "naive", "pairwise", "kahan"
    );
    for exponent in 1..=7 {
        let n = 10_usize.pow(exponent);
        let values = vec![0.1; n];
        let exact = n as f64 / 10.0;
        println!(
            "{:>9}  {:>9.2e}  {:>9.2e}  {:>9.2e}",
            n,
            (naive_sum(&values) - exact).abs(),
            (pairwise_sum(&values) - exact).abs(),
            (kahan_sum(&values) - exact).abs()
        );
    }

    let values = [1e16, 1.0, 1.0, -1e16];
    println!("\n[1e16, 1, 1, -1e16]: the exact sum is 2");
    println!("naive    {}", naive_sum(&values));
    println!("pairwise {}", pairwise_sum(&values));
    println!("kahan    {}", kahan_sum(&values));

    println!("\nOrder matters:");
    println!("(0.1 + 0.2) + 0.3 = {}", (0.1 + 0.2) + 0.3);
    println!("0.1 + (0.2 + 0.3) = {}", 0.1 + (0.2 + 0.3));
}

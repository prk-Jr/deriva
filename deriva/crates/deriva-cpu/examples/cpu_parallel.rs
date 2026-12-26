//! Three ways to run the same element-wise operation.
//!
//! Theory: Part V theory lessons 2, 7, 8 and 10.
//! Run with: `cargo run --example cpu_parallel`
//! Experiment: change the thread counts. Which lines of output can change?

use std::num::NonZero;

use deriva_cpu::{parallel, scoped, sequential};
use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let n = 200_000;
    let t = Tensor::arange(n).map(|x| x / n as f64);
    let f = |x: f64| (3.0 * x).tanh() + 0.5 * x;
    let reference = sequential::map(&t, f);

    // Who gets which elements, when n is not divisible by the thread count.
    let piece = 10_usize.div_ceil(4);
    let positions: Vec<usize> = (0..10).collect();
    println!("10 elements for 4 threads, {piece} per piece:");
    for (thread, part) in positions.chunks(piece).enumerate() {
        println!("  thread {thread}: {part:?}");
    }

    for count in [1, 2, 3, 8] {
        let threads = NonZero::new(count).expect("counts above are not zero");
        let equal = scoped::map(&t, threads, f) == reference;
        println!("scoped, {count} threads: equal to the reference: {equal}");
    }
    for count in [1, 2, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .expect("the operating system can start a few threads");
        let equal = pool.install(|| parallel::map(&t, f)) == reference;
        println!("Rayon,  {count} threads: equal to the reference: {equal}");
    }

    let mut values = vec![1.0; n];
    values[123_456] = f64::NAN;
    let doubled = parallel::map(&Tensor::vector(&values), |x| 2.0 * x);
    let nans: Vec<usize> = (0..n)
        .filter(|&i| doubled.get(&[i]).is_ok_and(f64::is_nan))
        .collect();
    println!("NaN found at {nans:?}");
    Ok(())
}

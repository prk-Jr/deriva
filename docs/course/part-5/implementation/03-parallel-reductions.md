---
track: implementation
lesson: Part V · Implementation lesson 3
status: available
prerequisites:
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism#map-and-zip
  - text: Work Partitioning
    link: /course/part-5/theory/08-work-partitioning#disjoint-slices
  - text: Rayon
    link: /course/part-5/theory/10-rayon#indexed-order
companions:
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism#reductions
---

# Parallel Reductions

<LessonMeta />

## Learning objective

Keep arithmetic grouping independent of task completion and worker count, including a deliberate maximum tie policy.

## Before you start

Complete Parts I–IV in the same learner workspace. Paste each file below in full; do not create engine files in the course repository. Use the workspace toolchain and Cargo from the earlier lessons.

| Required theory | Why now |
| --- | --- |
| [Data Parallelism](/course/part-5/theory/07-data-parallelism#map-and-zip) | Define map/zip correspondence and fixed-tree reductions. |
| [Work Partitioning](/course/part-5/theory/08-work-partitioning#disjoint-slices) | Prove output chunks are disjoint and cover the remainder. |
| [Rayon](/course/part-5/theory/10-rayon#indexed-order) | Explain indexed order, pool reuse and task-local scratch. |

## What you will build

Overview only: the files below extend `crates/deriva-cpu/`. The public API is `reductions::{sum, mean, max, sum_axis}`.

```text
crates/deriva-cpu/
  src/lib.rs
  src/reductions.rs
  tests/reductions.rs
  tests/boundaries.rs
  examples/cpu_reductions.rs
```

The numerical contract fixes chunk boundaries and pairwise combination order in this source. Finite test inputs agree bitwise with the reference on this build/platform, across the tested worker counts. This is not a cross-platform guarantee or a NaN payload guarantee. Maximum uses ordered chunk partials and the first equal value, so `[-0.0, +0.0]` retains negative zero. The sum’s positive-zero initial identity can turn an all-negative-zero input into positive zero.

## Step 1 — `src/lib.rs` {#step-1-src-lib-rs}

Publish tensor reductions alongside the sequential reference and the element-wise schedulers. [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

| Primitive | Why this file uses it |
| --- | --- |
| `pub mod reductions` | Give callers one path for operations that combine values. It keeps `reductions::sum` distinct from `sequential::sum` so learners can call both in the same experiment. [Reduction trees](/course/part-5/theory/07-data-parallelism#reductions) |
| Crate `//!` docs and retained sum doctest | Keep the scope of the numerical guarantee visible and continue compiling a use of the sequential API with doctests. [Integration tests and doctests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Re-exporting both sets of reduction functions at the crate root would require aliases for `sum`, `mean`, `max` and `sum_axis`. Adding reductions inside `parallel` would combine operations with a fixed arithmetic tree and operations whose outputs can be computed independently in a single module.

::: code-group

```rust [crates/deriva-cpu/src/lib.rs]
//! Inspectable CPU operations over immutable tensors.
//! Pure closures are required for scheduling-independent element results.
//! Finite bit equality is tested per build/platform; NaN payloads are not promised.
//!
//! ```
//! use deriva_cpu::sequential;
//! use deriva_tensor::Tensor;
//! assert_eq!(sequential::sum(&Tensor::vector(&[1.0, 2.0, 3.0])), 6.0);
//! ```

pub mod kernels;
pub mod layout;
pub mod parallel;
pub mod reductions;
pub mod scoped;
pub mod sequential;
```

:::

## Step 2 — `src/reductions.rs` {#step-2-src-reductions-rs}

Use a fixed arithmetic graph so the scheduler can assign work without choosing addition order. Rayon moves jobs between workers and shares tensor inputs, so the [Send and Sync bounds](/course/part-5/theory/02-cores-and-threads#thread-safety) govern which values can cross those boundaries.

| Primitive | Why here |
| --- | --- |
| `indexed collect` | Restores chunk-position order despite completion order. |
| `pairwise_sum` | Completes the same outer tree as the reference. |
| `map_init(Vec::new)` | Gives a Rayon job its own scratch. Closures can share the input while keeping scratch local to the job. [Send and Sync](/course/part-5/theory/02-cores-and-threads#thread-safety), [Scratch buffers](/course/part-5/theory/10-rayon#scratch-buffers) |
| `with_min_len` | Hints a minimum split size; it does not promise a precise task count. |
| `ordered max_of` | Keeps the first equal maximum, including signed-zero ties, after chunk maxima. |

Rayon’s general `sum` or `reduce` would take less code, but its grouping could change floating-point results. An unordered maximum would need extra information about input positions to preserve first-equal ties across partials. Allocating a fresh vector for each axis lane would repeat allocation work, while a scratch buffer shared behind a mutex would make tasks queue for the buffer. The initializer gives each work group independent scratch. [Reduction semantics](/course/part-5/theory/07-data-parallelism#reductions), [Ordered collection](/course/part-5/theory/10-rayon#indexed-order), [Scratch buffers](/course/part-5/theory/10-rayon#scratch-buffers)

::: code-group

```rust [crates/deriva-cpu/src/reductions.rs]
//! Parallel reductions whose results do not depend on the thread count.
//!
//! Floating-point addition is not associative, so the grouping of a sum is
//! part of its result. Here the grouping is fixed by the length of the input
//! and by [`CHUNK`]; threads only decide who computes which group.

use deriva_tensor::summation::pairwise_sum;
use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::kernels;
use crate::layout::{CHUNK, Lanes, elements};
use crate::parallel::PARALLEL_FROM;
use crate::sequential;

/// Fixed-tree sum matching [`sequential::sum`] arithmetic order. Zero if empty.
pub fn sum(t: &Tensor) -> f64 {
    let t = t.to_contiguous();
    if t.len() < PARALLEL_FROM {
        return sequential::sum(&t);
    }
    // `collect` puts every partial sum at its chunk's position, whichever
    // thread computed it and whenever it finished.
    let partials: Vec<f64> = elements(&t).par_chunks(CHUNK).map(pairwise_sum).collect();
    pairwise_sum(&partials)
}

/// Fixed-tree mean with the arithmetic order of [`sequential::mean`].
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if there are no elements.
pub fn mean(t: &Tensor) -> Result<f64, TensorError> {
    if t.is_empty() {
        return Err(TensorError::EmptyReduction { op: "mean" });
    }
    Ok(sum(t) / t.len() as f64)
}

/// The largest element, or NaN if any element is NaN.
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if there are no elements.
pub fn max(t: &Tensor) -> Result<f64, TensorError> {
    if t.len() < PARALLEL_FROM {
        return sequential::max(t);
    }
    let contiguous = t.to_contiguous();
    let partials: Vec<f64> = elements(&contiguous)
        .par_chunks(CHUNK)
        .map(kernels::max_of)
        .collect();
    Ok(kernels::max_of(&partials))
}

/// Sums along one axis in the order of [`sequential::sum_axis`].
///
/// # Errors
///
/// As [`sequential::sum_axis`].
pub fn sum_axis(t: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let t = t.to_contiguous();
    if t.len() < PARALLEL_FROM {
        return sequential::sum_axis(&t, axis);
    }
    let lanes = Lanes::new(&t, axis)?;
    // Enough lanes per task to make up one chunk of elements.
    let lanes_per_task = (CHUNK / t.shape()[axis]).max(1);
    let out: Vec<f64> = (0..lanes.count)
        .into_par_iter()
        .with_min_len(lanes_per_task)
        .map_init(Vec::new, |buffer, index| {
            lanes.read(index, buffer);
            pairwise_sum(buffer)
        })
        .collect();
    Tensor::from_vec(out, &lanes.shape)
}
```

:::

## Step 3 — `tests/reductions.rs` {#step-3-tests-reductions-rs}

Check the fixed tree, tie policy and tensor layout through the public reduction API.

| Primitive | Why this file uses it |
| --- | --- |
| `HashSet<u64>` and `to_bits` | Count distinct result encodings across repeated runs without relying on rounded display strings. [Test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives) |
| `naive_sum` and `div_ceil` in the deliberately split sum | Verify that this seeded input can expose changes in addition grouping. The production comparisons use the sequential fixed tree as the reference. [Reduction trees](/course/part-5/theory/07-data-parallelism#reductions) |
| `pool.install` and threshold-adjacent sizes | Vary the worker count while holding input and chunk cuts fixed. The sizes exercise both the sequential fallback and pool dispatch. [Custom pools](/course/part-5/theory/10-rayon#pools) |
| `to_bits` for signed zero and `is_nan` for nonfinite outcomes | Detect a changed first-equal maximum across chunks and verify classification for explicit NaN input or infinity cancellation. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |

A single run in the default pool could agree with the reference by chance if an implementation groups values by worker. Small whole-number sums could agree under several groupings because their additions are exact. This file tests several pool sizes and explicitly checks that its mixed-magnitude fixture can distinguish regrouping.

::: code-group

```rust [crates/deriva-cpu/tests/reductions.rs]
//! Parallel reductions must not depend on the number of threads.

mod support;

use std::collections::HashSet;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::parallel::PARALLEL_FROM;
use deriva_cpu::{kernels, reductions, sequential};
use deriva_tensor::summation::naive_sum;
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const THREADS: [usize; 6] = [1, 2, 3, 4, 7, 8];

fn sizes() -> [usize; 6] {
    let p = PARALLEL_FROM;
    [1, CHUNK, p - 1, p, p + 1, 5 * p + 3 * CHUNK + 11]
}

fn in_pools(work: impl Fn() + Sync) {
    for threads in THREADS {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(&work);
    }
}

#[test]
fn sums_and_means_have_the_same_bits_in_every_pool() {
    let mut random = Random(21);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let sum = sequential::sum(&t).to_bits();
        let mean = sequential::mean(&t).unwrap().to_bits();
        in_pools(|| {
            assert_eq!(reductions::sum(&t).to_bits(), sum);
            assert_eq!(reductions::mean(&t).unwrap().to_bits(), mean);
        });
    }
}

#[test]
fn repeated_runs_in_one_pool_give_one_result() {
    let t = Random(22).tensor(&[8 * PARALLEL_FROM + 1]);
    let results: HashSet<u64> = (0..200).map(|_| reductions::sum(&t).to_bits()).collect();
    assert_eq!(results.len(), 1);
}

/// Adds each of `parts` equal pieces from left to right, then the results.
fn sum_in_parts(values: &[f64], parts: usize) -> f64 {
    let piece = values.len().div_ceil(parts);
    let partials: Vec<f64> = values.chunks(piece).map(naive_sum).collect();
    naive_sum(&partials)
}

#[test]
fn the_data_of_these_tests_does_expose_the_grouping() {
    // If every grouping gave the same bits, the tests above would prove nothing.
    let values = Random(21).values(5 * PARALLEL_FROM);
    let results: HashSet<u64> = THREADS
        .map(|parts| sum_in_parts(&values, parts).to_bits())
        .into();
    assert!(results.len() >= 4, "{} distinct sums", results.len());
}

#[test]
fn maxima_equal_the_reference_in_every_pool() {
    let mut random = Random(23);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let expected = sequential::max(&t).unwrap().to_bits();
        in_pools(|| assert_eq!(reductions::max(&t).unwrap().to_bits(), expected));
    }
    let negative = Tensor::full(&[PARALLEL_FROM], -2.0).unwrap();
    assert_eq!(reductions::max(&negative), Ok(-2.0));
}

#[test]
fn axis_sums_equal_the_reference_in_every_pool() {
    let t = Random(24).tensor(&[40, 50, 60]);
    for view in [t.clone(), t.permute(&[2, 0, 1]).unwrap()] {
        for axis in 0..3 {
            let expected = sequential::sum_axis(&view, axis).unwrap();
            in_pools(|| assert_same(&reductions::sum_axis(&view, axis).unwrap(), &expected));
        }
    }
}

#[test]
fn axis_sums_with_lanes_longer_and_shorter_than_a_chunk() {
    let long = Random(25).tensor(&[2 * PARALLEL_FROM, 3]);
    for axis in 0..2 {
        let expected = sequential::sum_axis(&long, axis).unwrap();
        in_pools(|| assert_same(&reductions::sum_axis(&long, axis).unwrap(), &expected));
    }
}

#[test]
fn sums_of_views_equal_the_reference() {
    let t = Random(26).tensor(&[300, 400]).transpose(0, 1).unwrap();
    assert_eq!(reductions::sum(&t).to_bits(), sequential::sum(&t).to_bits());
    assert_eq!(reductions::max(&t), sequential::max(&t));
}

#[test]
fn nan_survives_in_every_chunk() {
    let n = PARALLEL_FROM + 2 * CHUNK + 3;
    for at in [0, CHUNK - 1, CHUNK, n / 2, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        in_pools(|| {
            assert!(reductions::sum(&t).is_nan());
            assert!(reductions::mean(&t).unwrap().is_nan());
            assert!(reductions::max(&t).unwrap().is_nan());
            assert!(
                reductions::sum_axis(&t, 0)
                    .unwrap()
                    .item()
                    .unwrap()
                    .is_nan()
            );
        });
    }
}

#[test]
fn unusual_shapes_and_bad_axes_behave_like_the_reference() {
    for shape in [vec![2, 0], vec![0, 2], vec![4]] {
        let t = Tensor::ones(&shape).unwrap();
        assert_eq!(reductions::sum(&t), sequential::sum(&t));
        assert_eq!(reductions::mean(&t), sequential::mean(&t));
        assert_eq!(reductions::max(&t), sequential::max(&t));
        for axis in 0..=shape.len() {
            assert_eq!(
                reductions::sum_axis(&t, axis),
                sequential::sum_axis(&t, axis)
            );
        }
    }
    let large = Tensor::arange(PARALLEL_FROM);
    assert_eq!(
        reductions::sum_axis(&large, 1),
        Err(TensorError::AxisOutOfRange { axis: 1, rank: 1 })
    );
    let wide = Tensor::zeros(&[0, usize::MAX / 8]).unwrap();
    assert!(matches!(
        reductions::sum_axis(&wide, 0),
        Err(TensorError::SizeOverflow { .. })
    ));
}

#[test]
fn infinities_of_both_signs_give_nan_not_a_number_by_luck() {
    let mut values = vec![1.0; PARALLEL_FROM];
    values[0] = f64::INFINITY;
    values[PARALLEL_FROM - 1] = f64::NEG_INFINITY;
    let t = Tensor::vector(&values);
    assert!(reductions::sum(&t).is_nan());
    assert_eq!(reductions::max(&t), Ok(f64::INFINITY));
    assert_eq!(kernels::max_of(&values), f64::INFINITY);
}

#[test]
fn signed_zero_maximum_keeps_first_tie_across_chunks() {
    let mut values = vec![-1.0; PARALLEL_FROM + 7];
    values[CHUNK - 1] = -0.0;
    values[CHUNK] = 0.0;
    let t = Tensor::vector(&values);
    for threads in [1, 2, 3, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| assert_eq!(reductions::max(&t).unwrap().to_bits(), (-0.0f64).to_bits()));
    }
}

#[test]
fn outer_partial_tree_is_pairwise_not_left_fold() {
    // Sixty-four chunk partials expose the outer pairwise split.
    let mut values = vec![0.0; 64 * CHUNK];
    values[0] = 1e16;
    values[31 * CHUNK] = 1.0;
    values[32 * CHUNK] = -1e16;
    values[63 * CHUNK] = 1.0;
    let t = Tensor::vector(&values);
    assert_eq!(sequential::sum(&t), 0.0);
    in_pools(|| assert_eq!(reductions::sum(&t).to_bits(), 0.0f64.to_bits()));
}
```

:::

## Step 4 — `tests/boundaries.rs` {#step-4-tests-boundaries-rs}

Check the boundary between slice validation and floating-point behavior through the public API.

| Primitive | Why this file uses it |
| --- | --- |
| `#[should_panic]` with an empty input and zero chunk size | Ensure that both `map_into` and `zip_into` reject the invalid chunk even when there are no elements to process. [Chunk requirements](/course/part-5/theory/10-rayon#indexed-order) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| Identity closure with an output split into chunks of two | Preserve both zeros, both signed infinities and NaN through the map. The last item lands in its own short chunk. |
| `to_bits` | Distinguish the negative zero preserved by identity mapping from the positive zero produced by the stated sum grouping and empty identity. [Test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives) |
| `is_nan` | Check NaN already present in the map input and NaN produced by adding opposite infinities in `sum_lanes`. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |

Ordinary equality would pass if the identity map turned negative zero into positive zero, and NaN fails equality even against itself. An empty-only numerical fixture would exercise the sum identity but omit both the sign of a mapped zero and a NaN created by infinity cancellation. Conversely, using only nonempty slices for the zero-chunk cases would miss an early return that silently accepts zero on empty input.

::: code-group

```rust [crates/deriva-cpu/tests/boundaries.rs]
//! Public boundaries, nonfinite classification and signed zeros.
use deriva_cpu::{kernels, parallel, reductions, sequential};
use deriva_tensor::Tensor;
#[test]
#[should_panic]
fn map_rejects_zero_chunk_even_when_empty() {
    parallel::map_into(&mut [], &[], 0, |x| x);
}
#[test]
#[should_panic]
fn zip_rejects_zero_chunk_even_when_empty() {
    parallel::zip_into(&mut [], &[], &[], 0, |x, y| x + y);
}
#[test]
fn elementwise_nonfinite_and_signed_zero_are_not_sanitized() {
    let t = Tensor::vector(&[-0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    let mut out = [0.0; 5];
    parallel::map_into(&mut out, &t.to_vec(), 2, |x| x);
    assert_eq!(out[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(out[1].to_bits(), 0.0f64.to_bits());
    assert_eq!(out[2], f64::INFINITY);
    assert_eq!(out[3], f64::NEG_INFINITY);
    assert!(out[4].is_nan());
    assert_eq!(
        sequential::sum(&Tensor::vector(&[-0.0])).to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(
        reductions::sum(&Tensor::zeros(&[0]).unwrap()).to_bits(),
        0.0f64.to_bits()
    );
    assert!(kernels::sum_lanes(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
}
```

:::

## Step 5 — `examples/cpu_reductions.rs` {#step-5-examples-cpu-reductions-rs}

Compare a simulated worker-dependent sum with fixed chunks under real pools. Then inspect axis order and NaN handling.

| Primitive | Why this file uses it |
| --- | --- |
| Parenthesized expressions and `sum_in_parts` | First isolate rounding in a three-term example. Then `div_ceil` and `naive_sum` simulate one left-to-right partial per part on the same harmonic-series data used by the fixed tree. [Reduction trees](/course/part-5/theory/07-data-parallelism#reductions) |
| `ThreadPoolBuilder` and `install` | Change the actual Rayon worker count for the fixed-tree version while keeping the same tensor and arithmetic graph. [Custom pools](/course/part-5/theory/10-rayon#pools) |
| `reshape`, `sum_axis` and tensor equality | Reuse the data as a grid and check the shape and values of the resulting column sums against the sequential axis routine. [Axis reductions](/course/part-5/theory/07-data-parallelism#axis) |
| `fold` with `f64::max` and `kernels::larger` | Contrast the two scalar maximum policies on the same NaN fixture used by `reductions::max`. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |

Only varying actual pools around a fixed-tree reduction would show agreement without demonstrating the failure mode. Implementing the deliberately regrouped sum with real workers would add scheduling to a demonstration whose only independent variable is the partition cut. The simulation uses ordinary slices so each arithmetic grouping can be traced.

::: code-group

```rust [crates/deriva-cpu/examples/cpu_reductions.rs]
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
```

:::

## Run and inspect

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p deriva-cpu
cargo run --quiet --example cpu_reductions
```

Expect these summaries from `cargo test -p deriva-cpu`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 15 passed; 0 failed; 0 ignored` |
| `tests/boundaries.rs` | `test result: ok. 3 passed; 0 failed; 0 ignored` |
| `tests/parallel.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/reductions.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

Compare the example’s output with the reference below.

::: code-group

```text [Output of: cargo run --quiet --example cpu_reductions]
(a + b) + c = 1
a + (b + c) = 0

1 + 1/2 + ... + 1/1000000, one part per thread:
  1 parts: 14.392726722864989
  2 parts: 14.392726722865813
  4 parts: 14.39272672286587
  8 parts: 14.39272672286561
fixed chunks:
  sequential: 14.392726722865726
  1 threads:  14.392726722865726
  2 threads:  14.392726722865726
  4 threads:  14.392726722865726
  8 threads:  14.392726722865726

column sums: shape [1000]
equal to the reference: true

max by f64::max  = 1
max by reductions = NaN
max by larger     = NaN
```

:::

## Experiments

Predict before running: move a cancellation-sensitive value across a chunk boundary, then repeat under one, three and eight workers. Record the input, prediction, actual result and explanation in your journal.

## Common mistakes and debugging

Random inputs can miss an incorrect grouping. `outer_partial_tree_is_pairwise_not_left_fold` uses 64 chunk partials with cancellation across the outer split. The pairwise tree gives zero, while a left fold gives one. Calling `.sum()` on a parallel iterator does not promise our fixed tree. A worker-local sum changes grouping with scheduling; a task-local scratch buffer only stores a lane.

## Completion criteria

- [ ] Paste every complete file and run the commands.
- [ ] Explain each primitive in the tables and the rejected alternative.
- [ ] Predict and check a remainder, empty input and nonfinite case.
- [ ] State what the numerical contract guarantees and what was only measured.

## Next

Continue to [Optimized Matrix Multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication).

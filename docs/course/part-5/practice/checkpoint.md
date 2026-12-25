---
title: Part V Checkpoint
lesson: Part V · Checkpoint
status: available
prerequisites:
  - text: Benchmarking CPU Execution
    link: /course/part-5/implementation/05-benchmarking-cpu-execution
---

# Part V Checkpoint

Use the learner workspace from the five implementation lessons. Explain first, then implement without looking at the reference.

## 1. Explain without documentation

1. Distinguish a core, an operating-system thread and a Rayon task.
2. Explain why exclusive output chunks need no mutex, while a shared counter does.
3. Show how arithmetic order can change a floating-point sum without a data race.
4. Explain why task-local buffers do not mean exactly one buffer per worker.
5. Describe cache locality, packing and the work inside an end-to-end matrix timing.
6. State the pure-closure, NaN-classification and signed-zero contracts precisely.

::: details Self-check

A worker can run many tasks, and tasks can be stolen. Slice borrowing proves disjoint writes before execution; a lock instead protects shared mutation at runtime. A fixed chunk/tree fixes grouping independently of scheduling. `map_init` can initialize state for multiple task groups on one worker. Packing changes memory order and incurs copies/allocation; it does not establish a speedup. `Fn + Sync` permits side effects; pure deterministic behavior is an additional numerical requirement. NaN must remain visible, but its payload is not promised. Ordered maximum keeps the first tie; sum starts at positive zero.

:::

## 2. Implement independently: fixed-tree dot product

Write `crates/deriva-cpu/tests/fixed_dot/mod.rs`, with a function taking two borrowed f64 slices and returning their dot product, or an explicit unequal-length error:

```rust
pub fn fixed_dot(a: &[f64], b: &[f64]) -> Result<f64, &'static str>
```

Use fixed 4096-element chunks, pairwise sums of products in each chunk, indexed parallel collect, then one pairwise sum of partials. Cover the final short chunk, empty input, mismatch, NaN, infinity×zero and worker counts 1,2,3,7.

A simpler sequential loop is a useful first reference but has a different arithmetic tree. An unordered parallel sum is concise but cannot define this grouping. The Vec of products deliberately makes allocation visible; optimizing it is a later measured question. `Result` distinguishes mismatched lengths from a legitimate NaN result. The [indexed-order explanation](/course/part-5/theory/10-rayon#indexed-order) and [reduction tree](/course/part-5/theory/07-data-parallelism#reductions) justify the primitives used here.

A file in a subfolder of `tests/` is not a test program of its own. The **acceptance test file** below declares yours with `mod fixed_dot;`, runs its tests alongside your own, and compares the result for a three-chunk input with a value recorded from the task's tree, so it does not contain the algorithm. Save it next to the folder and run:

::: code-group

```rust [crates/deriva-cpu/tests/checkpoint_fixed_dot.rs]
//! Acceptance tests for the Part V checkpoint: a fixed-tree dot product.
//!
//! Your solution goes in `tests/fixed_dot/mod.rs` and must define
//! `pub fn fixed_dot(a: &[f64], b: &[f64]) -> Result<f64, &'static str>`.

mod fixed_dot;

use deriva_cpu::layout::CHUNK;
use fixed_dot::fixed_dot;

/// Two full chunks and a short final chunk of 3 elements. Large and small
/// products make the result depend on how the additions are grouped.
fn fixture() -> (Vec<f64>, Vec<f64>) {
    let n = 2 * CHUNK + 3;
    let a = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                1e16
            } else {
                1.0 + (i % 7) as f64 * 0.1
            }
        })
        .collect();
    let b = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    (a, b)
}

/// Recorded from the task's tree. Other groupings give other answers:
/// a left-to-right loop 1.4, one pairwise sum of all products 72.0, and
/// left-to-right sums inside each chunk 2.0.
const FIXED_TREE_RESULT: f64 = 150.0;

#[test]
fn the_result_follows_the_fixed_tree_for_every_worker_count() {
    let (a, b) = fixture();
    for workers in [1, 2, 3, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let result = pool.install(|| fixed_dot(&a, &b)).unwrap();
        assert_eq!(
            result.to_bits(),
            FIXED_TREE_RESULT.to_bits(),
            "{workers} workers gave {result}"
        );
    }
}

#[test]
fn small_inputs_are_exact() {
    assert_eq!(fixed_dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), Ok(32.0));
    assert_eq!(fixed_dot(&[], &[]), Ok(0.0));
}

#[test]
fn unequal_lengths_are_an_error() {
    assert!(fixed_dot(&[1.0], &[]).is_err());
    assert!(fixed_dot(&[1.0, 2.0], &[3.0]).is_err());
    let long = vec![1.0; CHUNK + 1];
    assert!(fixed_dot(&long, &long[..CHUNK]).is_err());
}

#[test]
fn non_finite_values_stay_visible() {
    assert!(fixed_dot(&[1.0, f64::NAN], &[1.0, 1.0]).unwrap().is_nan());
    assert!(fixed_dot(&[f64::INFINITY], &[0.0]).unwrap().is_nan());
    assert_eq!(fixed_dot(&[f64::INFINITY], &[1.0]), Ok(f64::INFINITY));
    let mut a = vec![1.0; 2 * CHUNK + 3];
    a[2 * CHUNK + 1] = f64::NAN; // in the short final chunk
    assert!(fixed_dot(&a, &vec![1.0; a.len()]).unwrap().is_nan());
}
```

:::

```bash
cargo test -p deriva-cpu --test checkpoint_fixed_dot
```

:::: details Verified reference file

::: code-group

```rust [crates/deriva-cpu/tests/fixed_dot/mod.rs]
//! Part V checkpoint reference: a fixed-tree dot product.
//!
//! `tests/checkpoint_fixed_dot.rs` declares this file with `mod fixed_dot;`
//! and calls [`fixed_dot`].

use deriva_cpu::layout::CHUNK;
use deriva_tensor::summation::pairwise_sum;
use rayon::prelude::*;

/// The dot product of `a` and `b`, grouped in a fixed tree: a pairwise sum
/// of products in each `CHUNK`-element chunk, then a pairwise sum of the
/// chunk results in order. The tree does not depend on the worker count.
///
/// # Errors
///
/// `"dot lengths differ"` when the slices have different lengths.
pub fn fixed_dot(a: &[f64], b: &[f64]) -> Result<f64, &'static str> {
    if a.len() != b.len() {
        return Err("dot lengths differ");
    }
    let partials: Vec<f64> = a
        .par_chunks(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .map(|(a, b)| {
            let products: Vec<f64> = a.iter().zip(b).map(|(&x, &y)| x * y).collect();
            pairwise_sum(&products)
        })
        .collect();
    Ok(pairwise_sum(&partials))
}

#[test]
fn dot_matches_its_own_tree_built_sequentially() {
    let n = 2 * CHUNK + 3;
    let a: Vec<f64> = (0..n)
        .map(|i| if i % 3 == 0 { 1e16 } else { 1.0 })
        .collect();
    let b: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let expected: Vec<f64> = a
        .chunks(CHUNK)
        .zip(b.chunks(CHUNK))
        .map(|(a, b)| {
            let products: Vec<f64> = a.iter().zip(b).map(|(&x, &y)| x * y).collect();
            pairwise_sum(&products)
        })
        .collect();
    let expected = pairwise_sum(&expected);
    assert_eq!(fixed_dot(&a, &b).unwrap().to_bits(), expected.to_bits());
}

#[test]
fn dot_errors_and_signed_zero() {
    assert_eq!(fixed_dot(&[1.0], &[]), Err("dot lengths differ"));
    assert_eq!(
        fixed_dot(&[-0.0], &[1.0]).unwrap().to_bits(),
        0.0f64.to_bits()
    );
}
```

:::

With the acceptance file in place, the command above runs six tests: four acceptance tests and the reference's two. They passed when executed, and CI runs them with `scripts/check.sh`. The mismatch and nonfinite cases check classification/error contracts; finite values are compared by bits, which is safe here because IEEE-754 addition and multiplication are exactly specified and Rust does not fuse them.

::::

## 3. Debug a dropped remainder

Make an owned scratch copy of the reference. Replace both `par_chunks(CHUNK)` calls with `par_chunks_exact(CHUNK)`. Predict the failing inputs before running the same command.

::: details Observed diagnosis

The variant discards the final short piece. Four of the six tests fail. `the_result_follows_the_fixed_tree_for_every_worker_count` reports `1 workers gave 10000000000000146` instead of 150, because the products of the 3-element tail are missing; the reference's `dot_matches_its_own_tree_built_sequentially` fails for the same reason. `small_inputs_are_exact` gets `Ok(0.0)` instead of `Ok(32.0)`: an input shorter than one chunk is all tail, so nothing is summed. `non_finite_values_stay_visible` fails because a NaN in the tail is discarded. Restoring non-exact chunks includes the tail. No tolerance adjustment can repair missing work.

:::

Now remove the unequal-length validation. Explain how zipped iterators can hide a short right-hand side even though the Rust code is memory safe.

::: details Observed diagnosis

`unequal_lengths_are_an_error` and the reference's `dot_errors_and_signed_zero` fail: the mismatch returns a computed value (`Ok(0.0)` for `[1.0]` and `[]`) instead of an error. Shape/length validation is a semantic contract, not merely a memory-safety requirement.

:::

## 4. Justify the architecture

Write a paragraph for each decision: keep scheduling separate from slice arithmetic; reuse the tensor model rather than duplicate it; use explicit parallel chunks rather than a lock around the output; keep CPU kernels independent from autograd integration; introduce Rayon at this milestone and Criterion only after correctness; defer BLAS and unsafe intrinsics.

::: details Review guide

A strong answer identifies a concrete cost and rejected alternative for every decision. The course can compare allocation boundaries because slice kernels accept reusable output. Tensor layout normalization is explicit. Disjoint slices express ownership without contention. Part VII will integrate backends; this lesson does not silently change the neural-network engine. Rayon supplies worker reuse and work stealing with overhead; Criterion supplies statistical timing with dev dependencies. BLAS and hardware-specific intrinsics would obscure this milestone’s inspection of loops and arithmetic order.

:::

## Completion criteria

- [ ] Explain all six prompts without reading the answers.
- [ ] Implement the dot product before opening the reference, and pass the acceptance tests.
- [ ] Execute the reference and both buggy variants, then repair them.
- [ ] Defend one alternative you might measure next without claiming an unmeasured speedup.

## Next

Continue to [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture).

Review your experiment journal before starting Part VI. Part VII connects the CPU and GPU forward paths.

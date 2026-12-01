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

Write `crates/deriva-cpu/tests/checkpoint_dot.rs`. Implement a function taking two borrowed f64 slices and returning their dot product, or an explicit unequal-length error. Use fixed 4096-element chunks, pairwise sums of products in each chunk, indexed parallel collect, then one pairwise sum of partials. Cover the final short chunk, empty input, mismatch, NaN, infinity×zero and worker counts 1,2,3,7.

A simpler sequential loop is a useful first reference but has a different arithmetic tree. An unordered parallel sum is concise but cannot define this grouping. The Vec of products deliberately makes allocation visible; optimizing it is a later measured question. `Result` distinguishes mismatched lengths from a legitimate NaN result. The [indexed-order explanation](/course/part-5/theory/10-rayon#indexed-order) and [reduction tree](/course/part-5/theory/07-data-parallelism#reductions) justify the primitives used here.

:::: details Verified reference file

::: code-group

```rust [crates/deriva-cpu/tests/checkpoint_dot.rs]
//! Checkpoint reference: a fixed-tree dot product with explicit length checks.
use deriva_cpu::layout::CHUNK;
use deriva_tensor::summation::pairwise_sum;
use rayon::prelude::*;

fn fixed_dot(a: &[f64], b: &[f64]) -> Result<f64, &'static str> {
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
fn dot_covers_remainders_and_worker_counts() {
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
    for count in [1, 2, 3, 7] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(fixed_dot(&a, &b).unwrap().to_bits(), expected.to_bits());
            });
    }
    assert_eq!(fixed_dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), Ok(32.0));
}
#[test]
fn dot_empty_mismatch_and_nonfinite() {
    assert_eq!(fixed_dot(&[], &[]), Ok(0.0));
    assert_eq!(fixed_dot(&[1.0], &[]), Err("dot lengths differ"));
    assert!(fixed_dot(&[f64::NAN], &[1.0]).unwrap().is_nan());
    assert!(fixed_dot(&[f64::INFINITY], &[0.0]).unwrap().is_nan());
    assert_eq!(fixed_dot(&[f64::INFINITY], &[1.0]), Ok(f64::INFINITY));
    assert_eq!(
        fixed_dot(&[-0.0], &[1.0]).unwrap().to_bits(),
        0.0f64.to_bits()
    );
}
```

:::

Run:

```bash
cargo test -p deriva-cpu --test checkpoint_dot
```

The reference was executed with two tests passing. The mismatch and nonfinite cases check classification/error contracts; finite values are compared by bits on the tested build/platform.

::::

## 3. Debug a dropped remainder

Make an owned scratch copy of the reference. Replace both `par_chunks(CHUNK)` calls with `par_chunks_exact(CHUNK)`. Predict the failing inputs before running the same command.

::: details Observed diagnosis

The variant discards the final short piece. `dot_covers_remainders_and_worker_counts` fails because the fixed-tree dot omits valid products; `dot_empty_mismatch_and_nonfinite` fails because a one-element NaN input is discarded and returns the empty identity. Restoring non-exact chunks includes the tail. No tolerance adjustment can repair missing work.

:::

Now remove the unequal-length validation. Explain how zipped iterators can hide a short right-hand side even though the Rust code is memory safe.

::: details Observed diagnosis

`dot_empty_mismatch_and_nonfinite` fails: the mismatch returns a computed value instead of `Err("dot lengths differ")`. Shape/length validation is a semantic contract, not merely a memory-safety requirement.

:::

## 4. Justify the architecture

Write a paragraph for each decision: keep scheduling separate from slice arithmetic; reuse the tensor model rather than duplicate it; use explicit parallel chunks rather than a lock around the output; keep CPU kernels independent from autograd integration; introduce Rayon at this milestone and Criterion only after correctness; defer BLAS and unsafe intrinsics.

::: details Review guide

A strong answer identifies a concrete cost and rejected alternative for every decision. The course can compare allocation boundaries because slice kernels accept reusable output. Tensor layout normalization is explicit. Disjoint slices express ownership without contention. Part VII will integrate backends; this lesson does not silently change the neural-network engine. Rayon supplies worker reuse and work stealing with overhead; Criterion supplies statistical timing with dev dependencies. BLAS and hardware-specific intrinsics would obscure this milestone’s inspection of loops and arithmetic order.

:::

## Completion criteria

- [ ] Explain all six prompts without reading the answers.
- [ ] Implement the dot product before opening the reference.
- [ ] Execute the reference and both buggy variants, then repair them.
- [ ] Defend one alternative you might measure next without claiming an unmeasured speedup.

## Next

Continue to [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture).

Review your experiment journal before starting Part VI. Part VII connects the CPU and GPU forward paths.

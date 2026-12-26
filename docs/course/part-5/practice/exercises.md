---
title: Parallelism Exercises
lesson: Part V · Practice
status: available
prerequisites:
  - text: Benchmarking CPU Execution
    link: /course/part-5/implementation/05-benchmarking-cpu-execution
---

# Parallelism Exercises

Predict on paper before opening each answer. Use the [partitioning model](/course/part-5/theory/08-work-partitioning#disjoint-slices), then inspect the implementation.

## 1. Conceptual: concurrency and parallelism

A one-core machine alternates between two tasks. Is it concurrent? Must it be parallel? Why does `Sync` not prove a closure is pure?

::: details Answer

It is concurrent because both tasks can make progress during overlapping lifetimes, but they need not execute simultaneously. `Sync` permits sharing a reference across threads safely. A closure can use a mutex or atomics and still return a value dependent on invocation order. Pure deterministic functions depend only on their arguments; Rust does not encode that property in `Fn + Sync`.

:::

## 2. Mathematical: partition remainders

For 10 elements and 4 requested scoped workers, compute `ceil(10/4)`, the slices and their lengths. Repeat for 5 elements and 4 requested workers. Does this implementation always start four threads?

::: details Answer

The chunk size is 3: ranges 0..3, 3..6, 6..9, 9..10; lengths 3,3,3,1. For five elements, size 2 produces 0..2, 2..4, 4..5 and only three workers. The policy creates at most the requested count, rather than balanced quotient/remainder partitions. Empty input creates no tasks; max(1) still avoids an invalid zero chunk size.

:::

## 3. Mathematical: arithmetic trees

Let a=10^16, b=−10^16 and c=1. Evaluate `(a+b)+c` and `a+(b+c)` in f64, then explain why equal chunk counts do not prove equal reduction trees.

::: details Answer

The first expression gives 1; the second gives 0 because b+c rounds back to b. Equal numbers of chunks can still use different chunk boundaries, within-chunk order or partial-combination order. Fixed chunk positions plus fixed inner and outer trees define the operation we test. This controls grouping, not every compiler/platform floating-point property.

:::

## 4. Predict: NaN and ties

Predict `larger(-0.0,0.0)`, `larger(0.0,-0.0)`, and `larger(1.0,NaN)`. Why is an unordered maximum reduction insufficient for our first-equal policy?

::: details Answer

The first keeps negative zero, the second positive zero, and the third is NaN. The comparison includes equality, so it retains the earlier argument. An unordered parallel tree can select a later equal maximum. Indexed chunk maxima followed by an ordered fold preserves the logical first tie. Tests compare NaN classification, not payload bits.

:::

## 5. Predict: packing

For a 5×2 A panel, MR=4, how many packed scalars are stored? For a 2×9 B panel, NR=8? Which padding can be safely discarded when inputs contain infinity?

::: details Answer

A stores ceil(5/4)×4×2=16 scalars and B stores ceil(9/8)×8×2=32. Only missing output rows and columns are padded. Invalid tile cells can receive infinity×zero and become NaN, so writeback discards them. The reduction depth stays two. Extra depth filled with zeros on both sides would add harmless zero products and waste multiply-adds. Stale or unpaired depth padding could add a NaN to a valid cell.

:::

## 6. Investigation: interpret an honest comparison

A reusable slice kernel beats an allocating tensor wrapper. Does that establish the scheduler is faster? What must the journal record?

::: details Answer

The timing boundaries differ. Compare scheduler variants with the same scalar operation, inputs and allocation policy before attributing a difference to scheduling. Record release profile, CPU/OS/toolchain, dependency versions, pool size, input shape/data, warmup/sample configuration, each repeated estimate and spread, correctness checks, and whether materialization/packing/allocation are inside timing. Warmed array throughput is not automatically DRAM bandwidth.

:::

## Writing parallel code {#writing-parallel-code}

The sections above ask you to predict. The next six ask you to write code, in two progressions. Each progression starts with a worked example that you read and run, then a faded version where part of the code is missing, then a task from scratch.

Each task gives a complete acceptance-test file under `crates/deriva-cpu/tests/`. The test file loads your solution from `crates/deriva-cpu/tests/exercises/` with a `#[path]` attribute, so your code stays separate from the tests. Cargo does not treat the `exercises/` folder as a test of its own. Paste the acceptance file, write the solution file, then run the command given. The reference solutions sit in closed boxes; open one only after your tests pass or you are stuck.

Every function here works on borrowed slices or tensors and uses only the public API from the lessons: `deriva_cpu::kernels`, `deriva_cpu::layout::CHUNK`, `deriva_cpu::reductions`, `deriva_tensor::summation::pairwise_sum` and Rayon. The private helpers inside `deriva-cpu` (`elements`, `rebuild`, `Lanes`) are not available from a test crate.

## 7. Worked example: the ceiling partition {#worked-ceiling-partition}

`scoped::map` cuts its input into pieces of `ceil(len / threads)` elements. Exercise 2 worked this out by hand. This file writes the same rule as a function that returns the ranges, and checks it against the threads `scoped::map` really starts.

::: code-group

```rust [crates/deriva-cpu/tests/exercise_ceil_ranges.rs]
//! Worked example: the ceiling partition that `scoped::map` uses.

use std::collections::HashSet;
use std::num::NonZero;
use std::ops::Range;
use std::sync::Mutex;
use std::thread;

use deriva_cpu::scoped;
use deriva_tensor::Tensor;

/// Pieces of `ceil(len / workers)` elements; the last one may be shorter.
fn ceil_ranges(len: usize, workers: NonZero<usize>) -> Vec<Range<usize>> {
    // `step_by(0)` panics, and an empty input would give a piece of 0.
    let piece = len.div_ceil(workers.get()).max(1);
    (0..len)
        .step_by(piece)
        .map(|start| start..(start + piece).min(len))
        .collect()
}

fn workers(n: usize) -> NonZero<usize> {
    NonZero::new(n).unwrap()
}

#[test]
fn ten_elements_over_four_workers() {
    assert_eq!(ceil_ranges(10, workers(4)), [0..3, 3..6, 6..9, 9..10]);
}

#[test]
fn five_elements_use_only_three_of_four_workers() {
    assert_eq!(ceil_ranges(5, workers(4)), [0..2, 2..4, 4..5]);
}

#[test]
fn an_empty_input_has_no_pieces() {
    assert!(ceil_ranges(0, workers(4)).is_empty());
}

#[test]
fn scoped_map_starts_one_thread_per_piece() {
    for n in [5, 7, 10] {
        let seen = Mutex::new(HashSet::new());
        scoped::map(&Tensor::arange(n), workers(4), |x| {
            seen.lock().unwrap().insert(thread::current().id());
            x
        });
        let threads = seen.into_inner().unwrap().len();
        assert_eq!(threads, ceil_ranges(n, workers(4)).len());
    }
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_ceil_ranges
```

Four tests pass. Read the last one closely. It does not trust the formula; it counts the distinct thread identities that `scoped::map` really used. A closure that locks a `Mutex` is `Sync` but not pure. That is acceptable here because the test observes scheduling, not a numerical result.

## 8. Faded: a balanced partition {#faded-balanced-partition}

The ceiling rule can leave a worker idle (five elements, four workers) or give the last worker much less (10 over 4 gives 3, 3, 3, 1). A balanced partition uses quotient and remainder instead. With $q = \lfloor n / p \rfloor$ and $r = n \bmod p$, the first $r$ pieces get $q + 1$ elements and the rest get $q$. It never makes more pieces than elements, so no piece is empty.

Here is `crates/deriva-cpu/tests/exercises/balanced_ranges.rs` with the loop missing. Replace the `todo!()`.

```rust
//! A balanced partition: piece lengths differ by at most one.

use std::num::NonZero;
use std::ops::Range;

/// At most `workers` contiguous, non-empty ranges covering `0..len`.
/// The first `len % pieces` ranges are one element longer.
pub fn balanced_ranges(len: usize, workers: NonZero<usize>) -> Vec<Range<usize>> {
    let pieces = workers.get().min(len);
    if pieces == 0 {
        return Vec::new();
    }
    let (base, extra) = (len / pieces, len % pieces);
    // TODO: build `pieces` ranges. Range `i` has `base + 1` elements when
    // `i < extra` and `base` elements otherwise; each starts where the
    // previous one ended.
    todo!("use base = {base} and extra = {extra}")
}
```

Then paste the acceptance test and run it.

::: code-group

```rust [crates/deriva-cpu/tests/exercise_balanced_ranges.rs]
//! Acceptance tests for the balanced partition.

#[path = "exercises/balanced_ranges.rs"]
mod balanced_ranges;

use std::num::NonZero;

use balanced_ranges::balanced_ranges;

fn workers(n: usize) -> NonZero<usize> {
    NonZero::new(n).unwrap()
}

#[test]
fn ten_over_four_puts_the_remainder_first() {
    assert_eq!(balanced_ranges(10, workers(4)), [0..3, 3..6, 6..8, 8..10]);
}

#[test]
fn five_over_four_keeps_every_worker_busy() {
    assert_eq!(balanced_ranges(5, workers(4)), [0..2, 2..3, 3..4, 4..5]);
}

#[test]
fn more_workers_than_elements_gives_single_elements() {
    assert_eq!(balanced_ranges(3, workers(8)), [0..1, 1..2, 2..3]);
    assert!(balanced_ranges(0, workers(8)).is_empty());
}

#[test]
fn every_length_is_covered_once_with_sizes_within_one() {
    for len in 0..60 {
        for count in 1..10 {
            let ranges = balanced_ranges(len, workers(count));
            assert_eq!(ranges.len(), count.min(len), "len {len}, {count} workers");
            let mut next = 0;
            for range in &ranges {
                assert_eq!(range.start, next, "ranges must be contiguous");
                assert!(!range.is_empty(), "no worker gets an empty piece");
                next = range.end;
            }
            assert_eq!(next, len, "the ranges must reach the end");
            let sizes: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
            assert!(sizes.windows(2).all(|w| w[0] >= w[1] && w[0] - w[1] <= 1));
        }
    }
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_balanced_ranges
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-cpu/tests/exercises/balanced_ranges.rs]
//! A balanced partition: piece lengths differ by at most one.

use std::num::NonZero;
use std::ops::Range;

/// At most `workers` contiguous, non-empty ranges covering `0..len`.
/// The first `len % pieces` ranges are one element longer.
pub fn balanced_ranges(len: usize, workers: NonZero<usize>) -> Vec<Range<usize>> {
    let pieces = workers.get().min(len);
    if pieces == 0 {
        return Vec::new();
    }
    let (base, extra) = (len / pieces, len % pieces);
    let mut start = 0;
    (0..pieces)
        .map(|i| {
            let size = base + usize::from(i < extra);
            let range = start..start + size;
            start += size;
            range
        })
        .collect()
}
```

:::

`usize::from(i < extra)` turns the comparison into 1 or 0, which avoids an `if` with two nearly identical branches. The closure mutates `start`, so the iterator must be consumed in order; `collect` on a sequential `map` does that.

::::

## 9. From scratch: a balanced parallel map {#scratch-balanced-map}

Write `balanced_map` in `crates/deriva-cpu/tests/exercises/balanced_map.rs`. It has the signature of `scoped::map`, but cuts the input with your `balanced_ranges` and runs one scoped thread per range. It must:

- accept any tensor, including a non-contiguous view and an empty tensor, and return a tensor of the same shape;
- give exactly the values of `Tensor::map` with the same closure;
- start one thread per range, so `min(len, workers)` threads for a non-empty input.

Use `std::thread::scope`, `split_at_mut` to hand each thread its own part of the output, and `deriva_cpu::kernels::map_into` for the per-thread loop. Reach your partition with `use crate::balanced_ranges::balanced_ranges;`: the acceptance file loads both modules into one test crate.

::: code-group

```rust [crates/deriva-cpu/tests/exercise_balanced_map.rs]
//! Acceptance tests for a scoped-thread map over a balanced partition.

#[path = "exercises/balanced_map.rs"]
mod balanced_map;
#[path = "exercises/balanced_ranges.rs"]
mod balanced_ranges;

use std::collections::HashMap;
use std::num::NonZero;
use std::sync::Mutex;
use std::thread;

use balanced_map::balanced_map;
use deriva_tensor::Tensor;

fn workers(n: usize) -> NonZero<usize> {
    NonZero::new(n).unwrap()
}

/// How many elements each thread handled, smallest first.
fn piece_sizes(n: usize, count: usize) -> Vec<usize> {
    let seen = Mutex::new(HashMap::new());
    balanced_map(&Tensor::arange(n), workers(count), |x| {
        *seen
            .lock()
            .unwrap()
            .entry(thread::current().id())
            .or_insert(0) += 1;
        x
    });
    let mut sizes: Vec<usize> = seen.into_inner().unwrap().into_values().collect();
    sizes.sort_unstable();
    sizes
}

#[test]
fn values_match_the_sequential_map() {
    for n in 0..20 {
        let t = Tensor::arange(n);
        for count in [1, 2, 3, 4, 8, 30] {
            assert_eq!(
                balanced_map(&t, workers(count), |x| x * x - 1.0),
                t.map(|x| x * x - 1.0)
            );
        }
    }
}

#[test]
fn each_thread_gets_a_balanced_piece() {
    assert_eq!(piece_sizes(10, 4), [2, 2, 3, 3]);
    assert_eq!(piece_sizes(5, 4), [1, 1, 1, 2]);
    assert_eq!(piece_sizes(3, 8), [1, 1, 1]);
}

#[test]
fn views_and_empty_tensors_keep_their_shape() {
    let view = Tensor::arange(6)
        .reshape(&[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let out = balanced_map(&view, workers(4), |x| x + 0.5);
    assert_eq!(out, view.map(|x| x + 0.5));
    assert_eq!(out.shape(), &[3, 2]);
    let empty = Tensor::zeros(&[2, 0]).unwrap();
    assert_eq!(balanced_map(&empty, workers(3), f64::exp).shape(), &[2, 0]);
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_balanced_map
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-cpu/tests/exercises/balanced_map.rs]
//! A scoped-thread map that splits its input with a balanced partition.

use std::num::NonZero;
use std::thread;

use deriva_cpu::kernels;
use deriva_tensor::Tensor;

use crate::balanced_ranges::balanced_ranges;

/// Applies `f` to every element, with one scoped thread per balanced piece.
pub fn balanced_map<F>(t: &Tensor, workers: NonZero<usize>, f: F) -> Tensor
where
    F: Fn(f64) -> f64 + Sync,
{
    let t = t.to_contiguous();
    let input = t
        .as_slice()
        .expect("to_contiguous gives a contiguous tensor");
    let mut out = vec![0.0; input.len()];
    thread::scope(|scope| {
        let mut rest = out.as_mut_slice();
        for range in balanced_ranges(input.len(), workers) {
            // `take` moves the remaining slice out, so the split pieces can
            // outlive this loop iteration inside the scope.
            let (piece, tail) = std::mem::take(&mut rest).split_at_mut(range.len());
            rest = tail;
            let input = &input[range];
            let f = &f;
            scope.spawn(move || kernels::map_into(piece, input, f));
        }
    });
    Tensor::from_vec(out, t.shape()).expect("one value per element")
}
```

:::

| Primitive | Why it is used here |
| --- | --- |
| `to_contiguous` and `as_slice` | A transposed view has strides that do not walk memory in order. Copying once gives one slice that the ranges can index. See [strides](/course/part-3/theory/03-memory-layout-and-strides). |
| `thread::scope` | The threads borrow `input`, `out` and `f`; the scope guarantees they end before those borrows do. See [scoped threads](/course/part-5/theory/02-cores-and-threads#scoped-threads). |
| `std::mem::take` and `split_at_mut` | Each split hands one thread a `&mut` piece that no other thread can see. The borrow checker proves the writes are disjoint before anything runs. See [disjoint slices](/course/part-5/theory/08-work-partitioning#disjoint-slices). |

A `Mutex<Vec<f64>>` around the output would also compile, but every write would take the lock, and the disjointness that the slices prove at compile time would become a runtime promise.

::::

## 10. Worked example: a fixed-tree L1 norm {#worked-l1-norm}

The L1 norm is $\lVert x \rVert_1 = \sum_i |x_i|$. This file computes it with the grouping of `reductions::sum`: pairwise inside each `CHUNK`, an indexed `collect` of the partial sums, then one pairwise sum of the partials. The test builds a pool of 1, 2, 3 and 7 threads and requires the same bits from every one.

::: code-group

```rust [crates/deriva-cpu/tests/exercise_l1_norm.rs]
//! Worked example: a parallel L1 norm with a fixed reduction tree.

use deriva_cpu::layout::CHUNK;
use deriva_tensor::summation::pairwise_sum;
use rayon::prelude::*;

fn chunk_l1(chunk: &[f64]) -> f64 {
    let magnitudes: Vec<f64> = chunk.iter().map(|x| x.abs()).collect();
    pairwise_sum(&magnitudes)
}

/// Sum of magnitudes, grouped by `CHUNK` whatever the thread count.
fn l1_norm(values: &[f64]) -> f64 {
    let partials: Vec<f64> = values.par_chunks(CHUNK).map(chunk_l1).collect();
    pairwise_sum(&partials)
}

#[test]
fn small_cases() {
    assert_eq!(l1_norm(&[3.0, -4.0]), 7.0);
    assert_eq!(l1_norm(&[]), 0.0);
    assert!(l1_norm(&[1.0, f64::NAN]).is_nan());
    assert_eq!(l1_norm(&[f64::NEG_INFINITY]), f64::INFINITY);
}

#[test]
fn every_pool_size_gives_the_same_bits() {
    // Mixing 1e16 with ones makes the grouping visible in the last digits.
    let values: Vec<f64> = (0..2 * CHUNK + 5)
        .map(|i| if i % 5 == 0 { -1e16 } else { 1.0 })
        .collect();
    let sequential: Vec<f64> = values.chunks(CHUNK).map(chunk_l1).collect();
    let expected = pairwise_sum(&sequential);
    for threads in [1, 2, 3, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| l1_norm(&values));
        assert_eq!(actual.to_bits(), expected.to_bits(), "{threads} threads");
    }
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_l1_norm
```

Two tests pass. The reference in the second test uses plain `chunks`, not Rayon, so it cannot share a scheduling bug with the code under test. What makes the result independent of the pool is the indexed `collect`: partial sum $k$ lands at position $k$, whichever thread computed it.

## 11. Faded: a parallel argmax {#faded-argmax}

`argmax` returns the index of the largest value. It must follow the same policy as `kernels::larger`: the first of equal values wins, `-0.0` and `0.0` count as equal, the first NaN wins over everything, and an empty slice has no answer (`None`). The helper `better` below already encodes that policy for `(index, value)` pairs. Each chunk can find its own winner in parallel; the winners must then be combined in chunk order.

Here is `crates/deriva-cpu/tests/exercises/argmax.rs` with two parts missing.

```rust
//! A parallel argmax that keeps the first maximum and the first NaN.

use deriva_cpu::layout::CHUNK;
use rayon::prelude::*;

/// Keeps `best` unless `next` is larger or `next` is the first NaN.
fn better(best: (usize, f64), next: (usize, f64)) -> (usize, f64) {
    if best.1.is_nan() || next.1 <= best.1 {
        best
    } else {
        next
    }
}

/// The index of the first largest value, or of the first NaN.
pub fn argmax(values: &[f64]) -> Option<usize> {
    let winners: Vec<(usize, f64)> = values
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, piece)| {
            // TODO: the winner of `piece` as (index in `values`, value).
            todo!("chunk {chunk} has {} values", piece.len())
        })
        .collect();
    // TODO: combine the winners in chunk order and return the index.
    todo!("combine {} winners", winners.len())
}
```

::: code-group

```rust [crates/deriva-cpu/tests/exercise_argmax.rs]
//! Acceptance tests for the parallel argmax.

#[path = "exercises/argmax.rs"]
mod argmax;

use argmax::argmax;
use deriva_cpu::layout::CHUNK;

fn in_pools(values: &[f64], expected: Option<usize>) {
    for threads in [1, 2, 3, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| argmax(values)),
            expected,
            "{threads} threads"
        );
    }
}

#[test]
fn small_inputs_follow_the_policy() {
    assert_eq!(argmax(&[1.0, 3.0, 2.0]), Some(1));
    assert_eq!(argmax(&[]), None);
    assert_eq!(argmax(&[2.0, 5.0, 5.0]), Some(1));
    assert_eq!(argmax(&[-0.0, 0.0]), Some(0));
    assert_eq!(argmax(&[0.0, -0.0]), Some(0));
    assert_eq!(argmax(&[f64::NEG_INFINITY, f64::NEG_INFINITY]), Some(0));
    assert_eq!(argmax(&[1.0, f64::NAN, 9.0, f64::NAN]), Some(1));
}

#[test]
fn a_tie_across_chunks_keeps_the_first() {
    let mut values = vec![0.0; 3 * CHUNK + 7];
    values[2 * CHUNK + 1] = 4.0;
    values[CHUNK + 5] = 4.0;
    in_pools(&values, Some(CHUNK + 5));
}

#[test]
fn a_nan_in_a_later_chunk_beats_a_larger_value() {
    let mut values = vec![0.0; 3 * CHUNK + 7];
    values[5] = 1.0;
    values[2 * CHUNK + 3] = f64::NAN;
    values[3 * CHUNK + 2] = 9.0;
    in_pools(&values, Some(2 * CHUNK + 3));
}

#[test]
fn the_short_final_chunk_reports_its_global_index() {
    let mut values = vec![-1.0; 3 * CHUNK + 7];
    values[3 * CHUNK + 6] = 2.0;
    in_pools(&values, Some(3 * CHUNK + 6));
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_argmax
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-cpu/tests/exercises/argmax.rs]
//! A parallel argmax that keeps the first maximum and the first NaN.

use deriva_cpu::layout::CHUNK;
use rayon::prelude::*;

/// Keeps `best` unless `next` is larger or `next` is the first NaN.
fn better(best: (usize, f64), next: (usize, f64)) -> (usize, f64) {
    if best.1.is_nan() || next.1 <= best.1 {
        best
    } else {
        next
    }
}

/// The index of the first largest value, or of the first NaN.
pub fn argmax(values: &[f64]) -> Option<usize> {
    let winners: Vec<(usize, f64)> = values
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, piece)| {
            let offset = chunk * CHUNK;
            piece
                .iter()
                .enumerate()
                .map(|(i, &x)| (offset + i, x))
                .reduce(better)
                .expect("par_chunks never yields an empty piece")
        })
        .collect();
    winners.into_iter().reduce(better).map(|(index, _)| index)
}
```

:::

Two details carry the tests. The chunk number from `enumerate` times `CHUNK` turns a local index into a global one; without it the final-chunk test reports `6`. And the winners are folded left to right, an explicit, easy-to-check order. `better` is not symmetric (it keeps its first argument on a tie), so the order of its arguments is part of the result. An order-preserving `reduce_with(better)` would also be correct: Rayon may regroup partial results but always passes the earlier one on the left, and `better` is associative. What would break the first-tie policy is a combine that is not associative or that ignores order. `reduce` on an empty `Vec` returns `None`, which gives the empty case for free.

::::

## 12. From scratch: a stable log-sum-exp {#scratch-log-sum-exp}

Part IV's cross-entropy needs $\operatorname{LSE}(x) = \ln \sum_i e^{x_i}$. Computed directly, $e^{1000}$ overflows to infinity. The stable form subtracts the maximum $m$ first, which is exact algebra:

$$\operatorname{LSE}(x) = m + \ln \sum_i e^{x_i - m}, \qquad m = \max_i x_i.$$

Every exponent is now at most 0, so every term lies in $[0, 1]$ and one term equals 1. See [log-softmax](/course/part-4/theory/05-loss-functions#stability) for where Part IV uses the same shift.

Write `log_sum_exp(t: &Tensor) -> Result<f64, TensorError>` in `crates/deriva-cpu/tests/exercises/log_sum_exp.rs`. Fix the arithmetic tree so the result does not depend on the thread count:

1. $m$ from `deriva_cpu::reductions::max`, which already returns NaN if any element is NaN and an error if the tensor is empty. Return the error with `op: "log_sum_exp"`.
2. If $m$ is infinite, return $m$. (For $m = +\infty$ the shift would compute $\infty - \infty$; for $m = -\infty$ every element is $-\infty$.)
3. For each `CHUNK` of the contiguous elements, the `pairwise_sum` of $e^{x_i - m}$; collect the partials in order; then $m$ plus the natural log of the `pairwise_sum` of the partials.

::: code-group

```rust [crates/deriva-cpu/tests/exercise_log_sum_exp.rs]
//! Acceptance tests for a fixed-tree, overflow-free log-sum-exp.

#[path = "exercises/log_sum_exp.rs"]
mod log_sum_exp;

use deriva_cpu::layout::CHUNK;
use deriva_tensor::summation::pairwise_sum;
use deriva_tensor::{Tensor, TensorError};
use log_sum_exp::log_sum_exp;

/// The same tree, written sequentially.
fn reference(values: &[f64]) -> f64 {
    let m = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let partials: Vec<f64> = values
        .chunks(CHUNK)
        .map(|c| pairwise_sum(&c.iter().map(|x| (x - m).exp()).collect::<Vec<_>>()))
        .collect();
    m + pairwise_sum(&partials).ln()
}

fn lse(values: &[f64]) -> f64 {
    log_sum_exp(&Tensor::vector(values)).unwrap()
}

#[test]
fn equal_values_add_ln_2_without_overflow() {
    let ln2 = 2.0_f64.ln();
    assert_eq!(lse(&[0.0, 0.0]), ln2);
    assert_eq!(lse(&[1000.0, 1000.0]), 1000.0 + ln2);
    assert_eq!(lse(&[-1000.0, -1000.0]), -1000.0 + ln2);
    assert!(lse(&[1000.0, 999.0]).is_finite());
}

#[test]
fn non_finite_inputs_and_empty_tensors() {
    assert!(lse(&[1.0, f64::NAN]).is_nan());
    assert_eq!(lse(&[f64::INFINITY, 1.0]), f64::INFINITY);
    assert_eq!(
        lse(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        f64::NEG_INFINITY
    );
    assert_eq!(lse(&[f64::NEG_INFINITY, 0.0]), 0.0);
    assert_eq!(
        log_sum_exp(&Tensor::zeros(&[0]).unwrap()),
        Err(TensorError::EmptyReduction { op: "log_sum_exp" })
    );
}

#[test]
fn every_pool_size_gives_the_reference_bits() {
    // Longer than PARALLEL_FROM, so reductions::max takes its parallel path,
    // with more than 32 partials, so their pairwise sum is not a plain loop.
    // One 0 dominates; the other terms are tiny and differ from chunk to
    // chunk, so the result near 0.001 shows a change of grouping in its bits.
    let values: Vec<f64> = (0..40 * CHUNK + 3)
        .map(|i| {
            let wobble = ((i * 7919) % 1000) as f64 / 100.0;
            let chunk_shift = ((i / CHUNK) % 5) as f64 * 3.0;
            if i == 5 {
                0.0
            } else {
                -15.0 - wobble - chunk_shift
            }
        })
        .collect();
    let expected = reference(&values);
    let t = Tensor::vector(&values);
    for threads in [1, 2, 3, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| log_sum_exp(&t)).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits(), "{threads} threads");
    }
}

#[test]
fn a_transposed_view_reads_every_element() {
    let t = Tensor::arange(6).reshape(&[2, 3]).unwrap();
    let view = t.transpose(0, 1).unwrap();
    assert_eq!(log_sum_exp(&view), log_sum_exp(&t));
}
```

:::

```bash
cargo test -p deriva-cpu --test exercise_log_sum_exp
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-cpu/tests/exercises/log_sum_exp.rs]
//! A fixed-tree log-sum-exp that subtracts the maximum before `exp`.

use deriva_cpu::layout::CHUNK;
use deriva_cpu::reductions;
use deriva_tensor::summation::pairwise_sum;
use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

/// `ln(sum(exp(x)))`, computed as `m + ln(sum(exp(x - m)))`.
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if the tensor has no elements.
pub fn log_sum_exp(t: &Tensor) -> Result<f64, TensorError> {
    let m = reductions::max(t).map_err(|error| match error {
        TensorError::EmptyReduction { .. } => TensorError::EmptyReduction { op: "log_sum_exp" },
        other => other,
    })?;
    if m.is_infinite() {
        return Ok(m);
    }
    let t = t.to_contiguous();
    let values = t
        .as_slice()
        .expect("to_contiguous gives a contiguous tensor");
    let partials: Vec<f64> = values
        .par_chunks(CHUNK)
        .map(|chunk| {
            let shifted: Vec<f64> = chunk.iter().map(|x| (x - m).exp()).collect();
            pairwise_sum(&shifted)
        })
        .collect();
    Ok(m + pairwise_sum(&partials).ln())
}
```

:::

A NaN needs no special case: `max` returns NaN, `x - m` is NaN, and NaN flows through `exp`, the sum and `ln`. An infinite maximum does need one, because $\infty - \infty$ is NaN and $-\infty - (-\infty)$ is NaN too, which would turn a legitimate answer into an error signal. The test's reference finds $m$ with `f64::max`, which ignores NaN; that is why the reference is only used on finite data.

::::

## 13. Break it: equal values in `larger` {#break-larger}

In a scratch copy of the Part V project, change one character in `crates/deriva-cpu/src/kernels.rs`:

```rust
pub fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b < a { a } else { b }
}
```

Before running anything, predict: which inputs now give a different answer, and which tests can see it? Then run `cargo test -p deriva-cpu --no-fail-fast` and compare. Restore the original line afterwards.

::: details Observed result

Only equal values behave differently: `b < a` is false when they are equal, so the second argument wins. For most equal values that is invisible, because two equal finite numbers have the same bits. The exception is the signed zero pair, `-0.0 == 0.0`.

On the reference run, two tests failed:

- `kernels::tests::larger_keeps_nan_from_either_side_and_the_first_of_equals`, the unit test that checks `larger(-0.0, 0.0)` keeps the negative zero;
- `signed_zero_maximum_keeps_first_tie_across_chunks` in `tests/reductions.rs`, which puts `-0.0` at the end of the first chunk and `0.0` at the start of the second, and requires the bits of `-0.0` from `reductions::max` for 1, 2, 3 and 8 threads.

The other 68 tests and the documentation test still passed (counted with your `tests/exercise_*` files moved aside, so only the lesson tests run). The parallel `max` tests that compare against `sequential::max` do not notice, because both sides now share the changed rule. A test that compares two implementations cannot catch a bug they have in common; only a test of the policy itself, with an input chosen to expose it, can.

:::

## 14. Review from earlier parts {#review-earlier-parts}

Answer from memory first. Each question joins an earlier part to parallel CPU execution.

1. **Part I and Part V.** A central-difference gradient check divides a difference of two sums by $2h$. Why does a fixed reduction tree matter more here than in a plain forward pass?
2. **Part II and Part V.** In the scalar engine, two paths into the same node add their contributions to one gradient. If two threads did that accumulation at the same time on one `f64`, what could go wrong, and why does the Part V code never face it?
3. **Part III and Part V.** `parallel::map` calls `to_contiguous` before cutting the input into chunks. What would chunks of the raw storage mean for a transposed view?
4. **Part IV and Part V.** A training step computes the mean loss of a batch with `reductions::mean`. Will two runs with 3 and 7 Rayon threads produce the same weights after 100 steps? What would change with an unordered parallel sum?

::: details Answers

1. The two sums are nearly equal, so their difference keeps only their last few digits. A grouping change moves those digits and is then divided by a small $2h$, which magnifies it. The forward value alone changes only in its last bits.
2. Two read-add-write sequences can interleave, so one contribution is lost: a data race. Safe Rust rejects shared `&mut f64` across threads at compile time. The Part V reductions give every chunk its own partial result and combine them in a fixed order after the threads finish.
3. Storage order for a transposed view is not logical row-major order. Chunks of raw storage would pair each output position with the wrong input element. `to_contiguous` copies the logical order first, which is why `balanced_map` and `log_sum_exp` above also call it.
4. Yes, on the same build and platform: the grouping is fixed by `CHUNK` and the length, so every loss and gradient has the same bits, and so do the weights. An unordered sum could group differently in each run; one last-bit difference in step 1 can grow across 100 steps.

:::

## Completion criteria

- [ ] Explain each answer without reading it.
- [ ] Run the examples with one changed boundary each.
- [ ] Distinguish a mathematical contract from a measured property.
- [ ] Pass the acceptance tests of exercises 8, 9, 11 and 12 with your own code before opening the references.

## Next

Run [Sequential vs Parallel Experiments](/course/part-5/practice/experiments).

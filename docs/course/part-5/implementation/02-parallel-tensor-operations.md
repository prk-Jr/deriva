---
track: implementation
lesson: Part V · Implementation lesson 2
status: available
prerequisites:
  - text: Cores and Threads
    link: /course/part-5/theory/02-cores-and-threads#scoped-threads
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism#map-and-zip
  - text: Work Partitioning
    link: /course/part-5/theory/08-work-partitioning#disjoint-slices
  - text: Rayon
    link: /course/part-5/theory/10-rayon#indexed-order
companions:
  - text: Rayon
    link: /course/part-5/theory/10-rayon#indexed-order
---

# Parallel Tensor Operations

<LessonMeta />

## Learning objective

Run the same pure element operation on disjoint outputs with scoped threads and a reusable Rayon pool.

## Before you start

Complete Parts I–IV in the same learner workspace. Paste each file below in full; do not create engine files in the course repository. Use the workspace toolchain and Cargo from the earlier lessons.

| Required theory | Why now |
| --- | --- |
| [Cores and Threads](/course/part-5/theory/02-cores-and-threads#scoped-threads) | Scoped lifetimes, move captures, nonzero counts and shared closure safety. |
| [Data Parallelism](/course/part-5/theory/07-data-parallelism#map-and-zip) | Define map/zip correspondence and fixed-tree reductions. |
| [Work Partitioning](/course/part-5/theory/08-work-partitioning#disjoint-slices) | Prove output chunks are disjoint and cover the remainder. |
| [Rayon](/course/part-5/theory/10-rayon#indexed-order) | Explain indexed order, pool reuse and task-local scratch. |

Rayon 1.12.0 is a published, declared Rust-1.80-minimum work-stealing pool library, checked with `cargo info rayon@1.12.0`. Its [execution model](/course/part-5/theory/10-rayon#pools) matters: tasks can move among workers and invocation order is unspecified. Only pure deterministic closures have a value-equivalence contract. The exact pin makes this lesson reproducible; the full resolved graph still belongs in the learner’s Cargo.lock.

## What you will build

Overview only: the files below extend `crates/deriva-cpu/`. The public API is `scoped::map` plus `parallel::{map_into, zip_into, map, zip_with}`.

```text
crates/deriva-cpu/
  Cargo.toml
  src/lib.rs
  src/scoped.rs
  src/parallel.rs
  tests/parallel.rs
  examples/cpu_parallel.rs
```

## Step 1 — `Cargo.toml` {#step-1-cargo-toml}

Add the work-stealing scheduler to the existing CPU crate. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)

| Primitive | Why this file uses it |
| --- | --- |
| `version.workspace`, `edition.workspace`, `rust-version.workspace` and inherited lints | Keep the package policy, compiler floor and safe-Rust rules established in the sequential lesson. |
| Path dependency `deriva-tensor` | Keep both schedulers on the same `Tensor` inputs and typed shape errors. [Thread-safe tensor storage](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `rayon = "=1.12.0"` | Use parallel slice iterators on a reusable pool in library calls. Pin the direct version used here and let `Cargo.lock` record the resolved transitive graph. [Work stealing](/course/part-5/theory/10-rayon#work-stealing) |

Using only scoped threads would retain the cost of creating threads on every call. A custom persistent pool would need its own worker queue, balancing and shutdown logic before we could compare equivalent kernels. Rayon supplies the reusable scheduling machinery while the scoped implementation stays available for comparison.

::: code-group

```toml [crates/deriva-cpu/Cargo.toml]
[package]
name = "deriva-cpu"
description = "CPU kernels for deriva-tensor, checked against sequential references."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }
# Work-stealing thread pool. Justified in Part V theory lesson 10.
rayon = "=1.12.0"

[lints]
workspace = true
```

:::

## Step 2 — `src/lib.rs` {#step-2-src-lib-rs}

Add `parallel` and `scoped` to the public module list so examples and tests can select a schedule explicitly. [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

| Primitive | Why this file uses it |
| --- | --- |
| `pub mod parallel` and `pub mod scoped` | Give both parallel approaches their own paths while keeping `sequential::map` available as a reference. [Scoped threads](/course/part-5/theory/02-cores-and-threads#scoped-threads) |
| Crate `//!` docs and retained sum doctest | Put the pure-closure requirement at the API entrance. Keep testing the existing sequential path as new modules become public. [Integration tests and doctests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

A flat list of re-exports would require renaming several public `map` functions. Exposing only a single dispatching `map` would stop callers from deliberately selecting scoped threads, Rayon or the sequential reference on the same input.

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
pub mod scoped;
pub mod sequential;
```

:::

## Step 3 — `src/scoped.rs` {#step-3-src-scoped-rs}

Borrow input and disjoint outputs across short-lived standard-library threads.

| Primitive | Why here |
| --- | --- |
| `NonZero<usize>` | Rejects zero worker counts in the type. |
| `div_ceil/max(1)` | Covers a remainder and gives empty slices a nonzero chunk size. |
| `thread::scope` | Joins borrowed work before input/output can leave scope. |
| `Sync` and `move` | Share a reference to the closure safely and move each unique mutable output slice into one task. [Send and Sync](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `chunks_mut`, `chunks` and `zip` | Match each output piece with the corresponding input positions and hand that pair to the sequential slice kernel. |

Ordinary `thread::spawn` requires captures that satisfy `'static`, so it cannot take these borrowed pieces. An owned output split into temporary vectors would have to be gathered again after the workers finish. A shared mutex around the entire output would make writes wait on a common lock even though the pieces are disjoint. The scoped API keeps borrow checking responsible for both disjointness and lifetime. [Scoped lifetimes and Sync](/course/part-5/theory/02-cores-and-threads#scoped-threads), [Disjoint chunks](/course/part-5/theory/08-work-partitioning#disjoint-slices)

::: code-group

```rust [crates/deriva-cpu/src/scoped.rs]
//! Parallel element-wise operations on standard-library threads.

use std::num::NonZero;
use std::thread;

use deriva_tensor::Tensor;

use crate::kernels;
use crate::layout::{elements, rebuild};

/// Applies `f` to every element, using up to `threads` new threads.
///
/// Uses at most `threads` contiguous pieces, each with ceil(len / threads)
/// elements except a shorter final piece. The threads end before return.
///
/// # Panics
///
/// If `f` panics or a thread cannot be started.
pub fn map<F>(t: &Tensor, threads: NonZero<usize>, f: F) -> Tensor
where
    F: Fn(f64) -> f64 + Sync,
{
    let t = t.to_contiguous();
    let input = elements(&t);
    let mut out = vec![0.0; input.len()];
    // `chunks` rejects a length of 0, which an empty tensor would give.
    let piece = input.len().div_ceil(threads.get()).max(1);
    thread::scope(|scope| {
        for (out, input) in out.chunks_mut(piece).zip(input.chunks(piece)) {
            let f = &f;
            scope.spawn(move || kernels::map_into(out, input, f));
        }
    });
    rebuild(out, &t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn threads(n: usize) -> NonZero<usize> {
        NonZero::new(n).unwrap()
    }

    #[test]
    fn every_element_is_written_for_any_number_of_threads() {
        for n in 0..20 {
            let t = Tensor::arange(n);
            for count in [1, 2, 3, 8, 30] {
                assert_eq!(map(&t, threads(count), |x| x + 1.0), t.map(|x| x + 1.0));
            }
        }
    }

    #[test]
    fn ceiling_partition_uses_at_most_the_requested_workers() {
        for n in [5, 7, 10] {
            let seen = std::sync::Mutex::new(std::collections::HashSet::new());
            map(&Tensor::arange(n), threads(4), |x| {
                seen.lock().unwrap().insert(thread::current().id());
                x
            });
            let actual = seen.into_inner().unwrap().len();
            assert_eq!(actual, n.div_ceil(n.div_ceil(4)));
            assert!(actual <= 4);
        }
    }

    #[test]
    fn the_work_is_split_over_the_requested_threads() {
        let seen = std::sync::Mutex::new(std::collections::HashSet::new());
        map(&Tensor::arange(8), threads(4), |x| {
            seen.lock().unwrap().insert(thread::current().id());
            x
        });
        assert_eq!(seen.into_inner().unwrap().len(), 4);
    }

    #[test]
    #[should_panic(expected = "a scoped thread panicked")]
    fn a_panic_in_a_thread_reaches_the_caller() {
        map(&Tensor::arange(8), threads(2), |x| {
            assert!(x < 7.0, "seven");
            x
        });
    }
}
```

:::

## Step 4 — `src/parallel.rs` {#step-4-src-parallel-rs}

Separate reusable slice kernels from allocating tensor wrappers on Rayon.

| Primitive | Why here |
| --- | --- |
| `rayon::prelude::*` | Brings parallel iterator traits into scope. |
| `par_chunks_mut` | Proves disjoint writes without per-element locks. |
| `zip/for_each` | Assigns corresponding input and output chunks to a task. |
| `Sync` | Lets tasks borrow `f`. A closure can still have side effects. [Send and Sync](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `assert_eq!` before parallel `zip` | Reject mismatched lengths before any writes, even when the final chunks would otherwise pair up. |
| `PARALLEL_FROM` | Keep small tensor workloads on the existing sequential path. This teaching threshold needs workload-specific measurements before it can guide tuning. |

A Mutex around the whole vector serializes work. Manual thread spawning repeats lifecycle costs. Rayon reuses workers and steals tasks; scheduling and synchronization can still cost more than small kernels save. See [Indexed parallel iterators](/course/part-5/theory/10-rayon#indexed-order), [Closure sharing](/course/part-5/theory/02-cores-and-threads#scoped-threads).

::: code-group

```rust [crates/deriva-cpu/src/parallel.rs]
//! Parallel operations on Rayon's thread pool.
//!
//! Each output applies the same operation as [`crate::sequential`].
//! Equality requires a pure deterministic closure; invocation order is unspecified.

use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::kernels;
use crate::layout::{CHUNK, elements, pair, rebuild};
use crate::sequential;

/// Below this many elements the tensor operations stay on the calling thread.
///
/// A teaching policy, not a measured universal crossover. Benchmark on your machine.
pub const PARALLEL_FROM: usize = 64 * 1024;

/// Writes `f(x)` into `out` for every input element, in chunks of up to `chunk` elements.
/// Rayon can group several chunks into one job.
///
/// # Panics
///
/// If the lengths differ, `chunk` is 0, or `f` panics.
pub fn map_into<F>(out: &mut [f64], input: &[f64], chunk: usize, f: F)
where
    F: Fn(f64) -> f64 + Sync,
{
    assert_eq!(out.len(), input.len(), "map_into: lengths differ");
    out.par_chunks_mut(chunk)
        .zip(input.par_chunks(chunk))
        .for_each(|(out, input)| kernels::map_into(out, input, &f));
}

/// Writes `f(x, y)` into `out` for matching inputs in chunks of up to `chunk` elements.
/// Rayon can group several chunks into one job.
///
/// # Panics
///
/// If the lengths differ, `chunk` is 0, or `f` panics.
pub fn zip_into<F>(out: &mut [f64], a: &[f64], b: &[f64], chunk: usize, f: F)
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    assert_eq!(out.len(), a.len(), "zip_into: lengths differ");
    assert_eq!(out.len(), b.len(), "zip_into: lengths differ");
    out.par_chunks_mut(chunk)
        .zip(a.par_chunks(chunk))
        .zip(b.par_chunks(chunk))
        .for_each(|((out, a), b)| kernels::zip_into(out, a, b, &f));
}

/// Applies `f` to every element.
pub fn map<F>(t: &Tensor, f: F) -> Tensor
where
    F: Fn(f64) -> f64 + Sync,
{
    if t.len() < PARALLEL_FROM {
        return sequential::map(t, f);
    }
    let t = t.to_contiguous();
    let mut out = vec![0.0; t.len()];
    map_into(&mut out, elements(&t), CHUNK, f);
    rebuild(out, &t)
}

/// Applies `f` to matching elements after broadcasting. `op` names the
/// operation in errors.
///
/// # Errors
///
/// As [`sequential::zip_with`].
pub fn zip_with<F>(a: &Tensor, b: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let (a, b) = pair(a, b, op)?;
    let mut out = vec![0.0; a.len()];
    if a.len() < PARALLEL_FROM {
        kernels::zip_into(&mut out, elements(&a), elements(&b), f);
    } else {
        zip_into(&mut out, elements(&a), elements(&b), CHUNK, f);
    }
    Ok(rebuild(out, &a))
}
```

:::

## Step 5 — `tests/parallel.rs` {#step-5-tests-parallel-rs}

Test result equivalence through the public API, then observe dispatch and callback failure separately.

| Primitive | Why this file uses it |
| --- | --- |
| `ThreadPoolBuilder`, `install` and `impl Fn() + Sync` | Repeat each Rayon comparison with explicit worker counts and one sequential reference. The pool receives `&work`, so `Sync` permits that shared reference to cross the thread boundary. [Custom pools](/course/part-5/theory/10-rayon#pools), [Send and Sync](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `Mutex<HashSet<ThreadId>>` | Record distinct callback threads while allowing concurrent callbacks to share the observation safely. Check caller-thread membership on either side of the threshold. [Observing workers](/course/part-5/theory/10-rayon#parallel-test-primitives) |
| `catch_unwind` and `should_panic(expected)` | Observe a panic from a callback at the calling boundary and distinguish explicit length validation from incidental task panics. [Observing panics in tests](/course/part-5/theory/10-rayon#parallel-test-primitives) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| Size and chunk loops, `assert_same` and NaN index checks | Exercise partial chunks and the dispatch threshold. Check shape and values against the reference, and check the exact position of a NaN in either zip operand. [Disjoint chunks](/course/part-5/theory/08-work-partitioning#disjoint-slices) |

Checking only numerical output would let an implementation that always runs sequentially pass. Asserting that a particular callback index runs on a specific Rayon worker would depend on the scheduler. Caller-thread membership checks the dispatch policy while leaving worker assignments free.

::: code-group

```rust [crates/deriva-cpu/tests/parallel.rs]
//! Parallel element-wise results must equal the sequential ones, bit for bit.

mod support;

use std::collections::HashSet;
use std::num::NonZero;
use std::sync::Mutex;
use std::thread;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::parallel::{self, PARALLEL_FROM};
use deriva_cpu::{scoped, sequential};
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const THREADS: [usize; 5] = [1, 2, 3, 4, 8];

fn sizes() -> [usize; 6] {
    let p = PARALLEL_FROM;
    [0, 1, CHUNK + 1, p - 1, p, 2 * p + 3 * CHUNK + 7]
}

/// Runs `work` inside Rayon pools of several sizes.
fn in_pools(work: impl Fn() + Sync) {
    for threads in THREADS {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(&work);
    }
}

#[test]
fn map_equals_the_reference_in_every_pool() {
    let mut random = Random(11);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let expected = sequential::map(&t, |x| x.tanh() * x.exp());
        in_pools(|| assert_same(&parallel::map(&t, |x| x.tanh() * x.exp()), &expected));
    }
}

#[test]
fn zip_equals_the_reference_in_every_pool() {
    let mut random = Random(12);
    let f = |x: f64, y: f64| x / (y - 0.3);
    for n in sizes() {
        let (a, b) = (random.tensor(&[n]), random.tensor(&[n]));
        let expected = sequential::zip_with(&a, &b, "f", f).unwrap();
        in_pools(|| assert_same(&parallel::zip_with(&a, &b, "f", f).unwrap(), &expected));
    }
}

#[test]
fn slices_of_any_chunk_length_are_covered() {
    let mut random = Random(13);
    let (a, b) = (random.values(1000), random.values(1000));
    for chunk in [1, 7, 999, 1000, 5000] {
        let mut out = vec![0.0; 1000];
        parallel::map_into(&mut out, &a, chunk, |x| x * 3.0);
        assert!(out.iter().zip(&a).all(|(&o, &x)| o == x * 3.0));
        parallel::zip_into(&mut out, &a, &b, chunk, |x, y| x - y);
        assert!((0..1000).all(|i| out[i] == a[i] - b[i]));
    }
}

#[test]
fn scoped_threads_equal_the_reference() {
    let t = Random(14).tensor(&[3, 2 * CHUNK + 1]);
    let view = t.transpose(0, 1).unwrap();
    let expected = sequential::map(&view, f64::tanh);
    for threads in THREADS {
        let threads = NonZero::new(threads).unwrap();
        assert_same(&scoped::map(&view, threads, f64::tanh), &expected);
    }
}

#[test]
fn views_and_broadcasts_equal_the_reference() {
    let mut random = Random(15);
    let t = random.tensor(&[400, 300]).transpose(0, 1).unwrap();
    let row = random.tensor(&[400]);
    assert!(t.len() >= PARALLEL_FROM);
    let expected = sequential::zip_with(&t, &row, "sub", |x, y| x - y).unwrap();
    let actual = parallel::zip_with(&t, &row, "sub", |x, y| x - y).unwrap();
    assert_same(&actual, &expected);
    assert_same(&parallel::map(&t, f64::exp), &sequential::map(&t, f64::exp));
    assert!(matches!(
        parallel::zip_with(&t, &Tensor::arange(3), "sub", |x, _| x),
        Err(TensorError::ShapeMismatch { op: "sub", .. })
    ));
}

#[test]
fn nan_stays_where_it_is() {
    let n = PARALLEL_FROM + 5;
    for at in [0, CHUNK - 1, CHUNK, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        let one = Tensor::ones(&[n]).unwrap();
        let mapped = parallel::map(&t, |x| x * 2.0);
        let left = parallel::zip_with(&t, &one, "add", |x, y| x + y).unwrap();
        let right = parallel::zip_with(&one, &t, "add", |x, y| x + y).unwrap();
        for result in [mapped, left, right] {
            let nans: Vec<usize> = (0..n)
                .filter(|&i| result.get(&[i]).unwrap().is_nan())
                .collect();
            assert_eq!(nans, [at]);
        }
    }
}

/// The threads that ran `f` for a tensor of `n` elements.
fn workers(n: usize) -> HashSet<thread::ThreadId> {
    let seen = Mutex::new(HashSet::new());
    parallel::map(&Tensor::arange(n), |x| {
        seen.lock().unwrap().insert(thread::current().id());
        x
    });
    seen.into_inner().unwrap()
}

#[test]
fn small_tensors_stay_on_the_calling_thread() {
    let here = HashSet::from([thread::current().id()]);
    assert_eq!(workers(PARALLEL_FROM - 1), here);
    // From the threshold on, the pool's threads do the work.
    assert!(!workers(PARALLEL_FROM).contains(&thread::current().id()));
}

#[test]
fn a_panic_in_a_task_reaches_the_caller() {
    let result = std::panic::catch_unwind(|| {
        parallel::map(&Tensor::arange(PARALLEL_FROM), |x| {
            assert!(x != 5000.0);
            x
        })
    });
    assert!(result.is_err());
}

#[test]
#[should_panic(expected = "map_into: lengths differ")]
fn map_into_rejects_different_lengths() {
    parallel::map_into(&mut [0.0], &[1.0, 2.0], 1, |x| x);
}

#[test]
#[should_panic(expected = "zip_into: lengths differ")]
fn zip_into_rejects_a_long_left_input() {
    parallel::zip_into(&mut [0.0], &[1.0, 2.0], &[1.0], 1, |x, _| x);
}

#[test]
#[should_panic(expected = "zip_into: lengths differ")]
fn zip_into_rejects_a_long_right_input() {
    parallel::zip_into(&mut [0.0], &[1.0], &[1.0, 2.0], 1, |x, _| x);
}
```

:::

## Step 6 — `examples/cpu_parallel.rs` {#step-6-examples-cpu-parallel-rs}

Show a small logical partition, then verify that three execution strategies produce the same values for one pure closure on the larger tensor.

| Primitive | Why this file uses it |
| --- | --- |
| `arange`, tensor equality and a shared `f` | Generate the input once, then compare the scoped and Rayon outputs with one sequential result using the same scalar arithmetic. [Map and zip](/course/part-5/theory/07-data-parallelism#map-and-zip) |
| `NonZero::new(...).expect(...)` | Convert the known positive counts to the scoped API's worker-count type. |
| `ThreadPoolBuilder` and `install` | Select a fresh local Rayon pool for each count. The large input puts `parallel::map` above its parallel dispatch threshold. [Custom pools](/course/part-5/theory/10-rayon#pools) |
| `div_ceil`, `chunks` and `enumerate` | Apply the scoped partition rule to ten positions. Each printed label is a logical piece index, and the final short piece makes remainder handling visible. [Work partitions](/course/part-5/theory/08-work-partitioning#partitions) |
| `filter`, `is_ok_and` and `collect` | Gather the indices whose lookup succeeds and whose value is NaN. This prints the NaN's position after mapping, separately from the finite equality checks. |

Collecting real worker IDs would require synchronized instrumentation and show one runtime assignment, which can vary between runs. The calculation shows the scoped partition rule directly. Choosing a different closure for each schedule would change scalar arithmetic as well as execution strategy, so any output difference would be harder to diagnose.

::: code-group

```rust [crates/deriva-cpu/examples/cpu_parallel.rs]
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
```

:::

## Run and inspect

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p deriva-cpu
cargo run --quiet --example cpu_parallel
```

Expect these summaries from `cargo test -p deriva-cpu`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 15 passed; 0 failed; 0 ignored` |
| `tests/parallel.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

Compare the example’s output with the reference below.

::: code-group

```text [Output of: cargo run --quiet --example cpu_parallel]
10 elements for 4 threads, 3 per piece:
  thread 0: [0, 1, 2]
  thread 1: [3, 4, 5]
  thread 2: [6, 7, 8]
  thread 3: [9]
scoped, 1 threads: equal to the reference: true
scoped, 2 threads: equal to the reference: true
scoped, 3 threads: equal to the reference: true
scoped, 8 threads: equal to the reference: true
Rayon,  1 threads: equal to the reference: true
Rayon,  2 threads: equal to the reference: true
Rayon,  3 threads: equal to the reference: true
Rayon,  8 threads: equal to the reference: true
NaN found at [123456]
```

:::

## Experiments

Predict before running: change the pool sizes and chunk lengths; keep the closure pure, then explain why a mutex-protected counter can be race-free but order-dependent. Record the input, prediction, actual result and explanation in your journal.

## Common mistakes and debugging

`Fn + Sync` permits shared invocation, but does not enforce a side-effect-free function. Empty tensors still need nonzero chunk sizes. For five elements and four requested workers, ceil-sized chunks produce three tasks, not four balanced tasks. `ceiling_partition_uses_at_most_the_requested_workers` distinguishes ceiling-sized and floor-sized partitions by observing the workers. Worker creation is not free.

## Completion criteria

- [ ] Paste every complete file and run the commands.
- [ ] Explain each primitive in the tables and the rejected alternative.
- [ ] Predict and check a remainder, empty input and nonfinite case.
- [ ] State what the numerical contract guarantees and what was only measured.

## Next

Continue to [Parallel Reductions](/course/part-5/implementation/03-parallel-reductions).

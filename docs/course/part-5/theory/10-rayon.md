---
track: theory
lesson: Part V · Theory lesson 10
status: available
prerequisites:
  - text: Synchronization
    link: /course/part-5/theory/09-synchronization
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/02-parallel-tensor-operations
---

# Rayon

<LessonMeta />

Creating and joining operating-system threads for each map makes lifetimes tangible, but repeated thread startup can dominate small operations. Rayon supplies reusable worker pools and safe data-parallel iterators so the program describes independent work while the library schedules it.

## Learning objectives

- Explain Rayon's pool and work-stealing model.
- Distinguish iterator position from task completion order.
- Use grain hints and per-job scratch state without assuming worker identity.

## 1. A scheduler for independent work {#work-stealing}

Rayon is a Rust data-parallelism library, used here at version 1.12.0. A **thread pool** retains workers to execute many jobs. Each worker has a local deque, a queue with two ends. When `rayon::join(left, right)` runs on a worker, it makes one closure available on that worker’s deque and executes the other. The same worker can pick up the pending closure, or an idle worker can take it from the opposite end of the deque. This is why it is called **work stealing**. `join` returns both results after both closures finish. [Rayon 1.12.0 `join` source](https://raw.githubusercontent.com/rayon-rs/rayon/v1.12.0/rayon-core/src/join/mod.rs)

Parallel iterators can split their input recursively and use a `join` at each split. Rayon's splitter budgets how far to subdivide. When a job is stolen, the splitter can allow more subdivision so idle workers can find more work. This can change the leaves and therefore the grouping of a general `.reduce`, even if the logical input order is unchanged. An indexed iterator's `with_min_len` limits how small these splits can become. It can trade finer load balancing for less scheduling overhead. [Rayon 1.12.0 iterator splitter](https://github.com/rayon-rs/rayon/blob/v1.12.0/src/iter/plumbing/mod.rs)

The dependency is justified at this CPU milestone because we now need repeated parallel loops and controlled worker-count experiments. The standard library remains a simpler dependency-free way to demonstrate explicit scopes, but leaves repeated scheduling and balancing to us. A hand-written persistent pool would teach queueing and shutdown machinery before it taught numerical kernels. An async executor targets suspendable tasks and is not a direct substitute for these parallel iterators.

`use rayon::prelude::*` imports extension traits that make `.par_iter()`, `.par_chunks()` and related methods available. A parallel iterator describes data that can be split and processed concurrently. `.for_each` performs actions on items; `.map` produces transformed items; `.collect()` builds a collection. Trait imports add methods at compile time; they do not start workers by themselves.

## 2. Index order differs from completion order {#indexed-order}

An `IndexedParallelIterator` knows its exact length and can split at an exact position. Slices and ranges provide useful indexed iterators. `enumerate` retains logical indices; `zip` pairs corresponding indexed items. Ordered collection into a vector preserves the sequence's positions, although jobs may finish in any order. This is why a fixed chunk sum can gather partials in input-chunk order before applying its final tree. [IndexedParallelIterator](https://docs.rs/rayon/1.12.0/rayon/iter/trait.IndexedParallelIterator.html) documents splitting and ordering-related adapters.

This guarantee is about the result collection, not side effects. Printing inside `.map` can print in an unpredictable order. `for_each` need not run index 0 first. General `.reduce(identity, combine)` may regroup partials, so its existence does not give floating-point reproducibility. For sums we use explicitly positioned partials and a separate fixed combine; for a first-equal maximum, we fold the ordered partials.

`par_chunks_mut(c)` yields disjoint output slices; matching `par_chunks(c)` supplies immutable inputs. Kernels check lengths and reject chunk size zero. The parallel wrapper can also choose a sequential fallback below a documented policy threshold. That threshold is a starting policy, not a universal crossover derived from Rayon's API.

## 3. Control the pool deliberately {#pools}

`ThreadPoolBuilder::new()` creates a configuration builder. `.num_threads(p)` sets an upper bound on the number of threads the pool starts when `p > 0`. Zero lets Rayon choose. `.build()` returns a `Result<ThreadPool, ThreadPoolBuildError>` because pool creation can fail. `pool.install(|| computation())` executes the closure within that pool’s context so nested parallel iterator operations use it. An ordinary caller outside Rayon waits for the installed job to return. A Rayon worker calling into another pool can service work in its own pool while waiting. Neither case pins jobs to particular cores. In `small_tensors_stay_on_the_calling_thread`, the below-threshold wrapper calls the sequential map on the external test thread, while the at-threshold wrapper invokes Rayon and its pool workers call the closure. [ThreadPool::install](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPool.html#method.install) · [ThreadPoolBuilder](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPoolBuilder.html)

Each snippet is a complete program. Rayon snippets need a package that depends on `rayon = "1.12.0"`, as `deriva-cpu` does from [the parallel lesson](../implementation/02-parallel-tensor-operations); save one as `examples/try_it.rs` there and run `cargo run -p deriva-cpu --example try_it`. In the course workspace, Cargo also warns `missing documentation for the crate`, because the workspace enables the `missing_docs` lint; a first line such as `//! Trying out a primitive.` silences it.

```rust
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;

fn main() -> Result<(), rayon::ThreadPoolBuildError> {
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    // Parallel iterators inside `install` run on this pool, not the global one.
    let sum: f64 = pool.install(|| (1..=100).into_par_iter().map(f64::from).sum());
    println!("{} threads, sum {sum}", pool.current_num_threads());
    Ok(())
}
```

It prints `2 threads, sum 5050`. The sum is exact in any grouping because every partial is an integer below $2^{53}$; with arbitrary floats, the grouping would matter.

Build a custom pool once outside a timed steady-state loop when measuring reusable-pool kernel work. Include its construction only in a separately labelled end-to-end question that requires it. The global pool is convenient for ordinary calls but is initialized once; repeatedly calling `build_global` is not a way to change worker count between measurements. Separate local pools make worker-count experiments explicit.

**Oversubscription** occurs when more runnable workers compete for resources than the workload can effectively use. Multiple custom pools, concurrent benchmarks or a threaded BLAS called from Rayon can create it. More threads can increase scheduling and contention costs rather than throughput. This milestone does not run multiple heavy benchmark processes concurrently.

## 4. Reuse scratch without assuming one buffer per thread {#scratch-buffers}

`map_init(init, operation)` initializes mutable state for groups of iterator work, then passes `&mut state` to operations. `for_each_init` does the same for side effects. Axis reductions use this to reuse a `Vec<f64>` lane buffer; packed matmul uses it for an A-panel buffer. `Vec::clear()` removes elements while retaining capacity; resizing or extending can reuse that storage. Reuse avoids allocating a fresh vector for every lane or block.

The state is per job's work grouping, not a stable thread-local object. Rayon may invoke initialization multiple times; do not expect exactly one buffer per worker or assign persistent worker IDs through it. `with_min_len(n)` on an indexed iterator prevents further splits that would produce chunks shorter than `n` *iterator items*. The original iterator can already be shorter than `n`. On a lane-index iterator those items are lanes; on chunk iterators they are chunks. This influences granularity without promising a particular schedule. [ParallelIterator's initialization adapters](https://docs.rs/rayon/1.12.0/rayon/iter/trait.ParallelIterator.html#method.map_init) describe the state model.

The snippet below finds each row's median with one reusable scratch vector per piece of work instead of one allocation per row:

```rust
use rayon::prelude::*;

fn main() {
    let rows = vec![vec![3.0, 1.0, 2.0], vec![9.0, 7.0, 8.0]];
    let medians: Vec<f64> = rows
        .par_iter()
        .map_init(Vec::new, |scratch: &mut Vec<f64>, row| {
            scratch.clear(); // keeps the capacity from earlier rows
            scratch.extend_from_slice(row);
            scratch.sort_by(f64::total_cmp);
            scratch[scratch.len() / 2]
        })
        .collect();
    println!("{medians:?}");
}
```

It prints `[2.0, 8.0]`. How many times `Vec::new` runs depends on how Rayon splits the work, which is why the closure clears the buffer before every row.

## 5. Observe workers and panics in tests {#parallel-test-primitives}

The [parallel lesson](../implementation/02-parallel-tensor-operations)'s tests check two things that no output value shows: whether work left the calling thread, and what happens when a callback panics inside a worker.

`thread::current().id()` returns a `ThreadId`, an opaque identity for the running thread. It is not a core number, and Rayon may run any job on any worker. A `HashSet<ThreadId>` collects the distinct identities seen. Callbacks run concurrently, so they insert through a [`Mutex`](/course/part-5/theory/09-synchronization#mutex): a `Mutex<HashSet<ThreadId>>` synchronizes the observations, not the arithmetic. Such instrumentation belongs in a test, not in a timed benchmark.

`catch_unwind(|| operation())` returns `Ok` if the closure finishes and `Err` for an unwinding panic, including one that a Rayon worker raised and the pool passed back to the caller. Tests use it to observe a deliberately failing operation without treating that panic as an ordinary API result. It cannot catch process-aborting panics, and a panic hook can still print a message before capture. A captured closure must satisfy `UnwindSafe`, which marks an exception-safety boundary rather than guaranteeing recovery of arbitrary partially mutated state. Normal validation uses `Result`, not panic catching. [`catch_unwind` documentation](https://doc.rust-lang.org/std/panic/fn.catch_unwind.html) explains those limits.

## 6. Keep the visualization honest {#inspect}

The [inspector](/visual-lab/cpu-gpu-execution-inspector) uses fixed worker labels to explain assignments. Real Rayon work can be stolen and executed by different workers; its labels are not Rayon thread identities. Predict output positions and partial order, then run the [parallel lesson](../implementation/02-parallel-tensor-operations). Correct outputs must not depend on which worker did each chunk.

## Key ideas {#key-ideas}

- Rayon keeps a reusable thread pool. `rayon::join` puts one closure on the worker's deque and runs the other; an idle worker can steal the pending one (work stealing).
- Parallel iterators split their input recursively, and stealing can change the splits. A general `.reduce` may therefore regroup partials, so it does not give floating-point reproducibility.
- Indexed iterators keep logical positions: ordered collection preserves positions even though jobs finish in any order. Side effects such as printing have no such order.
- `ThreadPoolBuilder` with `.num_threads(p)` and `pool.install` make worker-count experiments explicit. Build the pool outside timed steady-state loops. Oversubscription, more runnable workers than the workload can use, can raise scheduling and contention costs.
- `map_init` and `for_each_init` reuse scratch state per job grouping, not per thread. `with_min_len(n)` limits how small splits become, counted in iterator items.
- Tests observe which threads ran callbacks with `ThreadId` and capture unwinding worker panics with `catch_unwind`; normal validation still uses `Result`.

## Common misconceptions

- Rayon assigns one fixed chunk to each thread. Work is dynamically scheduled.
- Ordered collect means ordered side effects. Completion and side-effect order remain unspecified.
- map_init creates exactly one buffer per worker. Initialization follows job grouping, not persistent identity.

## Knowledge check

**Conceptual.** Why reuse a worker pool?

**Mathematical.** If an iterator item is a lane of 32 values, what does a minimum length of 4 count?

**Programming.** Why use `install` on an explicitly built pool?

**Investigation.** Print indices in parallel, then collect indexed results. Which order may change?

::: details Answers

Reusing workers amortizes thread startup. The minimum counts 4 lanes, representing 128 values in this example. A split can produce a larger job, and an already shorter iterator can be processed whole. `install` selects the pool context for nested Rayon work. Printed side effects may be interleaved while indexed vector results retain logical position.
:::

## Completion criteria

- [ ] I can explain Rayon's pool and work-stealing model.
- [ ] I can distinguish iterator position from task completion order.
- [ ] I can use grain hints and per-job scratch state without assuming worker identity.

## Next

[BLAS](/course/part-5/theory/11-blas) continues the theory. [The implementation companion](/course/part-5/implementation/02-parallel-tensor-operations) makes these contracts executable.

New terms from this lesson: [rayon](/glossary/n-r#rayon), [thread pool](/glossary/s-z#thread-pool), [work stealing](/glossary/s-z#work-stealing), [indexed parallel iterator](/glossary/g-m#indexed-parallel-iterator), [oversubscription](/glossary/n-r#oversubscription), [scratch buffer](/glossary/s-z#scratch-buffer).

---
track: implementation
lesson: Part V · Implementation lesson 5
status: available
prerequisites:
  - text: Memory Bandwidth
    link: /course/part-5/theory/04-memory-bandwidth
  - text: Rayon
    link: /course/part-5/theory/10-rayon#indexed-order
  - text: BLAS
    link: /course/part-5/theory/11-blas#packing
companions:
  - text: Benchmarking
    link: /workshop/benchmarking
---

# Benchmarking CPU Execution

<LessonMeta />

## Learning objective

Compare equivalent workloads, report repeated measurements with spread, and identify the work included in each timing.

## Before you start

Complete Parts I–IV in the same learner workspace. Paste each file below in full; do not create engine files in the course repository. Use the workspace toolchain and Cargo from the earlier lessons.

| Required theory | Why now |
| --- | --- |
| [Memory Bandwidth](/course/part-5/theory/04-memory-bandwidth) | Distinguish element throughput, byte traffic and actual memory bandwidth. |
| [Rayon](/course/part-5/theory/10-rayon#indexed-order) | Explain indexed order, pool reuse and task-local scratch. |
| [BLAS](/course/part-5/theory/11-blas#packing) | Relate scalar GEMM, blocking and packed panels to the BLAS interface. |

Read the [benchmarking workshop](/workshop/benchmarking) first. Criterion 0.7.0 is a published declared Rust-1.80-minimum dev dependency (`cargo info criterion@0.7.0`); newer is not automatically more appropriate for our Rust-1.85 workspace minimum. No runtime dependency is added by these benchmarks.

## What you will build

Overview only: the files below extend `crates/deriva-cpu/`. The public API is a standalone `cpu_execution` Criterion target.

```text
crates/deriva-cpu/
  Cargo.toml
  benches/cpu_execution.rs
```

## Step 1 — `Cargo.toml` {#step-1-cargo-toml}

Register the Criterion benchmark while keeping the runtime dependencies and workspace policy established in the earlier CPU lessons. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)

| Primitive | Why this file uses it |
| --- | --- |
| `version.workspace`, `edition.workspace`, `rust-version.workspace` | Keep this package on the workspace's release version, Rust edition and declared compiler floor when replacing the manifest. |
| `[lints] workspace = true` | Keep the shared documentation and safe-Rust rules in force for the CPU crate's targets. |
| Path dependency `deriva-tensor` | Keep timing the learner's Part III tensor type and its layout behavior. The benchmark and library use the same tensor implementation. [CPU kernel boundary](/course/part-5/theory/01-how-a-cpu-works#rust-kernels) |
| `rayon = "=1.12.0"` | Keep the direct work-stealing dependency pinned for the CPU library's parallel operations. Cargo records transitive resolution in the lockfile. [Work stealing](/course/part-5/theory/10-rayon#work-stealing) |
| `criterion = "=0.7.0"` under `[dev-dependencies]` | Enable the benchmark harness during development without adding Criterion to the dependencies of an application linking the CPU library. [Benchmarking workshop](/workshop/benchmarking) |
| `default-features = false` | Leave Criterion's optional plotting and internal Rayon statistics disabled. The workload still uses the crate's direct Rayon dependency. |
| `[[bench]]` and `harness = false` | Name `cpu_execution` as the benchmark target and give its generated Criterion `main` control of execution. |

Copying version and lint settings into this manifest would allow the benchmark crate to drift from the learner workspace. Moving Rayon to dev dependencies would leave the library's parallel modules without their scheduler in ordinary builds. Making Criterion a runtime dependency would make applications resolve the timing library even though only the benchmark calls it. Keeping Cargo's built-in harness would give the entry point to that harness and bypass the Criterion runner configured in this lesson.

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

[dev-dependencies]
# Statistical timing only; not a runtime engine dependency.
criterion = { version = "=0.7.0", default-features = false }

[[bench]]
name = "cpu_execution"
harness = false
```

:::

## Step 2 — `benches/cpu_execution.rs` {#step-2-benches-cpu-execution-rs}

Measure the same operations with explicit timing boundaries and prebuilt input/pool.

| Primitive | Why here |
| --- | --- |
| `Criterion` | A dev-only statistical benchmark driver; ten samples estimate timing uncertainty. |
| `harness=false/criterion_main` | Replaces Rust test harness with Criterion CLI and runner. |
| `black_box` | Discourages optimizing away inputs/results; it is not a hardware barrier. |
| `Throughput::Elements` | Reports elements/s; matmul labels arithmetic operations as 2mnk explicitly. |
| `fn(f64) -> f64` | Gives the noncapturing cheap closure and the tanh function item one common [function-pointer type](/course/theory/08-rust-building-blocks#rust-function-pointers) in the benchmark case array. |
| `Duration/sample_size` | Uses short exploratory warmup/measurement windows, requiring repeated runs. |
| `pool.install` | Runs the measured calls inside a pool configured for four threads and includes entry into that pool. Individual jobs need not use every thread. |

One Instant measurement is vulnerable to warmup, noise and scheduling. Criterion adds transitive dev dependencies, so it enters only after correctness and only for timing. default-features=false avoids optional plotting and internal parallel statistics. A narrow missing_docs allow covers generated benchmark entry points, not the library.

The `as fn(f64) -> f64` casts give the noncapturing closure and the `f64::tanh` function item a common array element type. A noncapturing closure can coerce to a function pointer; a closure carrying captured state cannot. For each case, both schedules receive the same function pointer, so the compared scalar operation is equal. Function-pointer calls can have different optimization opportunities from a directly supplied monomorphized closure; the compiler may also remove known indirection. These measurements therefore do not establish the cost of every generic closure or attribute a difference specifically to indirect calls. See [Traffic versus throughput](/course/part-5/theory/04-memory-bandwidth), [Explicit pool boundaries](/course/part-5/theory/10-rayon#indexed-order).

::: code-group

```rust [crates/deriva-cpu/benches/cpu_execution.rs]
//! Equivalent-work CPU timings. Run in release with an explicit four-thread pool.
// Criterion generates an undocumented public entry point in this binary.
#![allow(missing_docs)]
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use deriva_cpu::layout::CHUNK;
use deriva_cpu::matmul::{Method, matmul_with};
use deriva_cpu::packing::pack_columns;
use deriva_cpu::{kernels, parallel, reductions, sequential};
use deriva_tensor::Tensor;
use std::hint::black_box;
use std::time::Duration;

fn benchmarks(c: &mut Criterion) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let n = 262_144;
    let input: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let tensor = Tensor::vector(&input);
    let mut output = vec![0.0; n];
    let mut group = c.benchmark_group("map");
    group.throughput(Throughput::Elements(n as u64));
    for (name, f) in [
        ("cheap", (|x: f64| x * 2.0 + 1.0) as fn(f64) -> f64),
        ("tanh", f64::tanh as fn(f64) -> f64),
    ] {
        // All variants apply the identical f to the identical input. Only the
        // tensor cases include output allocation and Tensor construction.
        let expected = sequential::map(&tensor, f);
        assert_eq!(pool.install(|| parallel::map(&tensor, f)), expected);
        group.bench_function(format!("{name}/sequential_reuse"), |b| {
            b.iter(|| {
                kernels::map_into(black_box(&mut output), black_box(&input), f);
                black_box(&output);
            })
        });
        group.bench_function(format!("{name}/rayon4_reuse"), |b| {
            b.iter(|| {
                pool.install(|| {
                    parallel::map_into(black_box(&mut output), black_box(&input), CHUNK, f);
                    black_box(&output);
                })
            })
        });
        group.bench_function(format!("{name}/sequential_tensor"), |b| {
            b.iter(|| black_box(sequential::map(black_box(&tensor), f)))
        });
        group.bench_function(format!("{name}/rayon4_tensor"), |b| {
            b.iter(|| pool.install(|| black_box(parallel::map(black_box(&tensor), f))))
        });
    }
    group.finish();
    let mut group = c.benchmark_group("sum");
    group.throughput(Throughput::Elements(n as u64));
    assert_eq!(
        sequential::sum(&tensor).to_bits(),
        pool.install(|| reductions::sum(&tensor)).to_bits()
    );
    group.bench_function("sequential", |b| {
        b.iter(|| black_box(sequential::sum(black_box(&tensor))))
    });
    group.bench_function("rayon4", |b| {
        b.iter(|| pool.install(|| black_box(reductions::sum(black_box(&tensor)))))
    });
    group.finish();
    let size = 96;
    let a = Tensor::arange(size * size)
        .map(|x| x / 1000.0)
        .reshape(&[size, size])
        .unwrap();
    let b = a.transpose(0, 1).unwrap().to_contiguous();
    let expected = matmul_with(Method::Textbook, &a, &b).unwrap();
    let mut group = c.benchmark_group("matmul96_end_to_end");
    group.throughput(Throughput::Elements((2 * size * size * size) as u64));
    for method in Method::ALL {
        assert_eq!(matmul_with(method, &a, &b).unwrap(), expected);
        group.bench_function(format!("{method:?}"), |bench| {
            bench.iter(|| {
                pool.install(|| {
                    black_box(matmul_with(method, black_box(&a), black_box(&b)).unwrap())
                })
            })
        });
    }
    group.finish();
    let data = b.to_vec();
    let mut packed = Vec::new();
    pack_columns(&mut packed, &data, size, size);
    let expected = packed.clone();
    let mut group = c.benchmark_group("pack96");
    group.throughput(Throughput::Elements((size * size) as u64));
    group.bench_function("reuse_capacity", |bench| {
        bench.iter(|| {
            pack_columns(black_box(&mut packed), black_box(&data), size, size);
            black_box(&packed);
        })
    });
    group.bench_function("allocate", |bench| {
        bench.iter(|| {
            let mut fresh = Vec::new();
            pack_columns(&mut fresh, black_box(&data), size, size);
            black_box(fresh);
        })
    });
    assert_eq!(packed, expected);
    group.finish();
}
criterion_group! { name=benches; config=Criterion::default().sample_size(10).warm_up_time(Duration::from_millis(100)).measurement_time(Duration::from_millis(200)); targets=benchmarks }
criterion_main!(benches);
```

:::

## Run and inspect

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p deriva-cpu
cargo bench -p deriva-cpu --bench cpu_execution -- --test
cargo bench -p deriva-cpu --bench cpu_execution
```

To reproduce the smoke-test transcript below, use `cargo bench --quiet -p deriva-cpu --bench cpu_execution -- --test`. Cargo's `--quiet` suppresses its log messages. Criterion still prints the individual case results. [Cargo bench display options](https://doc.rust-lang.org/cargo/commands/cargo-bench.html#display-options)

::: code-group

```text [Output of: cargo bench --quiet -p deriva-cpu --bench cpu_execution -- --test]
Testing map/cheap/sequential_reuse
Success
Testing map/cheap/rayon4_reuse
Success
Testing map/cheap/sequential_tensor
Success
Testing map/cheap/rayon4_tensor
Success
Testing map/tanh/sequential_reuse
Success
Testing map/tanh/rayon4_reuse
Success
Testing map/tanh/sequential_tensor
Success
Testing map/tanh/rayon4_tensor
Success

Testing sum/sequential
Success
Testing sum/rayon4
Success

Testing matmul96_end_to_end/Textbook
Success
Testing matmul96_end_to_end/Rows
Success
Testing matmul96_end_to_end/Blocked
Success
Testing matmul96_end_to_end/Packed
Success
Testing matmul96_end_to_end/ParallelRows
Success
Testing matmul96_end_to_end/ParallelPacked
Success

Testing pack96/reuse_capacity
Success
Testing pack96/allocate
Success

```

:::

`--test` executes each benchmark once without timing and checks its setup assertions. A normal run reports statistical timing ranges; these are measurements, never exact-output blocks. See the measured table below.

## Reference measurements {#reference-measurements}

Measured on 2026-11-30, Apple M3 with four performance cores and four efficiency cores, 16 GiB RAM, macOS 26.6.2, Rust 1.99.1 / LLVM 23.1.1, optimized Cargo bench profile, Rayon 1.12.0 and Criterion 0.7.0. Each parallel row uses an explicit four-worker pool. Three consecutive runs used a precompiled benchmark. Native-CPU flags, core pinning and power or thermal controls were absent. The OS could schedule workers on either kind of core. This is a plausible contributor to the high and low estimates, alongside other machine activity. The experiment does not record placement or establish two statistical modes. [Apple M3 specifications](https://www.apple.com/newsroom/2023/10/apple-unveils-m3-m3-pro-and-m3-max-the-most-advanced-chips-for-a-personal-computer/)

Each run used ten samples, a 100 ms warm-up and a 200 ms target measurement window per row. Criterion extended sampling where necessary. Values below are microseconds per invocation. The middle column lists the three point estimates. The final column gives their median and min–max spread. When you repeat the benchmark, save Criterion’s confidence intervals and outlier counts as well. The across-run spread is **not** a confidence interval and can understate within-run uncertainty. [Read Criterion’s output](/workshop/benchmarking#sampling)

| Workload / timing boundary | Run 1 / 2 / 3 (µs) | Median (min–max), µs |
| --- | --- | --- |
| `map/cheap/sequential_reuse` | 234.400 / 372.440 / 243.950 | 243.950 (234.400–372.440) |
| `map/cheap/rayon4_reuse` | 98.916 / 826.090 / 136.250 | 136.250 (98.916–826.090) |
| `map/cheap/sequential_tensor` | 274.350 / 454.420 / 422.680 | 422.680 (274.350–454.420) |
| `map/cheap/rayon4_tensor` | 189.220 / 296.680 / 238.600 | 238.600 (189.220–296.680) |
| `map/tanh/sequential_reuse` | 911.710 / 1010.200 / 1088.400 | 1010.200 (911.710–1088.400) |
| `map/tanh/rayon4_reuse` | 1251.100 / 537.310 / 597.770 | 597.770 (537.310–1251.100) |
| `map/tanh/sequential_tensor` | 1091.100 / 1204.400 / 1279.800 | 1204.400 (1091.100–1279.800) |
| `map/tanh/rayon4_tensor` | 1733.600 / 2599.800 / 2132.300 | 2132.300 (1733.600–2599.800) |
| `sum/sequential` | 90.179 / 108.610 / 86.607 | 90.179 (86.607–108.610) |
| `sum/rayon4` | 347.890 / 618.020 / 60.395 | 347.890 (60.395–618.020) |
| `matmul96_end_to_end/Textbook` | 4078.200 / 5351.300 / 4337.100 | 4337.100 (4078.200–5351.300) |
| `matmul96_end_to_end/Rows` | 601.600 / 1470.200 / 319.630 | 601.600 (319.630–1470.200) |
| `matmul96_end_to_end/Blocked` | 560.660 / 205.960 / 152.520 | 205.960 (152.520–560.660) |
| `matmul96_end_to_end/Packed` | 1369.200 / 98.122 / 98.475 | 98.475 (98.122–1369.200) |
| `matmul96_end_to_end/ParallelRows` | 379.470 / 109.810 / 79.238 | 109.810 (79.238–379.470) |
| `matmul96_end_to_end/ParallelPacked` | 1968.600 / 203.260 / 67.012 | 203.260 (67.012–1968.600) |
| `pack96/reuse_capacity` | 9.646 / 3.702 / 2.901 | 3.702 (2.901–9.646) |
| `pack96/allocate` | 17.114 / 4.053 / 3.181 | 4.053 (3.181–17.114) |

The intervals are noisy. For example, the first-run tanh Rayon reusable-buffer estimate has a 679.89–2282.7 µs interval; first-run ParallelPacked spans 1052.0–3778.5 µs. We retain this uncertainty and do not infer a universal algorithm winner from overlapping ranges. A longer follow-up with more samples, randomized case order and power/thermal observations would be needed before tuning dispatch thresholds.

The map input has 262144 f64 values (2 MiB), and the reusable output is another 2 MiB. Repeated runs warm these arrays; derived throughput describes this workload, **not measured DRAM bandwidth**. `cheap` computes x×2+1, while `tanh` applies the same f64::tanh in both schedules. `reuse` times writes into an existing output. `tensor` includes output allocation and Tensor construction. In the allocating Rayon path, workers finish filling a `Vec<f64>` before the caller converts it into `Arc<[f64]>`, which copies the elements into the shared allocation. That serial copy is a concrete [Amdahl term](/course/part-5/theory/06-parallelism-vs-concurrency#speedup) present in `tanh/rayon4_tensor` and absent from `tanh/rayon4_reuse`. It is too small to explain the gap on its own: copying 2 MiB takes tens of microseconds on this machine, while `tanh/rayon4_tensor` is about 1500 µs slower than `tanh/rayon4_reuse`, and the sequential schedule pays the same copy with only about 200 µs between its `tensor` and `reuse` rows. The allocation, initialization and scheduling costs were also timed, so these measurements cannot say which of them causes the rest; finding out would need a separate experiment. Inputs here are contiguous, so these rows do not estimate transposed-view materialization cost. The sum rows include the fixed-tree partial allocation and tensor handling in both schedules.

All six matrix methods multiply the same contiguous 96×96 matrices and include output allocation, packing where required, multiplication, result construction and the same pool submission wrapper. `ParallelPacked` exposes two independent row blocks at this size, one with 64 rows and one with 32. Its packing and multiplication work therefore cannot use four workers concurrently. [See the row-block loop](/course/part-5/implementation/04-optimized-matrix-multiplication). The conventional arithmetic count is 2mnk=1769472 operations; Criterion’s `Gelem/s` label for that group therefore means billions of **conventional arithmetic operations**, not output elements or measured machine instructions. `pack96` compares B-panel construction with reusable capacity against fresh Vec allocation; both write identical packed values. It is not a prepacked full-matmul benchmark.

The source checks workload equality before timing. Matrix assertions compare these finite outputs directly; the broader numerical suite checks bits for finite data and NaN classification separately. The teaching constants CHUNK=4096, map dispatch=65536, matmul dispatch=64³ and MC/KC/MR/NR are not claimed to be optimal or inferred from this single workload size. Save your own measurements in the journal before changing them.


## Experiments

Predict before running: repeat the complete benchmark three times; record each estimate, minimum/maximum across runs and the allocation boundary. Record the input, prediction, actual result and explanation in your journal.

## Common mistakes and debugging

Benchmarks run in the optimized bench profile. Input generation and pool creation stay outside the timed loop. Black-boxing only inputs is insufficient when the result can be discarded.

An observed lint failure was `error: missing documentation for a function` from `criterion_group!`. The scoped benchmark-binary lint allowance documents why generated entry points differ from the library API.

## Completion criteria

- [ ] Paste every complete file and run the commands.
- [ ] Explain each primitive in the tables and the rejected alternative.
- [ ] Predict and check a remainder, empty input and nonfinite case.
- [ ] State what the numerical contract guarantees and what was only measured.

## Next

Continue to [Parallelism Exercises](/course/part-5/practice/exercises).

Then run the [experiments](/course/part-5/practice/experiments) and complete the [checkpoint](/course/part-5/practice/checkpoint).

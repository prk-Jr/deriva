---
track: theory
lesson: Part V · Workshop
status: available
prerequisites:
  - text: Memory Bandwidth
    link: /course/part-5/theory/04-memory-bandwidth
  - text: Rayon
    link: /course/part-5/theory/10-rayon
companions:
  - text: Benchmarking CPU Execution
    link: /course/part-5/implementation/05-benchmarking-cpu-execution
---

# Benchmarking

<LessonMeta />

A benchmark is an experiment with a timing boundary. Before asking which implementation is faster, decide what work belongs inside that boundary and what conclusion the result can support. Correctness tests establish that the variants solve the same problem; timing does not replace them.

## Learning objectives

- Design a fair sequential/parallel comparison with explicit timing boundaries.
- Explain warm-up, sampling, confidence intervals and independent repeats.
- Interpret throughput and speedup without claiming a universal winner.
- Reproduce the Part V benchmark and distinguish preparation costs from kernel costs.

## 1. Write the question first {#question}

“Is Rayon faster?” is incomplete. A testable question names an operation, input size and layout, arithmetic, worker count and boundary. For example: “For this contiguous input and pure expensive mapping closure, how does a reusable-output map compare on one versus four pool workers?” This asks about a kernel with an already-created pool. A separate question asks what an allocating tensor caller pays.

| Comparison | Hold fixed | Include and disclose |
| --- | --- | --- |
| Reusable slice map | Input, mapping function, output length | Dispatch, scheduling and arithmetic; buffer allocation outside timing |
| Tensor map | Tensor shape/layout and function | Output allocation and any materialization inside the call |
| Fixed-tree sum | Values, chunk size and final combine | Partial buffers and fixed reduction policy |
| Six matrix methods | Input matrices and rank-two output contract | Complete calls, including output allocation and packing |
| Packing investigation | Same panel layout and dimensions | Fresh buffers versus retained capacity, clearly named separately |

A cheap multiply and a transcendental-heavy map are different workloads. A non-contiguous view and a contiguous input can also have different preparation costs. Keep them as separate named cases. Validate results outside timing, including shape, remainder, NaN and numerical-policy tests. Do not benchmark an incorrect shortcut and call its lower time an improvement.

## 2. Why Criterion? {#criterion}

Criterion is a Rust microbenchmark harness: it runs small selected computations repeatedly and analyzes elapsed measurements. Part V uses exact dev dependency `criterion = "=0.7.0"` with `default-features = false`. The dependency belongs in the CPU crate's development tools, not the runtime tensor interface. Disabling defaults avoids optional plotting and Criterion's own Rayon-backed statistics in this teaching setup; it does not remove Rayon's use by the kernels. The [0.7.0 crate API](https://docs.rs/criterion/0.7.0/criterion/) documents the harness types.

A single `Instant` interval is simpler and useful for an initial probe, but cannot by itself characterize variability. A custom repeated timer can be valid if it documents warm-up, iteration batching, repetitions and analysis. Criterion supplies a maintained implementation of those mechanics while leaving benchmark design our responsibility. It cannot detect that two functions do different work or that a background build distorted results.

`[[bench]]` in Cargo declares a benchmark target. `harness = false` lets Criterion provide its own entry point. `criterion_group!` groups benchmark functions; `criterion_main!` creates that entry point. A `BenchmarkGroup` names related cases, `BenchmarkId` identifies a case and input, and `Bencher::iter` repeatedly invokes its closure. `Duration::from_millis(n)` represents a time span of n milliseconds for warm-up and measurement settings; it is not itself a timer. `Throughput::Elements(n)` declares the logical work count used to turn time into elements per second. Inputs created outside `iter` are setup; work inside the closure is timed. A returned value's destructor can be included in the loop, so allocation and dropping should be described together where relevant. [The Criterion 0.7.0 timing-loop source](https://raw.githubusercontent.com/bheisler/criterion.rs/0.7.0/src/bencher.rs) documents the alternatives for setup and destruction.

The harness stores its cheap mapping closure and `f64::tanh` in one array using [function pointers](/course/theory/08-rust-building-blocks#rust-function-pointers). A common concrete type lets the cases share the setup loop. Separate generic calls could retain each closure type and allow specialization, with more setup code. Both schedules receive the same pointer-valued argument for the measured comparison.

`std::hint::black_box` returns its argument while discouraging the optimizer from assuming too much about its use. Apply it to inputs and observable outputs as appropriate so the benchmark retains intended work. It is a best-effort optimization hint, not a guarantee against every transformation, a timing primitive or a correctness mechanism. [Rust's black_box documentation](https://doc.rust-lang.org/std/hint/fn.black_box.html) states those limits.

## 3. Warm-up is preparation, not a best-case selection {#sampling}

A cold first call can include lazy pool initialization, page faults and allocation setup. **Warm-up** runs preliminary work before collecting the samples used for steady-state analysis. It helps define a steady-state question; it does not make thermal state, cache residency or operating-system noise perfectly controlled. If first-call latency matters, measure it separately and label it as such.

A **sample** may time a batch of many iterations so timer overhead is small relative to useful work. Sample count and iteration count are different. Thirty samples do not imply thirty total kernel calls. Longer measurement time or more samples can improve precision at a cost; neither fixes biased boundaries or a changing environment. Criterion's [0.7.0 analysis guide](https://raw.githubusercontent.com/bheisler/criterion.rs/0.7.0/book/src/analysis.md) distinguishes warm-up, measurement and analysis.

A **confidence interval** summarizes uncertainty in an estimated statistic under the sampling procedure. A 95% interval is not a range containing 95% of individual call times, nor a guarantee that 95% of future machines will agree. Repeated intervals constructed by the method are intended to cover the target quantity at the stated rate under its assumptions. Correlated noise, thermal drift or a systematic setup error can limit that interpretation.

Read Criterion 0.7.0’s output as follows:

| Field | How to read it |
| --- | --- |
| `time: [low est high]` | The middle value is the point estimate for this workload. The endpoints give the configured confidence interval. Criterion estimates uncertainty by resampling the measurements with replacement and recomputing the statistic. This procedure is called the **bootstrap**. |
| `change:` | A percentage change against the saved baseline for the same case. Negative time change means less time. Positive throughput change means more work per second. |
| `Performance has regressed.` | For time, Criterion found a statistically detectable change whose confidence interval indicates a slowdown beyond the configured noise threshold. The output can instead show improvement, a change within noise, or that no change was detected. Compare two different named cases yourself if those are the variants you want to compare. |
| `Found … outliers` | Criterion flags unusual observed samples relative to the spread of the middle half of the data. The counts distinguish low or high, mild or severe. They flag observations to investigate and are included in the analysis. |

By default, the harness saves samples, estimates and baseline data under `target/criterion`. A custom `CARGO_TARGET_DIR` changes that location to its `criterion` subdirectory, unless `CRITERION_HOME` overrides it. Keep the full log for a comparison you may revisit. [Criterion 0.7.0 analysis guide](https://raw.githubusercontent.com/bheisler/criterion.rs/0.7.0/book/src/analysis.md) · [Console report](https://raw.githubusercontent.com/bheisler/criterion.rs/0.7.0/src/report.rs) · [Report directory](https://github.com/bheisler/criterion.rs/blob/0.7.0/src/lib.rs)

## 4. Run the same experiment more than once {#protocol}

Use the [complete benchmark lesson](/course/part-5/implementation/05-benchmarking-cpu-execution) to create the harness in the learner's engine workspace. Follow its exact target command and recorded settings. Cargo's `bench` profile is optimized; an ordinary debug `cargo run` is not a fair substitute. The lesson's executed timing results are the measurement record; all toy numbers below are derived examples only.

1. Run the correctness suite first. Record toolchain, target, dependency versions and optimization flags.
2. Prepare input data and explicit pools outside the timed loop for reusable-pool experiments. Precompile the target before collecting controlled repeats.
3. Keep power configuration and foreground workload stable. Run one heavy benchmark process at a time; pause site builds and compilation. Record unavoidable background activity.
4. Use the same worker count, dimensions, inputs, warm-up and sampling settings across repeats. Save full output instead of copying only a favorable case.
5. Perform several separate process runs and report the spread of their estimates alongside within-run intervals. When feasible, alternate variant order to investigate drift.
6. Interpret variation before changing constants. If the apparent gain is smaller than run-to-run variation, collect more evidence or state the uncertainty.

A local pool's `install` call is part of the dispatch boundary if it appears inside the timed loop. Pool construction is a different startup cost. Multiple pools or a threaded native library can oversubscribe the CPU. Fix and disclose pool sizes; “default threads” is insufficient for a controlled worker-count comparison. See [pool configuration](/course/part-5/theory/10-rayon#pools).

Repeated access to the same buffers may make data cache-resident. That is a valid workload when labelled, but does not establish cold-memory performance or main-memory bandwidth. A cache-capacity experiment requires deliberate input sizes and a separate protocol; do not infer it from the inspector's animation.

## 5. Read ratios and units {#interpretation}

Let $T_s$ and $T_p$ be comparable sequential and parallel times. Their speedup ratio is $T_s/T_p$. For example, 12 milliseconds divided by 8 milliseconds gives 1.5. A ratio below one means the parallel variant took longer for that case.

**Relative speedup** compares against a stated baseline, often the same parallel implementation on one worker when studying scaling. **Absolute speedup** uses the best known sequential algorithm for the same problem as its baseline. The Part V table gives times for named implementations. Ratios between those rows are relative comparisons against the named baseline, not absolute claims about the fastest available sequential algorithm. The sequential and Rayon variants are separate code paths, so these comparisons also differ from running one implementation with different worker counts. [Foster, Developing Models](https://www.mcs.anl.gov/~itf/dbpp/text/node29.html)

Throughput for $N$ elements in $t$ seconds is $N/t$ elements per second. For a map, $16N/t$ *logical bytes/s* counts one `f64` read and one write per output; it does not measure actual DRAM traffic. For an $m\times k$ by $k\times n$ matrix product, the conventional approximate work count is $2mkn$ flops. If one chooses the exact mathematical dot-product count, a nonempty dot product has $k$ multiplies and $k-1$ additions. State which convention is used. Counting flops does not establish that all instructions are floating-point arithmetic.

Report the environment and shapes with every speed claim. A narrow conclusion is “in these repeated runs, method A's reported central estimate was lower than B's at this size.” That does not establish universal superiority, an optimal tile size or causation by caches or SIMD. Those explanations need additional evidence. The [memory-bandwidth lesson](/course/part-5/theory/04-memory-bandwidth#measurement) separates traffic models from measurements.

## 6. Keep an experiment journal {#journal}

Record date, processor/OS, memory, Rust/LLVM versions, build flags, exact command, revision or saved source snapshot, input generation, shape/layout, pool size, timing boundary, warm-up/sample settings and independent repeat results. State whether allocations, packing, buffer reuse, output destruction and `install` dispatch are timed. Record failed correctness checks too; omit their timings from speed claims.

For this milestone, actual controlled measurements are maintained in [Benchmarking CPU Execution](/course/part-5/implementation/05-benchmarking-cpu-execution). The [sequential/parallel experiments](/course/part-5/practice/experiments) ask you to reproduce and extend them. This workshop makes no substitute timing claims. Stop after recording Part V observations; GPU comparisons need a separately implemented and verified GPU backend.

## Common misconceptions

- **The lowest time is the truest result.** Selecting minima hides noise and changing conditions.
- **A confidence interval proves the implementation is correct.** It describes a timing estimate, not mathematical behavior.
- **Parallel is always faster above one fixed length.** Operation cost, layout, machine and environment change the crossover.
- **Kernel-only timing is end-to-end timing.** Allocation, packing and dispatch boundaries must be explicit.

## Knowledge check

**Conceptual.** Why repeat whole benchmark processes in addition to collecting samples inside one run?

**Mathematical.** A hypothetical fixed workload takes 20 ms sequentially and 25 ms in parallel. Compute speedup. Did parallel execution help?

**Programming.** Which costs change when creating a Rayon pool inside `iter` instead of once outside it?

**Investigation.** Compare cheap and expensive mapping closures with reusable output, then compare allocating tensor maps. Predict which boundaries may explain different ratios before running.

::: details Answers

Process repeats can expose drift and setup variation that a within-run interval misses. Speedup is 0.8, so the parallel variant was slower for that hypothetical case. Per-iteration pool creation adds worker startup and teardown rather than measuring only steady-state dispatch and computation. Expensive maps can amortize scheduling differently; allocating maps additionally include result storage and possible layout conversion. Those are hypotheses to test, not promised results.
:::

## Completion criteria

- [ ] I can define a benchmark's included and excluded costs.
- [ ] I can explain sample batching, confidence intervals and independent repeats.
- [ ] I can report speedup and throughput with declared units and assumptions.
- [ ] I can reproduce the implementation lesson and record variation without selecting favorable runs.

## Next

[Benchmarking CPU Execution](/course/part-5/implementation/05-benchmarking-cpu-execution) provides the complete harness and measured record. [Part V experiments](/course/part-5/practice/experiments) change one factor at a time.

New terms from this lesson: [benchmark](/glossary/a-c#benchmark), [warm-up](/glossary/s-z#warm-up), [sample](/glossary/s-z#sample), [confidence interval](/glossary/a-c#confidence-interval).

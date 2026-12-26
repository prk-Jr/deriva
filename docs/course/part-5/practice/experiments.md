---
title: Sequential vs Parallel Experiments
lesson: Part V · Experiments
status: available
prerequisites:
  - text: Benchmarking CPU Execution
    link: /course/part-5/implementation/05-benchmarking-cpu-execution
---

# Sequential vs Parallel Experiments

The question is not whether parallelism “wins” in general. Measure one workload and one timing boundary, then explain what the evidence supports. Read the [benchmarking workshop](/workshop/benchmarking).

## Experiment 1: arithmetic intensity and scheduling

**Question:** does applying tanh amortize four-worker scheduling better than a multiply/add on this input?

**Prediction:** write a predicted ordering for the cheap/tanh sequential and Rayon reusable-buffer rows. Explain the role of per-element work and the submission/join cost.

**Change:** first use the complete benchmark unchanged. In `crates/deriva-cpu/benches/cpu_execution.rs`, replace `let n = 262_144` with `let n = 4_096` and then with `let n = 1_048_576`, running the bench at each size. At 4096 the whole input fits in one `CHUNK`, so the Rayon reusable-buffer row has no element-level work to divide among workers. Its costs include entering the pool and setting up a parallel iterator for one chunk. At 1048576 the map has 256 chunks to distribute. Keep the function and input values identical in each pair and keep pool creation outside timing.

**Run:**

```bash
cargo bench -p deriva-cpu --bench cpu_execution
```

Repeat the command three times in an otherwise quiet session. The published [reference measurements](/course/part-5/implementation/05-benchmarking-cpu-execution#reference-measurements) include the unchanged workload and its spread. They do not determine a crossover threshold for all machines or functions.

**Journal:** record each estimate and min/median/max across runs, the pool size, input length, compiler/profile and whether allocation is timed. If uncertainty overlaps the apparent difference, say so.

## Experiment 2: packing is work

**Question:** can a faster packed multiplication kernel compensate for materializing and packing small matrices?

**Prediction:** rank the six 96×96 end-to-end rows before running. Predict how reusable-capacity B packing differs from fresh allocation.

**Change:** compare sizes 31, 96 and 257 by editing `let size = 96;` in `crates/deriva-cpu/benches/cpu_execution.rs`. Retain identical matrices and the increasing-inner-index reference. The group names `"matmul96_end_to_end"` and `"pack96"` are fixed text, so the rows still read 96 whatever the size. Rename them to keep the runs apart: `c.benchmark_group(format!("matmul{size}_end_to_end"))` and `c.benchmark_group(format!("pack{size}"))`.

A rectangular 5×257 by 257×9 case exposes padding and block remainders. To time it, add a group at the end of `benchmarks`, after the `pack` group's `group.finish();`:

```rust
// Rectangular: 5×257 times 257×9.
let (m, k, n) = (5, 257, 9);
let a = Tensor::arange(m * k)
    .map(|x| x / 1000.0)
    .reshape(&[m, k])
    .unwrap();
let b = Tensor::arange(k * n)
    .map(|x| x / 1000.0)
    .reshape(&[k, n])
    .unwrap();
let expected = matmul_with(Method::Textbook, &a, &b).unwrap();
let mut group = c.benchmark_group("matmul_5x257x9");
group.throughput(Throughput::Elements((2 * m * k * n) as u64));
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
```

`cargo bench -p deriva-cpu --bench cpu_execution -- --test` runs every benchmark once without timing it, which checks that the edited file builds and that every method's `assert_eq!` holds. Do not compare the rectangular case's throughput directly with a square workload as if the work were equal.

**Run:** repeat the same benchmark command three times per size. The `pack` rows (`pack96` at the original size) isolate B panel construction; the full packed matmul includes both A/B packing, allocation, dispatch and multiplication. No prepacked full-matmul performance claim is made.

**Reference result:** see the measured table linked above. There is no assumed winner; compute method ratios only within one equivalent workload and timing boundary.

**Journal:** separate useful output cells, conventional 2mnk arithmetic operations and padding overhead. List what the clock includes. Explain why a kernel-only number cannot predict an allocating public API’s latency.

## Experiment 3: fixed grouping, changed scheduling

**Question:** what remains stable when task completion order changes?

**Prediction:** distinguish the one-part-per-thread demonstration from fixed chunks.

**Change:** in `crates/deriva-cpu/examples/cpu_reductions.rs`, change **both** `for threads in [1, 2, 4, 8]` loops to `[1, 3, 7]`: the first sets the one-part-per-thread split, the second the pool sizes for the fixed-chunk sum. Run, then also move a value across a chunk boundary (`CHUNK` is 4096 elements). Make the vector mutable and swap its first element, `1.0`, with the first element of the second chunk:

```rust
let mut values: Vec<f64> = (1..=1_000_000).map(|i| 1.0 / f64::from(i)).collect();
values.swap(0, 4096);
```

Predict which lines change, and whether the fixed-chunk lines still agree with each other.

**Run:**

```bash
cargo run --quiet --example cpu_reductions
cargo test -p deriva-cpu --test reductions
```

**Reference result:** the captured [reduction example](/course/part-5/implementation/03-parallel-reductions) gives different one-part-per-thread decimal sums, while fixed-chunk sums agree for that input. With `[1, 3, 7]` the one-part-per-thread lines are `14.392726722864989`, `14.392726722865705` and `14.392726722865643`, and every fixed-chunk line is still `14.392726722865726`. After the swap the one-part-per-thread sums all change, and the fixed-chunk sum changes to `14.392726722865723`, the same for the sequential reference and every worker count: moving a value between chunks changes the grouping, while changing the worker count does not. Integration tests also use cancellation-sensitive finite data, nonfinite classification and signed-zero maximum ties. Agreement is scoped to the tested binary/platform; it is not a promise about all compilers or NaN payloads.

**Journal:** record input bits, chunk boundary, tree and output bits. Explain why changing CHUNK changes the algorithm while changing worker count only changes scheduling.

## Completion criteria

- [ ] Record predictions before collecting results.
- [ ] Save repeated measurements with spread and environment.
- [ ] Identify a result that surprised you and explain a possible mechanism without presenting it as proof.
- [ ] Propose one controlled follow-up experiment.

## Next

Complete the [Part V Checkpoint](/course/part-5/practice/checkpoint).

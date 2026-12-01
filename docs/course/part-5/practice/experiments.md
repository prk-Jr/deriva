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

**Change:** compare sizes 31, 96 and 257. Retain identical matrices and the increasing-inner-index reference. A rectangular 5×257 by 257×9 case exposes padding and block remainders; do not compare its throughput directly with a square workload as if the work were equal.

**Run:** repeat the same benchmark command three times per size. The `pack96` rows isolate B panel construction; the full packed matmul includes both A/B packing, allocation, dispatch and multiplication. No prepacked full-matmul performance claim is made.

**Reference result:** see the measured table linked above. There is no assumed winner; compute method ratios only within one equivalent workload and timing boundary.

**Journal:** separate useful output cells, conventional 2mnk arithmetic operations and padding overhead. List what the clock includes. Explain why a kernel-only number cannot predict an allocating public API’s latency.

## Experiment 3: fixed grouping, changed scheduling

**Question:** what remains stable when task completion order changes?

**Prediction:** distinguish the one-part-per-thread demonstration from fixed chunks. Change worker count to 1,3,7 and then shift one small value over a chunk boundary.

**Run:**

```bash
cargo run --quiet --example cpu_reductions
cargo test -p deriva-cpu --test reductions
```

**Reference result:** the captured [reduction example](/course/part-5/implementation/03-parallel-reductions) gives different one-part-per-thread decimal sums, while fixed-chunk sums agree for that input. Integration tests also use cancellation-sensitive finite data, nonfinite classification and signed-zero maximum ties. Agreement is scoped to the tested binary/platform; it is not a promise about all compilers or NaN payloads.

**Journal:** record input bits, chunk boundary, tree and output bits. Explain why changing CHUNK changes the algorithm while changing worker count only changes scheduling.

## Completion criteria

- [ ] Record predictions before collecting results.
- [ ] Save repeated measurements with spread and environment.
- [ ] Identify a result that surprised you and explain a possible mechanism without presenting it as proof.
- [ ] Propose one controlled follow-up experiment.

## Next

Complete the [Part V Checkpoint](/course/part-5/practice/checkpoint).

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

## 4. Programming: NaN and ties

Predict `larger(-0.0,0.0)`, `larger(0.0,-0.0)`, and `larger(1.0,NaN)`. Why is an unordered maximum reduction insufficient for our first-equal policy?

::: details Answer

The first keeps negative zero, the second positive zero, and the third is NaN. The comparison includes equality, so it retains the earlier argument. An unordered parallel tree can select a later equal maximum. Indexed chunk maxima followed by an ordered fold preserves the logical first tie. Tests compare NaN classification, not payload bits.

:::

## 5. Programming: packing

For a 5×2 A panel, MR=4, how many packed scalars are stored? For a 2×9 B panel, NR=8? Which padding can be safely discarded when inputs contain infinity?

::: details Answer

A stores ceil(5/4)×4×2=16 scalars and B stores ceil(9/8)×8×2=32. Only missing output rows and columns are padded. Invalid tile cells can receive infinity×zero and become NaN, so writeback discards them. The reduction depth stays two. Extra depth filled with zeros on both sides would add harmless zero products and waste multiply-adds. Stale or unpaired depth padding could add a NaN to a valid cell.

:::

## 6. Investigation: interpret an honest comparison

A reusable slice kernel beats an allocating tensor wrapper. Does that establish the scheduler is faster? What must the journal record?

::: details Answer

The timing boundaries differ. Compare scheduler variants with the same scalar operation, inputs and allocation policy before attributing a difference to scheduling. Record release profile, CPU/OS/toolchain, dependency versions, pool size, input shape/data, warmup/sample configuration, each repeated estimate and spread, correctness checks, and whether materialization/packing/allocation are inside timing. Warmed array throughput is not automatically DRAM bandwidth.

:::

## Completion criteria

- [ ] Explain each answer without reading it.
- [ ] Run the examples with one changed boundary each.
- [ ] Distinguish a mathematical contract from a measured property.

## Next

Run [Sequential vs Parallel Experiments](/course/part-5/practice/experiments).

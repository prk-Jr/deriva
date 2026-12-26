---
track: theory
lesson: Part V · Theory lesson 5
status: available
prerequisites:
  - text: Memory Bandwidth
    link: /course/part-5/theory/04-memory-bandwidth
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/01-sequential-tensor-operations
---

# SIMD

<LessonMeta />

Giving several workers one element each is one way to parallelize a map. A single core may also execute one instruction on several packed values. These mechanisms can coexist, but their units of work and costs are different.

## Learning objectives

- Distinguish SIMD lanes from CPU workers.
- Explain independent accumulators and remainder handling.
- State what compiler auto-vectorization does and does not guarantee.

## 1. One instruction, several values {#lanes}

**SIMD** expands to *single instruction, multiple data*. A vector instruction applies a specified operation to several lanes of values. A lane is one element position in that packed operation. This vector meaning concerns machine execution; it is not the same as Rust's growable `Vec<T>` or a mathematical vector's abstract dimension.

If a hypothetical instruction handles four `f64` lanes, adding two length-ten arrays takes two full four-lane groups plus two remaining elements. It does not follow that the loop is four times faster: loads, stores, dependencies, instruction choice and the tail all contribute. The four-lane width is an illustration, not a promise about the target CPU.

SIMD executes within a worker's instruction stream. Multithreading schedules multiple streams. A Rayon pool of four workers need not have a SIMD width of four; neither count determines the other.

## 2. Give the compiler legal independence {#auto-vectorization}

**Auto-vectorization** is a compiler transformation from suitable scalar operations to vector operations. An element-wise map over distinct outputs often exposes independent iterations. A running sum `total += x` has a dependency: each new total uses the previous one. Reassociating floating-point additions may change the result and is not a free algebraic rewrite.

LLVM documents loop and straight-line vectorization, legality checks and cost decisions in its [vectorizer guide](https://llvm.org/docs/Vectorizers.html). Source structure can make independence visible; it cannot guarantee an instruction sequence. Release compilation, target capabilities and the compiler's cost model all matter. Timing alone does not prove vectorization: inspecting generated assembly is a separate investigation. `#[inline]` is a hint about inlining, not a SIMD command.

## 3. Independent sums change arithmetic order {#accumulators}

The implementation's `sum_lanes` keeps eight scalar running totals. This is *source-level grouping*, not eight explicitly programmed SIMD registers. If the input is $x_0,x_1,\ldots$, accumulator $a_r$ receives positions $r,r+8,r+16,\ldots$ for $0\le r<8$. The accumulators are then combined, with the remainder handled explicitly. This can expose independent arithmetic to the compiler, but its sum is not the sequential pairwise reference used by tensor reductions.

For the toy grouping width 2 and values $[10^{16},-10^{16},1,1]$, left-to-right addition returns 2 in ordinary `f64` arithmetic. Two independent accumulators group $10^{16}+1$ and $-10^{16}+1$, which each round back to the large value; combining them returns 0. The demonstration concerns grouping, not a measured error bound or the exact eight-accumulator result for every input.

`chunks_exact(width)` yields only full groups. Its `remainder()` contains the tail, which must also be processed. Forgetting it can pass tests on lengths divisible by the width and fail every other length. The actual lesson tests lengths around group boundaries and puts NaNs in both body and tail.

## 4. Why no intrinsics yet? {#alternatives}

Explicit SIMD intrinsics name architecture-specific operations and may require feature detection, alignment and safety reasoning. Portable SIMD APIs and external vector libraries are other approaches, with their own stability and dependency constraints. This milestone uses safe scalar Rust that the compiler may optimize. It does not require `unsafe`, a SIMD crate, fast-math flags or architecture-specific dispatch.

This choice keeps correctness and order inspectable before machine specialization. It also limits the claim: a function named `sum_lanes` is an independent-accumulator experiment, not proof that SIMD instructions ran. We do not replace a fixed reduction tree with it merely because one benchmark is faster.

## 5. Inspect two kinds of lanes {#inspect}

The [execution inspector](/visual-lab/cpu-gpu-execution-inspector) shows CPU worker assignments and GPU grouping; it does not display CPU vector registers. With one CPU worker, imagine replacing each scalar group of four independent outputs by one hypothetical four-lane instruction. Then increase worker count. Explain why this adds a second dimension of parallel execution without changing the element-wise mathematical formula.

## Key ideas {#key-ideas}

- SIMD applies one instruction to several lanes of packed values within one worker's instruction stream. Multithreading schedules several streams; neither count determines the other.
- Auto-vectorization is a compiler transformation. Independent iterations make it possible, but source structure cannot guarantee it, and timing alone does not prove it happened.
- A running sum has a dependency on the previous total. Splitting it into independent accumulators changes the order of floating-point additions and can change the result.
- `sum_lanes` keeps eight scalar running totals; it is an independent-accumulator experiment, not proof that SIMD instructions ran.
- `chunks_exact` yields only full groups, so its `remainder()` tail must be processed too.
- This milestone uses safe scalar Rust that the compiler may optimize, with no intrinsics, `unsafe`, SIMD crate or fast-math flags.

## Common misconceptions

- SIMD width equals worker count. One is lanes per instruction; the other counts execution streams.
- Eight accumulators prove eight-lane vector code. Only generated code inspection can support that claim.
- Ignoring tails is harmless on large arrays. It loses real elements regardless of total size.

## Knowledge check

**Conceptual.** Can one worker use SIMD?

**Mathematical.** For 19 values and width 8, how many full groups and tail values exist?

**Programming.** Why call `remainder()` after `chunks_exact`?

**Investigation.** What evidence would distinguish auto-vectorization from a faster scalar loop?

::: details Answers

Yes, SIMD is within an instruction stream. There are 2 full groups and 3 tail values. The iterator deliberately excludes the tail. Inspect compiler output for the chosen target and build; a timing difference alone does not identify emitted instructions.
:::

## Completion criteria

- [ ] I can distinguish SIMD lanes from CPU workers.
- [ ] I can explain independent accumulators and remainder handling.
- [ ] I can state what compiler auto-vectorization does and does not guarantee.

## Next

[Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency) continues the theory. [The implementation companion](/course/part-5/implementation/01-sequential-tensor-operations) makes these contracts executable.

New terms from this lesson: [simd](/glossary/s-z#simd), [auto-vectorization](/glossary/a-c#auto-vectorization), [accumulator](/glossary/a-c#accumulator), [remainder](/glossary/n-r#remainder).

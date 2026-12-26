---
track: theory
lesson: Part V · Theory lesson 4
status: available
prerequisites:
  - text: Cache Hierarchy
    link: /course/part-5/theory/03-cache-hierarchy
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/05-benchmarking-cpu-execution
---

# Memory Bandwidth

<LessonMeta />

A wider road can move more cars per minute without shortening the journey of one car. Similarly, memory bandwidth and memory latency answer different questions. Numerical loops often need many bytes for each arithmetic operation, so extra workers can run out of shared data supply before they run out of arithmetic work.

## Learning objectives

- Compute logical traffic, throughput and arithmetic intensity.
- Distinguish latency from bandwidth.
- Use an explicit performance model without presenting it as a measurement.

## 1. Rate and delay {#bandwidth}

**Latency** is the delay before an individual request completes. **Bandwidth** is a rate of data transfer, usually bytes per second. **Throughput** counts completed work per time, such as elements per second. Overlapping requests can produce high aggregate bandwidth even when each has substantial latency.

Let $Q$ be transferred bytes, $t$ elapsed seconds and $B$ bytes per second. An observed rate is $Q/t$. If $B$ were a sustained upper bound for the relevant traffic path, a simple lower-bound model would be $t\ge Q/B$. The inequality reads "time is at least bytes divided by bandwidth." It ignores other costs and requires that $Q$ and $B$ refer to the same level of the memory system.

For a hypothetical 160 MB transfer at a sustained 20 GB/s using decimal units, $0.160/20=0.008$ seconds, or 8 milliseconds. These are stipulated quantities illustrating units, not this machine's bandwidth or the map kernel's measured time. Cache-resident traffic and main-memory traffic must not be mixed in one calculation.

## 2. Work per byte {#intensity}

**Arithmetic intensity** is arithmetic work divided by data movement. Let $F$ be floating-point operation count (flops); $I=F/Q$ is flops per byte. One multiply and one add count as two mathematical flops even if a processor can implement them with one fused instruction.

A map $y_i=2x_i$ on $N$ `f64` values has $F=N$ and simple logical input/output traffic $Q=16N$, giving $I=1/16$ flop per byte. An element-wise addition reads two inputs and writes one output: $F=N$, $Q=24N$, so $I=1/24$. These logical counts exclude cache-line effects, write allocation and allocation bookkeeping. They are useful lower-level workload descriptions, not measured DRAM counts.

A square matrix product of width $n$ does approximately $2n^3$ flops. If every input is read once and the output written once, its logical value traffic is $24n^2$ bytes, giving $I\approx n/12$. That optimistic reuse assumption requires a suitable execution strategy; a naive loop can transfer much more. This is why matrix multiplication and a cheap map need different optimization reasoning.

## 3. Competing ceilings {#model}

Let $P$ be available arithmetic throughput in flops per second and $B$ the relevant sustained bandwidth. A simple ceiling model for achieved flop rate $R$ is

$$R\le \min(P,BI).$$

$BI$ converts bytes per second into flops per second. A **bandwidth-bound** case is limited mainly by data supply; a **compute-bound** case mainly by arithmetic execution. This is a conditional model: dependencies, dispatch, synchronization, layout conversion and small workloads can leave both resources underused. Do not diagnose a bottleneck solely by seeing a low intensity estimate.

Adding threads may improve overlap or use more arithmetic resources, then stop helping when a shared memory path saturates. A more expensive mapping closure can have a different crossover point from multiplication alone. Non-contiguous tensor materialization adds traffic before the arithmetic, changing the end-to-end result.

## 4. What to measure {#measurement}

[Benchmarking](/workshop/benchmarking) separates a reusable output-slice map from an allocating tensor map. The former asks about kernel execution; the latter includes the cost a tensor caller pays. Comparing one of each and naming the ratio "parallel speedup" confounds execution strategy with allocation.

If a benchmark processes $N$ elements in $t$ seconds, report $N/t$ elements/s. Reporting $16N/t$ as *logical* bytes/s for a map is acceptable when the accounting is declared; it is not proof of actual memory bus bandwidth. Keep input sizes, arithmetic, validation, layout and timing boundaries equivalent before comparing.

## 5. Use the visual lab as a question generator {#inspect}

In the [inspector](/visual-lab/cpu-gpu-execution-inspector), increase CPU workers while holding element count constant. The picture still shows assignments, not a shared bandwidth ceiling. Predict when a cheap map might stop improving, then test that question with repeated release benchmarks. An animation with more active lanes cannot establish a speedup.

## Key ideas {#key-ideas}

- Latency is the delay before one request completes; bandwidth is a rate of data transfer; throughput counts completed work per time.
- If $B$ is a sustained bandwidth for the relevant traffic path, moving $Q$ bytes takes at least $Q/B$ seconds. $Q$ and $B$ must refer to the same level of the memory system.
- Arithmetic intensity $I=F/Q$ is flops per byte. A map $y_i=2x_i$ has $I=1/16$, while a square matrix product has $I\approx n/12$ under the optimistic assumption that every input is read once and the output written once.
- The ceiling model $R\le \min(P,BI)$ separates bandwidth-bound from compute-bound cases. It is a conditional model, not a diagnosis.
- Adding threads can stop helping once a shared memory path saturates.
- Benchmarks must keep sizes, arithmetic, layout and timing boundaries equivalent. Logical bytes per second is a declared accounting, not measured memory bus bandwidth.

## Common misconceptions

- Bandwidth and latency are interchangeable. One is a rate; one is a delay.
- Logical bytes per second measures DRAM traffic. Caching and store policies change actual transfers.
- All cores get an independent memory bus. Threads often contend for shared resources.

## Knowledge check

**Conceptual.** Why may an expensive map scale differently from a cheap map?

**Mathematical.** Count logical bytes for adding 100 `f64` pairs into outputs.

**Programming.** Why benchmark the same input layout in both variants?

**Investigation.** Would increasing workers in the visual lab reveal bandwidth saturation?

::: details Answers

More arithmetic per element can change the dominant cost and amortize scheduling. Addition uses 2400 logical bytes. A view conversion adds work that can dominate and bias a comparison. The lab does not model bandwidth; use real controlled measurements and keep the distinction explicit.
:::

## Completion criteria

- [ ] I can compute logical traffic, throughput and arithmetic intensity.
- [ ] I can distinguish latency from bandwidth.
- [ ] I can use an explicit performance model without presenting it as a measurement.

## Next

[SIMD](/course/part-5/theory/05-simd) continues the theory. [The implementation companion](/course/part-5/implementation/05-benchmarking-cpu-execution) makes these contracts executable.

New terms from this lesson: [memory bandwidth](/glossary/g-m#memory-bandwidth), [latency](/glossary/g-m#latency), [throughput](/glossary/s-z#throughput), [arithmetic intensity](/glossary/a-c#arithmetic-intensity), [bandwidth-bound](/glossary/a-c#bandwidth-bound), [compute-bound](/glossary/a-c#compute-bound).

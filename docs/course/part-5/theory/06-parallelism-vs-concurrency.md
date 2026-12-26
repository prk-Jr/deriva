---
track: theory
lesson: Part V · Theory lesson 6
status: available
prerequisites:
  - text: SIMD
    link: /course/part-5/theory/05-simd
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/02-parallel-tensor-operations
---

# Parallelism vs Concurrency

<LessonMeta />

An editor can keep a document responsive while a download waits for the network. That is a different problem from dividing a million independent multiplications among cores. Both involve multiple activities, but only the second directly asks for simultaneous numerical execution.

## Learning objectives

- Distinguish simultaneous work from overlapping progress.
- Apply a simple parallel speedup model.
- Explain why asynchronous I/O is not this milestone’s execution mechanism.

## 1. Progress versus simultaneous execution {#distinction}

**Concurrency** organizes multiple activities whose progress can overlap. **Parallelism** executes multiple pieces of work at the same time. A single core can interleave two threads concurrently without running their arithmetic simultaneously. A multicore machine can run two independent numerical tasks in parallel. A program may be both concurrent and parallel.

**Task parallelism** runs different tasks, such as loading the next batch while evaluating the current one. **Data parallelism** applies the same operation to different data partitions. Our CPU milestone primarily uses data parallelism. It does not add a concurrent training input pipeline or parallelize the mutable autograd graph.

An `async` function describes suspendable computation. Awaiting I/O can free an executor to work on another task, but writing `async` around a CPU loop does not divide that loop among cores. A pool of CPU workers and a nonblocking I/O executor solve different scheduling problems. Mixing blocking numerical work into an I/O executor can delay unrelated tasks unless explicitly managed.

## 2. A serial fraction limits the ideal gain {#speedup}

Let $T_1$ be one-worker execution time and $T_P$ the time with $P$ workers. **Speedup** is $S_P=T_1/T_P$. A speedup below 1 means the tested parallel variant took longer. **Parallel efficiency** is $E_P=S_P/P$: the speedup per worker relative to an ideal linear gain.

Suppose fraction $s$ of the one-worker time must remain serial and the rest divides perfectly. Ignoring overhead,

$$\frac{T_P}{T_1}=s+\frac{1-s}{P},\qquad S_P=\frac{1}{s+(1-s)/P}.$$

This fixed-workload serial-fraction model is **Amdahl’s law**, after [Gene Amdahl’s 1967 paper](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf). If $s=0.2$ and $P=4$, normalized time is $0.2+0.8/4=0.4$, giving speedup 2.5 and efficiency 0.625. Even infinitely many ideal workers leave normalized time 0.2 and speedup at most 5 under these assumptions.

The example is derived, not measured. Real overhead adds time; caching and changing memory behavior can also invalidate the assumption of perfectly divided constant-cost work. Do not use the formula to predict a processor's exact crossover size.

## 3. Find the serial phases {#phases}

A tensor map can validate inputs, materialize a view, allocate output, schedule parallel arithmetic and construct a result. Only some phases are divided among workers. A packed matrix product also prepares panels and combines work across depth blocks. A reduction computes private partials before combining them. These are concrete sources of serial work and overhead.

A barrier waits until a group reaches a phase boundary; a join waits for a particular worker or scoped workers to finish. Waiting may be necessary for correctness even if it reduces parallel efficiency. Removing synchronization without checking dependencies changes the program, not just its performance.

## 4. Predict, inspect, then measure {#inspect}

Use CPU element-wise mode in the [inspector](/visual-lab/cpu-gpu-execution-inspector). More workers expose more independent assignments; the model does not include allocation, startup or waiting on the operating system. Switch to reduction: the need for a combine stage remains even after workers finish their private groups. Record these as hypotheses for the [benchmark workshop](/workshop/benchmarking).

**Strong scaling** keeps the total workload fixed while varying the worker count. The Part V comparisons keep the input and operation fixed for each case. **Weak scaling** grows the workload to keep roughly the same work per worker, and asks whether elapsed time stays roughly constant. For example, compare a one-worker map of one million elements with a four-worker map of four million.

[Gustafson’s 1988 scaled-speedup argument](https://jeewhanchoi.github.io/uocis531f23/Gustafson.pdf) asks what would happen if one worker had to perform the larger workload completed in a fixed parallel time. If the serial fraction of that parallel time is $s_P$, the ideal one-worker time in units of that time is $s_P+P(1-s_P)$. With four workers and $s_P=0.2$, the scaled speedup is $3.4$. The fraction is taken from the parallel run on the scaled problem. It differs from $s$ in Amdahl’s fixed-workload formula, which is measured against one-worker time. Neither model accounts for scheduling or memory overhead by itself.

## Key ideas {#key-ideas}

- Concurrency organizes activities whose progress can overlap; parallelism executes work at the same time. The CPU milestone uses data parallelism: the same operation on different partitions.
- `async` describes suspendable computation for waiting on I/O. It does not divide a CPU loop among cores.
- Speedup is $S_P=T_1/T_P$ and parallel efficiency is $E_P=S_P/P$.
- Amdahl's law: with serial fraction $s$ and the rest divided perfectly, ignoring overhead, $S_P=\frac{1}{s+(1-s)/P}$. The serial part limits the gain: with $s=0.2$, even infinitely many ideal workers give speedup at most 5.
- Only some phases of a tensor operation are divided among workers; validation, materialization, allocation, scheduling and combine stages are sources of serial work and overhead. Joins and barriers may be needed for correctness even when they reduce efficiency.
- Strong scaling fixes the total workload; weak scaling grows it with the worker count. Gustafson's scaled speedup takes its serial fraction from the parallel run on the scaled problem.

## Common misconceptions

- Concurrent work must run at the same instant. Interleaving is sufficient for concurrency.
- async automatically uses more cores. It provides suspension, not a parallel arithmetic decomposition.
- Perfectly independent arithmetic implies perfect end-to-end speedup. Serial phases and overhead still contribute.

## Knowledge check

**Conceptual.** Describe concurrency on one core.

**Mathematical.** With serial fraction 0.5 and two ideal workers, what is speedup?

**Programming.** Why is a CPU thread pool a better match than an async I/O executor here?

**Investigation.** List map phases omitted from the inspector.

::: details Answers

One core alternates progress between activities. Normalized time is 0.75, giving speedup 4/3. These kernels need simultaneous compute resources rather than waiting on I/O. Validation, materialization, allocation, scheduling and result construction are omitted from the animation; measure their inclusion explicitly.
:::

## Completion criteria

- [ ] I can distinguish simultaneous work from overlapping progress.
- [ ] I can apply a simple parallel speedup model.
- [ ] I can explain why asynchronous I/O is not this milestone’s execution mechanism.

## Next

[Data Parallelism](/course/part-5/theory/07-data-parallelism) continues the theory. [The implementation companion](/course/part-5/implementation/02-parallel-tensor-operations) makes these contracts executable.

New terms from this lesson: [concurrency](/glossary/a-c#concurrency), [parallelism](/glossary/n-r#parallelism), [task parallelism](/glossary/s-z#task-parallelism), [speedup](/glossary/s-z#speedup), [parallel efficiency](/glossary/n-r#parallel-efficiency), [Amdahl’s law](/glossary/a-c#amdahls-law), [Gustafson’s law](/glossary/g-m#gustafsons-law), [strong scaling](/glossary/s-z#strong-scaling), [weak scaling](/glossary/s-z#weak-scaling).

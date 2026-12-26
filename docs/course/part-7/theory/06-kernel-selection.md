---
track: theory
lesson: Part VII · Theory lesson 6
status: available
prerequisites:
  - text: Memory Planning
    link: /course/part-7/theory/05-memory-planning
companions:
  - text: Execution Backend Abstraction
    link: /course/part-7/implementation/01-execution-backend-abstraction
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
---

# Kernel Selection

<LessonMeta />

A backend chooses a representation and execution environment. A **kernel selection** chooses the concrete arithmetic routine for a supported operation. Part V implemented six matrix multiplication methods. Part VII makes the choice explicit so that experiments can change the method while holding the algorithm and data fixed.

## Learning objectives

- Compare reference and Part V choices for matrix multiplication.
- Trace a saved kernel choice across autograd's three products.
- Design a paired training comparison and explain its limitations.

## 1. Selection within the CPU backend {#cpu-selection}

The CPU reference is Part III's `Tensor::matmul`. A second choice wraps a Part V method. Part V provides textbook, row-oriented, blocked, packed, parallel-row and parallel-packed schedules. They apply the same rank-two product contract and visit the same inner-index order for each finite output in the teaching implementation. Partitioning by rows allows multiple workers without introducing a second reduction tree for an output entry. Packing rearranges how inputs are read, with extra setup and copying. [Part V matrix multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication)

An explicit enum choice makes a run reproducible and lets a test exercise each method. A size heuristic can choose a default without involving the user, but it can hide whether a kernel changed across runs. Selecting a GPU path for CPU training would change representation and precision along with the kernel, invalidating this controlled comparison.

## 2. Expose selection and operation errors {#kernel-errors}

Each route has a supported domain. A legitimate matrix product still requires both inputs to have rank two and matching inner dimensions. Backend errors can also report an unsupported representation, shape or resource limit. A runner that silently substitutes another kernel could hide the selection under test. The interface exposes an error to help the caller distinguish arithmetic preconditions from device and capability failures.

A Rust `match` over the variants can return a single function pointer with the same signature. A noncapturing closure can be coerced to a function pointer. A function pointer stores code selection and carries no captured runtime state. This makes it small enough to keep alongside a graph node and avoids adding a type parameter to each `Var` in the earlier lessons. The earlier CPU reference remains the default outside the wrapper. [Scoped selection in Rust](./01-execution-engines#kernel-scope)

## 3. Verify the training kernel in all three positions {#training-kernel}

The forward product uses two saved operand values for autograd. Backward forms its two products in the orientations derived in [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation). The wrapper selects only that CPU function. The node captures it once, and backward uses the captured function to recompute neither the forward result nor the execution policy. One output gradient is multiplied by the transposed right operand. The other product applies the transposed left operand to that same upstream gradient.

A useful integration test compares recorded losses and final parameter bits from a fixed seed and dataset under each CPU method on the same tested stack. Functional equality does not prove a method was called. An instrumented kernel can count or inspect the forward call and both backward calls. A central finite difference independently checks a selected gradient. Feed NaN through each operand in separate tests and check the affected gradient. In $dA=GB^\mathsf{T}$ a NaN in $B$ can appear in $dA$. In $dB=A^\mathsf{T}G$ a NaN in $A$ can appear in $dB$. The other operand's gradient need not contain NaN if its rule does not read the injected value.

## 4. Compare training time with a controlled boundary {#training-performance}

Let $T_\mathrm{seq}$ be elapsed time for one reference training run and $T_\mathrm{par}$ elapsed time for the same workload with the selected parallel kernel. The ratio $T_\mathrm{seq}/T_\mathrm{par}$ compares times only under the measured conditions. Define whether the interval covers model construction, warmup, shuffling, optimization, validation or any readback before measuring. Run the same data, initial parameters, optimizer settings and number of updates. Repeat to see spread, and avoid competing measurements when possible.

Use `std::time::Instant` to delimit host elapsed time. This CPU experiment measures whole training calls. It includes operations whose kernels did not change. Small products or expensive normalization and packing can dominate a mixed workload. Worker startup, input size, shape and scheduling can affect observed improvements. Record measurements separately from deterministic stdout. This testing policy does not guarantee bitwise agreement across architectures, compilers or future kernels. [Part V benchmarking workshop](/workshop/benchmarking)

## Key ideas {#key-ideas}

- A backend chooses a representation and execution environment; kernel selection chooses the arithmetic routine within it. The CPU choices are Part III's `Tensor::matmul` and the six Part V methods.
- An explicit enum choice makes runs reproducible and testable, while a size heuristic can hide a kernel change. A GPU path would change representation and precision too.
- Unsupported cases return errors instead of silently substituting another kernel.
- A `match` returns one function pointer, which the matmul node keeps so the forward product and both backward products, $dA=GB^\mathsf{T}$ and $dB=A^\mathsf{T}G$, use the same kernel.
- Equal outputs do not prove a method was called: instrumented kernels check dispatch, while losses, parameter bits, finite differences and NaN injection check correctness.
- The ratio $T_\mathrm{seq}/T_\mathrm{par}$ holds only for the measured conditions; define the timing boundary and keep data, parameters and settings the same.

## Common misconceptions

- The same printed loss proves the same backend was selected.
- Only the forward matmul needs checking when dispatching a training operation.
- One elapsed interval predicts performance for other datasets and worker counts.

## Knowledge check

**Conceptual.** Why is the reference backend necessary when evaluating a new kernel?

**Mathematical.** A measured reference interval is 80 ms and the paired parallel interval is 100 ms. What ratio does that give and what does it say about those runs?

**Programming.** Why store a function pointer on the graph operation instead of looking up the current setting in backward?

**Investigation.** Plan how to check both dispatch and numerical equivalence for two CPU methods.

::: details Answers

The reference fixes the intended semantics and supplies an independent comparison. The ratio is $80/100=0.8$. The reference took less time for that pair. The stored pointer preserves the choice even if backward happens outside the original scope. Count which calls reach an instrumented kernel, compare predictions or parameter bits over a controlled run, and separately check gradients with finite differences.
:::

## Completion criteria

- [ ] I can distinguish backend from kernel selection.
- [ ] I can design tests for both dispatch and correctness.
- [ ] I can describe the timing boundary and its limits.

## Next

[Mixed Precision](./07-mixed-precision) continues the course.

New terms from this lesson: [Kernel selection](/glossary/g-m#kernel-selection), [Dispatch instrumentation](/glossary/d-f#dispatch-instrumentation), [Speedup](/glossary/s-z#speedup).

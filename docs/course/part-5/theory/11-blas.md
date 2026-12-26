---
track: theory
lesson: Part V · Theory lesson 11
status: available
prerequisites:
  - text: Rayon
    link: /course/part-5/theory/10-rayon
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/04-optimized-matrix-multiplication
---

# BLAS

<LessonMeta />

Matrix multiplication dominates many dense layers because it reuses inputs to produce many outputs. BLAS provides a standard vocabulary for such operations; understanding that vocabulary helps us compare our inspectable Rust loops with established libraries without assuming that a library call is magic.

## Learning objectives

- Explain BLAS levels and GEMM arguments.
- Derive packing, padding and output-row ownership.
- State the safe Rust matrix experiment’s numerical and performance limits.

## 1. A family of interfaces {#blas-levels}

**BLAS** means Basic Linear Algebra Subprograms. Level 1 covers vector operations, Level 2 matrix-vector operations and Level 3 matrix-matrix operations. These levels describe operation families rather than quality grades. A reference implementation explains the interface; tuned implementations can use packing, specialized kernels and threading. [Netlib's BLAS overview](https://netlib.org/blas/) gives the three families.

**GEMM** means general matrix-matrix multiplication. The `dgemm` prefix `d` denotes double precision in this interface. Its more general contract is

$$C\leftarrow\alpha\,\operatorname{op}(A)\operatorname{op}(B)+\beta C.$$

The arrow means replace the destination; $\alpha$ and $\beta$ (alpha and beta) scale the new product and previous output. Here `op` selects either a matrix or its transpose, rather than an arbitrary operation. With $A$ shape $m\times k$, $B$ shape $k\times n$ and $C$ shape $m\times n$, ordinary product corresponds to no transpose, $\alpha=1$, $\beta=0$. Leading dimensions describe physical storage spacing and must not be confused with logical row and column counts. [Netlib's DGEMM specification](https://netlib.org/blas/dgemm.f) defines these arguments.

Part V implements ordinary rank-two products, not the full GEMM interface. It links no BLAS library. This avoids native linking, library thread configuration, foreign-function safety and a machine-specific vendor choice while we learn the mechanisms. Those costs may be worthwhile in production, but would hide this milestone's arithmetic and ownership reasoning.

## 2. Change locality while preserving a dot product {#blocking}

For each output position, $C_{ij}=\sum_{p=0}^{k-1}A_{ip}B_{pj}$. The indices $i,j,p$ select output row, output column and shared depth. The textbook loop uses $i,j,p$. A row-oriented $i,p,j$ loop reuses one A value while traversing consecutive B and C values. Both can add to each particular output in increasing $p$ order, starting from positive zero.

Blocking selects subranges of depth and columns or rows, completing those before advancing. For example, a depth block of 256 and 64 columns contains at most 128 KiB of B payload. This is a derived storage bound for those constants, not evidence of a cache's capacity or guaranteed residency. The implementation deliberately exposes tunable constants instead of asserting an optimal choice.

## 3. Pack panels for a small kernel {#packing}

**Packing** copies a matrix panel into a predictable contiguous order. A **microkernel** updates a small output tile while reusing a column of A values and a row of B values. Our teaching tile has `MR = 4` rows and `NR = 8` columns. At each depth position it computes 32 products and 32 additions, updating 32 independent accumulators. These tile dimensions are algorithm constants, not a declaration of physical SIMD register width.

For one depth value, a packed A strip stores the four row values together; a packed B strip stores eight column values together. Repeating these groups in increasing depth order supplies the kernel without jumping through the original matrix strides. A depth-two A strip with two real rows, values `[[1,2],[3,4]]`, becomes `[1,3,0,0,2,4,0,0]` under the four-row format. Missing rows are padding.

**Padding** fills unused slots of a partial tile with zero so the same kernel handles full-sized local arrays. Only valid output rows and columns are copied back. For a 5 by 9 output, four-by-eight tiles need two row strips and two column strips; the final strips have only one real row or column. Do not silently drop remainders, write padded outputs into the real tensor or assume dimensions divide tile widths.

Padding also deserves nonfinite tests. A padded multiplication `0 * infinity` can become NaN in an unused slot. Correct packing and writeback keep such unused slots separate from valid accumulators; zero padding is not a universal mathematical neutralizer of every floating-point operation. Validate buffer extents and checked padded sizes, even when public tensor shapes were valid.

## 4. Keep depth order and parallelize output ownership {#numerical-contract}

The six methods—textbook, rows, blocked, packed, parallel rows and parallel packed—are different execution strategies for the same rank-two contract. Output rows or row blocks belong to independent tasks. Depth blocks proceed in increasing order, preserving the sequence of additions for each real output. Splitting depth into independently reduced partial products would change that sequence and is outside this comparison.

For pure scalar arithmetic in the tested build and platform, preserving operands and order supports finite bit-level regression comparisons. It is not a cross-compiler, cross-machine or future fused-instruction guarantee. NaN results are checked by classification, without promising payload identity; signed-zero behavior is checked where specified. Explicit fused multiply-add would round differently from separate multiplication and addition and requires a deliberate new contract.

Empty output shapes and zero inner dimension are legitimate cases: an empty inner sum produces zero in each output slot. Rank mismatch, inner-size mismatch and allocation-size overflow must be errors before invalid slicing. Transposed inputs must be read in logical order, materializing contiguous data if needed.

## 5. Pay for packing honestly {#costs}

Packing adds work before reuse can save it. Benchmark total matrix calls, including allocation and packing, for the caller's cost. Separately measure packing into reused capacity versus fresh buffers when investigating preparation costs. A kernel-only result cannot establish end-to-end superiority. A threaded BLAS combined with Rayon would also need an oversubscription policy; no such stack is introduced here.

In the [inspector](/visual-lab/cpu-gpu-execution-inspector), use CPU independent outputs as a schematic for row ownership, then draw four-by-eight output tiles on paper. The instrument has no matrix-packing or cache simulation. The [matrix implementation](../implementation/04-optimized-matrix-multiplication) supplies actual layouts, tests and complete files; the [benchmark workshop](/workshop/benchmarking) explains how to compare them.

## Key ideas {#key-ideas}

- BLAS is a standard interface family: Level 1 for vectors, Level 2 for matrix-vector and Level 3 for matrix-matrix operations. GEMM computes $C\leftarrow\alpha\,\operatorname{op}(A)\operatorname{op}(B)+\beta C$.
- Part V implements ordinary rank-two products in safe Rust and links no BLAS library, so the arithmetic and ownership stay inspectable.
- Loop reordering and blocking change locality while each output $C_{ij}$ still receives its products in increasing $p$ order.
- Packing copies panels into contiguous order for a microkernel that updates a 4 by 8 output tile. Zero padding fills partial tiles, and only valid outputs are written back.
- Output rows belong to independent tasks and depth blocks proceed in increasing order, so all six methods share one numerical contract.
- Packing adds work before reuse can save it: benchmark complete calls, including allocation and packing, for the caller's cost.

## Common misconceptions

- BLAS is one particular binary library. It is an interface family with multiple implementations.
- Packing is free because it improves locality. It allocates or reuses buffers and copies data.
- Padding with zero makes all nonfinite arithmetic harmless. Unused invalid slots must stay isolated.

## Knowledge check

**Conceptual.** Why teach BLAS without linking it?

**Mathematical.** How many four-by-eight tiles cover a 5 by 9 output, and how many outputs are real?

**Programming.** Why parallelize rows instead of independent depth partials?

**Investigation.** Compare matrix timings including packing with a separately labelled packing benchmark. What may each conclusion establish?

::: details Answers

The vocabulary and mechanisms are useful before native integration; safe Rust keeps them inspectable. Four tiles cover 45 real outputs, with unused slots excluded from writeback. Row ownership avoids shared writes and preserves depth addition order. End-to-end timings describe complete calls; packing-only timings isolate preparation and do not prove overall speedup.
:::

## Completion criteria

- [ ] I can explain BLAS levels and GEMM arguments.
- [ ] I can derive packing, padding and output-row ownership.
- [ ] I can state the safe Rust matrix experiment’s numerical and performance limits.

## Next

Continue to [Sequential Tensor Operations](/course/part-5/implementation/01-sequential-tensor-operations).

[Optimized Matrix Multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication) makes the BLAS contracts executable. [The benchmarking workshop](/workshop/benchmarking) turns performance questions into controlled experiments.

New terms from this lesson: [blas](/glossary/a-c#blas), [gemm](/glossary/g-m#gemm), [packing](/glossary/n-r#packing), [panel](/glossary/n-r#panel), [microkernel](/glossary/g-m#microkernel), [padding](/glossary/n-r#padding), [leading dimension](/glossary/g-m#leading-dimension).

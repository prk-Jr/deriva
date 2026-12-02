---
track: theory
lesson: Part VI · Theory lesson 8
status: available
prerequisites:
  - text: Parallel Reductions
    link: /course/part-6/theory/07-parallel-reductions
companions:
  - text: Matrix Multiplication Kernel
    link: /course/part-6/implementation/05-matrix-multiplication-kernel
---

# GPU Matrix Multiplication

<LessonMeta />

Each output of a matrix product is a dot product. A GPU can assign those outputs to separate invocations. A workgroup then has a chance to reuse values needed by more than one of its dot products.

## Learning objectives

- Translate matrix coordinates into compact buffer indices.
- Trace an eight-by-eight workgroup tile, including incomplete tiles.
- Distinguish a correctness improvement from a measured performance result.

## 1. From dot product to indices {#matrix-indices}

Let $A$ have $m$ rows and $k$ columns. Let $B$ have $k$ rows and $n$ columns. Their product $C$ has $m$ rows and $n$ columns. For row $r$ and column $c$, accumulate $A_{r,d} B_{d,c}$ over shared dimension coordinates $d=0$ through $k-1$. The three row-major indices are $rk+d$, $dn+c$ and $rn+c$. In the shader, global y names the row and global x the column.

An untiled kernel assigns one output per invocation and reads both source values from their storage buffers for every depth step. The reasoning is simple. Invocations in the same output row reread the same left values, and invocations in the same output column reread the same right values. This reuse is the motivation for a shared tile. The relation to dense layers is the same as in [Part III matrix multiplication](/course/part-3/theory/08-matrix-multiplication) and [Part V BLAS](/course/part-5/theory/11-blas).

## 2. Cooperative tiling {#tile}

A **tile** is a rectangular subregion processed as a unit. One eight-by-eight workgroup owns one eight-by-eight output tile. For each chunk of eight depth positions, each invocation loads one left value and one right value into the workgroup arrays. WGSL represents each as `array<array<f32, 8>, 8>`, eight rows of eight values indexed as `[row][column]`. If $i$ and $j$ are the local row and column and $d_0$ is the starting depth of the chunk, its two loads are $A_{r,d_0+j}$ and $B_{d_0+i,c}$. With the two tiles ready, invocation $(i,j)$ reads its left tile row and right tile column. It adds the eight products to a private accumulator.

| Phase | Purpose |
| --- | --- |
| Populate scratch | Spread input loads across the workgroup, with zero for coordinates past an input's edge. |
| First barrier | Ensure all tiles are ready before any invocation reads a neighbor's slot. |
| Accumulate | Reuse scratch to advance each invocation's dot product. |
| Second barrier | Ensure no invocation overwrites the old tile while another still reads it. |

For one full eight-by-eight output tile and eight valid depth positions, the untiled loop issues two source-level storage reads per product. That is $64\times8\times2=1024$ storage reads. In the [tiled shader](../implementation/05-matrix-multiplication-kernel), each of 64 invocations loads one element from each input buffer, giving 128 source-level storage reads. The inner loop still reads both operands for each product, now from workgroup scratch. These counts describe buffer accesses in the source. Cache behavior and physical memory traffic require separate measurements.

## 3. Preserve participation at edges {#matrix-tails}

A product of 9-by-10 and 10-by-11 needs a two-by-two grid of eight-by-eight workgroups. A partial output lane can be useful to its group even when it will never write an output. A lane beyond the output width may still need to load a valid left-tile element. A lane beyond the output height may still need to load a valid right-tile element. Check each input's coordinates independently, write zero for an invalid load, and guard the final output store by both output coordinates.

All invocations execute the same number of depth strips. The last dimension strip for $k=10$ has two valid entries in depth and six zeros. A workgroup barrier belongs outside the input guards. If an output axis is zero, there are no results. If $k=0$ with nonzero output axes, each output equals an empty sum and must be zero.

## 4. Host checks and numeric bounds {#matmul-bounds}

Check rank two and equality of inner dimensions before constructing output shape. A Rust slice pattern like `&[m, k]` matches exactly two entries. A `let … else` pattern can return a shape error at the failed match. The existing tensor `element_count` checks shape multiplication, and the GPU then enforces its separate logical cap. Validate the product $mn$ and the device dispatch limits before allocating. WGSL uses unsigned indices. The checked bounds must cover addresses in both inputs and the output. The shader receives sizes from a fixed parameter packet, and a uniform depth size makes its counted loop a uniform control-flow region.

With input magnitude estimates $a$ and $b$, every real partial dot product has magnitude at most $kab$. The carried output estimate adds slack for products and sums. Even cancellation to zero can hide large intermediate values, so do not validate only the expected final magnitude. **Contracted arithmetic** combines operations that were written separately. A [fused multiply-add](/course/part-7/theory/04-operator-fusion#rounding-order) rounds the exact product plus addend once, which can give a different result from rounding the product before addition. WGSL allows fusion when the transformed expression is at least as accurate as the original. [WGSL floating-point evaluation, §15.7.5](https://www.w3.org/TR/WGSL/#floating-point-evaluation).

Test rectangular and edge dimensions with values arranged to make row/column swaps visible, then compare general data to the CPU with tolerance.

A larger tile could expose more reuse and increase scratch demand or wasted edge work. A device-specific matrix library could specialize tile selection and instructions further. The simple square tile makes index, memory and synchronization rules visible with no additional math library.

## Common misconceptions

- **“Each workgroup owns only one scalar output.”** In the tiled implementation it covers an output tile, with one possible result per lane.
- **“The right-hand matrix can be indexed with the left matrix’s row width.”** Each matrix has its own stride. In the compact layout here, the left stride is K and the right stride is N.
- **“A lane without an output can leave a tiled kernel early.”** It must still help load or pad the shared tiles and participate in both barriers. Only its final write is skipped.

## Knowledge check

**Conceptual.** Why use two barriers within each depth strip?

**Mathematical.** With a right-hand matrix of width 11, what is the offset of its row 3, column 8? How many tiles along x does a width of 11 need?

**Programming.** What happens for shapes 3-by-0 and 0-by-4?

**Investigation.** Choose integer-valued inputs and a 9-by-10 times 10-by-11 product that would expose an incorrect right-hand stride or an omitted last depth strip.

::: details Answers

The first barrier protects tile production and the second protects consumers before reuse. The offset is $3(11)+8=41$ elements, and x needs two groups. The 3-by-4 product consists entirely of zero. For a tail test, put ones only in the last depth column of the left matrix and put distinct small nonzero values across the last depth row of the right matrix. Every output row should reproduce those values.
:::

## Completion criteria

- [ ] I can draw input and output tile coordinates for a rectangular product.
- [ ] I can explain zero fill, both barriers and the final store guard.
- [ ] I can choose a shape and pattern that detect a tile indexing defect.

## Next

[GPU Synchronization](/course/part-6/theory/09-gpu-synchronization) continues the course.

New terms from this lesson: [Tile](/glossary/#tile), [Contracted arithmetic](/glossary/#contracted-arithmetic).

---
track: theory
lesson: Part VI · Theory lesson 3
status: available
prerequisites:
  - text: GPU Execution Model
    link: /course/part-6/theory/02-gpu-execution-model
companions:
  - text: Element-wise GPU Operations
    link: /course/part-6/implementation/03-element-wise-gpu-operations
---

# Threads and Thread Blocks

<LessonMeta />

A shader usually describes one output or one piece of an output. To run it over an entire buffer, the API launches many copies and gives each copy a position. The host and shader must agree about what those positions mean.

## Learning objectives

- Convert between local, workgroup and global coordinates.
- Compute a padded dispatch and validate its integer arithmetic.
- Handle the extra invocations without making a later workgroup barrier unsafe.

## 1. Invocations and their IDs {#invocation-ids}

An **invocation** is one execution of a compute entry point. A **workgroup** is a programmer-chosen block of invocations that can share scratch memory and synchronize. CUDA calls the corresponding grouping a *thread block*. The WGSL attribute `@workgroup_size(X,Y,Z)` declares the number of invocations per group on each axis. The host's `dispatch_workgroups(G_x,G_y,G_z)` supplies counts of groups. The total count on each axis is the product of these two counts.

`local_invocation_id` gives a zero-based coordinate within a group. `workgroup_id` locates the group, and `global_invocation_id` locates the invocation in the whole dispatch. On the x-axis, if $s$ is the group size, $g$ the group ID and $\ell$ the local ID, the global coordinate is $gs+\ell$. `local_invocation_index` is a single integer within the group, with x varying fastest, useful for a one-dimensional scratch array. These are WGSL built-ins supplied by the execution environment. [WGSL compute built-ins](https://www.w3.org/TR/WGSL/#builtin-inputs-outputs).

## 2. Dispatch arithmetic {#dispatch-arithmetic}

Let $n$ be the count of outputs and $s>0$ be the number of invocations per one-dimensional group. The host needs $g=\lceil n/s\rceil$ groups, where the ceiling rounds up. With $n=65$ and $s=64$, two groups produce IDs 0 through 127. The 63 extra positions must skip accesses. A zero-size operation can return without a dispatch.

<figure style="margin: 1.25rem 0">
<svg data-gpu-diagram="grid-ids" role="img" aria-labelledby="gpu-grid-ids-title gpu-grid-ids-desc" viewBox="0 0 320 214" style="display: block; width: 100%; max-width: 24rem; height: auto; color: var(--vp-c-text-1)">
  <title id="gpu-grid-ids-title">Two workgroups cover 65 elements</title>
  <desc id="gpu-grid-ids-desc">Workgroup zero has 64 valid invocations, local and global IDs zero through 63. Workgroup one has one valid invocation, local ID zero and global ID 64. The other 63 invocations, local IDs one through 63 and global IDs 65 through 127, return before any storage read or write.</desc>
  <g font-size="14" fill="currentColor">
    <rect x="2" y="2" width="316" height="94" rx="8" fill="var(--vp-c-bg-soft)" stroke="currentColor"/>
    <text x="12" y="24" font-weight="600">Workgroup x = 0</text>
    <rect x="12" y="36" width="296" height="49" rx="5" fill="var(--vp-c-brand-soft)" stroke="currentColor"/>
    <text x="22" y="56">Local x 0–63 · global x 0–63</text>
    <text x="22" y="75">64 outputs</text>
    <rect x="2" y="107" width="316" height="105" rx="8" fill="var(--vp-c-bg-soft)" stroke="currentColor"/>
    <text x="12" y="129" font-weight="600">Workgroup x = 1</text>
    <rect x="12" y="141" width="109" height="60" rx="5" fill="var(--vp-c-brand-soft)" stroke="currentColor"/>
    <text x="22" y="159">Local x 0</text>
    <text x="22" y="176">Global x 64</text>
    <text x="22" y="193">1 output</text>
    <rect x="131" y="141" width="177" height="60" rx="5" fill="none" stroke="currentColor" stroke-dasharray="4 3"/>
    <text x="141" y="159">Local x 1–63</text>
    <text x="141" y="176">Global x 65–127</text>
    <text x="141" y="193">63 skip storage</text>
  </g>
</svg>
<figcaption>The element-wise kernel uses <code>dispatch_workgroups(2, 1, 1)</code> for 65 elements. Each group contains 64 invocations. The boxes group ranges of IDs and their widths are schematic.</figcaption>
</figure>

Part VI uses a capped one-dimensional grid for flat jobs. A future, larger flat job could fold into rows when one axis cannot hold all groups. Let $g_x$ be the number of groups along x and $g_y$ along y. With a group of shape $(s,1,1)$ there are $p=g_xs$ positions per grid row. For global coordinates $(x,y)$, the serialized position is $i=x+yp$. A similar group-level flattening uses $g_x$ as its row width rather than $p$. Two-dimensional matrix outputs keep both coordinates and use x for the column and y for the row.

## 3. Check before narrowing {#dispatch-rust}

**Round up before converting.** The course starts with a host count of type `usize` and calls `n.div_ceil(s)` to get the number of groups for a positive width `s`. The formula `(n + s - 1) / s` gives the same mathematical result, but the intermediate addition can overflow. [Rust’s `usize::div_ceil`](https://doc.rust-lang.org/std/primitive.usize.html#method.div_ceil)

**Check the padded span in a wider type.** WGSL’s `u32` can hold IDs from 0 to $2^{32}-1$. If a nonempty grid has $t$ positions, its last index is $t-1$, so the bound is $t\le 2^{32}$. For example, suppose a hypothetical grid covers 4,294,967,295 items in groups of six. Padding gives 4,294,967,298 positions. The last ID, 4,294,967,297, exceeds the `u32` maximum even though the item count fits. Compute the product in a sufficiently wide type such as `u64` or `u128` when checking a larger grid. Any separately encoded row width needs its own check.

**Choose a conversion with the right failure mode.** A narrowing cast with `as` discards high bits, so `4_294_967_296_u64 as u32` gives zero. `u32::try_from` returns an error for the same value. The course converts its host group count with `try_from` and separately checks the configured device axis limit. Its $2^{20}$ element cap makes the `as u32` conversion of the element count safe. With groups of 64 the padded flat grid stays within the cap, which is a multiple of 64. A nonempty matrix product can have up to $2^{20}$ entries along a row or column, with at most seven extra positions on a padded axis. Tensor-to-byte arithmetic remains a separate check. [Rust Reference on numeric casts](https://doc.rust-lang.org/reference/expressions/operator-expr.html#numeric-cast)

A square or folded grid can include a whole extra group on its last row. Check tests for one item, one exact group, one extra item, an oversized grid and zero. Checked arithmetic matters even when a particular adapter's storage limit usually prevents the largest synthetic grid.

## 4. Guard the tail {#tail-guards}

For a simple map, let only invocations with `i < count` load and store. For cooperative work, such as computing sums in workgroup memory, an invocation with no input still initializes its slot to the identity value and reaches every barrier. The two strategies preserve the same logical output bound and have different participation requirements. [Workgroup barrier uniformity](./09-gpu-synchronization#uniformity) explains the difference.

In the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector), select GPU element-wise with 10 elements and 8 threads per block. Step to the launch frame: block 0 holds IDs 0 through 7 and block 1 holds IDs 8 through 15. Block 1 shows elements [8] and [9], then six cells marked idle: those are IDs 10 through 15, which must skip reading and writing. Then switch to reduction and, before pressing Next, predict what these six positions store in shared memory.

<CpuGpuExecutionInspector />

## Key ideas {#key-ideas}

- `@workgroup_size(X,Y,Z)` sets invocations per group and `dispatch_workgroups(G_x,G_y,G_z)` sets the number of groups. On the x-axis the global coordinate is $gs+\ell$.
- A one-dimensional dispatch needs $g=\lceil n/s\rceil$ groups. The padded positions beyond $n$ must skip their accesses, and a zero-size operation can return without a dispatch.
- Round up with `div_ceil` before converting, and check the padded span in a wider type, since WGSL IDs are `u32`.
- `u32::try_from` reports an error where an `as` cast would silently discard high bits.
- A simple map lets only invocations with `i < count` load and store. A cooperative kernel keeps tail invocations participating: they initialize their slot to the identity value and reach every barrier.

## Common misconceptions

- **“`dispatch_workgroups(64, 1, 1)` always launches 64 invocations.”** The arguments count workgroups. With 64 invocations per workgroup, the dispatch launches 4,096 invocations.
- **“The runtime derives tensor length from group size.”** The host supplies the logical length. The shader checks it separately because the last group can extend beyond the tensor.
- **“Every out-of-bounds tail invocation can return immediately.”** An independent map can return before accessing any element. A kernel with a later workgroup barrier must keep the tail invocations participating and guard their memory accesses.

## Knowledge check

**Conceptual.** Which invocations can share workgroup memory?

**Mathematical.** Find the global x coordinate for group 3 and local x 5 with group width 8. How many groups cover 27 items?

**Programming.** Explain why a host count that fits `u32` can still lead to a padded coordinate that wraps.

**Investigation.** In the Inspector's map with 13 elements and workgroup width 8, find every unwritten position in the launch grid.

::: details Answers

Only invocations in the same workgroup share that allocation. The global x is 29 and 27 elements need four groups. The grid holds whole groups, and a folded grid can add a whole extra group on its last row, so it has more positions $t$ than items. Its last ID is $t-1$, which can exceed $2^{32}-1$ even when the item count fits: 4,294,967,295 items in groups of six pad to 4,294,967,298 positions, and the last ID, 4,294,967,297, does not fit in `u32`. Check the padded span in a wider type such as `u64` and convert with `try_from`. The grid for 13 elements has 16 positions. IDs 13 through 15 have no corresponding output.
:::

## Completion criteria

- [ ] I can predict all IDs in a small dispatch.
- [ ] I can compute workgroup counts and tail size.
- [ ] I can explain which size and conversion checks the course dispatch uses.

## Next

[GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy) continues the course.

New terms from this lesson: [Invocation](/glossary/g-m#invocation), [Workgroup](/glossary/s-z#workgroup), [Dispatch](/glossary/d-f#dispatch).

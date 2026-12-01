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

`local_invocation_id` gives a zero-based coordinate within a group. `workgroup_id` locates the group, and `global_invocation_id` locates the invocation in the whole dispatch. On the x-axis, if $s$ is the group size, $g$ the group ID and $\ell$ the local ID, the global coordinate is $gs+\ell$. `local_invocation_index` is a single integer within the group, with x varying fastest, useful for a one-dimensional scratch array. These are WGSL built-ins supplied by the execution environment. [WGSL compute built-ins](https://www.w3.org/TR/WGSL/#builtin-values).

## 2. Dispatch arithmetic {#dispatch-arithmetic}

Let $n$ be the count of outputs and $s>0$ be the number of invocations per one-dimensional group. The host needs $g=\lceil n/s\rceil$ groups, where the ceiling rounds up. With $n=65$ and $s=64$, two groups produce IDs 0 through 127. The 63 extra positions must skip accesses. A zero-size operation can return without a dispatch.

Part VI uses a capped one-dimensional grid for flat jobs. A future, larger flat job could fold into rows when one axis cannot hold all groups. Let $g_x$ be the number of groups along x and $g_y$ along y. With a group of shape $(s,1,1)$ there are $p=g_xs$ positions per grid row. For global coordinates $(x,y)$, the serialized position is $i=x+yp$. A similar group-level flattening uses $g_x$ as its row width rather than $p$. Two-dimensional matrix outputs keep both coordinates and use x for the column and y for the row.

## 3. Check before narrowing {#dispatch-rust}

`usize` represents a host count, while WGSL `u32` is unsigned 32-bit. Rust's `.div_ceil(s)` expresses ceiling division without the intermediate addition in `(n + s - 1) / s`. The denominator must be positive. `u64` or `u128` can represent products when checking how much a grid or buffer could occupy. If the padded grid has $t$ positions, its last index is $t-1$ and fits a `u32` only when $t\le 2^{32}$. For the course's one-dimensional dispatch, the logical cap of $2^{20}$ and width 64 also bound the padded length. For a nonempty matrix product, a row or column dimension is at most $2^{20}$, plus up to seven padded positions. An expanded implementation would also have to check any row-width parameter encoded separately. Keep device axis limits and tensor-to-byte arithmetic explicit even with the cap. A cast with `as` can truncate an oversized integer. `try_from` detects conversion failure when a prior size comparison has not already proved the conversion safe.

A square or folded grid can include a whole extra group on its last row. Check tests for one item, one exact group, one extra item, an oversized grid and zero. Checked arithmetic matters even when a particular adapter's storage limit usually prevents the largest synthetic grid.

## 4. Guard the tail {#tail-guards}

For a simple map, let only invocations with `i < count` load and store. For cooperative work, such as computing sums in workgroup memory, an invocation with no input still initializes its slot to the identity value and reaches every barrier. The two strategies preserve the same logical output bound and have different participation requirements. [Workgroup barrier uniformity](./09-gpu-synchronization#uniformity) explains the difference.

In the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector), select GPU element-wise with 10 elements and 8 threads per block. Mark the IDs 0 through 15 and identify the six that must skip reading and writing. Switch to reduction and predict what these positions contribute.

## Common misconceptions

- **“`dispatch_workgroups(64, 1, 1)` always launches 64 invocations.”** The arguments count workgroups. With 64 invocations per workgroup, the dispatch launches 4,096 invocations.
- **“The runtime derives tensor length from group size.”** The host supplies the logical length. The shader checks it separately because the last group can extend beyond the tensor.
- **“Every out-of-bounds tail invocation can return immediately.”** An independent map can return before accessing any element. A kernel with a later workgroup barrier must keep the tail invocations participating and guard their memory accesses.

## Knowledge check

**Conceptual.** Which invocations can share workgroup memory?

**Mathematical.** Find the global x coordinate for group 3 and local x 5 with group width 8. How many groups cover 27 items?

**Programming.** Explain why a host count that fits `u32` can still lead to a padded coordinate that wraps.

**Investigation.** In the Inspector's map with 17 elements and workgroup width 8, find every unwritten position in the launch grid.

::: details Answers

Only invocations in the same workgroup share that allocation. The global x is 29 and 27 elements need four groups. Ceiling division and an additional grid row can increase padded size beyond the unpadded count. The grid for 17 elements has 24 positions. IDs 17 through 23 have no corresponding output.
:::

## Completion criteria

- [ ] I can predict all IDs in a small dispatch.
- [ ] I can compute workgroup counts and tail size.
- [ ] I can explain which size and conversion checks the course dispatch uses.

## Next

[GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy) continues the course.

New terms from this lesson: [Invocation](/glossary/#invocation), [Workgroup](/glossary/#workgroup), [Dispatch](/glossary/#dispatch).

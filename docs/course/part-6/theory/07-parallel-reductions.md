---
track: theory
lesson: Part VI · Theory lesson 7
status: available
prerequisites:
  - text: GPU Kernels
    link: /course/part-6/theory/06-gpu-kernels
companions:
  - text: Reduction Kernels
    link: /course/part-6/implementation/04-reduction-kernels
---

# Parallel Reductions

<LessonMeta />

A reduction combines many inputs into fewer outputs. A neural network might sum every loss term or every gradient that contributes to one weight. Many workers can calculate pieces in parallel, but the pieces have to meet before the reduction is complete.

## Learning objectives

- Trace a workgroup tree by hand.
- Explain why the GPU backend uses several dispatches for large sums.
- Recognize how partial sums affect numerical tests and range validation.

## 1. A group-wide tree {#tree}

Let $s$ be a power of two giving the workgroup size. Each lane initializes one slot in workgroup memory. Lanes with an out-of-range input write the sum's identity, zero. After a barrier, the first $s/2$ lanes combine their entries with entries $s/2$ slots later. After another barrier the first $s/4$ lanes combine those results, continuing until lane zero has the group's sum. Each round roughly halves the remaining numbers.

For a group of four loaded with `[2, 3, 5, 7]`, the stride-two step yields 7 and 10, and the stride-one step yields 17. The barriers ensure the numbers consumed in each round were all produced by the preceding round. The lanes with no addition in a round still arrive at its barrier. See [workgroup barriers](./09-gpu-synchronization#workgroup-barriers).

<figure style="margin: 1.5rem 0">
  <svg data-gpu-diagram="reduction-tree" viewBox="0 0 320 288" role="img" aria-labelledby="reduction-tree-title reduction-tree-desc" style="display: block; width: 100%; max-width: 320px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="reduction-tree-title">The live branches of a 64-lane reduction</title>
    <desc id="reduction-tree-desc">Workgroup zero loads 34 inputs and pads lanes 34 through 63 with zero. Only lanes 0, 1, 32 and 33 start nonzero. Stride 32 pairs lanes 0 and 32 into 7 in lane 0 and lanes 1 and 33 into 10 in lane 1. Strides 16, 8, 4 and 2 add only zero to those two sums. At stride 1, lane 0 adds lane 1 and writes 17 after the final barrier. All 64 lanes reach the initial barrier and all six round barriers.</desc>
    <g fill="none" stroke="currentColor" stroke-width="1.5">
      <path d="M40 91l40 23 40-23 M200 91l40 23 40-23 M80 160v60l80 25 80-25v-60" />
    </g>
    <g fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5">
      <rect x="6" y="43" width="68" height="48" rx="6" />
      <rect x="86" y="43" width="68" height="48" rx="6" />
      <rect x="166" y="43" width="68" height="48" rx="6" />
      <rect x="246" y="43" width="68" height="48" rx="6" />
      <rect x="43" y="114" width="74" height="46" rx="6" />
      <rect x="203" y="114" width="74" height="46" rx="6" />
      <rect x="103" y="245" width="114" height="42" rx="6" />
    </g>
    <g fill="currentColor" text-anchor="middle">
      <text x="160" y="17" font-size="16" font-weight="600">34 inputs in 64 lanes</text>
      <g font-size="14">
        <text x="160" y="35">Only the four shown start nonzero</text>
        <text x="40" y="61">Lane 0</text><text x="40" y="81">2</text>
        <text x="120" y="61">Lane 32</text><text x="120" y="81">5</text>
        <text x="200" y="61">Lane 1</text><text x="200" y="81">3</text>
        <text x="280" y="61">Lane 33</text><text x="280" y="81">7</text>
        <text x="160" y="132">Stride 32</text>
        <text x="80" y="132">Lane 0</text><text x="80" y="151">2 + 5 = 7</text>
        <text x="240" y="132">Lane 1</text><text x="240" y="151">3 + 7 = 10</text>
        <text x="160" y="184">Strides 16, 8, 4, 2</text>
        <text x="160" y="204">Add only zeros</text>
        <text x="160" y="226">Stride 1</text>
        <text x="160" y="263">Lane 0</text><text x="160" y="281">7 + 10 = 17</text>
      </g>
    </g>
  </svg>
  <figcaption>In the real 64-lane shader, lanes 34–63 initialize scratch to zero without reading input. All 64 lanes reach seven barriers: one after the initial writes, then one after each of the six strides. Lane zero writes the group sum after the last barrier. <a href="../implementation/04-reduction-kernels">See the reduction kernel.</a></figcaption>
</figure>

## 2. From group sums to a total {#algorithms}

Each group writes one partial into a separate storage slot. Groups can run in any order, and a barrier inside one group cannot wait for the others. A second dispatch reads the partials as its inputs, writing to a different buffer. Repeat while there is more than one partial. For 65 elements and group width 64, the stage lengths are 65, 2 and 1. A sum's empty result is the identity, a scalar zero.

A CPU could download the first partials and finish the sum, paying a readback and keeping the final sum on the host. Resident multipass reduction can feed a following shader without this boundary. A one-lane loop avoids inter-lane synchronization but gives up the tree's parallelism. Updating one shared total serializes updates, changes float accumulation order with the schedule, and needs suitable atomic operations. Standard WGSL atomics are for `i32` and `u32` under their address-space restrictions. [WGSL atomic types](https://www.w3.org/TR/WGSL/#atomic-types).

## 3. Partial magnitudes and error {#reduction-bounds}

Let $n$ be the length and $a$ a bound on the absolute magnitude of each input. Every partial sum consists of at most $n$ leaves, so its magnitude is at most $na$ in exact arithmetic. The implementation can apply a rounding margin once to the bound needed over the entire pass sequence. Treating every partial as if it could contain the whole original input and multiplying by group width again at each stage would grow the estimate unnecessarily. The sum policy uses the same finite guard as other arithmetic. See [range validation](./06-gpu-kernels#range-validation).

Addition is associative over the reals, and rounding makes grouping visible in floating-point arithmetic. With values such as $[2^{24},1,-2^{24},1]$, a sequential nearest-even single-precision sum gives 1, while the stride-two tree first pairs $2^{24}$ with $-2^{24}$ and 1 with 1, giving a total of 2. Check exact integers where all partials fit, and use a justified tolerance for general data. A fixed tree determines which inputs may feed each addition, while WGSL arithmetic need not be bitwise identical to the CPU reference on all devices.

## 4. Loop and buffer primitives {#reduction-primitives}

A shader can use `@builtin(local_invocation_index)` to address scratch. Use a mutable unsigned stride and halve it on every round. A uniform loop exit based solely on that stride allows every invocation to take the same number of barriers. In a one-dimensional dispatch `workgroup_id.x` names the partial written by lane zero.

On the host, update the logical count after each dispatch using ceiling division. With group width and input count both greater than one, the next input count is strictly smaller. The next dispatch consumes the previous output on the same queue. A partial vector has shape `[groups]`, while the final scalar has shape `[]`. Each pass writes to separate storage. Alternating two reusable buffers could cut allocations if the ranges and lifetimes were managed explicitly. See the [host pass loop in Reduction Kernels](../implementation/04-reduction-kernels).

In the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector), choose GPU reduction with eight threads per block. Step through strides four, two and one. Focus on who writes a scratch slot, who reads it next, and which threads are waiting. The inspector ends by copying the block sums to the host and adding them there. In the implementation, subsequent GPU dispatches combine those partials on the device before the scalar is read back.

## Key ideas {#key-ideas}

- A workgroup reduces its slots as a tree: each round, the first half of the active lanes add entries from the other half, with a barrier between rounds. Out-of-range lanes write zero, the identity, and still reach every barrier.
- A barrier coordinates only one workgroup. Each group writes one partial to its own slot, and further dispatches reduce the partials until one value remains.
- Resident multipass reduction keeps the result on the device for a following shader, without a readback.
- Every partial of $n$ inputs bounded by $a$ has magnitude at most $na$, so one rounding margin covers the whole pass sequence.
- The tree groups additions differently from a sequential sum, so results can differ by rounding. Use exact integer fixtures to check indexing and a justified tolerance for general data.
- A loop exit based only on the halving stride gives every invocation the same number of barriers. The host updates the count by ceiling division after each pass.

## Common misconceptions

- **“A workgroup barrier makes every partial in the dispatch ready.”** It coordinates only one workgroup. A later dispatch combines partials from different groups.
- **“Idle tail lanes can leave before the first barrier.”** They put the additive identity in scratch and still reach the barriers with the other lanes.
- **“A finite result that differs from a CPU sum proves an element was lost.”** A different reduction tree or precision can change rounding even when all inputs are included. Compare against the stated tolerance and use exact fixtures to check indexing.

## Knowledge check

**Conceptual.** Why do reduction rounds use separate partials for each workgroup?

**Mathematical.** If 130 elements are reduced with groups of 64, what are the stage lengths?

**Programming.** Where should a workgroup barrier be placed relative to its per-lane branch?

**Investigation.** Which tests would distinguish an omitted tail from harmless floating-point reassociation?

::: details Answers

Separate slots give every partial one writer and permit arbitrary scheduling of groups. The lengths are 130, 3 and 1. Put the barrier where every invocation reaches it, after the branch that performs eligible additions. An exact test with only the last item nonzero at length 65 exposes a lost tail. A reference comparison with tolerance helps interpret general floats after the exact cases pass.
:::

## Completion criteria

- [ ] I can draw the tree and trace a reduction across group boundaries.
- [ ] I can explain why tail lanes participate in every barrier.
- [ ] I can choose tests for both data coverage and floating-point behavior.

## Next

[GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication) continues the course.

New terms from this lesson: [Partial sum](/glossary/n-r#partial-sum), [Reduction tree](/glossary/n-r#reduction-tree).

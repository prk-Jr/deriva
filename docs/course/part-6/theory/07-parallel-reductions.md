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

## 2. From group sums to a total {#algorithms}

Each group writes one partial into a separate storage slot. Groups can run in any order, and a barrier inside one group cannot wait for the others. A second dispatch reads the partials as its inputs, writing to a different buffer. Repeat while there is more than one partial. For 65 elements and group width 64, the stage lengths are 65, 2 and 1. A sum's empty result is the identity, a scalar zero.

A CPU could download the first partials and finish the sum, paying a readback and keeping the final sum on the host. Resident multipass reduction can feed a following shader without this boundary. A one-lane loop avoids inter-lane synchronization but gives up the tree's parallelism. Updating one shared total serializes updates, changes float accumulation order with the schedule, and needs suitable atomic operations. Standard WGSL atomics are for `i32` and `u32` under their address-space restrictions. [WGSL atomic types](https://www.w3.org/TR/WGSL/#atomic-types).

## 3. Partial magnitudes and error {#reduction-bounds}

Let $n$ be the length and $a$ a bound on the absolute magnitude of each input. Every partial sum consists of at most $n$ leaves, so its magnitude is at most $na$ in exact arithmetic. The implementation can apply a rounding margin once to the bound needed over the entire pass sequence. Treating every partial as if it could contain the whole original input and multiplying by group width again at each stage would grow the estimate unnecessarily. The sum policy uses the same finite guard as other arithmetic. See [range validation](./06-gpu-kernels#range-validation).

Addition is associative over the reals, and rounding makes grouping visible in floating-point arithmetic. With values such as $[2^{24},1,-2^{24},1]$, a sequential nearest-even single-precision sum gives 1, while the stride-two tree first pairs $2^{24}$ with $-2^{24}$ and 1 with 1, giving a total of 2. Check exact integers where all partials fit, and use a justified tolerance for general data. A fixed tree determines which inputs may feed each addition, while WGSL arithmetic need not be bitwise identical to the CPU reference on all devices.

## 4. Loop and buffer primitives {#reduction-primitives}

A shader can use `@builtin(local_invocation_index)` to address scratch. Use a mutable unsigned stride and halve it on every round. A uniform loop exit based solely on that stride allows every invocation to take the same number of barriers. In a one-dimensional dispatch `workgroup_id.x` names the partial written by lane zero.

On the host, update the logical count after each dispatch using ceiling division. An `Option<GpuTensor>` holds the previous owned temporary buffer when there is one. `as_ref().unwrap_or(input)` borrows it if present and falls back to the original borrowed tensor for the first dispatch. Each replacement moves the new output into the option after encoding, with submitted commands retaining the resources they still use. The final shape `[]` represents the scalar, while shape `[groups]` describes an intermediate vector. The next input count must strictly decrease for a group width greater than one and an input count greater than one. Use separate output allocations here. Buffer ping-pong can reduce allocation if the next input and output ranges and lifetimes are carefully controlled.

In the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector), choose GPU reduction with eight threads per block. Step through strides four, two and one. Focus on who writes a scratch slot, who reads it next, and which threads are waiting. The inspector ends by copying the block sums to the host and adding them there. In the implementation, subsequent GPU dispatches combine those partials on the device before the scalar is read back.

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

New terms from this lesson: [Partial sum](/glossary/#partial-sum), [Reduction tree](/glossary/#reduction-tree).

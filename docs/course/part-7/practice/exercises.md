---
track: practice
lesson: Part VII · Practice
status: available
prerequisites:
  - text: Execution Engines
    link: /course/part-7/theory/01-execution-engines
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
companions:
  - text: Part VII Checkpoint
    link: /course/part-7/practice/checkpoint
---

# Systems Exercises

<LessonMeta />

Use the CPU reference for your predictions. Record the input, shape, backend and observed result when you run a check.

## 1. Predict the schedule {#predict-schedule}

Let $a$ and $b$ be input tensors of the same shape. The graph computes $p=a\odot b$, $q=p+a$, and $r=p+q$. The symbol `⊙` means element-wise multiplication.

- Write a dependency order for the three operations.
- Compute the number of consumers for each intermediate.
- Identify the last place each intermediate is needed.
- Suppose the output changes from $r$ to $q$. Explain why pruning at the output and reclaiming a consumed value solve different problems.

::: details Answer
Execute the product, then `q`, then `r`. The product has two consumers and stays live through the final addition. The value `q` has one consumer, also the final addition. Keep `r` for the caller. With `q` selected, the caller no longer requests `r` but this runner still executes it to preserve any error. A separate pruning policy would decide whether removing `r` is legal. Reclaiming frees values after their last use within the operations that execute.
:::

## 2. Decide whether fusion is legal {#decide-fusion}

Consider $y=(a\odot b)+c$, with three equally shaped tensors. What can a CPU loop avoid allocating if the product has one consumer? What additional condition must hold if the loop uses a hardware fused multiply-add instruction? Consider the result when the product is also a requested output.

::: details Answer
One loop can multiply a pair of inputs, round the product to the working precision, add the third input and write the result. This avoids materializing the product tensor. A hardware fused multiply-add rounds only once, so using it requires a contract that permits the resulting numerical differences. A product requested by the caller must still be retained or recomputed explicitly. A single-consumer rule makes that distinction easy to check.
:::

## 3. Trace the two backward products {#backward-products}

A batch `A` has shape `[2, 3]` and a weight matrix `B` has shape `[3, 4]`. Their output receives gradient `G` of shape `[2, 4]`.

1. Give the order of operands and the output shape for each backward product.
2. In a sum loss, a NaN in `A` can reach the weight gradient even when the corresponding input gradient is finite. Explain how.
3. Repeat the reasoning for a NaN in `B`.

::: details Answer
The input gradient is `G @ Bᵀ` with shape `[2, 3]`. The weight gradient is `Aᵀ @ G` with shape `[3, 4]`. In a sum loss, each output has a seed of one. A NaN in `A` participates in the weight product, whose other operand is `G`. The input product only uses `G` and `B`, so it can be finite for finite `B`. A NaN in `B` instead participates in the input gradient. The other gradient can remain finite.
:::

## 4. Compare precision contracts {#compare-precision-contracts}

A CPU prediction is a small nonzero residual of two large terms. A GPU prediction is zero after rounding its inputs to `f32`.

- Why would rounding only the CPU output fail to model this difference?
- Why does an absolute margin matter near zero?
- What should the application do if a supplied input is NaN?

::: details Answer
The GPU rounds the inputs before doing arithmetic. A CPU result rounded only after the subtraction still incorporates all the original input bits. Relative error divides by the reference magnitude and becomes unstable near zero. An absolute margin sets a scale for this case. The checked host boundary reports a non-finite input before upload. Quietly replacing it with zero would change the computation and mask the bad input.
:::

## 5. Save and restore optimizer state {#format-extension}

Design a separate training-checkpoint format that can reproduce the next update of an interrupted fit. Start with a single fixed batch and Adam. In a scratch learner project, add a way to save and reload the optimizer state alongside the model file.

1. Run two updates uninterrupted and save the final parameters as a reference.
2. Restart from the same seed, run one update and save the model and optimizer state. Load both and run the second update. Compare the final parameter bits against the uninterrupted run.
3. Repeat with a fresh optimizer and explain any difference. Use a fixture where the first and second updates have different gradients.
4. Attempt to restore a state tensor with the wrong shape. Require the loader to reject it before assigning state. Explain which extra records would be needed for shuffled batches or early stopping.

::: details Answer
For the course’s Adam, store both moment tensors for every parameter, both running beta powers and the optimizer settings. Preserve the powers’ bits for exact replay. Preserve the parameter order and validate each state tensor against its parameter shape. Replaying a shuffled training loop also needs the random state, the epoch and position within the shuffled batches. Schedule and early-stopping state matter if they govern the next update. Give the training format its own identifier or a compatible versioned envelope with explicit record kinds. Validate lengths and bounds before allocating state.
:::

## 6. Explain what a timing measures {#timing-boundary}

Two runs select different CPU matmul implementations and produce identical final weights. The parallel run takes longer on your small input. Give two costs that could explain the measurement and one change to the experiment that would help distinguish them.

::: details Answer
Scheduling and joining tasks take time even on cores with spare capacity. Packing or normalizing tensor views also moves data before multiplication. Keep the same model, data and seeds, compare several shapes, and measure individual products as well as the complete training loop. A controlled pool size and repeated trials help distinguish an overhead that is roughly fixed from a cost that grows with the operands.
:::

## Completion criteria

- [ ] I can compute the last use of each tensor in a short graph.
- [ ] I can explain why the chosen CPU kernel has to cover both gradient products.
- [ ] I can reason about non-finite inputs at the CPU and Metal boundaries.
- [ ] I can distinguish a model file from the state required to resume a fit.

## Next {#next}

Continue to [Operator Fusion Experiments](/course/part-7/practice/experiments).

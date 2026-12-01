---
track: theory
lesson: Part VIII · Advanced theory 5
status: available
prerequisites:
  - text: Training and Evaluation
    link: /course/part-4/theory/07-training-and-evaluation
  - text: Parallel Reductions
    link: /course/part-5/implementation/03-parallel-reductions
companions:
  - text: Independent Research Projects
    link: /course/part-8/research-projects/independent-research-projects
---

# Distributed Training

<LessonMeta />

On one machine, a matrix kernel can give workers different rows of the same multiplication. Distributed training adds a larger boundary. Processes may each hold a model or a piece of it, and they have to exchange information to agree on the next update.

## Learning objectives

- Trace one step of synchronous data-parallel training.
- Derive the correct global mean gradient when workers process unequal numbers of examples.
- Explain how communication order, precision and restart policy affect correctness and timing.

## 1. Divide the batch and exchange gradients {#distributed-step}

A **rank** is the number identifying a participant within a group. In this example each participant is a process. In synchronous data-parallel training, each rank starts a step with the same parameters. Each processes a portion of the batch and computes a local gradient. A **collective** is a communication operation whose semantics involve the group. A sum **all-reduce** combines corresponding entries from every rank and returns the combined array to each rank. All ranks can then apply the same optimizer update if their optimizer state and update rules agree. This use of data parallelism builds on independent local work and a reduction, familiar from [Data Parallelism](/course/part-5/theory/07-data-parallelism).

Collectives need a common call sequence and compatible buffer counts and types. If a rank enters a different operation or exits early, the others can wait on work it will never perform. A non-finite gradient needs coordinated error handling. For example, participants can agree on a failure flag before choosing to skip a step together. Quietly substituting zero for NaN changes the update and hides the reason a rank failed. [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

## 2. Weight local means by their example counts {#weighted-gradients}

Let $n_r$ be the number of examples on rank $r$, and let $g_r$ be its local mean gradient if $n_r>0$. If individual examples contribute equally to the loss, the global mean is

$$
g=\frac{\sum_r n_r g_r}{\sum_r n_r}.
$$

The numerator adds each example's gradient once. The denominator is the number of examples actually used. A simple mean of rank means gives each rank the same weight. That formula agrees with the global mean when the counts are equal. Using locally summed gradients and reducing the counts as well handles an empty local partition with a zero sum. If the total count is zero, the mean is undefined and the group needs a shared policy for that case.

For a one-parameter model, let rank 0 hold three examples whose mean gradient is $4$, and rank 1 hold one example whose gradient is $0$. The mean across all examples is $(3\cdot4+1\cdot0)/4=3$. Averaging the two rank means instead gives $2$. A learner implementing a simulation can return each local gradient sum and sample count as a pair, reduce both fields, then divide once in a checked final step. This stays separate from optimizer details and gives a small exact test.

The equation assumes additive per-example loss terms evaluated at the same parameters. Batch-dependent computation can change when a batch is split, and custom weights or masks can change the appropriate denominator. Compare the actual training objective before claiming that one distributed step matches a single-rank step. PyTorch's data-parallel API synchronizes gradients and leaves input partitioning to the caller. [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)

## 3. Account for data movement and scheduling {#communication-cost}

Sending one message per parameter tensor is easy to reason about. Small transfers can spend more time on launch and communication latency. A **gradient bucket** groups gradients into a buffer for one collective. A larger bucket can amortize overhead while delaying the time it becomes ready. Smaller buckets can start earlier and overlap communication with backward computation that has yet to finish. The useful size depends on gradient readiness, interconnect and compute duration. Timing one collective in isolation captures a different interval than timing a whole optimizer step. [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)

Data parallelism typically replicates model parameters. When that memory cost is too large, a different design can partition parameters, optimizer state or layers across ranks. Such partitioning saves local memory and may require additional transfers to assemble inputs or values used by each operation. Choice of transport, device, precision and consistency policy belongs to that design. Deriva's implementation remains the CPU trainer and the separate checked forward Metal experiments. [Decision 0014](/architecture/decisions)

## 4. Verify one step before measuring throughput {#distributed-evidence}

First compare one simulated distributed step against a single-rank CPU reference using the same examples. Then check uneven counts, empty partitions, and what happens when a rank sees a non-finite result. Floating-point additions depend on their grouping. Another rank count or reduction tree may produce small numerical differences, so specify whether your test requires equality on constructed exact inputs or a justified tolerance on ordinary inputs. Choose a restart point that stores the optimizer state and any data position or random state needed for the next step. A Part VII model file stores architecture and weights only. [Parallel Reductions](/course/part-5/implementation/03-parallel-reductions) · [Model Serialization](/course/part-7/implementation/05-model-serialization)

For a speed comparison, record the number of ranks, communication boundaries, batch sizes and whether global work remains fixed as the number of workers changes. A larger per-step batch can alter optimization even when examples per second rises. Report throughput and time to a stated quality target separately if both matter. A simulated gradient aggregation proves an arithmetic rule on its inputs. A measured distributed system would also need evidence for communication costs, failures and the chosen hardware.

## Common misconceptions

- Equal weighting of ranks always gives equal weighting of examples.
- Replica agreement follows from averaging gradients even when replicas began with different parameters.
- A faster collective guarantees a proportionally faster training step.

## Knowledge check

**Conceptual.** Why must the ranks agree on whether a bad gradient skips the step?

**Mathematical.** Rank 0 processes two examples with mean gradient $3$. Rank 1 processes four with mean gradient $-3$. What is the global mean?

**Programming.** How can a rank with no local data take part without evaluating its local mean?

**Investigation.** Which measurements can distinguish a communication delay from an imbalanced partition?

::: details Answers

Different skip decisions can leave parameters and optimizer state inconsistent. The global mean is $(2\cdot3+4\cdot(-3))/6=-1$. Contribute zero to the gradient sum and zero to the example count, and make the same collective calls as the other ranks. Compare per-rank local compute duration and readiness time, then record the collective and complete step boundaries. A late-ready rank can delay the group even if the collective itself is efficient once everyone enters.
:::

## Completion criteria

- [ ] I can explain synchronous data-parallel training and an all-reduce.
- [ ] I can derive the sample-weighted gradient and handle empty partitions.
- [ ] I can distinguish arithmetic correctness, communication cost and end-to-end training performance.

## Next

[Custom GPU Kernels](../implementation-experiments/custom-gpu-kernels) and [Automatic Kernel Selection](../implementation-experiments/automatic-kernel-selection) investigate smaller execution choices under the current engine's contract.

New terms from this lesson: [Collective](/glossary/#collective), [All-reduce](/glossary/#all-reduce), [Gradient bucket](/glossary/#gradient-bucket).

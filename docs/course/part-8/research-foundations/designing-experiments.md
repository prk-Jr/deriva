---
track: research
lesson: Part VIII · Research Foundations 2
status: available
prerequisites:
  - text: Reading Research Papers
    link: /course/part-8/research-foundations/reading-research-papers
companions:
  - text: Automatic Kernel Selection
    link: /course/part-8/implementation-experiments/automatic-kernel-selection
  - text: Custom GPU Kernels
    link: /course/part-8/implementation-experiments/custom-gpu-kernels
---

# Designing Experiments

<LessonMeta />

Decide what would change your mind before you run the program. A research question specifies the comparison. A **hypothesis** makes a prediction you can check. The experiment then defines which measurements count and how to interpret an unexpected result.

## Learning objectives {#design-objectives}

- Plan a comparison with a clear baseline, condition and response.
- Separate correctness checks from performance measurements.
- Identify confounding factors and plan paired trials.

## 1. Specify a comparison {#specify-a-comparison}

For the CPU selector, ask whether the default chooses the lower measured median of two explicit Part V matrix multiplication methods on a fixed set of shapes. A concrete hypothesis might predict that the method favored by the threshold remains the same for equal-work shapes and wins within each shape. Record both predictions separately. The first is about the rule's behavior. The second is about timed runs, so a trace alone cannot support it.

Choose shapes in advance. For a matrix product of dimensions $m$ rows, $k$ contracted elements and $n$ output columns, the mathematical product has $mkn$ logical scalar multiplications. Packed kernels can also compute padding lanes. A hand-worked comparison can use $(m,k,n)=(128,64,64)$ and $(8,256,256)$, each with $524{,}288$ products. The first has more output rows. Hold the data generation policy, precision, layout, build and worker count fixed across method comparisons. These dimensions illustrate why equal work is not a complete description of a workload. Check the experiment page for its actual fixture and command. [Automatic Kernel Selection](/course/part-8/implementation-experiments/automatic-kernel-selection)

## 2. Check meaning before measuring time {#meaning-before-time}

Compare the candidate and baseline with the CPU reference on the same data. Check shape and the declared arithmetic policy independently of timing. For Part V packed matrix methods, check the expected numerical agreement on the tested inputs. For checked Metal `f32` output, validate with a tolerance appropriate to the operation and test the host's rejection of invalid inputs separately.

For a custom shader, choose whether the interval starts with a resident input or includes upload. End it after completion of the stated work. Measuring submission alone answers a host overhead question. Starting one variant with warm buffers and the other with a device initialization answers a different question from comparing the kernels. [GPU Profiling](/course/part-6/theory/10-gpu-profiling)

## 3. Pair observations and vary order {#pair-observations}

A **paired trial** runs both variants on the same fixture within one trial. It gives a per-trial comparison under more similar conditions than two unrelated runs. If the baseline is always first, its measurements can inherit first-use effects. When it is feasible, warm up both variants and alternate or randomize which one runs first. Record the chosen order. Report variation across trials. Pairing limits some sources of drift and does not make the observations independent. [Hoefler and Belli, *Scientific Benchmarking of Parallel Computing Systems*](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf)

A **confounding factor** is a differing condition that could account for an apparent treatment effect. Changing the multiplication schedule and worker count together leaves two candidate explanations. Control worker count if you want to identify the effect of the schedule at that count. When a factor cannot be controlled, record it and narrow the claim. Save failed and inconclusive attempts along with successful ones.

## 4. Decide how to read the results {#interpret-before-running}

Write the comparison rule before measuring. For example, use the median elapsed interval by shape, report the range, preserve every pair and name a difference too small to act on. A result inside that difference can be inconclusive for selecting a kernel. If you choose a policy from a set of cases, rerun it on held-out cases to evaluate it independently of that selection. A handful of pairs can guide a follow-up experiment. A broader timing claim needs a design and evidence that cover the broader conditions.

## Common misconceptions {#design-misconceptions}

- Equal scalar product counts make two tensor workloads interchangeable.
- Alternating run order removes every source of drift.
- Agreement of timings proves that the same numerical computation ran.

## Knowledge check {#design-check}

**Conceptual.** Why check candidate output with a reference before timing?

**Mathematical.** Do $(m,k,n)=(16,32,64)$ and $(32,32,32)$ have the same scalar product count?

**Programming.** Which observation can reveal a wrong CPU method when both results have identical bits?

**Investigation.** The fused run includes readback, while the baseline measures only submission. What intervention makes a test of forward execution cost meaningful?

::: details Answers

An incorrect shortcut may be cheaper because it computes a different result. Both examples have $32{,}768$ products. An observation at the kernel entry point reveals the selected method independently of the numerical outcome. Choose the same start condition and completion boundary for both, then verify that both complete equivalent work. If you retain the two timings with different boundaries, label them as two different measurements.
:::

## Completion criteria {#design-completion}

- [ ] I can state my hypothesis and name an outcome that would contradict it.
- [ ] I have named a reference check and one controlled timing boundary.
- [ ] I can explain why the selected cases and trial order support my proposed claim.

## Next {#design-next}

[Reproducible Measurements](/course/part-8/research-foundations/reproducible-measurements) defines what another reader needs to rerun the experiment.

New terms from this lesson: [Paired trial](/glossary/n-r#paired-trial), [Confounding factor](/glossary/a-c#confounding-factor).

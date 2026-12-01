---
track: research
lesson: Part VIII · Research Foundations 1
status: available
prerequisites:
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
companions:
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
  - text: Custom GPU Kernels
    link: /course/part-8/implementation-experiments/custom-gpu-kernels
---

# Reading Research Papers

<LessonMeta />

A performance statement is a claim about particular work under particular conditions. When a paper reports a speedup, first find what it timed, what it compared against, and which inputs it ran. That reading gives you a question you can test in Deriva.

## Learning objectives {#paper-objectives}

- Separate a paper's model, measured results and interpretation.
- Recover the conditions under which a result supports a claim.
- Convert a published observation into a falsifiable question for a smaller engine.

## 1. Read for a decision {#reading-for-a-decision}

Read the abstract for the problem and the proposed contribution. Then read the relevant figure, its caption and the methods that produced it. For a performance figure, write down the units, the operation, the workload, the hardware, the compiler or runtime and the time boundary. Identify the **baseline**, the comparison procedure against which improvement is judged. Check whether both variants begin with the same input placement and finish with the same result available to the caller.

Next read the limitations and look for the least favorable case. A reported improvement may be an observation on a particular size range. Its explanation may be a separate hypothesis about caches, allocation or scheduling. Write what the authors measured before summarizing why they think it happened.

## 2. Read a performance model {#read-a-performance-model}

Williams, Waterman and Patterson's *Roofline* technical report works through a bound for computation on multicore machines. Section 3 uses **operational intensity** in its stated sense of floating-point operations per byte of traffic to main memory after cache filtering. Its Figure 1 plots performance against that intensity. One ceiling comes from compute throughput. The other comes from multiplying memory bandwidth by intensity. Both constrain the attainable rate, and the smaller ceiling gives the bound. [Roofline technical report, section 3](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf#page=3)

For a by-hand example, let $P$ be a compute ceiling of 80 billion floating-point operations per second, $B$ a bandwidth ceiling of 20 billion bytes per second, and $I$ an intensity of 2 floating-point operations per byte at the measured memory interface. The bandwidth ceiling $BI$ is 40 billion operations per second, so the combined bound is 40 billion. Actual execution can be below that value. These inputs are illustrative values for the calculation.

Using this model on Deriva first requires defining the traffic boundary. The size of a logical tensor is useful for reasoning about allocations. Traffic at an actual memory interface also depends on cache behavior and the way operations access storage. On the checked Metal path, a fused kernel can remove an intermediate result from the program. A claim about device memory traffic would need evidence at that interface. [Memory Planning](/course/part-7/theory/05-memory-planning)

## 3. Write the claim boundary {#write-the-claim-boundary}

A **claim boundary** is the set of conditions for which the evidence supports the claim. Make a note with five fields.

| Field | What to extract |
| --- | --- |
| Claim | The observed effect, with its unit and the operation it applies to |
| Comparison | The baseline, variant and their common correctness criterion |
| Conditions | Inputs, layouts, precision, hardware, software and timing boundary |
| Evidence | The figure or table and the number and spread of observations, if reported |
| Open question | One condition you can vary and an outcome that would challenge your prediction |

For the CPU matrix experiment, a count of scalar multiplications captures part of the mathematical work. Two shapes may have equal counts and very different numbers of output row blocks. Ask whether the existing threshold chooses the lower measured median among the tested methods on both shapes. A case in which the other method has the lower median contradicts that prediction for that run. Repeated trials help show how stable the difference is. [Automatic Kernel Selection](/course/part-8/implementation-experiments/automatic-kernel-selection)

## Common misconceptions {#paper-misconceptions}

- A hardware ceiling predicts the time of an individual run.
- A promising graph establishes the same result for a different input layout, precision or platform.
- A benchmark figure identifies a cause even when it never varies or measures the proposed mechanism.

## Knowledge check {#paper-check}

**Conceptual.** What detail could make two reports of GPU latency incomparable even on the same device?

**Mathematical.** With the ceilings above, increasing $I$ to six gives what bound?

**Programming.** Which reference path would you keep when validating a custom forward kernel in this course?

**Investigation.** A paper says a fused kernel saves memory traffic. Name one observation that supports a narrower claim and one additional measurement needed for the traffic claim.

::: details Answers

One report might include upload and readback while the other starts with resident input and synchronizes after the last dispatch. At intensity six the bandwidth ceiling is 120 billion operations per second, so the compute ceiling of 80 billion sets the bound. Keep the CPU reference for value comparisons and use a justified tolerance for finite `f32` GPU results. Observing that no intermediate output buffer is created supports a statement about the program's allocations. To make a claim about traffic, measure the relevant interface or justify a traffic model for that interface and test its assumptions.
:::

## Completion criteria {#paper-completion}

- [ ] I can identify what a paper predicts and what it directly measures.
- [ ] I can reconstruct the comparison and state its claim boundary.
- [ ] I can propose a result that would change my interpretation.

## Next {#paper-next}

[Designing Experiments](/course/part-8/research-foundations/designing-experiments) turns your reading note into a runnable comparison.

New terms from this lesson: [Baseline](/glossary/#baseline), [Claim boundary](/glossary/#claim-boundary).

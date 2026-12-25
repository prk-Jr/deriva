---
track: research
lesson: Part VIII · Research Projects
next: false
status: available
prerequisites:
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
  - text: Reproducible Measurements
    link: /course/part-8/research-foundations/reproducible-measurements
companions:
  - text: Automatic Kernel Selection
    link: /course/part-8/implementation-experiments/automatic-kernel-selection
  - text: Custom GPU Kernels
    link: /course/part-8/implementation-experiments/custom-gpu-kernels
  - text: "Capstone: Iris Classifier"
    link: /course/part-8/implementation-experiments/iris-capstone
---

# Independent Research Projects

<LessonMeta />

Choose one question small enough to answer with a controlled comparison. Write down an outcome that would make you reject your prediction. A negative or inconclusive result is worth a careful report when the comparison remains valid and the record explains its limits.

## 1. Test where a CPU selection rule generalizes {#project-cpu-selection}

**Question.** Does a size-based selection rule choose the lower measured median between `Packed` and `ParallelPacked` on held-out shapes?

**Hypothesis.** Equal operation counts can hide different amounts of parallel work. In at least one pair of held-out shapes matched for $mkn$, where $m$, $k$ and $n$ are the matrix dimensions, the measured ranking will differ across shapes.

**Method.** First reproduce [Automatic Kernel Selection](/course/part-8/implementation-experiments/automatic-kernel-selection). Define a held-out set before timing. Change the output row count and balance the three dimensions to preserve $mkn$ across pairs where possible. If proposing a new rule, choose its parameters from a separate calibration set. Compare the default and both explicit methods on identical inputs and a fixed worker count. Use the CPU reference for correctness and the entry-point trace for method identity. Run the reference comparison outside the timed interval and keep warm-up separate from recorded trials. Record whether the interval includes the operation’s own validation. The provided runner includes the checks inside `matmul_with`.

**What would challenge the prediction?** Every predeclared pair has the same clear ranking within the tested conditions, or the spreads are too large to resolve a ranking reliably. The second result is inconclusive rather than evidence that shape never matters.

**Threats to validity.** A small fixture grid can miss transitions in row blocking and packing. Reused inputs can make timings differ from a caller with changing data. Worker count, machine load and caching can vary outcomes. Keep the benchmark rule separate from the engine's default until held-out evidence supports a recommendation.

## 2. Find the boundary of a custom forward kernel {#project-gpu-kernel}

**Question.** On the tested Metal backend, does the custom fused forward path pass a fixed finite-value contract across a wider shape set than the lesson's initial fixture?

**Hypothesis.** For admitted finite inputs, the fused `f32` path matches the independent CPU reference within a documented tolerance across the chosen shapes. Host checks report rejected inputs explicitly.

**Method.** Start from [Custom GPU Kernels](/course/part-8/implementation-experiments/custom-gpu-kernels). Compare the fused result with both the unfused GPU composition and the CPU reference. Choose sizes around the shader's declared workgroup width, including the boundary and one item past it. Add cancellation cases and finite inputs near the experiment's supported bounds. Specify the tolerance before running, with its scale tied to the expected arithmetic and input narrowing. Test non-finite rejection separately. Run hardware checks by opting in on Metal. Keep the experiment forward-only. [Mixed Precision](/course/part-7/theory/07-mixed-precision)

**What would challenge the prediction?** A finite admissible fixture whose result exceeds the tolerance, a wrong output shape, or an input outside the contract that reaches the shader without the intended error. Preserve the smallest fixture that reproduces any failure.

**Threats to validity.** The tested cases cover a limited input domain, device and software stack. GPU agreement with another GPU expression could hide a shared error, which is why the CPU comparison is independent. A change in logical intermediate allocations does not establish a latency change or measured memory traffic.

## 3. Turn an advanced topic into a comparison {#project-advanced-comparison}

For [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors), compare a small compressed sparse-row representation with a dense reference. Hold shape and stored nonzero count fixed, then change where entries occur. Record conversion time separately from repeated multiplication. A sparse path can use fewer value operations while accessing memory less regularly. Alternatively, use [Quantization](/course/part-8/advanced-theory/quantization) to compare fixed scaling rules on an identical held-out tensor set. Report saturation and reconstruction error separately. Here a calibration sample chooses a scale and a held-out sample evaluates it.

Start with a by-hand oracle small enough to verify. Write your success criterion before adding a faster candidate. In a numerical comparison include a failure condition for incorrect results even if the candidate saves time or space.

## 4. Deliver a replayable report {#project-deliverables}

| Artifact | Include |
| --- | --- |
| One-page proposal | Question, prediction, comparison, inputs, metric and result that would challenge the prediction |
| Runnable record | Source revision and changes, lockfile, exact build and launch commands, toolchain, device and worker count |
| Correctness evidence | Reference, shapes, tolerance or exactness policy, and failing fixtures retained |
| Measurements | Raw trials and order, units, boundaries, summary method and spread |
| Interpretation | Result tied to the stated hardware and workload, threats to validity, and one narrower follow-up |

Before sharing the report, ask another reader to reconstruct the comparison using the record. If they cannot tell whether a timing starts before upload or after it, fix the measurement description. If they challenge a too-broad conclusion, revise the wording or gather evidence over the missing conditions. The [research journal](/research-notes/) is the place to record the question, the attempt and the resulting next decision.

## Completion criteria {#project-completion}

- [ ] I stated my hypothesis and acceptance rule before running the comparison.
- [ ] I preserved reproducible commands, correctness evidence and raw observations.
- [ ] My conclusion names the tested conditions and distinguishes a finding from a proposed explanation.
- [ ] I can identify the next experiment most likely to change my conclusion.

## Finish the course and choose a follow-up {#course-finish}

You built numerical derivatives, a scalar and tensor autograd engine, and trainable neural networks. You then compared CPU kernels and a checked Metal forward path, ran graph optimizations, and saved model weights. Part VIII gives you a way to investigate a specific limit of that system with a controlled comparison.

For your next project, choose one question from this page. Start with the earlier lesson that supplies your reference and use its fixtures to verify correctness. Keep the experiment with the code and record the result in your [research journal](/research-notes/). Use [Learning Progress](/course/progress) to revisit a lesson where you need a prerequisite.

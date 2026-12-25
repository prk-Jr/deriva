---
track: research
lesson: Part VIII · Research Foundations 3
status: available
prerequisites:
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
  - text: Benchmarking
    link: /workshop/benchmarking
companions:
  - text: Independent Research Projects
    link: /course/part-8/research-projects/independent-research-projects
---

# Reproducible Measurements

<LessonMeta />

A measurement is reproducible in the practical sense used here when another reader can recover the comparison and rerun it under stated conditions. Different hosts can give different times. A useful record lets the reader distinguish a changed setup from variation in the same setup.

## Learning objectives {#reproduction-objectives}

- Keep enough evidence to identify the measured binary and workload.
- Recover the analysis from trial-level data.
- Separate replayable numerical checks from timing observations.

## 1. Record what actually ran {#record-what-ran}

An **experiment artifact** is a retained item that supports rerunning or auditing the experiment. Keep the source revision and any local changes, the lockfile, build command and profile, relevant environment variables, and the exact launch command. Record the device model, operating system, driver or backend when relevant, compiler version and worker count. Preserve input data, or preserve the generator and seed when it recreates the input. Share device model and software versions while keeping hostnames, machine identifiers, credentials and private paths out of artifacts intended for others.

From the learner workspace, record these versions alongside the exact example command:

```bash
rustc --version --verbose
cargo --version
```

If the learner workspace uses Git, also record its commit and whether it has modifications. The course repository and learner workspace are separate projects. Save the source you actually ran if commits are unavailable. Save an executable checksum alongside its name, build arguments and toolchain. The checksum identifies a specific binary. It is not a promise that recompilation on a different system produces the same bytes. For dependency resolution, Cargo's `--locked` requires the build to use the recorded lockfile without changing it. Record toolchain and profile separately because the lockfile does not capture them. [Cargo build options](https://doc.rust-lang.org/cargo/commands/cargo-build.html#manifest-options)

## 2. Preserve observations before summarizing {#preserve-observations}

Write one row per measured interval. Record the shape, method, trial, order and duration in a declared unit. Label discarded warm-up work separately. Allow a failed correctness test to stop the comparison and retain its input and diagnostics. If a run has an interruption or invalid sample, retain the row and explain its treatment.

The following is a schema example for a CSV file, with headers only:

```text
shape,method,trial,position,elapsed_ns,status
```

Rust's `Instant` measures intervals on the host using its monotonic clock abstraction. A GPU dispatch may finish after the host call returns. Include the synchronization point when measuring through completion. For short operations, a timed batch can make the interval easier to measure. Record the number of operations in each batch and avoid counting each constituent launch as its own independent observation. [Rust `Instant` documentation](https://doc.rust-lang.org/std/time/struct.Instant.html) · [GPU Profiling](/course/part-6/theory/10-gpu-profiling)

## 3. Recompute the summary {#recompute-the-summary}

Consider three illustrative paired observations, in microseconds.

| Trial | Baseline | Candidate | Baseline divided by candidate |
| --- | ---: | ---: | ---: |
| 1 | 90 | 75 | 1.2 |
| 2 | 180 | 120 | 1.5 |
| 3 | 100 | 100 | 1.0 |

The median paired ratio is 1.2. The ratio of the two marginal medians is $100/100=1.0$. Both answers describe a different summary of the same rows. State which one you report, and retain the rows so a reader can recompute it. In this example the baseline range is 90–180 microseconds and the candidate range is 75–120. The table is for hand calculation and does not report a timing experiment.

The course replays deterministic example stdout. Timed results live separately with their units, environment and boundaries. For a device-specific numerical check, record the fixture and tolerance even if one run happens to match the reference exactly. Preserving the contract lets later runs differ slightly while still being meaningful. [Hoefler and Belli, *Scientific Benchmarking of Parallel Computing Systems*](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf)

## Common misconceptions {#reproduction-misconceptions}

- A source commit alone identifies all build inputs.
- A lockfile captures the compiler version, thread count and launch arguments.
- Any summary of a set of ratios can replace the ratio of two summaries.

## Knowledge check {#reproduction-check}

**Conceptual.** Why should the source snapshot and executable checksum both be preserved?

**Mathematical.** What is the candidate median and range in the worked example?

**Programming.** Why save a launch command separately from a build command?

**Investigation.** A colleague gets different times with identical outputs. Which differences should you inspect first?

::: details Answers

The first supports rebuilding and code inspection. The second identifies the binary that supplied the measurements. The candidate median is 100 microseconds and its range is 75–120 microseconds. The launch command supplies runtime options such as the requested mode or case selector. Compare the time boundary, build profile, worker count, warm-up and input placement first. Then compare hardware and software and inspect the spread instead of demanding the same interval.
:::

## Completion criteria {#reproduction-completion}

- [ ] I have retained enough information to identify the executable and reconstruct the workload.
- [ ] Another reader can recompute my summary from the trial rows.
- [ ] I can explain which evidence belongs in a deterministic output check.

## Next {#reproduction-next}

Continue to [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation), which applies the same care to model accuracy on a small real dataset.

New term from this lesson: [Experiment artifact](/glossary/d-f#experiment-artifact).

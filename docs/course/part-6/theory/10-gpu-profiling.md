---
track: theory
lesson: Part VI · Theory lesson 10
status: available
prerequisites:
  - text: GPU Synchronization
    link: /course/part-6/theory/09-gpu-synchronization
companions:
  - text: CPU/GPU Backend Comparison
    link: /course/part-6/implementation/06-cpu-gpu-backend-comparison
---

# GPU Profiling

<LessonMeta />

Timing a GPU function from before submission until the Rust call returns can measure mostly host work. Timing until the result reaches a CPU tensor answers a different question than timing a pass on the GPU. Define the interval before drawing a conclusion about either backend.

## Learning objectives

- Choose and state a timing boundary for a comparison.
- Distinguish a CPU wall-clock interval from a GPU timestamp interval.
- Explain how to retain and interpret measurements for one device and workload.

## 1. Timing boundaries {#measurement-boundaries}

**Profiling** measures how execution time or resources are spent, often by separating stages. A comparison can use several host wall-clock intervals, each starting from an idle or explicitly prepared queue.

| Interval | Start and finish | Costs represented |
| --- | --- | --- |
| End to end | CPU tensor ready to begin upload until the CPU result returns | Layout traversal, narrowing, allocations, transfers, queue submission, compute, host wait and decode. |
| Resident inputs and output | After upload and completion of initialization through the computation and its host wait | Host preparation, dispatch and completion with no input upload or result readback in the interval. |
| Submit and return | Immediately around command preparation or submit | Host time at that call boundary only. The GPU may still be running. |
| Pass timestamp interval | Device timestamps at compute-pass boundaries | Elapsed interval according to device counters. It excludes host encoding and later query readback. |

The resident measurement here uses a host clock and a wait. It still includes allocation, command preparation, submission and waiting as enclosed by the code. Warming the pipeline and running the same workload before sampling separates cold shader compilation from steady-state measurements. Ensure earlier uploads have been submitted and have completed before the start of a resident sample. Compare CPU results for mathematical correctness separately from recording latency.

## 2. Device timestamp queries {#timestamps}

A timestamp query asks the device to write a clock reading at a command position. An adapter can advertise `TIMESTAMP_QUERY`, which must also be enabled on the device before use. A compute pass can write a start and an end index of a timestamp query set. Resolve the query set into a buffer, copy to a readable staging allocation, wait for completion, and decode the two `u64` readings.

Let $q_0$ and $q_1$ be those readings. With native wgpu, `Queue::get_timestamp_period()` gives $p$, the nanoseconds per tick. Convert the duration as $(q_1-q_0)p$ nanoseconds. For 200 ticks with a period of 5 nanoseconds, the interval is 1000 nanoseconds. The WebGPU API expresses resolved timestamps in nanoseconds, but native wgpu backends can need the explicit conversion. Timestamps have implementation-dependent resolution and sampling behavior. A measured pass interval is not a complete command-encoding, transfer or CPU visibility measurement. The runnable Part VI comparison uses host wall-clock intervals. [WebGPU timestamp queries](https://www.w3.org/TR/webgpu/#timestamp-query), [wgpu timestamp period](https://docs.rs/wgpu/30.0.2/wgpu/struct.Queue.html#method.get_timestamp_period).

## 3. Host measurement primitives {#timing-rust}

`std::time::Instant::now()` captures an opaque point on Rust's monotonic clock and `.elapsed()` returns a `Duration`. Convert with `as_secs_f64()` or keep integer duration units until presenting the samples. Start and stop around the exact operations whose costs the sample claims. Use a release build so an unoptimized host baseline does not skew the comparison. Use `std::hint::black_box` as a best-effort compiler hint when a benchmark otherwise discards a calculated value. The timing helper's `impl FnOnce() -> Result<T, E>` calls one fallible operation while allowing it to borrow the current tensors or the mutable GPU context. Check the result before recording a duration. Stop the timer before consuming and dropping the returned value when the experimental boundary excludes destruction. [Rust Instant](https://doc.rust-lang.org/std/time/struct.Instant.html).

Repeat after warm-up. A median is the middle value after sorting, or the mean of the two central values for an even number of readings. Record spread, sample count, shape, numeric type, backend, profile, toolchain and measurement boundary. Changing one variable at a time helps attribute a difference. Capturing actual output separately keeps nondeterministic values out of exact-output verification blocks.

## 4. Interpret measurements within their boundaries {#interpreting-results}

For comparable workloads let $T_c$ be CPU time and $T_g$ be GPU time. Speedup is $T_c/T_g$. If one side includes transfers while the other assumes an existing array, that is a valid application-level comparison only when those boundaries reflect a real caller's costs. Conversely, comparing an end-to-end CPU operation to a GPU pass alone cannot establish end-to-end speedup.

The Part III CPU reference works in `f64` and the shaders in `f32`. A comparison of these paths measures their behavior as implemented with different precision and algorithms. It cannot isolate the processor architecture alone. Report the observed times and precision together. An exact integer fixture can catch coordinate errors, while ordinary floats need tolerances and interpretation appropriate to their operation. Actual transfer and timing samples are in [Transfer Overhead Experiments](/course/part-6/practice/experiments).

## Key ideas {#key-ideas}

- Define the timing boundary first: end to end, resident inputs and output, submit and return, or a device pass timestamp interval each include different costs.
- Warm the pipeline and run the workload before sampling, so cold shader compilation stays out of steady-state measurements.
- A timestamp query must be enabled on the device. With native wgpu the pass duration is $(q_1-q_0)p$ nanoseconds, and it excludes host encoding, transfers and readback.
- Host timing uses `Instant::now()` and `.elapsed()` in a release build, around exactly the operations the sample claims.
- Repeat after warm-up, and record spread, sample count, shape, numeric type, backend, profile, toolchain and measurement boundary.
- Speedup is $T_c/T_g$. If one side includes transfers and the other does not, the comparison is valid at application level only when those boundaries reflect a real caller's costs. The CPU path uses `f64` and the shaders `f32`, so the comparison cannot isolate the processor architecture alone.

## Common misconceptions

- **“Stopping the timer at `submit` measures shader completion.”** A host interval ending there measures submission. A completion interval needs an explicit wait.
- **“A timestamp around a GPU pass includes uploading and downloading tensors.”** It measures the device interval between the recorded timestamp points. Report host transfers separately.
- **“One faster sample establishes a universal CPU/GPU crossover.”** Report repeated timings and their spread, along with the tested workload, hardware and timing boundary.

## Knowledge check

**Conceptual.** Why can resident GPU work have a lower measured host interval than the same operation end to end?

**Mathematical.** A pass spans 8000 ticks at 2.5 nanoseconds per tick. What interval does that report?

**Programming.** How can a host timer around only resident GPU work avoid measuring an earlier upload?

**Investigation.** Which data would you record if two passes have similar medians but one has a much wider spread?

::: details Answers

Resident inputs and outputs avoid data conversion and transfers inside the timed boundary. The timestamps span 20,000 nanoseconds, or 20 microseconds. Submit pending upload writes, wait, and start the timer after the queue work completes. Keep the raw samples and try repeated runs under the same conditions, recording workload, backend, background load and the exact sample boundary.
:::

## Completion criteria

- [ ] I can label every cost potentially included by a timer.
- [ ] I can explain feature negotiation and units for a timestamp query.
- [ ] I can compare documented timings without overgeneralizing across devices or precision.

## Next

[GPU Device Initialization](/course/part-6/implementation/01-gpu-device-initialization) continues the course.

New terms from this lesson: [Profiling](/glossary/n-r#profiling), [Timestamp query](/glossary/s-z#timestamp-query).

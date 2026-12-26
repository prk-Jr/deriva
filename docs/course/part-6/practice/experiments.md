---
title: Transfer Overhead Experiments
lesson: Part VI · Experiments
status: available
prerequisites:
  - text: CPU/GPU Backend Comparison
    link: /course/part-6/implementation/06-cpu-gpu-backend-comparison
---

# Transfer Overhead Experiments

An application with inputs already resident on the GPU starts at a different point from one that receives host tensors and needs a host result. Measure both jobs before comparing them with CPU execution. Keep the [timing boundaries](/course/part-6/theory/10-gpu-profiling#measurement-boundaries) beside your records.

## 1. Predict and hold the workload fixed

For vectors of 32, 4096 and 262144 values, predict the order of five host-wall measurements.

- **CPU.** One Part III `Tensor::try_add`, with a new f64 result.
- **Upload.** Pack and upload two f64 input tensors, then wait. This includes logical iteration, f32 conversion, staging and submissions.
- **Resident.** Add two already resident f32 tensors, allocate a resident result, and wait. This includes command creation, bindings and queue submission.
- **Readback.** Download one existing resident output. This includes staging, copy, wait, map and reconstruction of a host tensor.
- **End-to-end.** Upload both inputs, dispatch the add and download the result. The queue orders the submissions, and the readback waits at the end.

Write down which formula would count only the raw payload size. Each element occupies four GPU bytes, so two inputs plus one result amount to `12 × n` bytes at the API boundary. This is a count of logical payload bytes. Actual traffic and waiting can include other work.

## 2. Run release builds and retain each trial

Use the complete example from [CPU/GPU Backend Comparison](/course/part-6/implementation/06-cpu-gpu-backend-comparison). Run in a learner workspace on a machine with a GPU adapter. The reference results below are Metal results on an Apple M3; other backends and adapters give different timings.

```bash
cargo build --release -p deriva-gpu --example gpu_transfer_study
shasum -a 256 target/release/examples/gpu_transfer_study
target/release/examples/gpu_transfer_study | tail -n +2 > gpu-run-1.csv
target/release/examples/gpu_transfer_study | tail -n +2 > gpu-run-2.csv
target/release/examples/gpu_transfer_study | tail -n +2 > gpu-run-3.csv
```

The program's first line names the adapter (for example `Adapter: Apple M3`) and comes before the CSV header. `tail -n +2` drops that line, so each file starts with the header `n,trial,cpu_us,upload_us,resident_us,readback_us,end_to_end_us`. Record the adapter line in your journal; run the program once without `tail` to see it.

Each program first validates the CPU and GPU result at each size, which also warms the corresponding paths. There are five trials per size within each process. Device and pipeline initialization happen before the measurements. Every recorded phase ends with work complete. Group the 15 records per input size and boundary, then report the median, minimum and maximum. Use the [benchmarking workshop](/workshop/benchmarking) to record setup and noise.

## 3. Reference measurements

Measured on an Apple M3 with macOS 26.6.2, Rust 1.99.1, wgpu 30.0.2 and the release profile. Each entry is median [minimum, maximum] in microseconds over three process runs of five trials each. The precompiled binary was unchanged across the runs.

| Values per input | CPU | Upload | Resident | Readback | End-to-end |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.458 [0.333, 1.875] | 244.584 [206.292, 1842.875] | 281.000 [246.958, 505.583] | 197.458 [165.000, 380.417] | 370.417 [291.292, 2107.417] |
| 4096 | 2.042 [1.625, 3.791] | 235.625 [209.875, 876.459] | 294.791 [243.167, 1710.750] | 236.875 [209.083, 401.625] | 415.584 [380.667, 629.917] |
| 262144 | 212.000 [95.583, 540.250] | 2084.833 [1994.875, 2402.084] | 466.291 [369.959, 1989.375] | 1293.375 [1200.291, 2543.458] | 3327.584 [3079.625, 4339.791] |

For the three measured sizes (32, 4096 and 262144 elements), the end-to-end median was higher than the resident median. At each measured size, the sum of the three isolated GPU phase medians exceeded the end-to-end median. The isolated phases wait separately and use independent samples, while end-to-end waits at readback. These trials give no comparison at unmeasured sizes. The CPU and GPU also use different precisions and implementations.

## 4. Change one boundary and measure again

In a scratch copy of the example, compare the same resident computation with a chain of two adds that needs one readback at the end. Keep result validation outside the timed closure. Predict how much your resident and end-to-end measurements might change, then record the actual spread. If you change the workload size as well, do it in a separate run so you can attribute differences.

In your journal, record hardware, OS, Rust and wgpu versions, build profile, executable hash, input shape, precision, warmup, output validation, repetitions, boundaries and every observed interval. Note any overlap between timing ranges and identify one plausible follow-up measurement.

## Completion criteria

- [ ] Record all five boundaries over repeated runs or analyze the supplied reference measurements.
- [ ] Distinguish a resident host-wall measurement from a device timestamp.
- [ ] Explain why separately measured phases do not sum directly into the end-to-end measurement.

## Next

The [Part VI Checkpoint](./checkpoint) asks you to build and debug a resident computation.

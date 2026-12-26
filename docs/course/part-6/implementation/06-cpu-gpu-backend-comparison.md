---
track: implementation
lesson: Part VI · Implementation lesson 6
status: available
prerequisites:
  - text: "Matrix Multiplication Kernel"
    link: /course/part-6/implementation/05-matrix-multiplication-kernel
  - text: "CPU vs GPU Architecture"
    link: /course/part-6/theory/01-cpu-vs-gpu-architecture
  - text: "GPU Profiling"
    link: /course/part-6/theory/10-gpu-profiling
companions:
  - text: "CPU vs GPU Architecture"
    link: /course/part-6/theory/01-cpu-vs-gpu-architecture
  - text: "GPU Profiling"
    link: /course/part-6/theory/10-gpu-profiling
---

# CPU/GPU Backend Comparison

<LessonMeta />

Begin with a product you can verify by hand. Then time a separate elementwise addition workload at several sizes, keeping the measurement boundaries visible. The Part III CPU and Metal paths consume equivalent logical inputs through different representations.

## Learning objective

Compare a known CPU and GPU result, then distinguish the cost of a resident submission from the cost of getting a finished host answer.

## Before you start

| You need | Where it is explained |
| --- | --- |
| What is included in a CPU/GPU comparison | [Cost model](/course/part-6/theory/01-cpu-vs-gpu-architecture#cost-model) |
| Exact small checks and tolerance for rounded data | [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| Host measurement boundaries, `Instant`, and `black_box` | [Measurement boundaries](/course/part-6/theory/10-gpu-profiling#measurement-boundaries), [timing in Rust](/course/part-6/theory/10-gpu-profiling#timing-rust) |

## What you will build

Add `examples/gpu_compare.rs` and `examples/gpu_transfer_study.rs`. The first can run its CPU reference on a machine with no GPU adapter. The second explicitly opens the GPU for its measurements. These examples call the backends separately. Backend integration with the trainer or autograd is outside this milestone.

## Step 1 — Check a hand-computable product

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::from_vec` | Build small asymmetric integer matrices so transposed dimensions or a wrong cell are easy to spot. [Matrix indices](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| Part III `Tensor::matmul` | Compute the CPU reference before opening a GPU connection. |
| `to_vec` | Print values in logical order so the output can be compared with the mathematical result. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `std::env::args()` | Read owned process arguments starting with the executable name. [Backend boundary](/course/part-6/theory/01-cpu-vs-gpu-architecture#backend-boundary) |
| `nth(1)` | Select the first learner-supplied argument, since position zero holds the executable name. |
| `as_deref()` | Borrow the optional argument as `Option<&str>` to compare it with a string literal. |
| `Some("--cpu")` | Select the CPU-only path so the reference can run on a machine without a GPU adapter. |
| `Gpu::new` | Open the real device only after checking whether the learner requested CPU-only mode. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `upload` | Convert and copy both inputs to resident GPU storage. |
| Resident `Gpu::matmul` | Multiply the resident inputs on the device without intermediate downloads. |
| `download` | Recover the GPU result as a host tensor for value comparison. |
| `assert_eq!` | Require exact agreement because the small integer case and its intermediate products fit f32 exactly. |
| `Result<(), Box<dyn std::error::Error>>` | Hold errors from several subsystems in one CLI return type. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `?` | Abort when construction, compute or transfer fails because the example has no valid result to compare. |
| `println!` | Report the CPU shape and values and, when requested, the GPU values the learner should observe. |

Testing the GPU product against the GPU result from a second call would miss a consistent indexing error. Using only random, noninteger inputs with a loose tolerance would make it harder to diagnose a first mismatch. Automatically falling back to CPU when opening the GPU fails would conceal whether the GPU path actually executed.

::: code-group

```rust [crates/deriva-gpu/examples/gpu_compare.rs]
//! Compare a checked GPU product against the Part III CPU reference.

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])?;
    let cpu = a.matmul(&b)?;
    println!("CPU shape: {:?}", cpu.shape());
    println!("CPU values: {:?}", cpu.to_vec());
    if std::env::args().nth(1).as_deref() == Some("--cpu") {
        return Ok(());
    }

    let mut gpu = Gpu::new()?;
    let a = gpu.upload(&a)?;
    let b = gpu.upload(&b)?;
    let product = gpu.matmul(&a, &b)?;
    let actual = gpu.download(&product)?;
    assert_eq!(actual, cpu, "small integer example must be exact");
    println!("GPU values: {:?}", actual.to_vec());
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu]
CPU shape: [2, 2]
CPU values: [58.0, 64.0, 139.0, 154.0]
```

:::

With a GPU adapter run `cargo run --quiet -p deriva-gpu --example gpu_compare`. On the tested adapter, an Apple M3 with Metal, the executable printed:

```text
CPU shape: [2, 2]
CPU values: [58.0, 64.0, 139.0, 154.0]
GPU values: [58.0, 64.0, 139.0, 154.0]
```

## Step 2 — Time work that actually completed

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Instant::now()` | Sample the host's monotonic clock immediately before each measurement closure. [Timing in Rust](/course/part-6/theory/10-gpu-profiling#timing-rust) |
| `.elapsed()` | End the interval after the closure returns and before consuming its result. |
| `.as_secs_f64()` | Obtain seconds including the fractional part because the intervals can be short. |
| `* 1e6` | Convert seconds to the microseconds printed by the experiment. |
| `micros<T, E>` | Share one boundary helper across operations with different result and error types. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `FnOnce` | Invoke each measurement closure once because one call defines one trial interval. |
| `?` | Abort on a failed operation before printing its duration as a valid sample. |
| `black_box` | Give the optimizer a reason to retain the measured result without promising to eliminate all optimizer effects. |
| `drop` | Destroy that result after measuring so the destructor stays outside the helper's interval. |
| `Tensor::full` | Construct predictable operands once per size, outside the trial loop. [Measurement boundaries](/course/part-6/theory/10-gpu-profiling#measurement-boundaries) |
| `try_add` | Use the existing CPU reference and include allocation of its result. |
| `assert_eq!` | Verify the GPU result before measurement. The preceding GPU add also warms the pipeline before timing. |
| `Gpu::wait()` | Include completion for upload-only and resident-only measurements because they otherwise return before device work finishes. Mapping already waits in the download paths. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |
| Fixed size array | Run the same boundaries at three declared problem sizes. [Interpreting results](/course/part-6/theory/10-gpu-profiling#interpreting-results) |
| `1..=5` | Take five trials at each size so the report can show spread as well as a median. |
| `println!` | Record each complete trial as a CSV row after all five intervals are measured. |

Timing only a call to `gpu.add` would measure submission without a guaranteed finished shader. Device timestamps could isolate GPU execution but would omit the host-side transfer and validation costs this experiment asks about. Running each operation in a new process would add repeated startup and pipeline compilation to the cost of obtaining a ready result. One observation at each size would hide the spread visible in the repeated runs.

::: code-group

```rust [crates/deriva-gpu/examples/gpu_transfer_study.rs]
//! Host-wall measurements with explicit transfer and wait boundaries.

use std::{error::Error, hint::black_box, time::Instant};

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn micros<T, E>(run: impl FnOnce() -> Result<T, E>) -> Result<f64, E> {
    let start = Instant::now();
    let result = run()?;
    let time = start.elapsed().as_secs_f64() * 1e6;
    drop(black_box(result));
    Ok(time)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut gpu = Gpu::new()?;
    println!("Adapter: {}", gpu.adapter_info().name);
    println!("n,trial,cpu_us,upload_us,resident_us,readback_us,end_to_end_us");
    for n in [32, 4_096, 262_144] {
        let a = Tensor::full(&[n], 2.0)?;
        let b = Tensor::full(&[n], 3.0)?;
        let expected = a.try_add(&b)?;

        let resident_a = gpu.upload(&a)?;
        let resident_b = gpu.upload(&b)?;
        let resident_out = gpu.add(&resident_a, &resident_b)?;
        assert_eq!(gpu.download(&resident_out)?, expected);

        for trial in 1..=5 {
            let cpu = micros(|| a.try_add(&b))?;
            let upload = micros(|| -> Result<_, Box<dyn Error>> {
                let inputs = (gpu.upload(&a)?, gpu.upload(&b)?);
                gpu.wait()?;
                Ok(inputs)
            })?;
            let resident = micros(|| -> Result<_, Box<dyn Error>> {
                let result = gpu.add(&resident_a, &resident_b)?;
                gpu.wait()?;
                Ok(result)
            })?;
            let readback = micros(|| gpu.download(&resident_out))?;
            let end_to_end = micros(|| -> Result<_, Box<dyn Error>> {
                let left = gpu.upload(&a)?;
                let right = gpu.upload(&b)?;
                let result = gpu.add(&left, &right)?;
                Ok(gpu.download(&result)?)
            })?;
            println!(
                "{n},{trial},{cpu:.3},{upload:.3},{resident:.3},{readback:.3},{end_to_end:.3}"
            );
        }
    }
    Ok(())
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-gpu
cargo test -p deriva-gpu -- --ignored --nocapture
cargo build --release -p deriva-gpu --example gpu_transfer_study
target/release/examples/gpu_transfer_study
```

If you have set `CARGO_TARGET_DIR`, the program is under that directory instead of `./target`.

The ignored test command executes all hardware checks included in the implementation lessons. The timing program prints an adapter line, one CSV header and 15 rows. The header is:

```text
n,trial,cpu_us,upload_us,resident_us,readback_us,end_to_end_us
```

The [transfer experiment](../practice/experiments) gives measured medians and the range across separate runs. Timing rows vary with input size and machine state. The resident column still includes host work and a completion wait.

## Experiment and debugging

Mark in each closure where its timer starts and where work is guaranteed complete. A resident timer omitting `wait` and a wall timer including compilation answer different questions. If the CPU and GPU product disagree, compare shapes and logical iteration order first, then distinguish an indexing error from f32 rounding with the small integer case.

## Completion criteria

- [ ] Recompute one cell of the product and compare the CPU and GPU output.
- [ ] Identify which benchmarks contain packing, queuing, dispatch, mapping and host reconstruction.
- [ ] Collect repeated runs and describe their spread using the practice experiment.

## Next

[GPU Exercises](../practice/exercises) tests your numerical and execution reasoning before the transfer experiment and checkpoint.

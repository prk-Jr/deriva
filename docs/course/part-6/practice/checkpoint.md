---
title: Part VI Checkpoint
lesson: Part VI · Checkpoint
status: available
prerequisites:
  - text: CPU/GPU Backend Comparison
    link: /course/part-6/implementation/06-cpu-gpu-backend-comparison
---

# Part VI Checkpoint

Use the learner workspace from the six implementation lessons. Explain the contracts first, then implement the operation before revealing the reference. Checking it against a real adapter requires a GPU adapter: Metal on macOS, Vulkan on Linux, or Vulkan or DX12 on Windows.

## 1. Explain without documentation

1. Distinguish a backend, adapter, device and queue.
2. For a 65-element input, explain the difference between the elementwise tail return and the reduction tail's zero value.
3. Show how both matrix barriers protect shared tile storage and which invocations reach them.
4. Explain three observations from the raw shader probe and how the checked path handles each.
5. Trace the synchronization from a queued copy to receiving the mapped bytes. Explain why the channel receive follows the device poll.
6. Say what is included in a resident wall-clock measurement and how it differs from an end-to-end measurement.

::: details Self-check

A backend is the native API wgpu drives (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows), an adapter describes the chosen GPU, the device creates its resources, and the queue orders submissions. The elementwise tail can return because its work has no local barrier. Reduction must supply zeros and still rendezvous. The matrix load barrier makes the tile readable, and the second waits for readers before overwrite. The tested raw tanh produced NaN for several large positives, while the shader NaN predicate flag and max returned zero for NaN. The checked kernel uses a bounded exponent and accepts only finite CPU inputs under the lesson caps. Mapping staging memory requires copy completion followed by callback delivery. A poll can make work complete while another thread is carrying out the callback. Resident measurements start with device inputs and include host command setup, submission and completion. End-to-end starts and ends with host tensors.

:::

## 2. Implement a resident squared norm

Write `crates/deriva-gpu/tests/squared_norm/mod.rs`, defining

```rust
pub fn squared_norm(gpu: &mut Gpu, x: &GpuTensor) -> Result<GpuTensor, ComputeError>
```

Return the sum of squared values as one resident scalar. Preserve the crate's admission errors if any intermediate bound is rejected. Verify a mixed-sign input, a 65-element tail, an empty input and an out-of-contract intermediate.

A file in a subfolder of `tests/` is not a test program of its own. The **acceptance test file** below declares yours with `mod squared_norm;` and checks those four cases through your function. Its tests need a physical adapter, so they are ignored unless you ask for them. Save it next to the folder and run:

::: code-group

```rust [crates/deriva-gpu/tests/checkpoint_squared_norm.rs]
//! Acceptance tests for the Part VI checkpoint: a resident squared norm.
//!
//! Your solution goes in `tests/squared_norm/mod.rs` and must define
//! `pub fn squared_norm(gpu: &mut Gpu, x: &GpuTensor) -> Result<GpuTensor, ComputeError>`.
//! The tests need a physical adapter, so they are ignored by default.

mod squared_norm;

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;
use squared_norm::squared_norm;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn squared_norm_checks_signs_tails_and_empty_identity() {
    let mut gpu = Gpu::new().unwrap();
    let mut tail = vec![1.0; 64];
    tail.push(3.0);
    for (host, expected) in [
        (Tensor::vector(&[3.0, -3.0]), 18.0),
        (Tensor::vector(&tail), 73.0),
        (Tensor::zeros(&[2, 0]).unwrap(), 0.0),
    ] {
        let resident = gpu.upload(&host).unwrap();
        let result = squared_norm(&mut gpu, &resident).unwrap();
        assert!(result.shape().is_empty());
        assert_eq!(gpu.download(&result).unwrap().item().unwrap(), expected);
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn squared_norm_propagates_admission_error() {
    let mut gpu = Gpu::new().unwrap();
    let value = (1_u64 << 30) as f64;
    let resident = gpu.upload(&Tensor::scalar(value)).unwrap();
    assert!(matches!(
        squared_norm(&mut gpu, &resident),
        Err(ComputeError::ArithmeticRange { .. })
    ));
}
```

:::

```bash
cargo test -p deriva-gpu --test checkpoint_squared_norm
cargo test -p deriva-gpu --test checkpoint_squared_norm -- --ignored
```

The first command only checks that your file compiles against the tests and reports the two hardware tests as ignored. The second runs them on the adapter.

:::: details Verified reference

| Primitive or library API | Why the reference or its acceptance tests use it |
| --- | --- |
| `&mut Gpu`, borrowed `&GpuTensor`, `Gpu::mul` and `Gpu::sum` | Reuse the same connection and chain both passes without upload or readback between them. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors), [ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Result<GpuTensor, ComputeError>` and `?` | Expose the first admission failure and preserve scalar residency in the success case. A float sentinel would conflate an error with a value. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `vec![1.0; 64]`, `push(3.0)`, and exact `assert_eq!` | Give the last invocation a contribution of 9 so losing it changes the exact result. A length of 64 would miss the tail. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `shape().is_empty()`, `item()`, `matches!` and an ignored hardware test | Distinguish rank zero from a one-element vector, confirm the expected f64 value after readback, and check the specific range error after squaring. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests), [reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |

Computing a CPU norm after downloading would introduce a transfer and a different arithmetic path. A fused norm shader could avoid the intermediate buffer, but would need its own arithmetic-envelope and reduction proof. The reference keeps the two existing stage boundaries visible.

::: code-group

```rust [crates/deriva-gpu/tests/squared_norm/mod.rs]
//! Part VI checkpoint reference: a resident squared Euclidean norm.
//!
//! `tests/checkpoint_squared_norm.rs` declares this file with
//! `mod squared_norm;` and calls [`squared_norm`].

use deriva_gpu::{ComputeError, Gpu, GpuTensor};

/// The sum of the squares of `x`, as a resident rank-0 tensor.
///
/// # Errors
///
/// The first admission error from either pass, unchanged.
pub fn squared_norm(gpu: &mut Gpu, x: &GpuTensor) -> Result<GpuTensor, ComputeError> {
    let squares = gpu.mul(x, x)?;
    gpu.sum(&squares)
}
```

:::

With this file and the acceptance file in place, the first command above reported the two hardware tests ignored, and the second ran on a physical Apple M3 and passed both. The exact scalar values for the mixed-sign, tail and empty cases were `18.0`, `73.0` and `0.0`. Squaring the submitted `2^30` input is allowed, but its product bound exceeds the reduction operand cap, so the chain returns `ComputeError::ArithmeticRange`. CI has no GPU: it compiles both files and checks them with rustfmt and clippy, but does not run the ignored tests.

::::

## 3. Diagnose two wrong results

Try each change to the reference in a scratch copy, run `cargo test -p deriva-gpu --test checkpoint_squared_norm -- --ignored`, and restore it after the run. For the first, sum the input first and multiply the scalar by itself. For the second, run ReLU on the input before squaring and summing. Predict the first failing input for each variant.

::: details Observed diagnosis

Summing before squaring returns 0 for `[3.0, -3.0]`, where `squared_norm_checks_signs_tails_and_empty_identity` requires 18. `squared_norm_propagates_admission_error` fails too: the sum of $2^{30}$ has bound $2^{31}$, which is admitted, so the large scalar returns `Ok` instead of the expected refusal. Both tests fail.

Applying ReLU before squaring returns 9 for the same input, so the same test fails. A negative element contributes a positive square to the norm. Restoring multiplication before reduction and removing the activation makes the checks pass.

:::

## 4. Justify the architecture

Explain the costs of reusing Part III shapes, keeping GPU buffers resident, checking finite values before upload, using an explicit arithmetic cap, and using host-wall timing with a completion wait.

::: details Review guide

Keeping host tensor semantics preserves noncontiguous views and rank while packing adds a copy and converts precision. Residence avoids repeated readback but requires same-owner validation and enough device storage. Host rejection preserves the NaN error on the observed path. The carried magnitude is conservative and can refuse otherwise representable later work, buying headroom for finite arithmetic without scanning the device. Waiting inside a resident timing measures completed work and includes synchronization overhead. Silent fallback or an unqualified speed comparison would obscure those boundaries.

:::

## Completion criteria

- [ ] Explain the queue, tail, barrier and numerical contracts aloud.
- [ ] Implement the resident squared norm and pass the acceptance tests on a real GPU adapter.
- [ ] Run both wrong variants and explain each diagnosed failure.
- [ ] Defend a design choice and name the cost it imposes.

## Next

Continue to [Execution Engines](/course/part-7/theory/01-execution-engines).

Review your experiment journal and close this checkpoint before connecting the engine’s subsystems in Part VII.

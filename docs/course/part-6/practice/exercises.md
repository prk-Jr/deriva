---
title: GPU Exercises
lesson: Part VI · Practice
status: available
prerequisites:
  - text: CPU/GPU Backend Comparison
    link: /course/part-6/implementation/06-cpu-gpu-backend-comparison
---

# GPU Exercises

Work through each prediction before reading the answer. The exact shape and numerical contracts are in the [kernel theory](/course/part-6/theory/06-gpu-kernels#float-contract).

## 1. Draw the bindings and transfer path

Sketch a host f64 tensor, a packed f32 storage buffer, its resident result, readback staging, and a new host tensor. Add arrows for every transfer. Which call submits work and which events make the result readable?

::: details Answer

Upload converts logical values and submits the queue write. Compute reads the input storage and writes the resident result. Download submits a copy into the staging buffer, asks to map it, waits for the device and receives map completion. The mapped view supplies bytes copied into host-owned memory before unmapping. A new f64 tensor is reconstructed from those f32 values. Consecutive compute passes on one queue can consume resident results without host copies.

:::

## 2. Count work and padding

A flat operation adds two vectors with 130 values each. How many workgroups does `@workgroup_size(64)` need? Name the valid global indices assigned to the final group and count the padded invocations. Then reduce the same length to a scalar.

::: details Answer

Three groups cover indices 0–191. The final group owns valid indices 128 and 129 and 62 padded positions. An elementwise kernel returns before touching storage for those 62 positions. A reduction supplies zeros for them and still executes every barrier. The first reduction pass writes three partials. One more group reduces those partials to one scalar.

:::

## 3. Predict two different empty products

Write the result shapes and counts for `[0, 3] × [3, 5]` and `[2, 0] × [0, 3]`. Then find the output dispatch for nonempty `[9, 17] × [17, 11]` with 8-by-8 tiles.

::: details Answer

The first product is shape `[0, 5]` and has no cell. The second is shape `[2, 3]` with six zero cells because each cell is an empty sum. The nonempty product launches two groups across x and two down y, accounting for 16-by-16 padded output positions. There are three strips in the inner dimension because 17 spans two whole strips and one entry into the third. Every lane in a group reaches the two barriers in each strip.

:::

## 4. Predict and run the numerical checks

Predict the first cell for the example matrices `[[1,2,3],[4,5,6]]` and `[[7,8],[9,10],[11,12]]`. Would you expect the same bit-level comparison to pass after multiplying every left input by `0.013`? For the float probe, explain what the checked path should do with host NaN and large finite inputs.

```bash
cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu
cargo run --quiet -p deriva-gpu --example gpu_compare
cargo test -p deriva-gpu --test metal_elementwise -- --ignored
cargo test -p deriva-gpu --lib observes_raw_tanh_nan_predicate_and_max -- --ignored --nocapture
```

::: details Answer

The first dot product is `1*7 + 2*9 + 3*11 = 58`. The reference execution printed `[58.0, 64.0, 139.0, 154.0]` on both paths. The fractional case can differ because the device rounds inputs to f32 and uses a different arithmetic path. The transfer guard returns an error for host NaN before writing a buffer. Stable tanh saturates near ±1 for sufficiently large finite positive and negative inputs. On the tested Apple M3, raw WGSL tanh gave NaN on several large positive inputs, and the raw NaN predicate flag and max both returned zero for NaN. These measurements are local to that shader and toolchain.

:::

## 5. Follow a carried bound

Upload a scalar `2^49`, multiply it by itself and pass the result to ReLU. Can you feed that output to `gpu.add`? Could you feed it to `gpu.tanh`? Explain why f32 representability is a different question than arithmetic admission.

::: details Answer

The product is `2^98` and remains finite. The carried bound from multiplication is approximately `2^99` and ReLU retains it. Addition requires operand bounds at most `2^49`, so it rejects the operand. Stable tanh admits the resident result and returns 1 for this positive input on the observed adapter. The stricter arithmetic limit leaves room for future intermediate operations and rounding. The test `validates_shape_range_and_ownership` covers this chain.

:::

## Writing GPU code {#writing-gpu-code}

The next sections ask you to write code, in two progressions: host-side planning that predicts what the device will do, then resident computations composed from the crate's kernels. Each progression starts with a worked example, then a faded version with parts missing, then a task from scratch.

Each task gives a complete acceptance-test file under `crates/deriva-gpu/tests/`. The test file loads your solution from `crates/deriva-gpu/tests/exercises/` with a `#[path]` attribute; Cargo does not treat that folder as a test of its own. Paste the acceptance file, write the solution, then run both commands shown.

Tests that need a GPU adapter are marked `#[ignore]`, like the lessons' hardware tests. The first command runs everything else, on any machine; each task has at least one such test that checks your own code against known values. The second command, with `-- --ignored`, runs the hardware tests on a machine with a GPU adapter (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows); the reference results come from an Apple M3.

Only the public API is available from a test crate: `Gpu::upload`, `download`, `add`, `mul`, `relu`, `tanh`, `sum`, `matmul`, `GpuTensor::shape`, `len`, `magnitude_bound`, and the error types. There is no subtraction, broadcasting or scalar multiply on the device.

## 6. Worked example: count workgroups and padding {#worked-workgroups}

Exercise 2 counted the workgroups for 130 values by hand. This file writes the count as two functions, tests them on the host, and checks on the device that an addition of 130 values is correct in its final, partly padded group.

::: code-group

```rust [crates/deriva-gpu/tests/exercise_workgroups.rs]
//! Worked example: workgroup counts and padded invocations.

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

/// Workgroups needed so that `groups * width >= len`.
fn workgroups(len: usize, width: usize) -> usize {
    len.div_ceil(width)
}

/// Invocations launched past the last valid index.
fn padded_invocations(len: usize, width: usize) -> usize {
    workgroups(len, width) * width - len
}

#[test]
fn counts_for_the_course_width() {
    assert_eq!((workgroups(130, 64), padded_invocations(130, 64)), (3, 62));
    assert_eq!((workgroups(64, 64), padded_invocations(64, 64)), (1, 0));
    assert_eq!((workgroups(65, 64), padded_invocations(65, 64)), (2, 63));
    assert_eq!((workgroups(0, 64), padded_invocations(0, 64)), (0, 0));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn the_final_partial_group_writes_only_valid_indices() {
    let mut gpu = Gpu::new().unwrap();
    let left: Vec<f64> = (0..130).map(f64::from).collect();
    let a = gpu.upload(&Tensor::vector(&left)).unwrap();
    let b = gpu.upload(&Tensor::ones(&[130]).unwrap()).unwrap();
    let resident = gpu.add(&a, &b).unwrap();
    let sum = gpu.download(&resident).unwrap();
    assert_eq!(sum.len(), 130);
    assert_eq!(sum.to_vec()[128..], [129.0, 130.0]);
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_workgroups
cargo test -p deriva-gpu --test exercise_workgroups -- --ignored
```

The first command passes one test and reports one ignored. On the reference Apple M3 the second passed the hardware test. The values 0 to 129 plus one are small integers, exact in `f32`, so exact equality is a fair check. The test reads only the last two results, the ones computed by the third group.

## 7. Faded: plan the passes of a sum {#faded-sum-passes}

`Gpu::sum` reduces in passes. Each pass turns `len` values into `ceil(len / 64)` partial sums, and it stops after the pass that writes one value. An empty input needs no pass at all. Write `sum_passes`, which returns the number of values each pass writes.

Here is `crates/deriva-gpu/tests/exercises/sum_passes.rs` with the loop missing.

```rust
//! The output length of every pass of the hierarchical sum.

/// Lengths written by each pass, ending with 1. Empty input: no pass.
pub fn sum_passes(len: usize, width: usize) -> Vec<usize> {
    let mut passes: Vec<usize> = Vec::new();
    let mut current = len;
    // TODO: while there is something to reduce, record the number of
    // workgroups for `current` values and continue with that many.
    // Stop after recording a pass of 1.
    todo!("reduce {current} values into {passes:?}")
}
```

::: code-group

```rust [crates/deriva-gpu/tests/exercise_sum_passes.rs]
//! Acceptance tests for the reduction pass planner.

#[path = "exercises/sum_passes.rs"]
mod sum_passes;

use deriva_gpu::{Gpu, MAX_ELEMENTS};
use deriva_tensor::Tensor;
use sum_passes::sum_passes;

#[test]
fn pass_lengths_for_the_course_width() {
    assert_eq!(sum_passes(0, 64), Vec::<usize>::new());
    assert_eq!(sum_passes(1, 64), [1]);
    assert_eq!(sum_passes(64, 64), [1]);
    assert_eq!(sum_passes(65, 64), [2, 1]);
    assert_eq!(sum_passes(130, 64), [3, 1]);
    assert_eq!(sum_passes(4097, 64), [65, 2, 1]);
    assert_eq!(sum_passes(MAX_ELEMENTS, 64), [16384, 256, 4, 1]);
}

#[test]
fn other_widths() {
    assert_eq!(sum_passes(9, 2), [5, 3, 2, 1]);
    assert_eq!(sum_passes(1000, 1000), [1]);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn a_three_pass_sum_returns_one_exact_scalar() {
    let mut gpu = Gpu::new().unwrap();
    let ones = gpu.upload(&Tensor::ones(&[4097]).unwrap()).unwrap();
    let total = gpu.sum(&ones).unwrap();
    assert!(total.shape().is_empty());
    assert_eq!(gpu.download(&total).unwrap().item(), Some(4097.0));
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_sum_passes
cargo test -p deriva-gpu --test exercise_sum_passes -- --ignored
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-gpu/tests/exercises/sum_passes.rs]
//! The output length of every pass of the hierarchical sum.

/// Lengths written by each pass, ending with 1. Empty input: no pass.
pub fn sum_passes(len: usize, width: usize) -> Vec<usize> {
    let mut passes = Vec::new();
    let mut current = len;
    while current > 0 {
        current = current.div_ceil(width);
        passes.push(current);
        if current == 1 {
            break;
        }
    }
    passes
}
```

:::

A loop condition of `current > 1` looks natural but is wrong twice: it skips the single pass that a 1-element input still needs, and it would make the planner agree with an implementation that downloads an unreduced input. The device sum of 4097 ones is exact because every partial is an integer far below $2^{24}$, where `f32` stops representing every integer.

::::

## 8. From scratch: predict the carried bounds {#scratch-bounds}

Every `GpuTensor` carries a conservative bound on its magnitudes, and every arithmetic kernel refuses an operand whose bound exceeds $2^{49}$ ([magnitude bounds](/course/part-6/theory/06-gpu-kernels#range-validation)). Write `crates/deriva-gpu/tests/exercises/bounds.rs` with these functions, so that you can predict an admission error before running anything. Let $\mu$ be `f32::MIN_POSITIVE as f64` (the margin the crate adds for subnormal rounding).

| Function | Rule |
| --- | --- |
| `upload_bound(&Tensor) -> f64` | the largest magnitude after rounding each value to `f32`; 0 for an empty tensor |
| `add_bound(a, b)` | $2(a + b) + \mu$ |
| `mul_bound(a, b)` | $2ab + \mu$ |
| `relu_bound(x)` and `tanh_bound()` | $x$, and 2 |
| `sum_bound(len, x)` | $2 \cdot len \cdot x + \mu$, or 0 when `len` is 0 |
| `admitted(bound) -> bool` | whether an arithmetic kernel accepts an operand with this bound |

These rules are read from the lessons' source, `transfer.rs`, `elementwise.rs` and `reduction.rs`. The acceptance test checks your predictions against the bounds the device crate really attaches, bit for bit.

::: code-group

```rust [crates/deriva-gpu/tests/exercise_bounds.rs]
//! Acceptance tests for carried magnitude-bound predictions.

#[path = "exercises/bounds.rs"]
mod bounds;

use bounds::{add_bound, admitted, mul_bound, relu_bound, sum_bound, tanh_bound, upload_bound};
use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

const P49: f64 = (1_u64 << 49) as f64;

#[test]
fn upload_bounds_round_to_f32_first() {
    assert_eq!(upload_bound(&Tensor::vector(&[3.0, -4.5])), 4.5);
    assert_eq!(upload_bound(&Tensor::vector(&[0.1])), f64::from(0.1_f32));
    assert_eq!(upload_bound(&Tensor::zeros(&[0]).unwrap()), 0.0);
}

#[test]
fn the_exercise_5_chain_is_predicted_on_the_host() {
    let product = mul_bound(P49, P49);
    assert_eq!(product, 2.0_f64.powi(99));
    assert!(!admitted(product), "add must refuse the product");
    assert!(admitted(P49));
    assert!(
        !admitted(P49 * (1.0 + f64::EPSILON)),
        "just above the limit"
    );
    assert!(!admitted(relu_bound(product)), "ReLU keeps the bound");
    assert!(admitted(tanh_bound()), "tanh resets it");
    assert_eq!(sum_bound(0, 5.0), 0.0);
    assert_eq!(sum_bound(3, 1.0), 6.0 + f64::from(f32::MIN_POSITIVE));
    assert_eq!(add_bound(1.0, 2.0), 6.0 + f64::from(f32::MIN_POSITIVE));
    // With zero bounds nothing absorbs the margin, so its position shows.
    let margin = f64::from(f32::MIN_POSITIVE);
    assert_eq!((add_bound(0.0, 0.0), mul_bound(0.0, 0.0)), (margin, margin));
    assert_eq!(sum_bound(4, 0.0), margin);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn predictions_match_the_device_crate_bit_for_bit() {
    let mut gpu = Gpu::new().unwrap();
    let host_a = Tensor::vector(&[0.1, -3.0, 2.5]);
    let host_b = Tensor::vector(&[1.0, 7.25, -0.5]);
    let a = gpu.upload(&host_a).unwrap();
    let b = gpu.upload(&host_b).unwrap();
    let (ba, bb) = (upload_bound(&host_a), upload_bound(&host_b));
    assert_eq!(a.magnitude_bound().to_bits(), ba.to_bits());

    let sum = gpu.add(&a, &b).unwrap();
    assert_eq!(sum.magnitude_bound().to_bits(), add_bound(ba, bb).to_bits());
    let product = gpu.mul(&a, &sum).unwrap();
    let expected = mul_bound(ba, add_bound(ba, bb));
    assert_eq!(product.magnitude_bound().to_bits(), expected.to_bits());
    let rectified = gpu.relu(&product).unwrap();
    assert_eq!(
        rectified.magnitude_bound().to_bits(),
        relu_bound(expected).to_bits()
    );
    let squashed = gpu.tanh(&product).unwrap();
    assert_eq!(squashed.magnitude_bound(), tanh_bound());
    let total = gpu.sum(&product).unwrap();
    assert_eq!(
        total.magnitude_bound().to_bits(),
        sum_bound(3, expected).to_bits()
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn a_refused_operand_reports_the_predicted_bound() {
    let mut gpu = Gpu::new().unwrap();
    let edge = gpu.upload(&Tensor::scalar(P49)).unwrap();
    let product = gpu.mul(&edge, &edge).unwrap();
    match gpu.add(&product, &edge) {
        Err(ComputeError::ArithmeticRange { bound }) => {
            assert_eq!(bound.to_bits(), mul_bound(P49, P49).to_bits());
        }
        Err(other) => panic!("expected an arithmetic range error, got {other}"),
        Ok(_) => panic!("expected an arithmetic range error, got a result"),
    }
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_bounds
cargo test -p deriva-gpu --test exercise_bounds -- --ignored
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-gpu/tests/exercises/bounds.rs]
//! Host-side predictions of the magnitude bounds that `deriva-gpu` carries.

use deriva_tensor::Tensor;

/// The margin added for subnormal rounding.
const MARGIN: f64 = f32::MIN_POSITIVE as f64;
/// The largest operand bound an arithmetic kernel accepts.
const LIMIT: f64 = (1_u64 << 49) as f64;

/// Largest magnitude after rounding to `f32`; 0 if empty.
pub fn upload_bound(host: &Tensor) -> f64 {
    host.iter()
        .map(|x| f64::from((x as f32).abs()))
        .fold(0.0, f64::max)
}

/// Bound on the result of an element-wise addition.
pub fn add_bound(a: f64, b: f64) -> f64 {
    2.0 * (a + b) + MARGIN
}

/// Bound on the result of an element-wise product.
pub fn mul_bound(a: f64, b: f64) -> f64 {
    2.0 * a * b + MARGIN
}

/// ReLU never increases a magnitude.
pub fn relu_bound(x: f64) -> f64 {
    x
}

/// The bounded tanh is attached a fixed bound.
pub fn tanh_bound() -> f64 {
    2.0
}

/// Bound on a sum of `len` values bounded by `x`.
pub fn sum_bound(len: usize, x: f64) -> f64 {
    if len == 0 {
        0.0
    } else {
        2.0 * len as f64 * x + MARGIN
    }
}

/// Whether an arithmetic kernel accepts an operand with this bound.
pub fn admitted(bound: f64) -> bool {
    bound <= LIMIT
}
```

:::

`f64::max` would ignore a NaN, but `upload` refuses NaN before computing any bound, so it never meets one here. The bit-level comparison works because the predictions apply the same roundings as the crate. Multiplying by 2 is exact, so `a * b * 2.0` would give the same bits as `2.0 * a * b`; moving the margin inside, as in `2.0 * (a + b + MARGIN)`, would not: for two zero bounds it gives $2\mu$ instead of $\mu$. On the reference Apple M3 both hardware tests passed.

::::

## 9. Worked example: a resident dot product {#worked-gpu-dot}

A dot product is a product followed by a sum, both resident on the device. The file pairs it with a host reference written with `deriva-tensor`. The host test runs everywhere; the hardware test compares the two.

::: code-group

```rust [crates/deriva-gpu/tests/exercise_gpu_dot.rs]
//! Worked example: a resident dot product and its host reference.

use deriva_gpu::{ComputeError, Gpu, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// The host reference: equal shapes, then the sum of the products.
fn host_dot(a: &Tensor, b: &Tensor) -> Result<f64, TensorError> {
    if a.shape() != b.shape() {
        return Err(TensorError::ShapeMismatch {
            op: "dot",
            left: a.shape().to_vec(),
            right: b.shape().to_vec(),
        });
    }
    Ok(a.try_mul(b)?.sum())
}

/// Two passes on the device, no readback in between.
fn gpu_dot(gpu: &mut Gpu, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
    let products = gpu.mul(a, b)?;
    gpu.sum(&products)
}

#[test]
fn host_reference_values() {
    let a = Tensor::vector(&[1.0, 2.0, 3.0]);
    let b = Tensor::vector(&[4.0, -5.0, 6.0]);
    assert_eq!(host_dot(&a, &b), Ok(12.0));
    assert!(host_dot(&a, &Tensor::vector(&[1.0])).is_err());
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn device_matches_host_on_exact_values() {
    let mut gpu = Gpu::new().unwrap();
    let left: Vec<f64> = (0..100).map(|i| f64::from(i % 7) - 3.0).collect();
    let right: Vec<f64> = (0..100).map(|i| f64::from(i % 5)).collect();
    let (a, b) = (Tensor::vector(&left), Tensor::vector(&right));
    let (da, db) = (gpu.upload(&a).unwrap(), gpu.upload(&b).unwrap());
    let resident = gpu_dot(&mut gpu, &da, &db).unwrap();
    assert!(resident.shape().is_empty());
    let device = gpu.download(&resident).unwrap().item().unwrap();
    assert_eq!(device, host_dot(&a, &b).unwrap());
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_gpu_dot
cargo test -p deriva-gpu --test exercise_gpu_dot -- --ignored
```

The host check is the part that runs in the lesson-code CI on Linux, which has no GPU driver, so `Gpu::new` cannot open a device there. It never calls `Gpu::new`. The hardware test uses small integers, so both sides are exact and equality is the right comparison; with fractional inputs the device would round to `f32` first and the test would need a tolerance.

## 10. Faded: a dense layer with ReLU {#faded-dense-relu}

Part IV's linear layer computes $\operatorname{relu}(XW + b)$. The device has no broadcasting, so here the bias arrives already expanded to the output shape `[m, n]`. Your host reference must refuse other bias shapes too, even though `Tensor::try_add` would broadcast a `[n]` bias: otherwise the two implementations would accept different inputs.

Here is `crates/deriva-gpu/tests/exercises/dense_relu.rs` with the bodies unfinished.

```rust
//! A dense layer with ReLU, on the device and on the host.

use deriva_gpu::{ComputeError, Gpu, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// `relu(x @ w + bias)` on the host; `bias` must have the product's shape.
pub fn host_dense_relu(x: &Tensor, w: &Tensor, bias: &Tensor) -> Result<Tensor, TensorError> {
    let product = x.matmul(w)?;
    // TODO: refuse a bias whose shape differs from the product's with
    // `TensorError::ShapeMismatch { op: "dense bias", .. }`, then add the
    // bias and apply ReLU.
    todo!("bias {:?} for product {:?}", bias.shape(), product.shape())
}

/// The same layer as three resident passes.
pub fn dense_relu(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &GpuTensor,
    bias: &GpuTensor,
) -> Result<GpuTensor, ComputeError> {
    let product = gpu.matmul(x, w)?;
    // TODO: add the bias on the device, then apply ReLU.
    todo!("bias {:?} for product {:?}", bias.shape(), product.shape())
}
```

::: code-group

```rust [crates/deriva-gpu/tests/exercise_dense_relu.rs]
//! Acceptance tests for the dense ReLU layer.

#[path = "exercises/dense_relu.rs"]
mod dense_relu;

use dense_relu::{dense_relu, host_dense_relu};
use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::{Tensor, TensorError};

fn fixture() -> (Tensor, Tensor, Tensor) {
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, -1.0, 0.0, 2.0], &[2, 3]).unwrap();
    let w = Tensor::from_vec(vec![1.0, -1.0, 0.0, 2.0, -1.0, 1.0], &[3, 2]).unwrap();
    let bias = Tensor::from_vec(vec![1.0, -4.0, 0.0, 0.5], &[2, 2]).unwrap();
    (x, w, bias)
}

#[test]
fn host_layer_values() {
    let (x, w, bias) = fixture();
    // x @ w = [[-2, 6], [-3, 3]]; plus bias = [[-1, 2], [-3, 3.5]].
    let out = host_dense_relu(&x, &w, &bias).unwrap();
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.to_vec(), [0.0, 2.0, 0.0, 3.5]);
}

#[test]
fn host_layer_refuses_a_broadcast_bias() {
    let (x, w, _) = fixture();
    let row = Tensor::vector(&[1.0, 1.0]);
    assert!(matches!(
        host_dense_relu(&x, &w, &row),
        Err(TensorError::ShapeMismatch {
            op: "dense bias",
            ..
        })
    ));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn device_layer_matches_the_host() {
    let mut gpu = Gpu::new().unwrap();
    let (x, w, bias) = fixture();
    let (dx, dw, db) = (
        gpu.upload(&x).unwrap(),
        gpu.upload(&w).unwrap(),
        gpu.upload(&bias).unwrap(),
    );
    let out = dense_relu(&mut gpu, &dx, &dw, &db).unwrap();
    assert_eq!(
        gpu.download(&out).unwrap(),
        host_dense_relu(&x, &w, &bias).unwrap()
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn device_layer_refuses_a_row_bias_and_keeps_empty_batches() {
    let mut gpu = Gpu::new().unwrap();
    let (x, w, _) = fixture();
    let (x, w) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap());
    let row = gpu.upload(&Tensor::vector(&[1.0, 1.0])).unwrap();
    assert!(matches!(
        dense_relu(&mut gpu, &x, &w, &row),
        Err(ComputeError::Shape)
    ));

    let none = gpu.upload(&Tensor::zeros(&[0, 3]).unwrap()).unwrap();
    let no_bias = gpu.upload(&Tensor::zeros(&[0, 2]).unwrap()).unwrap();
    let out = dense_relu(&mut gpu, &none, &w, &no_bias).unwrap();
    assert_eq!(out.shape(), &[0, 2]);
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_dense_relu
cargo test -p deriva-gpu --test exercise_dense_relu -- --ignored
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-gpu/tests/exercises/dense_relu.rs]
//! A dense layer with ReLU, on the device and on the host.

use deriva_gpu::{ComputeError, Gpu, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// `relu(x @ w + bias)` on the host; `bias` must have the product's shape.
pub fn host_dense_relu(x: &Tensor, w: &Tensor, bias: &Tensor) -> Result<Tensor, TensorError> {
    let product = x.matmul(w)?;
    if bias.shape() != product.shape() {
        return Err(TensorError::ShapeMismatch {
            op: "dense bias",
            left: product.shape().to_vec(),
            right: bias.shape().to_vec(),
        });
    }
    Ok(product.try_add(bias)?.relu())
}

/// The same layer as three resident passes.
pub fn dense_relu(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &GpuTensor,
    bias: &GpuTensor,
) -> Result<GpuTensor, ComputeError> {
    let product = gpu.matmul(x, w)?;
    let shifted = gpu.add(&product, bias)?;
    gpu.relu(&shifted)
}
```

:::

The device side needs no shape check of its own: `Gpu::add` returns `ComputeError::Shape` for any two unequal shapes. The host side needs one because `try_add` follows broadcasting rules, which are right for tensors and wrong for this contract. On the reference Apple M3 both hardware tests passed; the empty batch never dispatches a kernel because `matmul` and `add` return early for zero elements.

::::

## 11. From scratch: a resident squared error {#scratch-squared-error}

Part IV's mean squared error starts from $\sum_i (p_i - t_i)^2$. Write both versions in `crates/deriva-gpu/tests/exercises/squared_error.rs`:

- `host_squared_error(prediction, target) -> Result<f64, TensorError>`: refuse unequal shapes with `TensorError::ShapeMismatch { op: "squared error", .. }` (do not broadcast), and return 0 for empty tensors.
- `gpu_squared_error(gpu, prediction, target) -> Result<GpuTensor, ComputeError>`: a resident scalar. The device has no subtraction; build $-t$ by multiplying by an uploaded tensor of $-1$ (`Tensor::full`). `Gpu::upload` returns `GpuError`, which `?` converts into `ComputeError`. Check the shapes yourself before uploading anything, and keep the crate's admission errors.

Before running the last test, work out by hand which of the five device calls refuses a prediction of $2^{24}$ with a target of 0. Chain the rules from the previous task: `upload_bound`, then `mul_bound` for the negation, `add_bound`, `mul_bound` for the square, and the check each kernel makes on its operands.

::: code-group

```rust [crates/deriva-gpu/tests/exercise_squared_error.rs]
//! Acceptance tests for a resident sum of squared errors.

#[path = "exercises/squared_error.rs"]
mod squared_error;

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::{Tensor, TensorError};
use squared_error::{gpu_squared_error, host_squared_error};

#[test]
fn host_reference_values() {
    let p = Tensor::vector(&[3.0, 1.0]);
    let t = Tensor::vector(&[0.0, 5.0]);
    assert_eq!(host_squared_error(&p, &t), Ok(25.0));
    let empty = Tensor::zeros(&[0, 2]).unwrap();
    assert_eq!(host_squared_error(&empty, &empty), Ok(0.0));
    assert!(matches!(
        host_squared_error(
            &Tensor::zeros(&[2, 1]).unwrap(),
            &Tensor::zeros(&[2]).unwrap()
        ),
        Err(TensorError::ShapeMismatch {
            op: "squared error",
            ..
        })
    ));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn device_matches_host_including_the_tail() {
    let mut gpu = Gpu::new().unwrap();
    let mut prediction = vec![2.0; 64];
    prediction.push(4.0);
    let cases = [
        (Tensor::vector(&[3.0, 1.0]), Tensor::vector(&[0.0, 5.0])),
        (Tensor::vector(&prediction), Tensor::ones(&[65]).unwrap()),
        (
            Tensor::zeros(&[0, 2]).unwrap(),
            Tensor::zeros(&[0, 2]).unwrap(),
        ),
    ];
    for (p, t) in cases {
        let (dp, dt) = (gpu.upload(&p).unwrap(), gpu.upload(&t).unwrap());
        let resident = gpu_squared_error(&mut gpu, &dp, &dt).unwrap();
        assert!(resident.shape().is_empty());
        let device = gpu.download(&resident).unwrap().item().unwrap();
        assert_eq!(device, host_squared_error(&p, &t).unwrap());
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn device_refuses_mismatched_shapes_and_large_values() {
    let mut gpu = Gpu::new().unwrap();
    let column = gpu.upload(&Tensor::zeros(&[2, 1]).unwrap()).unwrap();
    let row = gpu.upload(&Tensor::zeros(&[2]).unwrap()).unwrap();
    assert!(matches!(
        gpu_squared_error(&mut gpu, &column, &row),
        Err(ComputeError::Shape)
    ));
    let big = gpu.upload(&Tensor::scalar(f64::from(1_u32 << 24))).unwrap();
    let zero = gpu.upload(&Tensor::scalar(0.0)).unwrap();
    assert!(matches!(
        gpu_squared_error(&mut gpu, &big, &zero),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let fine = gpu.upload(&Tensor::scalar(f64::from(1_u32 << 20))).unwrap();
    let total = gpu_squared_error(&mut gpu, &fine, &zero).unwrap();
    assert_eq!(gpu.download(&total).unwrap().item(), Some(2.0_f64.powi(40)));
}
```

:::

```bash
cargo test -p deriva-gpu --test exercise_squared_error
cargo test -p deriva-gpu --test exercise_squared_error -- --ignored
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-gpu/tests/exercises/squared_error.rs]
//! The sum of squared errors on the host and as resident device passes.

use deriva_gpu::{ComputeError, Gpu, GpuError, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// `sum((prediction - target)^2)` for equal shapes; 0 if empty.
pub fn host_squared_error(prediction: &Tensor, target: &Tensor) -> Result<f64, TensorError> {
    if prediction.shape() != target.shape() {
        return Err(TensorError::ShapeMismatch {
            op: "squared error",
            left: prediction.shape().to_vec(),
            right: target.shape().to_vec(),
        });
    }
    let error = prediction.try_sub(target)?;
    Ok(error.try_mul(&error)?.sum())
}

/// The same sum as a resident scalar, using `p + (-1 * t)` for the difference.
pub fn gpu_squared_error(
    gpu: &mut Gpu,
    prediction: &GpuTensor,
    target: &GpuTensor,
) -> Result<GpuTensor, ComputeError> {
    if prediction.shape() != target.shape() {
        return Err(ComputeError::Shape);
    }
    let minus_one = Tensor::full(target.shape(), -1.0).map_err(GpuError::Tensor)?;
    let minus_one = gpu.upload(&minus_one)?;
    let negated = gpu.mul(target, &minus_one)?;
    let error = gpu.add(prediction, &negated)?;
    let squares = gpu.mul(&error, &error)?;
    gpu.sum(&squares)
}
```

:::

The early shape check is good practice rather than something the tests can see: `Gpu::add` would report the same `ComputeError::Shape`, but only after `Tensor::full` and `upload` had allocated a buffer for the target's shape. `Tensor::full` can only fail with a size overflow, which the target's existing shape rules out; `map_err(GpuError::Tensor)` still keeps the error typed instead of calling `unwrap`.

For $p = 2^{24}$ and $t = 0$, the uploaded bounds are $2^{24}$ for the prediction, 0 for the target and 1 for the tensor of $-1$. The negation's bound is $2 \cdot 0 \cdot 1 + \mu = \mu$. The difference's bound is $2(2^{24} + \mu) + \mu$, which rounds to $2^{25}$. Both operands of the square are admitted, and its bound is $2 \cdot 2^{25} \cdot 2^{25} = 2^{51}$. So the upload and the three element-wise calls succeed, and `sum` refuses its operand: $2^{51} > 2^{49}$. The real square, $2^{48}$, would fit comfortably; the bound is conservative by design. With $p = 2^{20}$ every check passes and the result is exactly $2^{40}$. On the reference Apple M3 both hardware tests passed.

::::

## 12. Break it: round the workgroup count down {#break-groups}

In a scratch copy of the Part VI project, change one expression in `groups_for` in `crates/deriva-gpu/src/compute.rs`:

```rust
let groups = u32::try_from(items / width).map_err(|_| ComputeError::DispatchLimit)?;
```

Integer division rounds down, so 130 values get 2 groups instead of 3. Predict, for each kernel, what happens to an input whose length is not a multiple of the workgroup width, and to one shorter than a single group. Move your `tests/exercise_*` files aside first (one of them also sums a short input and would hang), then run the commands below and restore everything afterwards. Run the hardware test binaries one at a time: run together, Cargo stops at the first one that hangs.

```bash
cargo test -p deriva-gpu --no-fail-fast
cargo test -p deriva-gpu --test metal_elementwise -- --ignored
cargo test -p deriva-gpu --test metal_matmul -- --ignored
cargo test -p deriva-gpu --test metal_reduction -- --ignored   # interrupt it with Ctrl-C
cargo test -p deriva-gpu --test metal_device -- --ignored
cargo test -p deriva-gpu --test metal_transfers -- --ignored
```

::: details Observed result

Without a GPU, one test fails: the unit test `compute::tests::rounds_up_and_checks_dispatch_limits`, which expects 2 groups for 65 items. It is the only test of the formula that runs everywhere.

With `--ignored` on the reference Apple M3:

- `metal_elementwise`: three of four tests fail (`round_up_and_chain_device_operations`, `stable_tanh_saturates_and_matches_cpu_near_zero`, `validates_shape_range_and_ownership`). The tail values are never written; wgpu zero-initialises new buffers, so they read back as 0 instead of the expected results.
- `metal_matmul`: two of three fail (`rectangular_tiles_match_the_cpu_reference`, `validates_shapes_output_size_dispatch_and_range`). The rows and columns of the final partial tile are missing.
- `metal_reduction` never finishes. `bounded_reductions_can_chain_and_reject_large_operands` was still running after 30 seconds and was stopped. A pass over fewer than 64 values now launches 0 groups and writes an empty partial buffer; the loop in `Gpu::sum` only stops at a pass of exactly 1 group, so it repeats forever.
- `metal_device`, `metal_transfers` and the unit tests that use no dispatch still pass.

The same one-line change produces wrong values in one kernel and a hang in another. Your `sum_passes` planner from exercise 7 shows when: with `/` instead of `div_ceil`, a pass over fewer than 64 values plans 0 groups (3 values give `[0]`, 130 give `[2, 0]`), so the loop never records a 1; inputs that never reach such a pass, such as 64 or 100 values, still finish.

:::

## 13. Review from earlier parts {#review-earlier-parts}

Answer from memory first. Each question joins an earlier part to the GPU.

1. **Part I and Part VI.** A central-difference derivative uses $h = 10^{-5}$ on inputs near 1. Why would computing $f(x+h)$ and $f(x-h)$ on this device give a poor derivative even with a perfect kernel?
2. **Part III and Part VI.** `Tensor::try_add` accepts shapes `[2, 3]` and `[3]`, while `Gpu::add` returns `ComputeError::Shape`. Name the Part III rule involved, and say where a caller has to apply it before using the device.
3. **Part IV and Part VI.** The squared error in exercise 11 is the numerator of MSE. Which extra device operation would the mean need that the crate lacks, and how could you obtain the mean without adding a kernel?
4. **Part V and Part VI.** The CPU reductions fix the arithmetic tree with `CHUNK`. Does the GPU sum also have a fixed tree for a given length? Does that make its result equal to `sequential::sum`?

::: details Answers

1. Values are rounded to `f32` on upload, whose spacing near 1 is about $1.2 \times 10^{-7}$. The difference $f(x+h) - f(x-h)$ is about $2 \times 10^{-5}$ times the slope, so it keeps only two or three significant digits, and dividing by $2h$ magnifies the rounding. Part I's step-size trade-off assumed f64.
2. Broadcasting: dimensions are aligned from the right, and a size-1 or missing dimension is repeated. On this device the caller must call `broadcast_to` on the host and upload the expanded tensor; upload reads the view in logical order, so no `to_contiguous` is needed. That is why the dense layer's bias in exercise 10 is built at the full output shape.
3. Division by the element count (a scalar multiply by $1/n$). `Gpu::sum` returns shape `[]`, so multiplying it by an uploaded `Tensor::scalar(1/n)` works with no new kernel. Dividing on the host after downloading the one value is still often preferable: $1/n$ is generally not exact in `f32`, and the device multiply adds another rounding.
4. Yes: the workgroup width and the pass structure (`sum_passes`) fix which values are combined in which order, independently of scheduling. No: the tree differs from the CPU's pairwise chunks, and the device adds in `f32` after rounding the inputs, so the results agree only when every value and partial sum is exact, as in the integer tests.

:::

## Completion criteria

- [ ] Draw the device and host boundaries of one operation.
- [ ] Work out each global and local index in the tail cases.
- [ ] Compare a known exact case before testing rounded inputs.
- [ ] Explain the different roles of device-side arithmetic and host-side admission.
- [ ] Pass the host tests of exercises 7, 8, 10 and 11 with your own code, and the hardware tests if you have a GPU adapter.

## Next

[Transfer Overhead Experiments](./experiments) measures the boundaries you just identified.

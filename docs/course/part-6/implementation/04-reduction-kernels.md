---
track: implementation
lesson: Part VI · Implementation lesson 4
status: available
prerequisites:
  - text: "Element-wise GPU Operations"
    link: /course/part-6/implementation/03-element-wise-gpu-operations
  - text: "Parallel Reductions"
    link: /course/part-6/theory/07-parallel-reductions
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
companions:
  - text: "Parallel Reductions"
    link: /course/part-6/theory/07-parallel-reductions
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
---

# Reduction Kernels

<LessonMeta />

A sum takes many inputs to one output. A single workgroup can combine its inputs in a shared array. Several workgroups combine their outputs in a later dispatch on the same queue.

## Learning objective

Trace the lane pairs in a 64-lane tree, extend it to multiple dispatches, and account for every value when the last group is short.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Reduction identity, local tree and device-wide passes | [The tree](/course/part-6/theory/07-parallel-reductions#tree), [algorithms](/course/part-6/theory/07-parallel-reductions#algorithms) |
| Group-local memory, barrier participation and queue order | [Workgroup storage](/course/part-6/theory/04-gpu-memory-hierarchy#workgroup-storage), [uniformity](/course/part-6/theory/09-gpu-synchronization#uniformity), [ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| Error growth under this lesson's cap | [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |

## What you will build

Add `src/reduction.rs`, `src/shaders/sum.wgsl` and `tests/metal_reduction.rs`. Replace `src/lib.rs` in full.

**Overview only.** `gpu.sum(&input)?` returns shape `[]` on the device. For 4097 elements, the first pass writes 65 partials, the second writes 2, and the third writes a scalar. Download only when the host needs that value.

## Step 1 — Drive passes in queue order

| Primitive or library API | Why this file uses it |
| --- | --- |
| `include_str!` | Embed the reduction shader so each pass can select the same compile-time source. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `LANES` | Use 64 inputs per workgroup to match the shader's declared width. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) |
| `groups_for` | Round up and check the grid because the last group may have fewer than 64 inputs. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `Job` | Pass the current count and resources for one dispatch through the common encoder. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `check_device` | Reject a tensor from another connection before using its resource. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `arithmetic_bound` | Reject an input estimate above the admitted cap. Use the bound from the original input once, because the intermediate passes belong to one checked operation. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| `SUBNORMAL_MARGIN` | Include a fixed allowance for absolute rounding error in the estimate `2.0 * len * max_abs + margin`. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| `?` | Return ownership, length, range or grid errors before the affected dispatch. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `allocate(&[], 1, 0.0)` | Represent an empty sum as one scalar zero. A newly created wgpu buffer starts zeroed, so this path needs no shader dispatch. [Reduction algorithms](/course/part-6/theory/07-parallel-reductions#algorithms) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Option<GpuTensor>` | Own the previous resident partials when there is a previous pass, with `None` on entry. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `as_ref` | Borrow the previous tensor without removing its owned handle from the option. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `unwrap_or(input)` | Use the borrowed original input on the first iteration because there is no previous tensor then. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `loop` | Repeat dispatch until one group remains. The represented length strictly decreases at every nonfinal iteration. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) · [Patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `&[][..]` | Describe the last one-element result as a scalar with shape `[]`. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `[groups as usize]` | Describe multiple partials as a vector with one slot per group. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) |
| `allocate` | Give each pass a distinct writable allocation because concurrent groups can still be reading from its input. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| `current.len() as u32` | Encode the next logical length in the uniform. The original cap and decreasing pass lengths keep this conversion in range. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| `Some(output)` | Replace the previous host handle after queue submission. Submitted commands retain the resources they still use. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

Downloading each group's partials and finishing on the CPU would be easy to inspect, but would insert a transfer, queue wait and a different arithmetic tree. Reusing the input as writable scratch could let an earlier workgroup overwrite another group's source data. Two reusable scratch allocations could avoid repeated allocation, with a buffer-sizing and lifetime policy to teach before isolating this first reduction.

::: code-group

```rust [crates/deriva-gpu/src/reduction.rs]
//! Hierarchical sum of a resident tensor.

use crate::{
    ComputeError, Gpu, GpuTensor,
    compute::{Job, LANES, SUBNORMAL_MARGIN, arithmetic_bound},
};

const SHADER: &str = include_str!("shaders/sum.wgsl");

impl Gpu {
    /// Sum all elements into a resident scalar, with zero for an empty input.
    pub fn sum(&mut self, input: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(input)?;
        if input.is_empty() {
            return Ok(self.allocate(&[], 1, 0.0)?);
        }
        let bound = 2.0 * input.len() as f64 * arithmetic_bound(input)? + SUBNORMAL_MARGIN;
        let mut previous: Option<GpuTensor> = None;
        loop {
            let current = previous.as_ref().unwrap_or(input);
            let groups = self.groups_for(current.len(), LANES)?;
            let partial_shape = [groups as usize];
            let shape = if groups == 1 { &[][..] } else { &partial_shape };
            let output = self.allocate(shape, groups as usize, bound)?;
            self.run(Job {
                label: "sum pass",
                source: SHADER,
                params: [current.len() as u32, 0, 0, 0],
                inputs: &[&current.buffer],
                output: &output.buffer,
                groups: [groups, 1],
            });
            if groups == 1 {
                return Ok(output);
            }
            previous = Some(output);
        }
    }
}
```

:::

## Step 2 — Reduce inside each workgroup

| WGSL primitive | Why this file uses it |
| --- | --- |
| `vec4<u32>` | Match the four-word host uniform even though reduction needs only the current input length. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `array<f32>` | Match the dense flat current input and next partials buffers. [Address spaces](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces) |
| `var<storage, read>` | Give the shader a read-only input because one group may still be reading while another writes its partial. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| `var<storage, read_write>` | Allow one writer per group to store its partial in a distinct slot. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| `var<workgroup> partial: array<f32, 64>` | Give each lane its own initial scratch slot in memory private to its group. [Workgroup storage](/course/part-6/theory/04-gpu-memory-hierarchy#workgroup-storage) |
| `@workgroup_size(64)` | Match the width used by the host's ceiling division. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| `global_invocation_id` | Get the dispatch-wide coordinate that selects this lane's input. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `local_invocation_index` | Get a 0–63 index in this workgroup's scratch array. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `workgroup_id` | Select a distinct output slot using the group's x coordinate. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `var value = 0.0` | Supply the addition identity for padded lanes. They still write scratch and reach every barrier. [Reduction algorithms](/course/part-6/theory/07-parallel-reductions#algorithms) |
| `if id.x < params.x` | Guard the load so the rounded-up tail cannot access absent elements. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `workgroupBarrier()` | Make scratch writes visible before the first combine and before each later step. All lanes reach the barrier outside the conditional addition. [Workgroup barriers](/course/part-6/theory/09-gpu-synchronization#workgroup-barriers) · [Uniformity](/course/part-6/theory/09-gpu-synchronization#uniformity) |
| `stride /= 2u` | Halve the combining distance after each step so only one partial remains. [Reduction tree](/course/part-6/theory/07-parallel-reductions#tree) |
| `lane < stride` | Select the lanes below the current stride as the only writers for the step. [Reduction tree](/course/part-6/theory/07-parallel-reductions#tree) |
| `partial[lane] += partial[lane + stride]` | Combine the two slots after the preceding barrier. Each writer has a distinct destination. [Reduction tree](/course/part-6/theory/07-parallel-reductions#tree) |
| `if lane == 0u` | Store the result once from the single remaining slot. [Reduction tree](/course/part-6/theory/07-parallel-reductions#tree) |

An early return for missing tail inputs would skip barriers reached by other lanes. Putting the barrier inside the adding branch has the same participation problem. A single contended global accumulator would change the operation order and need an atomic approach to floating-point accumulation. Assigning one serial invocation all inputs would avoid both synchronization choices but conceal the tree and use no parallel combination.

::: code-group

```wgsl [crates/deriva-gpu/src/shaders/sum.wgsl]
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    var value = 0.0;
    if id.x < params.x {
        value = input[id.x];
    }
    partial[lane] = value;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        out[group.x] = partial[0];
    }
}
```

:::

## Step 3 — Add the reduction module

| Primitive | Why this file uses it |
| --- | --- |
| `mod reduction` | Compile the inherent `Gpu::sum` method while keeping its shader path and constants private. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Preserve the existing public names across the file replacement. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `#[cfg(test)]` | Keep the raw float probe confined to the test build. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

A public free function called through `reduction::sum` would require passing the connection separately at every call. Putting this pipeline directly in the elementwise module would mix their different dispatch and output contracts.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI GPU lessons.

mod compute;
mod device;
mod elementwise;
mod reduction;
mod transfer;

pub use compute::ComputeError;
pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};

#[cfg(test)]
mod probe;
```

:::

## Step 4 — Verify exact cases and an approximate chain

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::vector` | Build exact small-integer vectors at lengths immediately before and after pass boundaries. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| `Tensor::scalar` | Exercise a scalar input independently of vector and empty shapes. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `Tensor::sum` | Supply the independent f64 reduction for exact comparison on fixtures too small to round. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `is_empty()` | Confirm the returned shape slice is empty, as required for a scalar. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `item()` | Read the scalar value after checking the shape independently. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `Tensor::full` | Fill 257 positions with the same decimal to exercise a rounded upload and a multi-pass sum. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| `Gpu::mul` | Consume the reported sum on-device before any readback to exercise the carried bound through a chain. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `powi(2)` | Square the independent CPU reference for that chain. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `assert!` | Check a stated absolute tolerance for the decimal chain. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `assert_eq!` | Compare the exact integer sums and check the scalar shape separately. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `matches!` | Match range or wrong-connection rejection instead of accepting any failure. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `unwrap` | Surface unexpected failures when the operator explicitly runs the hardware tests. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `#[ignore]` | Make the GPU adapter requirement opt-in. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Using only the sum of ones could hide a permutation or compensating omission in the tree. An input length of exactly 64 would exercise neither padding nor a second pass. Bit equality for the noninteger chain would overstate the precision expected after f32 narrowing and a changed summation tree.

::: code-group

```rust [crates/deriva-gpu/tests/metal_reduction.rs]
//! Reduce resident tensors on a physical adapter.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn sums_empty_scalar_and_multi_pass_inputs() {
    let mut gpu = Gpu::new().unwrap();
    for n in [0, 1, 2, 63, 64, 65, 4096, 4097] {
        let data: Vec<f64> = (0..n).map(|i| f64::from(i % 7 - 2)).collect();
        let cpu = Tensor::vector(&data);
        let input = gpu.upload(&cpu).unwrap();
        let sum = gpu.sum(&input).unwrap();
        let host = gpu.download(&sum).unwrap();
        assert!(host.shape().is_empty());
        assert_eq!(host.item().unwrap(), cpu.sum(), "length {n}");
    }
    let scalar = gpu.upload(&Tensor::scalar(-3.0)).unwrap();
    let sum = gpu.sum(&scalar).unwrap();
    assert_eq!(gpu.download(&sum).unwrap().item().unwrap(), -3.0);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn bounded_reductions_can_chain_and_reject_large_operands() {
    let mut gpu = Gpu::new().unwrap();
    let cpu = Tensor::full(&[257], 0.001).unwrap();
    let input = gpu.upload(&cpu).unwrap();
    let total = gpu.sum(&input).unwrap();
    let squared = gpu.mul(&total, &total).unwrap();
    let got = gpu.download(&squared).unwrap().item().unwrap();
    assert!((got - cpu.sum().powi(2)).abs() < 2e-7);

    let limit = (1_u64 << 49) as f64;
    let edge = gpu.upload(&Tensor::vector(&[limit, limit])).unwrap();
    let total = gpu.sum(&edge).unwrap();
    assert_eq!(gpu.download(&total).unwrap().item().unwrap(), 2.0 * limit);
    // The bound must grow with the length: four values of 2^48 add to 2^50.
    let four = gpu
        .upload(&Tensor::full(&[4], limit / 2.0).unwrap())
        .unwrap();
    let total = gpu.sum(&four).unwrap();
    let got = gpu.download(&total).unwrap().item().unwrap();
    assert_eq!(got, 2.0 * limit);
    assert!(got <= total.magnitude_bound());
    assert!(matches!(
        gpu.sum(&total),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    let large = gpu.upload(&Tensor::scalar((1_u64 << 50) as f64)).unwrap();
    assert!(matches!(
        gpu.sum(&large),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let foreign = Gpu::new().unwrap().upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(gpu.sum(&foreign), Err(ComputeError::Transfer(_))));
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-gpu
cargo test -p deriva-gpu --test metal_reduction -- --ignored
```

The hardware command passed `sums_empty_scalar_and_multi_pass_inputs` and `bounded_reductions_can_chain_and_reject_large_operands`. The empty case returns scalar zero, the scalar case returns `-3.0`, and the two-element cap case returns `1125899906842624.0` before a subsequent arithmetic request is rejected for its bound.

## Experiment and debugging

Trace a group with only the first three lanes occupied. List the values supplied by lanes 0, 1, 2, and 3 after loading and identify which stride first combines each pair. Compare 4096 to 4097 elements and write down all pass lengths. If only the last value is wrong, inspect how the host calculates group count and how the shader fills tail slots before checking tolerance.

## Completion criteria

- [ ] Trace the 64-lane tree and show which lanes participate in every barrier.
- [ ] Distinguish a scalar zero from a tensor with no elements.
- [ ] With a GPU adapter, run the reduction integration tests including the three-pass case.

## Next

[Matrix Multiplication Kernel](./05-matrix-multiplication-kernel) applies a two-dimensional dispatch and shares input tiles.

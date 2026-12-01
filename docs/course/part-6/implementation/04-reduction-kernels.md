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
| `include_str!`, `LANES`, `groups_for` and `Job` | Submit the same shader until one group remains. The host width agrees with `@workgroup_size(64)`, and a rounded-up dispatch covers all input lengths. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) |
| `check_device`, `arithmetic_bound`, `SUBNORMAL_MARGIN` and `?` | Enforce ownership and the arithmetic cap before executing. The bound `2.0 * len * max_abs + margin` encloses all partials and the result. Intermediate passes are internal parts of that one checked operation. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| Empty `allocate(&[], 1, 0.0)` | Represent the empty sum as one scalar value. wgpu guarantees newly allocated buffers start at zero, so a write or GPU dispatch is unnecessary for this case. [Reduction algorithms](/course/part-6/theory/07-parallel-reductions#algorithms) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Option<GpuTensor>`, `as_ref().unwrap_or(input)`, `loop` | Choose the borrowed original input for the first pass, then borrow the resident partials owned by the loop. The length decreases on every nonfinal pass. [Reduction primitives](/course/part-6/theory/07-parallel-reductions#reduction-primitives) |
| Shape `&[][..]` or `&[groups as usize]`, and a new allocation | The final one-element result is a scalar, while intermediate partials are one-dimensional. Distinct allocations mean no invocation overwrites a value another group is reading. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Count casts following admission and the contiguous input binding | Every pass length fits u32 because the original tensor length is bounded and subsequent passes shrink. The input GPU layout already follows row-major value order. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |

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
| `vec4<u32>` uniform, `array<f32>` storage and access modes | Supply the input length and dense arrays for the current input and next partials. The binding order matches the job encoder. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `var<workgroup> partial: array<f32, 64>` | Give invocations in the group shared mutable scratch and let each lane own its initial slot. Different groups have independent copies. [Workgroup storage](/course/part-6/theory/04-gpu-memory-hierarchy#workgroup-storage) |
| `global_invocation_id`, `local_invocation_index`, `workgroup_id` | Select respectively the global input, local scratch slot, and unique result slot in the partials buffer. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `var value = 0.0` with a bounds-guarded load | Pad the tail with the sum identity. Even lanes outside the input still write their scratch slots and reach every synchronization point. [Reduction algorithms](/course/part-6/theory/07-parallel-reductions#algorithms) |
| `workgroupBarrier()` after loading and after each halving stride | Make the initial writes visible before the first combining step and each stage's writes visible before the next. All lanes reach the barriers after reconverging from the conditional arithmetic. [Workgroup barrier](/course/part-6/theory/09-gpu-synchronization#workgroup-barriers), [uniformity](/course/part-6/theory/09-gpu-synchronization#uniformity) |
| `stride /= 2u`, `lane < stride` and `partial[lane] += partial[lane + stride]` | At each stage, combine two disjoint halves into the lower half. Only the lower lanes write. Lane 0 then writes the group result. [Reduction tree](/course/part-6/theory/07-parallel-reductions#tree) |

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
| Private `mod reduction` | Compile the inherent `Gpu::sum` method so it is available on the same public type. The shader path and constants stay private. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| Existing `pub use` items and `#[cfg(test)] mod probe` | Preserve the learner-facing API and test-only probe across the file replacement. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

A public free function called through `reduction::sum` would require passing the connection separately at every call. Putting this pipeline directly in the elementwise module would mix their different dispatch and output contracts.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI Metal lessons.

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
| `Tensor::vector`, `Tensor::scalar`, small integer generators and `Tensor::sum` | Use the independent Part III f64 reduction, with inputs small enough that roundoff cannot hide incorrect addends. Include lengths immediately before and after each pass boundary. [Reduction bounds](/course/part-6/theory/07-parallel-reductions#reduction-bounds) |
| `shape().is_empty()` and `item()` | Check scalar shape independently of there being just one value. The scalar shape is the empty slice. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `Tensor::full`, `Gpu::mul`, `powi(2)` and an absolute error bound | Test a resident chain and compare a noninteger reference whose input is rounded during upload. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `matches!`, explicit `unwrap` and `#[ignore]` | Pin admission and ownership failures and execute the arithmetic cases only on the physical adapter. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Using only the sum of ones could hide a permutation or compensating omission in the tree. An input length of exactly 64 would exercise neither padding nor a second pass. Bit equality for the noninteger chain would overstate the precision expected after f32 narrowing and a changed summation tree.

::: code-group

```rust [crates/deriva-gpu/tests/metal_reduction.rs]
//! Reduce resident tensors on a physical adapter.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a physical Metal adapter"]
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
#[ignore = "requires a physical Metal adapter"]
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
- [ ] With Metal access, run the reduction integration tests including the three-pass case.

## Next

[Matrix Multiplication Kernel](./05-matrix-multiplication-kernel) applies a two-dimensional dispatch and shares input tiles.

---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: GPU Kernels
    link: /course/part-6/theory/06-gpu-kernels
  - text: Execution Backend Abstraction
    link: /course/part-7/implementation/01-execution-backend-abstraction
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
companions:
  - text: Graph Compilation
    link: /course/part-8/advanced-theory/graph-compilation
---

# Custom GPU Kernels

<LessonMeta />

Can one Metal dispatch combine addition and ReLU while preserving the existing host checks and agreeing with the CPU reference on a stated fixture? The [Part VII fusion experiment](/course/part-7/implementation/03-operator-fusion-experiments) combined operations in a CPU loop. Here we write a fused GPU kernel for a different expression.

## Question and hypothesis {#fused-question}

For equal-shape resident tensors $a$ and $b$, compute $y_i=a_i+b_i$ when the sum is nonnegative and $y_i=0$ otherwise. The subscript $i$ is the logical element index. This rectification is the ReLU from [Part IV](/course/part-4/theory/03-activation-functions).

**Hypothesis.** For the 65-element fixture, both the two-pass and fused implementations will agree with the CPU reference within an absolute error of $5\times10^{-7}$ per element. Shape mismatch, foreign buffers and operands above the arithmetic cap should still return errors. Inspect the code separately to see what the fused path submits and which tensor buffers it needs.

## Method {#fused-method}

Use the learner workspace after Part VII. Keep the existing device connection, upload conversion, buffer layout and readback. Build both GPU paths from the same resident inputs. Evaluate the CPU reference using the original host tensors. The reference and staged comparisons change different things.

| Path | Input and precision | Work between upload and readback |
| --- | --- | --- |
| CPU reference | Original host tensors, `f64` | Tensor addition followed by ReLU |
| Two-pass GPU | One upload per operand, `f32` | Write the sum to a resident buffer, then read it for ReLU |
| Fused GPU | Reuse the uploaded operands, `f32` | Add and rectify within each lane, then write the final value |

The fixture repeats four operand pairs that produce positive sums, a negative sum and an exact cancellation. The positive sum at index 64 is the only in-bounds result in the second 64-lane workgroup. Test the admission rules separately so a numerically accurate kernel cannot pass after dropping validation. [WGSL evaluation](/course/part-6/theory/06-gpu-kernels) · [Finite comparison](/course/part-7/theory/07-mixed-precision#gpu-tolerance)

On this fixture, each input magnitude is at most 1.25, so binary32 input spacing is at most $2^{-23}$. Each Rust conversion can change its input by at most half that spacing. At magnitude up to 2.5, binary32 output spacing is at most $2^{-22}$. WGSL addition can choose either adjacent representable value when the exact result is between them. Roughly $2^{-23}+2^{-22}$ covers the two conversions and one shader addition, leaving margin within $5\times10^{-7}$ for the host reference rounding. ReLU cannot increase the absolute difference between two finite sums. This budget is specific to the fixture. [Rust float narrowing](https://doc.rust-lang.org/reference/expressions/operator-expr.html#r-expr.as.numeric.float-narrowing) · [WGSL floating-point accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy)

## 1. Reuse the checked dispatch boundary {#fused-rust}

Replace the complete elementwise module. The new entry point reuses the same checks and output-bound formula as addition. ReLU can reduce a magnitude or leave it unchanged, so the addition bound also covers the fused result.

| Primitive or library | Why this file uses it |
| --- | --- |
| `include_str!` and `#[repr(u32)]` | Embed one shader and use fixed operation numbers across the Rust and WGSL boundary. Keep existing operation numbers in place. |
| `GpuTensor`, `check_device` and `binary_bounds` | Validate ownership and equal logical shapes before binding storage. Test both operand bounds before a dispatch can perform the addition. |
| `sum_bound` and `SUBNORMAL_MARGIN` | Share the conservative bound with the existing addition path and preserve the margin expected by later admission checks. |
| `is_empty`, `allocate` and `groups_for` | Preserve an empty shape without a dispatch. Allocate one output for nonempty inputs and check the rounded-up workgroup count. |
| `Job`, `&mut self` and `?` | Give the shared queue code the parameters, buffers and grid. Allow the pipeline cache to update and carry validation failures to the caller. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

A wrapper around `add` followed by `relu` would reuse validation but retain the intermediate allocation and second dispatch. Creating a separate Rust dispatcher for this one operation would repeat buffer binding and cache logic already used by the existing kernels. [Host-side bounds and dispatch](/course/part-6/theory/06-gpu-kernels#range-validation)

::: code-group

```rust [crates/deriva-gpu/src/elementwise.rs]
//! Same-shape arithmetic and unary activation kernels.

use crate::{
    ComputeError, Gpu, GpuTensor,
    compute::{Job, LANES, SUBNORMAL_MARGIN, arithmetic_bound},
};

const SHADER: &str = include_str!("shaders/elementwise.wgsl");

#[repr(u32)]
enum Op {
    Add = 0,
    Mul = 1,
    Relu = 2,
    Tanh = 3,
    AddRelu = 4,
}

impl Gpu {
    /// Add resident tensors of exactly equal shape.
    pub fn add(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::Add, a, b, sum_bound(a_bound, b_bound))
    }

    /// Add equal-shape resident tensors and apply ReLU in one dispatch.
    ///
    /// Ownership, shape and operand bounds are checked as in [`Self::add`].
    pub fn add_relu(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::AddRelu, a, b, sum_bound(a_bound, b_bound))
    }

    /// Multiply resident tensors of exactly equal shape, one element at a time.
    pub fn mul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::Mul, a, b, 2.0 * a_bound * b_bound + SUBNORMAL_MARGIN)
    }

    /// Replace negative values with zero on the device.
    pub fn relu(&mut self, x: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(x)?;
        self.elementwise(Op::Relu, x, x, x.magnitude_bound())
    }

    /// Apply the bounded-exponent tanh on the device.
    pub fn tanh(&mut self, x: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(x)?;
        self.elementwise(Op::Tanh, x, x, 2.0)
    }

    fn binary_bounds(&self, a: &GpuTensor, b: &GpuTensor) -> Result<(f64, f64), ComputeError> {
        self.check_device(a)?;
        self.check_device(b)?;
        if a.shape() != b.shape() {
            return Err(ComputeError::Shape);
        }
        Ok((arithmetic_bound(a)?, arithmetic_bound(b)?))
    }

    fn elementwise(
        &mut self,
        op: Op,
        a: &GpuTensor,
        b: &GpuTensor,
        bound: f64,
    ) -> Result<GpuTensor, ComputeError> {
        if a.is_empty() {
            return Ok(self.allocate(a.shape(), 0, 0.0)?);
        }
        let groups = self.groups_for(a.len(), LANES)?;
        let output = self.allocate(a.shape(), a.len(), bound)?;
        self.run(Job {
            label: "elementwise",
            source: SHADER,
            params: [a.len() as u32, op as u32, 0, 0],
            inputs: &[&a.buffer, &b.buffer],
            output: &output.buffer,
            groups: [groups, 1],
        });
        Ok(output)
    }
}

fn sum_bound(a: f64, b: f64) -> f64 {
    2.0 * (a + b) + SUBNORMAL_MARGIN
}
```

:::

## 2. Add one shader selector {#fused-shader}

Replace the complete shader. Each active lane reads two operands, evaluates the sum and rectifies it before storing one result. The standalone ReLU selector, case `2u`, also changes. Part VI used `max(a[i], 0.0)`. Both cases now call the same `relu(x)` helper so the staged and fused paths compare the same rectification rule. The comparison selects `+0.0` for negative finite values and returns the input otherwise. In particular, the comparison is false for either sign of zero, so at the source level the helper selects its original input at zero. The comparison here makes no claim about preserving signed zero through the preceding addition or across shader compilers. Host checks still reject nonfinite inputs and bound the arithmetic. The shader helper is used on already validated values. [Finite-math assumptions](/course/part-6/theory/06-gpu-kernels#range-validation)

| Primitive or library | Why this file uses it |
| --- | --- |
| Uniform `vec4<u32>` and storage `array<f32>` bindings | Preserve the existing parameter packet and read-only operand layout. Only the third storage buffer accepts writes. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `@workgroup_size(64)`, `global_invocation_id` and the length guard | Map lanes directly to logical elements. Return before any out-of-range lane reads or writes the last partial workgroup. [One output per invocation](/course/part-6/theory/06-gpu-kernels#elementwise) |
| `switch` and the local WGSL `relu` function | Keep the existing operations selectable. Evaluate the same rectifier in both paths and map a negative finite sum to zero without a floating-point maximum. |
| `select` and `x < 0.0` | Choose between two already computed finite values. Both arms are safe to evaluate. [WGSL building blocks](/course/part-6/theory/06-gpu-kernels#wgsl-primitives) |

A separate shader entry point would let you change its workgroup or layout independently. It would require a second pipeline selection and an explicit launch-size choice to keep the comparison controlled. A workgroup tile would add temporary storage here without sharing either operand between lanes. [GPU execution model](/course/part-6/theory/02-gpu-execution-model)

::: code-group

```wgsl [crates/deriva-gpu/src/shaders/elementwise.wgsl]
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn relu(x: f32) -> f32 {
    return select(x, 0.0, x < 0.0);
}

fn stable_tanh(x: f32) -> f32 {
    let t = exp(-2.0 * abs(x));
    let y = (1.0 - t) / (1.0 + t);
    return select(y, -y, x < 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x {
        return;
    }
    switch params.y {
        case 0u: { out[i] = a[i] + b[i]; }
        case 1u: { out[i] = a[i] * b[i]; }
        case 2u: { out[i] = relu(a[i]); }
        case 4u: { out[i] = relu(a[i] + b[i]); }
        default: { out[i] = stable_tanh(a[i]); }
    }
}
```

:::

## 3. Check numbers and admission {#fused-tests}

| Primitive or library | Why this file uses it |
| --- | --- |
| `repeat`, `Tensor::vector` and the 65-element slice | Build a controlled fixture across a workgroup boundary. Give its final lane a nonzero expected output. |
| Shape assertion, `iter().zip` and `is_finite` | Prevent a shortened output from silently passing an element-wise comparison. Reject unexpected nonfinite results before checking absolute error. [Compare like with like](/course/part-6/theory/06-gpu-kernels#comparison) |
| `matches!` and typed error variants | Distinguish shape, foreign-device, host conversion and operand range rejections. Exercise both operand positions. |
| `#[ignore]` and `Gpu::new` | Make physical execution explicit. An opt-in run fails if the required adapter cannot open. [Skip tests explicitly](/course/part-6/implementation/01-gpu-device-initialization) |

Comparing only the first four values would miss the second workgroup. Requiring bit equality across CPU and Metal would confound upload rounding with kernel correctness. Testing only successful inputs would also miss a removed admission check.

::: code-group

```rust [crates/deriva-gpu/tests/metal_fused_add_relu.rs]
//! Numerical and admission checks for the fused GPU kernel.

use deriva_gpu::{ComputeError, Gpu, GpuError};
use deriva_tensor::Tensor;

const ABS_TOLERANCE: f64 = 5e-7;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn fused_add_relu_agrees_with_cpu_and_two_pass_metal() {
    let left = [0.1, -0.2, 1.25, 0.6].repeat(17);
    let right = [0.2, -0.1, -1.25, 0.7].repeat(17);
    let a = Tensor::vector(&left[..65]);
    let b = Tensor::vector(&right[..65]);
    let cpu = a.try_add(&b).unwrap().relu();
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&a).unwrap();
    let b = gpu.upload(&b).unwrap();

    let intermediate = gpu.add(&a, &b).unwrap();
    let staged = gpu.relu(&intermediate).unwrap();
    let fused = gpu.add_relu(&a, &b).unwrap();

    for output in [staged, fused] {
        let observed = gpu.download(&output).unwrap();
        assert_eq!(observed.shape(), &[65]);
        for (index, (actual, expected)) in observed.iter().zip(cpu.iter()).enumerate() {
            assert!(actual.is_finite(), "lane {index} was non-finite");
            assert!(
                (actual - expected).abs() <= ABS_TOLERANCE,
                "lane {index}: actual {actual}, CPU {expected}"
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn fused_add_relu_preserves_admission_and_shape() {
    let mut gpu = Gpu::new().unwrap();
    let scalar = gpu.upload(&Tensor::scalar(1.0)).unwrap();
    let vector = gpu.upload(&Tensor::vector(&[1.0])).unwrap();
    assert!(matches!(
        gpu.add_relu(&scalar, &vector),
        Err(ComputeError::Shape)
    ));

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            gpu.upload(&Tensor::scalar(invalid)),
            Err(GpuError::InvalidInput { .. })
        ));
    }

    let too_large = gpu.upload(&Tensor::scalar(2_f64.powi(50))).unwrap();
    for (a, b) in [(&too_large, &scalar), (&scalar, &too_large)] {
        assert!(matches!(
            gpu.add_relu(a, b),
            Err(ComputeError::ArithmeticRange { .. })
        ));
    }

    let within_cap = gpu.upload(&Tensor::scalar(2_f64.powi(48))).unwrap();
    let fused = gpu.add_relu(&within_cap, &within_cap).unwrap();
    assert!(matches!(
        gpu.add(&fused, &scalar),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    let empty = gpu.upload(&Tensor::zeros(&[0, 65]).unwrap()).unwrap();
    let fused = gpu.add_relu(&empty, &empty).unwrap();
    assert_eq!(gpu.download(&fused).unwrap().shape(), &[0, 65]);

    let other = Gpu::new().unwrap();
    let foreign = other.upload(&Tensor::scalar(1.0)).unwrap();
    for (a, b) in [(&foreign, &scalar), (&scalar, &foreign)] {
        assert!(matches!(
            gpu.add_relu(a, b),
            Err(ComputeError::Transfer(GpuError::WrongDevice))
        ));
    }
}
```

:::

## 4. Run the comparison {#fused-run}

| Primitive or library | Why this file uses it |
| --- | --- |
| `Tensor::try_add` and `relu` | Use Part III algebra on the original host operands as the CPU reference. |
| `std::env::args().nth(1)` and the explicit `--gpu` flag | Run the CPU example in the cumulative verifier. Open a device only for the separately selected hardware branch. |
| `Gpu::upload`, `download` and `adapter_info` | Share uploads between the two GPU paths, read back at a consistent boundary and identify the adapter used. |
| `first_four`, fixed decimal formatting and `Result<(), Box<dyn Error>>` | Show a concise preview and report errors from tensor creation or device operations to the caller. Keep the numerical assertion in the integration test. |

Always opening a GPU device would make a verification command depend on available hardware. Printing all 65 values would make the output harder to scan and still require an explicit tolerance check. The physical test checks all lanes, while this example shows a small preview.

::: code-group

```rust [crates/deriva-gpu/examples/fused_add_relu.rs]
//! Compare a composed add and ReLU with one GPU dispatch.

use std::error::Error;

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn first_four(tensor: &Tensor) -> String {
    tensor
        .iter()
        .take(4)
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() -> Result<(), Box<dyn Error>> {
    let left = [0.1, -0.2, 1.25, 0.6].repeat(17);
    let right = [0.2, -0.1, -1.25, 0.7].repeat(17);
    let a = Tensor::vector(&left[..65]);
    let b = Tensor::vector(&right[..65]);
    let cpu = a.try_add(&b)?.relu();
    println!("{} elements", cpu.len());
    println!("CPU reference, first four: {}", first_four(&cpu));

    if std::env::args().nth(1).as_deref() == Some("--gpu") {
        let mut gpu = Gpu::new()?;
        let a = gpu.upload(&a)?;
        let b = gpu.upload(&b)?;
        let intermediate = gpu.add(&a, &b)?;
        let staged = gpu.relu(&intermediate)?;
        let fused = gpu.add_relu(&a, &b)?;
        println!("GPU adapter: {}", gpu.adapter_info().name);
        println!(
            "Two-pass GPU, first four: {}",
            first_four(&gpu.download(&staged)?)
        );
        println!(
            "Fused GPU, first four: {}",
            first_four(&gpu.download(&fused)?)
        );
    }
    Ok(())
}
```

:::

Run from the learner workspace root.

```bash
cargo run --quiet -p deriva-gpu --example fused_add_relu
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-gpu --example fused_add_relu]
65 elements
CPU reference, first four: 0.300000, 0.000000, 0.000000, 1.300000
```

:::

On a machine with a GPU adapter (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows), run the comparison and the two opt-in tests.

```bash
cargo run --quiet -p deriva-gpu --example fused_add_relu -- --gpu
cargo test -p deriva-gpu --test metal_fused_add_relu -- --ignored
```

Recorded example output on Apple M3 (Metal) using Rust 1.99.1. The adapter line names your own adapter.

```text
65 elements
CPU reference, first four: 0.300000, 0.000000, 0.000000, 1.300000
GPU adapter: Apple M3
Two-pass GPU, first four: 0.300000, 0.000000, 0.000000, 1.300000
Fused GPU, first four: 0.300000, 0.000000, 0.000000, 1.300000
```

The Metal test run passed `fused_add_relu_agrees_with_cpu_and_two_pass_metal` and `fused_add_relu_preserves_admission_and_shape`. The tolerance check used the underlying numbers, before formatting.

**Recheck the Part VI kernels after replacing the shader.** Run `cargo test -p deriva-gpu -- --ignored` on your GPU adapter. This also runs the earlier element-wise tests against the replacement, including the standalone ReLU selector. Use the individual `metal_fused_add_relu` run above when investigating only the new operation.

## Results and threats to validity {#fused-validity}

Both paths met the numerical hypothesis for this fixture, and the admission tests passed. You can reproduce the structural comparison from the lesson files. For nonempty inputs, follow `add` and then `relu` in Step 1. Each goes through `elementwise`, which calls `allocate` for its output and calls `run` once. The staged path feeds the first tensor to the second call. Now trace `add_relu`, which goes through `elementwise` once. [`Gpu::run` in Part VI](/course/part-6/implementation/03-element-wise-gpu-operations) records one `dispatch_workgroups` per call. These source paths account for two dispatches and an intermediate **tensor** buffer in the staged case, and one dispatch with just the result tensor buffer in the fused case. The empty branch returns before `run`. The dispatcher also creates a parameter buffer for each call. With logical 4-byte per-element words, omitting the intermediate tensor write and read accounts for $65\times 2\times4=520$ logical bytes at the kernel interface. This count excludes metadata and physical traffic through GPU caches.

The result uses one adapter, shader compiler and small same-shape fixture. It does not test broadcasting, other device backends, large inputs or general rounding limits. The six-decimal preview can hide small differences. The test compares every value before formatting. The fused path is a forward experiment over bounded `f32` buffers. Training still runs on the CPU. [Precision boundary](/course/part-7/implementation/06-integrated-training-engine#dispatch-boundary)

The tests check numerical and admission behavior. The dispatch and tensor-buffer counts come from reading the source. A speed claim would need a separate controlled measurement with repeated trials, explicit synchronization, recorded pipeline warm-up and a decision about whether to include transfers. [Reproducible Measurements](/course/part-8/research-foundations/reproducible-measurements)

## Extend the experiment {#fused-extend}

Keep the same operand construction and compare lengths 63, 64 and 65. Predict the active workgroup count for each length. To change the length, edit both `[..65]` slices in `crates/deriva-gpu/examples/fused_add_relu.rs` (`left[..65]` and `right[..65]`). If you also rerun the Metal test, edit its two slices and its `assert_eq!(observed.shape(), &[65])` in `crates/deriva-gpu/tests/metal_fused_add_relu.rs`.

The example prints only the first four values, and a missed write would be at the final lane. Add a function beside `first_four` and print the last value of the CPU reference and of both GPU results:

```rust
fn last(tensor: &Tensor) -> String {
    tensor
        .iter()
        .last()
        .map(|value| format!("{value:.6}"))
        .unwrap_or_default()
}
```

```rust
// after the CPU reference line
println!("CPU reference, last: {}", last(&cpu));
// after the fused GPU line
println!("Two-pass GPU, last: {}", last(&gpu.download(&staged)?));
println!("Fused GPU, last: {}", last(&gpu.download(&fused)?));
```

The operands repeat every four lanes, and lanes 0, 1, 2 and 3 of each group of four give `0.3`, `0`, `0` and `1.3`. With `[..64]` the last value is `1.3` and with `[..65]` it is `0.3`, so a missed final write would show. With `[..63]` the last lane is an exact cancellation (`1.25 + (-1.25)`), so the correct value is `0` and a missed write could look the same. Take `[1..64]` instead: still 63 elements, with `1.3` at the final lane. Record each result and adapter before changing the fixture again.

## Completion criteria

- [ ] State the hypothesis, the checked fixture and the absolute error budget.
- [ ] Trace the shared admission checks and explain why fusion can reuse the addition bound.
- [ ] Reproduce the CPU example and record the hardware result if a GPU adapter is available.
- [ ] Distinguish a dispatch or logical-transfer count from a measured speedup.

## Next

[Automatic Kernel Selection](/course/part-8/implementation-experiments/automatic-kernel-selection) tests a different aspect of kernel choice on the CPU.

---
track: implementation
lesson: Part VII · Implementation lesson 1
status: available
prerequisites:
  - text: Execution Engines
    link: /course/part-7/theory/01-execution-engines
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
companions:
  - text: Execution Engines
    link: /course/part-7/theory/01-execution-engines
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
---

# Execution Backend Abstraction

<LessonMeta />

Build a forward boundary using the existing f64 CPU and checked f32 Metal implementations. The trait shares operation names and supported shapes while each backend keeps its own storage and numeric policy.

## Learning objective

Explain why the backend chooses its own value representation. Compare the two CPU selectors on the worked product.

## Before you start

Complete Parts I–VI in the cumulative learner workspace. Run all commands from its root.

| Prerequisite | What you use |
| --- | --- |
| [The forward backend contract](/course/part-7/theory/01-execution-engines#backend-contract) | Give CPU and Metal the same operation names while each backend owns its value type. |
| [CPU kernel selection](/course/part-7/theory/06-kernel-selection#cpu-selection) | Select between the reference tensor product and Part V CPU kernels. |
| [Checked `f32` conversion](/course/part-7/theory/07-mixed-precision#precision-boundary) | Keep Metal values on the device and reject unsupported host inputs before dispatch. |

## What you will build

Paste the complete files below into `crates/deriva-engine/`. The tree shows only files you create or replace in this lesson.

```text
crates/deriva-engine/
├── Cargo.toml
├── examples/
│   └── forward_backends.rs
├── src/
│   ├── backend.rs
│   └── lib.rs
└── tests/
    └── backend.rs
```

The interface covers same-shape element-wise addition and multiplication, ReLU, and rank-two matrix products. The CPU keeps Part III element-wise arithmetic and selects Part III or Part V for matrix multiplication. Metal uses the checked Part VI operations with resident intermediates. This contract handles plain tensors for forward computation. The training lesson adds a separate CPU-only selector to autograd.

## Step 1 — `Cargo.toml` {#file-1}

Build the new execution crate in the existing learner workspace.

| Primitive or library | Why this file uses it |
| --- | --- |
| `version.workspace`, `edition.workspace` and `license.workspace` | Reuse the root settings. The existing `crates/*` glob makes this crate a member. |
| `[lints] workspace` and `rust-version` | Apply the course documentation and safety checks. The crate explicitly keeps Part VI’s Rust 1.87 floor. |
| `deriva-tensor` and `deriva-cpu` path dependencies | Use the existing f64 tensors and select among Part III and Part V products. |
| `deriva-gpu` path dependency | Use Part VI uploads, resident operations and readback. Opening a physical adapter remains an explicit runtime step. |

Copying these numerical implementations would require maintaining another version of the shape and rounding rules. Making the GPU dependency optional would save build work in a CPU-only configuration but would require checking a second build configuration across this sequence.

[Cargo workspaces](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)

::: code-group

```toml [crates/deriva-engine/Cargo.toml]
[package]
name = "deriva-engine"
description = "Explicit forward graph execution and training integration for the Deriva course."
version.workspace = true
edition.workspace = true
rust-version = "1.87"
license.workspace = true

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }
deriva-cpu = { path = "../deriva-cpu" }
deriva-gpu = { path = "../deriva-gpu" }

[lints]
workspace = true
```

:::

## Step 2 — `src/lib.rs` {#file-2}

Expose the backend module and a short public path for the CPU selector.

| Primitive or library | Why this file uses it |
| --- | --- |
| `pub mod` | Group the forward contract and errors under one module. The selector is shared with the later training lesson. |
| `pub use backend::CpuBackend` | Keep one short and consistent selector import for the examples and training. |

A flat root works for one module but mixes later executor and training names. Re-exporting every backend item would make it harder to locate the contract as a group.

[Backend contract](/course/part-7/theory/01-execution-engines#backend-contract) · [Rust dispatch](/course/part-7/theory/01-execution-engines#dispatch-in-rust) · [Kernel selection](/course/part-7/theory/06-kernel-selection#cpu-selection) · [Precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;

pub use backend::CpuBackend;
```

:::

## Step 3 — `src/backend.rs` {#file-3}

The backend contract names both host boundaries and the computation between them.

| Primitive or library | Why this file uses it |
| --- | --- |
| `ForwardBackend` and associated `Value` | Let CPU values own immutable host tensor handles and Metal values own resident GPU tensors. A generic caller cannot feed a CPU value to the GPU implementation. |
| `&mut self`, `load` and `finish` | Permit pipeline caching and separate transfer from kernel launch. The CPU clones the immutable handle at entry and moves it out at exit. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `CpuBackend`, bare `fn` and noncapturing closures | Select the reference or one fixed Part V method without a global selector. The same function signature can later be captured by CPU autograd. |
| `same_shape`, `map_err` and `Error::source` | Require equal shapes even though the underlying CPU operations support broadcasting. Preserve the cause and distinguish errors from the CPU, Metal transfers and Metal computation. · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `GpuTensor` and qualified calls such as `Gpu::mul` | Keep buffers resident and delegate directly to the inherited kernels. Upload applies the established host-side finite and magnitude checks. |

Using a host `Tensor` as every intermediate would require round trips between adjacent GPU operations. One type-erased design could use a tagged value and check its type at each use. Here the compiler specializes the executor for each concrete backend.

[Backend contract](/course/part-7/theory/01-execution-engines#backend-contract) · [Rust dispatch](/course/part-7/theory/01-execution-engines#dispatch-in-rust) · [Kernel selection](/course/part-7/theory/06-kernel-selection#cpu-selection) · [Precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

::: code-group

```rust [crates/deriva-engine/src/backend.rs]
//! Forward execution contracts and concrete CPU and GPU implementations.

use std::{error::Error, fmt};

use deriva_cpu::matmul::{Method, matmul_with};
use deriva_gpu::{ComputeError, Gpu, GpuError, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// Which f64 kernel supplies the CPU matrix product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuBackend {
    /// The original Part III reference.
    Reference,
    /// One of the explicit Part V kernels.
    PartV(Method),
}

impl CpuBackend {
    /// Selects a CPU function pointer with the Part III matrix product contract.
    pub fn kernel(self) -> fn(&Tensor, &Tensor) -> Result<Tensor, TensorError> {
        match self {
            Self::Reference => Tensor::matmul,
            Self::PartV(Method::Textbook) => |a, b| matmul_with(Method::Textbook, a, b),
            Self::PartV(Method::Rows) => |a, b| matmul_with(Method::Rows, a, b),
            Self::PartV(Method::Blocked) => |a, b| matmul_with(Method::Blocked, a, b),
            Self::PartV(Method::Packed) => |a, b| matmul_with(Method::Packed, a, b),
            Self::PartV(Method::ParallelRows) => |a, b| matmul_with(Method::ParallelRows, a, b),
            Self::PartV(Method::ParallelPacked) => |a, b| matmul_with(Method::ParallelPacked, a, b),
        }
    }
}

/// A forward operation failed on the selected backend.
#[derive(Debug)]
pub enum ForwardError {
    /// The CPU detected invalid tensor dimensions or capacity.
    Tensor(TensorError),
    /// The GPU boundary rejected a host transfer or its readback failed.
    Transfer(GpuError),
    /// A resident GPU operation rejected the operands or dispatch.
    Compute(ComputeError),
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "CPU tensor: {e}"),
            Self::Transfer(e) => write!(f, "GPU transfer: {e}"),
            Self::Compute(e) => write!(f, "GPU compute: {e}"),
        }
    }
}

impl Error for ForwardError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Transfer(e) => Some(e),
            Self::Compute(e) => Some(e),
        }
    }
}

/// A host-to-host forward boundary with backend-specific intermediate storage.
///
/// Element-wise binary operands have equal shapes and matrix products are rank
/// two. The CPU and GPU share operation names and shapes. Their precision
/// and accepted value ranges differ.
pub trait ForwardBackend {
    /// An owned value for this backend.
    type Value;

    /// Starts using the supplied host tensor.
    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError>;

    /// Produces a host tensor from one selected value.
    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError>;

    /// A same-shape element-wise sum.
    fn add(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// A same-shape element-wise product.
    fn mul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// An element-wise rectifier.
    fn relu(&mut self, x: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// A rank-two matrix product.
    fn matmul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;
}

pub(crate) fn same_shape(a: &Tensor, b: &Tensor, op: &'static str) -> Result<(), ForwardError> {
    if a.shape() != b.shape() {
        return Err(ForwardError::Tensor(TensorError::ShapeMismatch {
            op,
            left: a.shape().to_vec(),
            right: b.shape().to_vec(),
        }));
    }
    Ok(())
}

impl ForwardBackend for CpuBackend {
    type Value = Tensor;

    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError> {
        Ok(host.clone())
    }

    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError> {
        Ok(value)
    }

    fn add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        same_shape(a, b, "forward add")?;
        a.try_add(b).map_err(ForwardError::Tensor)
    }

    fn mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        same_shape(a, b, "forward multiply")?;
        a.try_mul(b).map_err(ForwardError::Tensor)
    }

    fn relu(&mut self, x: &Tensor) -> Result<Tensor, ForwardError> {
        Ok(x.relu())
    }

    fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        self.kernel()(a, b).map_err(ForwardError::Tensor)
    }
}

impl ForwardBackend for Gpu {
    type Value = GpuTensor;

    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError> {
        self.upload(host).map_err(ForwardError::Transfer)
    }

    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError> {
        self.download(&value).map_err(ForwardError::Transfer)
    }

    fn add(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::add(self, a, b).map_err(ForwardError::Compute)
    }

    fn mul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::mul(self, a, b).map_err(ForwardError::Compute)
    }

    fn relu(&mut self, x: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::relu(self, x).map_err(ForwardError::Compute)
    }

    fn matmul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::matmul(self, a, b).map_err(ForwardError::Compute)
    }
}
```

:::

## Step 4 — `tests/backend.rs` {#file-4}

Exercise the common boundary on a noncontiguous tensor and on a physical Metal device.

| Primitive or library | Why this file uses it |
| --- | --- |
| `Method::ALL` and `f64::to_bits` | Check every CPU kernel on this finite fixture against the Part III result. |
| `matches!` and `is_nan()` | Verify typed shape errors on CPU and keep NaN observable through element-wise operations. |
| `#[ignore]`, `Gpu::new` and absolute tolerance | Keep default tests portable and fail an explicit hardware run if opening Metal fails. Compare device results approximately and check that upload rejects NaN and both infinities. |

Small integer inputs alone can hide precision-boundary mistakes. Silently skipping when Metal fails to open would make a broken hardware setup appear to pass.

[Backend contract](/course/part-7/theory/01-execution-engines#backend-contract) · [Rust dispatch](/course/part-7/theory/01-execution-engines#dispatch-in-rust) · [Kernel selection](/course/part-7/theory/06-kernel-selection#cpu-selection) · [Precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

::: code-group

```rust [crates/deriva-engine/tests/backend.rs]
//! Forward backend contract and physical GPU integration tests.

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    backend::{ForwardBackend, ForwardError},
};
use deriva_gpu::{Gpu, GpuError};
use deriva_tensor::Tensor;

fn matrix(values: &[f64]) -> Tensor {
    Tensor::from_vec(values.to_vec(), &[2, 2]).unwrap()
}

#[test]
fn cpu_methods_are_reference_equal_on_finite_views() {
    let a = matrix(&[0.1, -0.5, 0.125, 0.875]).transpose(0, 1).unwrap();
    let b = matrix(&[0.2, 0.75, -0.25, -0.375]);
    let expected = a
        .matmul(&b)
        .unwrap()
        .iter()
        .map(f64::to_bits)
        .collect::<Vec<_>>();
    for method in Method::ALL {
        let mut backend = CpuBackend::PartV(method);
        let result = ForwardBackend::matmul(&mut backend, &a, &b).unwrap();
        assert_eq!(
            result.iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn cpu_elementwise_checks_shapes_and_preserves_nan() {
    let mut cpu = CpuBackend::Reference;
    let a = Tensor::vector(&[f64::NAN, -0.0]);
    let b = Tensor::vector(&[0.5, 2.0]);
    let c = Tensor::scalar(2.0);
    assert!(matches!(cpu.add(&a, &c), Err(ForwardError::Tensor(_))));
    assert!(matches!(cpu.mul(&a, &c), Err(ForwardError::Tensor(_))));
    assert!(cpu.add(&a, &b).unwrap().get(&[0]).unwrap().is_nan());
    assert!(cpu.mul(&a, &b).unwrap().get(&[0]).unwrap().is_nan());
    assert!(cpu.relu(&a).unwrap().get(&[0]).unwrap().is_nan());
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12); run the documented hardware command"]
fn metal_retains_intermediates_and_checks_host_inputs() {
    let a = matrix(&[0.1, -0.5, 0.125, 0.875]).transpose(0, 1).unwrap();
    let b = matrix(&[0.2, 0.75, -0.25, -0.375]);
    let mut cpu = CpuBackend::Reference;
    let mut gpu = Gpu::new().expect("a physical GPU adapter is required");
    let ga = gpu.load(&a).unwrap();
    let gb = gpu.load(&b).unwrap();
    let gc = ForwardBackend::matmul(&mut gpu, &ga, &gb).unwrap();
    let gc = ForwardBackend::add(&mut gpu, &gc, &gb).unwrap();
    let gc = ForwardBackend::mul(&mut gpu, &gc, &ga).unwrap();
    let gc = ForwardBackend::relu(&mut gpu, &gc).unwrap();
    let actual = gpu.finish(gc).unwrap();
    let expected = cpu.matmul(&a, &b).unwrap();
    let expected = cpu.add(&expected, &b).unwrap();
    let expected = cpu.mul(&expected, &a).unwrap();
    let expected = cpu.relu(&expected).unwrap();
    assert_eq!(actual.shape(), expected.shape());
    for (got, want) in actual.iter().zip(expected.iter()) {
        assert!((got - want).abs() <= 2.0e-6, "{got} differs from {want}");
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            gpu.load(&Tensor::scalar(invalid)),
            Err(ForwardError::Transfer(GpuError::InvalidInput {
                index: 0,
                ..
            }))
        ));
    }
}
```

:::

## Step 5 — `examples/forward_backends.rs` {#file-5}

Make this stage observable on a small CPU input.

| Primitive or library | Why this file uses it |
| --- | --- |
| Array of labelled CPU choices | Run the same product under two explicit selectors. |
| `load`, matrix product and `finish` | Show the entry and exit of the contract even when execution stays on the host. |
| `Result` from `main` | Surface tensor and backend failures with their causes. |

A hard-coded output would skip kernel selection. Measuring elapsed time here would add nondeterministic output without checking values.

[Backend contract](/course/part-7/theory/01-execution-engines#backend-contract) · [Rust dispatch](/course/part-7/theory/01-execution-engines#dispatch-in-rust) · [Kernel selection](/course/part-7/theory/06-kernel-selection#cpu-selection) · [Precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

::: code-group

```rust [crates/deriva-engine/examples/forward_backends.rs]
//! Compare two CPU kernels behind the same forward boundary.

use deriva_cpu::matmul::Method;
use deriva_engine::{CpuBackend, backend::ForwardBackend};
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let b = Tensor::from_vec(vec![1.0, 0.0, 2.0, 1.0], &[2, 2])?;
    for (label, mut backend) in [
        ("reference", CpuBackend::Reference),
        ("parallel packed", CpuBackend::PartV(Method::ParallelPacked)),
    ] {
        let a_value = backend.load(&a)?;
        let b_value = backend.load(&b)?;
        let product = backend.matmul(&a_value, &b_value)?;
        println!("{label}: {:?}", backend.finish(product)?.to_vec());
    }
    Ok(())
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-engine --test backend
cargo run --quiet -p deriva-engine --example forward_backends
```

Expect `test result: ok. 2 passed; 0 failed; 1 ignored` from `tests/backend.rs`. The Metal test is ignored in this run. The example prints these deterministic values.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example forward_backends]
reference: [5.0, 2.0, 11.0, 4.0]
parallel packed: [5.0, 2.0, 11.0, 4.0]
```

:::

Run the hardware test directly on a machine with a GPU adapter (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows; the course recorded its runs on Apple M3 with Metal).

```bash
cargo test -p deriva-engine --test backend metal_retains_intermediates_and_checks_host_inputs -- --ignored
```

For this two-by-two chain, inputs have magnitudes below one, the dot product has two terms, and all ideal intermediates have magnitudes below three. Let $u=2^{-24}$ be the binary32 unit roundoff. In a round-to-nearest estimate, each uploaded input differs by at most $u$ in absolute value. Allow about $4u$ per converted and rounded product and $2u$ to add two such products. Allow about $4u$ more for the next addition, including its uploaded operand, then about $7u$ for the final multiplication, including its uploaded operand. This fixture uses an absolute tolerance of `2e-6`, about $34u$, above the resulting estimate. ReLU cannot increase an absolute difference between two finite inputs. The test checks shape separately and compares values approximately. Larger operands or longer dot products need their own error budget. [GPU tolerance](/course/part-7/theory/07-mixed-precision#gpu-tolerance)

## Experiment

Switch the CPU choice from parallel packed to textbook (`Method::Textbook`, and change the `"parallel packed"` label too) and predict the four values. Then pass a scalar to a vector binary map: add these lines inside the loop of `examples/forward_backends.rs`, after the `println!`, and inspect the shape error.

```rust
let scalar = backend.load(&Tensor::scalar(1.0))?;
let vector = backend.load(&Tensor::vector(&[1.0, 2.0]))?;
println!("{label} scalar + vector: {:?}", backend.add(&scalar, &vector).map(|_| ()));
```

## Common mistakes and debugging

Distinguish a failure opening the physical adapter from a transfer error at a logical index. The GPU input guard can reject host values before a shader runs.

## Completion criteria

- [ ] I pasted each complete file and ran the checks from the learner workspace.
- [ ] Explain why the backend chooses its own value representation. Compare the two CPU selectors on the worked product.
- [ ] I restored the baseline after the experiment.

## Next

Continue with [Graph Execution](/course/part-7/implementation/02-graph-execution).

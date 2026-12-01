---
track: implementation
lesson: Part VI · Implementation lesson 3
status: available
prerequisites:
  - text: "Memory Transfers"
    link: /course/part-6/implementation/02-memory-transfers
  - text: "Threads and Thread Blocks"
    link: /course/part-6/theory/03-threads-and-thread-blocks
  - text: "GPU Kernels"
    link: /course/part-6/theory/06-gpu-kernels
companions:
  - text: "Threads and Thread Blocks"
    link: /course/part-6/theory/03-threads-and-thread-blocks
  - text: "GPU Kernels"
    link: /course/part-6/theory/06-gpu-kernels
---

# Element-wise GPU Operations

<LessonMeta />

Run a command on a resident tensor without taking its values back to the CPU. Addition, multiplication, ReLU and tanh share one flat dispatch. The host validates metadata before enqueueing work. The shader assigns valid invocations one output each.

## Learning objective

Build the host-to-shader binding contract, guard the tail of a dispatch, and verify a numerical fix against an independently executed shader probe.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Mapping IDs to positions and rounding workgroup counts up | [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids), [dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| WGSL types and bindings | [WGSL primitives](/course/part-6/theory/06-gpu-kernels#wgsl-primitives), [bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| Limits on the values admitted by this crate | [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract), [range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| Creating a compute pipeline and reusing it | [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands), [pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) |

## What you will build

| File | Role |
| --- | --- |
| `src/device.rs`, `src/lib.rs` | Replace these complete files to store a per-device cache and expose the compute error. |
| `src/compute.rs` | Validate dispatch sizes, build bindings and submit a shader. |
| `src/elementwise.rs`, `src/shaders/elementwise.wgsl` | Validate requests and implement four operations. |
| `src/probe.rs`, `src/shaders/float_probe.wgsl` | Run an unchecked raw float experiment only in the test build. |
| `tests/metal_elementwise.rs` | Verify the checked operations on physical Metal. |

**Overview only.** `gpu.add(&a, &b)?`, `gpu.mul(&a, &b)?`, `gpu.relu(&a)?`, and `gpu.tanh(&a)?` return resident tensors. Binary shapes must match exactly. Kernel operations borrow `&mut Gpu` to update the cache. Transfer methods still use a shared borrow.

## Step 1 — Store pipelines on their device

| Primitive or library API | Why this file uses it |
| --- | --- |
| `HashMap<&'static str, wgpu::ComputePipeline>` and `HashMap::new()` | Cache by embedded source for the fixed `main` entry point. A source borrowed for the program lifetime avoids allocating a new string on every lookup. Keeping the map on `Gpu` confines native pipelines to their owning connection. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Arc<()>` and crate-private state | Continue labeling tensor ownership independently of wgpu's device representation. Only the backend wrapper sees the cache and handles. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `OpenError`, ordinary descriptor defaults, `cfg!` and `pollster::block_on` | Preserve the same startup contract and availability errors while adding compute. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup), [host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `submit([])` and `poll` | Preserve the device smoke check and allow callers to wait independently after later batched work. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |

Recompiling every shader for every call would make repeated dispatch costs include repeated pipeline setup. A process-wide map would need both synchronization and per-device keys. A local `Mutex` would permit compute through `&Gpu` but would add locking to a path where this API can require an exclusive borrow.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a Metal adapter and open a headless compute device.

use std::{collections::HashMap, error::Error, fmt, sync::Arc};

/// Why a Metal device could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// This course targets native macOS.
    UnsupportedPlatform,
    /// wgpu could not select a Metal adapter.
    Adapter(wgpu::RequestAdapterError),
    /// wgpu could not create the device and queue.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => f.write_str("the GPU lessons require macOS with Metal"),
            Self::Adapter(error) => write!(f, "selecting Metal adapter: {error}"),
            Self::Device(error) => write!(f, "opening Metal device: {error}"),
        }
    }
}

impl Error for OpenError {}

/// A headless Metal device and its queue.
pub struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    pub(crate) identity: Arc<()>,
    pub(crate) pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
}

impl Gpu {
    /// Open a Metal device with the default limits and no optional features.
    pub fn new() -> Result<Self, OpenError> {
        if !cfg!(target_os = "macos") {
            return Err(OpenError::UnsupportedPlatform);
        }
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, OpenError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .map_err(OpenError::Adapter)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(OpenError::Device)?;
        Ok(Self {
            device,
            queue,
            adapter_info: adapter.get_info(),
            identity: Arc::new(()),
            pipelines: HashMap::new(),
        })
    }

    /// Identifying information about the selected adapter.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Submit an empty batch, then wait for it.
    pub fn check_queue(&self) -> Result<(), wgpu::PollError> {
        self.queue.submit([]);
        self.wait()
    }

    /// Wait for submitted work to finish.
    pub fn wait(&self) -> Result<(), wgpu::PollError> {
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }
}
```

:::

## Step 2 — Prepare, bind and submit one compute pass

| Primitive or library API | Why this file uses it |
| --- | --- |
| `ComputeError`, `From<GpuError>`, `Error` and `fmt::Display` | Expose shape, envelope and grid failures alongside errors from resident buffers. `From` lets `?` preserve the underlying transfer error without a hand-written conversion at every call. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `arithmetic_bound`, `magnitude_bound`, `1_u64 << 49`, and `f32::MIN_POSITIVE as f64` | Admit resident arithmetic operands whose carried bounds fit the exact power-of-two cap. Provide an additive allowance for subnormal rounding in the supported kernels. The bound arithmetic uses f64 so the host calculation does not repeat the shader's f32 rounding. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `div_ceil`, `u32::try_from` and `device.limits()` | Cover a partial final group without adding before division, which could overflow. Check the conversion into wgpu's dispatch type and compare against the configured device axis limit. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `Job<'a>`, `&'static str`, borrowed buffer slice and `[u32; 4]` | Group the layout and dispatch for one submission. Short borrows avoid transferring buffer ownership. Four u32s pack naturally into one 16-byte uniform shared across the shaders. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings), [storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `entry().or_insert_with()`, `create_shader_module`, and `create_compute_pipeline` | Lazily translate the embedded WGSL and create a pipeline on its first use. Default compilation options and an inferred layout come from the shader. The entry is always `main`. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) |
| `UNIFORM \| COPY_DST`, `iter().flat_map()`, `to_le_bytes` and `write_buffer` | Flatten four words to 16 bytes and queue them for this dispatch. A separate parameter buffer ensures each job has its own values. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes), [bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `once`, `chain`, `copied`, `(0..).zip(buffers)` in binding order | Number the uniform, inputs and output consecutively. The code uses `(0..).zip(buffers)`, so the finite buffer list determines when iteration ends. `copied` copies references from the input slice and keeps ownership with the resident tensors. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `get_bind_group_layout(0)`, `create_bind_group`, `as_entire_binding` | Bind each complete allocation to the layout inferred for this pipeline's group zero. The host's order must match the WGSL declarations. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| Encoder, scoped compute pass, `set_pipeline`, `set_bind_group`, `dispatch_workgroups`, `finish` and `submit` | Record one pass and end its borrow before finishing the encoder. Empty dynamic offsets mean each resource starts at its bound range. Submit without a wait so resident operations can queue behind one another. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands), [ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| `#[cfg(test)]`, `assert_eq!`, `matches!` | Cover ceiling division and limits on the host with no physical adapter. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |

A separate manual bind-group layout for each shader would duplicate the access modes already expressed in WGSL. Inference keeps one layout authority but leaves binding order as a host/shader agreement that the physical tests check. A hard-coded workgroup limit could reject valid requests or allow unsupported axes. Always waiting inside `run` would put a host synchronization after every dispatch and interrupt the resident chain. wgpu's uncaptured device, allocation or shader validation errors can still cause a panic. This wrapper's typed checks handle the documented admission rules and fallible mapping path.

::: code-group

```rust [crates/deriva-gpu/src/compute.rs]
//! Shared dispatch machinery and arithmetic admission checks.

use std::{error::Error, fmt};

use crate::{Gpu, GpuError, GpuTensor};

pub(crate) const LANES: usize = 64;
pub(crate) const SUBNORMAL_MARGIN: f64 = f32::MIN_POSITIVE as f64;
const MAX_ARITHMETIC_ABS: f64 = (1_u64 << 49) as f64;

/// Why a compute request could not be dispatched.
#[derive(Debug)]
pub enum ComputeError {
    /// A buffer or host tensor operation failed.
    Transfer(GpuError),
    /// Incompatible tensor shapes for this operation.
    Shape,
    /// The arithmetic operand's conservative bound exceeds the course cap.
    ArithmeticRange {
        /// Upper bound on the operand's absolute values.
        bound: f64,
    },
    /// A dispatch axis exceeds the device limit.
    DispatchLimit,
}

impl From<GpuError> for ComputeError {
    fn from(error: GpuError) -> Self {
        Self::Transfer(error)
    }
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transfer(error) => write!(f, "{error}"),
            Self::Shape => f.write_str("incompatible tensor shapes"),
            Self::ArithmeticRange { bound } => {
                write!(f, "arithmetic operand bound {bound} exceeds 2^49")
            }
            Self::DispatchLimit => f.write_str("too many workgroups along one axis"),
        }
    }
}

impl Error for ComputeError {}

pub(crate) fn arithmetic_bound(tensor: &GpuTensor) -> Result<f64, ComputeError> {
    let bound = tensor.magnitude_bound();
    if bound > MAX_ARITHMETIC_ABS {
        return Err(ComputeError::ArithmeticRange { bound });
    }
    Ok(bound)
}

pub(crate) fn groups_for(items: usize, width: usize, limit: u32) -> Result<u32, ComputeError> {
    let groups = u32::try_from(items.div_ceil(width)).map_err(|_| ComputeError::DispatchLimit)?;
    if groups > limit {
        return Err(ComputeError::DispatchLimit);
    }
    Ok(groups)
}

pub(crate) struct Job<'a> {
    pub(crate) label: &'static str,
    pub(crate) source: &'static str,
    pub(crate) params: [u32; 4],
    pub(crate) inputs: &'a [&'a wgpu::Buffer],
    pub(crate) output: &'a wgpu::Buffer,
    pub(crate) groups: [u32; 2],
}

impl Gpu {
    pub(crate) fn groups_for(&self, items: usize, width: usize) -> Result<u32, ComputeError> {
        groups_for(
            items,
            width,
            self.device.limits().max_compute_workgroups_per_dimension,
        )
    }

    pub(crate) fn run(&mut self, job: Job<'_>) {
        let pipeline = self.pipelines.entry(job.source).or_insert_with(|| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(job.label),
                    source: wgpu::ShaderSource::Wgsl(job.source.into()),
                });
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(job.label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });

        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parameters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bytes: Vec<u8> = job
            .params
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        self.queue.write_buffer(&params, 0, &bytes);

        let buffers = std::iter::once(&params)
            .chain(job.inputs.iter().copied())
            .chain(std::iter::once(job.output));
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(job.label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(job.groups[0], job.groups[1], 1);
        }
        self.queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_up_and_checks_dispatch_limits() {
        assert_eq!(groups_for(0, LANES, 2).unwrap(), 0);
        assert_eq!(groups_for(64, LANES, 2).unwrap(), 1);
        assert_eq!(groups_for(65, LANES, 2).unwrap(), 2);
        assert!(matches!(
            groups_for(129, LANES, 2),
            Err(ComputeError::DispatchLimit)
        ));
        assert!(matches!(
            groups_for(usize::MAX, LANES, 65_535),
            Err(ComputeError::DispatchLimit)
        ));
    }
}
```

:::

## Step 3 — Check the operation before touching the queue

| Primitive or library API | Why this file uses it |
| --- | --- |
| `include_str!`, `#[repr(u32)]` and `op as u32` | Embed shader source and assign operation codes that are written as uniform words. One pipeline keeps the flat dispatch and bindings identical across operations. [WGSL bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `check_device`, shape slice equality, `arithmetic_bound` and `?` | Check both owners and the exact dimensions before deriving a binary output. A returned error prevents dispatch. ReLU and tanh also check ownership and accept the full resident finite range. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `2.0 * (a_bound + b_bound)`, `2.0 * a_bound * b_bound` and `SUBNORMAL_MARGIN` | Carry an upper bound into later calls. The factor of two covers relative rounding for a single operation. The additive margin covers absolute errors near the subnormal range. ReLU cannot increase magnitude and stable tanh is bounded here by 2. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `is_empty`, `groups_for`, `LANES`, checked admission before `as u32` | Preserve empty shape without dispatch. A nonempty input has at most 2²⁰ elements, so converting its length to u32 is sound and 64-lane round-up stays well inside the index range. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `allocate` and `Job` | Give each dispatch a fresh writable buffer. Unary calls bind the same read-only buffer twice because the single shader layout also serves binary operations. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |

In-place mutation would permit another reference to observe different values and require tracking buffer aliases. Per-operation shaders could use fewer bindings for unary work and avoid the shared switch, at the cost of four pipelines and another layout to teach. Broadcasting would require new index logic, while equal shapes let corresponding flat positions pair directly. Re-reading the output after every call to tighten its bound would force transfers and waits that defeat residence.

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
}

impl Gpu {
    /// Add resident tensors of exactly equal shape.
    pub fn add(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::Add, a, b, 2.0 * (a_bound + b_bound) + SUBNORMAL_MARGIN)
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
```

:::

## Step 4 — Write the flat shader

| WGSL primitive | Why this file uses it |
| --- | --- |
| `@group(0)`, `@binding`, `var<uniform>`, `vec4<u32>` | Connect the count and operation code to the fixed four-word host buffer. Use named component swizzles `.x` and `.y` for those words. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `var<storage, read>`, `var<storage, read_write>` and `array<f32>` | Read dense flat inputs and write one f32 output per valid invocation. The read-only permissions allow the same input to be bound twice for unary work. [Address spaces](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces) |
| `@compute`, `@workgroup_size(64)`, `global_invocation_id` and an early `return` | Use the x-coordinate as the flat index and stop padded invocations before any storage access. No barrier waits for them. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `switch`, same-index `+` and `*`, and `max` | Select the operation from the uniform. The switch's selector is shared across the dispatch. ReLU's `max(x, 0)` receives values from the checked public path, where NaN inputs are refused on the host. [Elementwise kernels](/course/part-6/theory/06-gpu-kernels#elementwise), [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `fn`, `let`, `f32`, `abs`, `exp`, `select` and `x < 0.0` | Compute one negative-exponent exponential and restore sign via an ordinary finite comparison. The case for tanh is the default branch for the private fourth operation code. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |

The uploaded bound is at most 2¹⁰⁰. Later operations can create a larger resident result. Even the worst allowed matrix bound is approximately 2¹²⁰, so multiplying its magnitude by two in the exponent remains below f32 overflow. The exponent is nonpositive and `1 + t` stays away from zero. Near zero, subtraction can lose relative precision, so the tests use an absolute tolerance there. Shader outputs make no sign-of-zero guarantee. See [the derivation and cancellation discussion](/course/part-6/theory/06-gpu-kernels#stable-tanh).

Built-in WGSL `tanh` returned NaN for finite large positives on the tested Metal path. The textbook positive-exponent quotient also risks overflow. Replacing the host check with a shader `v != v` check would miss NaN on the observed run. This shader uses `select` only for a sign comparison on finite values.

::: code-group

```wgsl [crates/deriva-gpu/src/shaders/elementwise.wgsl]
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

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
        case 2u: { out[i] = max(a[i], 0.0); }
        default: { out[i] = stable_tanh(a[i]); }
    }
}
```

:::

## Step 5 — Expose compute and compile the probe only in tests

| Primitive | Why this file uses it |
| --- | --- |
| `mod compute`, `mod elementwise`, `pub use compute::ComputeError` | Make inherent `Gpu` operations and their error visible through the existing crate entry points, with host job construction kept internal. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `#[cfg(test)] mod probe` | Permit raw buffer access in the diagnostic without exposing a production API that bypasses admission. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

A public unchecked upload convenience would undermine the range contract for downstream kernels. Mixing the probe into the library's normal dispatch path would introduce separate rules into every operation.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI Metal lessons.

mod compute;
mod device;
mod elementwise;
mod transfer;

pub use compute::ComputeError;
pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};

#[cfg(test)]
mod probe;
```

:::

## Step 6 — Build a raw probe with a known control

| Primitive or library API | Why this file uses it |
| --- | --- |
| Test-only module, `#[ignore]`, `Gpu::new` and `include_str!` | Execute the diagnostic on Metal only when asked, with private access to the device and readback helper. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `f32::NAN`, `f32::INFINITY`, raw `create_buffer`, and `queue.write_buffer` | Supply exceptional data deliberately from storage so it reaches the shader. The public upload path would refuse these inputs. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `into_iter().flat_map(f32::to_le_bytes).collect()`, `Job`, `read_buffer` | Encode the array, dispatch one job and copy back the three columns. The usual `download` would reject nonfinite observations, so decode the raw bytes only here. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes), [readback](/course/part-6/theory/05-host-and-device-memory#readback) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `chunks_exact`, `f32::from_le_bytes`, `zip`, `println!` | Decode one word at a time and pair three outputs with their original input. Print the real adapter and measured results. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| Finite control assertions | Verify column wiring with `x = 1` using a tolerance for tanh and exact results for max and the predicate flag. Print the exceptional rows as observations. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |

Hard-coding NaN on every device as a required outcome would turn a backend observation into a portable claim. A host-only evaluation would test Rust floating-point behavior while missing shader translation and compilation. Supplying shader literals instead of storage values would introduce a different constant-evaluation path.

::: code-group

```rust [crates/deriva-gpu/src/probe.rs]
//! Local floating-point observations. This module exists only in tests.

use crate::{Gpu, compute::Job};

const SHADER: &str = include_str!("shaders/float_probe.wgsl");

#[test]
#[ignore = "requires a physical Metal adapter"]
fn observes_raw_tanh_nan_predicate_and_max() {
    let mut gpu = Gpu::new().unwrap();
    let values = [
        1.0_f32,
        50.0,
        88.0,
        100.0,
        -100.0,
        f32::NAN,
        f32::INFINITY,
        1e30,
    ];
    let input = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unchecked probe input"),
        size: values.len() as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    gpu.queue.write_buffer(&input, 0, &bytes);
    let output = gpu
        .allocate(&[values.len(), 3], values.len() * 3, 0.0)
        .unwrap();
    gpu.run(Job {
        label: "raw float probe",
        source: SHADER,
        params: [values.len() as u32, 0, 0, 0],
        inputs: &[&input],
        output: &output.buffer,
        groups: [values.len() as u32, 1],
    });
    let bytes = gpu
        .read_buffer(&output.buffer, output.len() as u64 * 4)
        .unwrap();
    let result: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();

    println!("Adapter: {}", gpu.adapter_info().name);
    for (x, row) in values.into_iter().zip(result.chunks_exact(3)) {
        println!("x={x:e} tanh={} v!=v={} max={}", row[0], row[1], row[2]);
    }

    // The ordinary finite control checks wiring. Exceptional rows are observations.
    assert!((result[0] - 1.0_f32.tanh()).abs() < 2e-6);
    assert_eq!(&result[1..3], &[0.0, 1.0]);
}
```

:::

## Step 7 — Keep the three raw shader expressions visible

| WGSL primitive | Why this file uses it |
| --- | --- |
| `@workgroup_size(1)`, `global_invocation_id` and the length guard | Assign one raw observation to each invocation with explicit indexing. There is no shared memory and no synchronization requirement. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| Separate `array<f32>` input and output plus `3u * i` | Retain the original inputs and write three adjacent output words per case. Bindings differ from the original archived probe and the normal elementwise kernel. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `tanh(v)`, `select(0.0, 1.0, v != v)`, `max(v, 0.0)` | Isolate the three raw forms that motivated the course's admission and activation rules. Store the comparison as f32 so all observations share a simple output layout. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |

Adding the stable formula or host rejection inside this probe would remove the behaviors it was designed to observe. An in-place four-word record would duplicate the archived buffer layout and give a less independent replication.

::: code-group

```wgsl [crates/deriva-gpu/src/shaders/float_probe.wgsl]
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x {
        return;
    }
    let v = input[i];
    out[3u * i] = tanh(v);
    out[3u * i + 1u] = select(0.0, 1.0, v != v);
    out[3u * i + 2u] = max(v, 0.0);
}
```

:::

## Step 8 — Test the mitigations and the tail

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::full`, `Tensor::vector`, `Tensor::scalar`, `Tensor::zeros` | Construct one-element, empty, full-workgroup-plus-tail and varied inputs. Known small integers give exact checks before more general tolerance comparisons. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards), [comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| Resident `add`, `mul`, `relu`, `tanh` and `download` | Test the result across a true GPU chain and cross-check the bound after a large product or ReLU. A carried bound can reject a further arithmetic operation even though the actual output fits f32. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `iter().zip()`, Part III `Tensor::tanh`, absolute tolerance and exact assertions | Compare every stable shader output with a CPU reference, including near zero and large signed inputs. The absolute check remains meaningful when the expected result approaches zero. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh), [comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `f32::from_bits(1)` and `magnitude_bound` | Exercise metadata for the smallest positive f32 subnormal without requiring a particular shader underflow result. Validate that the downloaded magnitude fits the carried envelope. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `matches!`, `#[ignore]` and `unwrap` | Distinguish validation failures from wrong output and make a missing physical adapter fail an explicitly requested run. A separate transfer test checks NaN rejection. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests), [host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |

Testing only 64 elements would miss under-dispatch at 65. Comparing only the range of tanh could accept an implementation returning zero everywhere. Checking just the first operand's range and ownership would leave an equivalent bug in the other binding undetected.

::: code-group

```rust [crates/deriva-gpu/tests/metal_elementwise.rs]
//! Verify elementwise computation and its admission rules on Metal.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a physical Metal adapter"]
fn round_up_and_chain_device_operations() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::full(&[65], -3.0).unwrap()).unwrap();
    let b = gpu.upload(&Tensor::full(&[65], 2.0).unwrap()).unwrap();
    let sum = gpu.add(&a, &b).unwrap();
    assert_eq!(gpu.download(&sum).unwrap().to_vec(), vec![-1.0; 65]);
    let product = gpu.mul(&a, &sum).unwrap();
    assert_eq!(gpu.download(&product).unwrap().to_vec(), vec![3.0; 65]);
    let values = gpu.relu(&sum).unwrap();
    assert_eq!(gpu.download(&values).unwrap().to_vec(), vec![0.0; 65]);
}

#[test]
#[ignore = "requires a physical Metal adapter"]
fn stable_tanh_saturates_and_matches_cpu_near_zero() {
    let mut gpu = Gpu::new().unwrap();
    let x = Tensor::vector(&[
        -1e30, -100.0, -1.0, -1e-4, -0.0, 1e-4, 1.0, 50.0, 88.0, 100.0, 1e30,
    ]);
    let input = gpu.upload(&x).unwrap();
    let y = gpu.tanh(&input).unwrap();
    for (got, want) in gpu.download(&y).unwrap().iter().zip(x.tanh().iter()) {
        assert!((got - want).abs() <= 2e-6, "got {got}, want {want}");
    }
    let relu = gpu.relu(&input).unwrap();
    assert_eq!(gpu.download(&relu).unwrap().to_vec()[0], 0.0);
    assert_eq!(
        gpu.download(&relu).unwrap().to_vec()[10],
        f64::from(1e30_f32)
    );
}

#[test]
#[ignore = "requires a physical Metal adapter"]
fn validates_shape_range_and_ownership() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::ones(&[2, 2]).unwrap()).unwrap();
    let b = gpu.upload(&Tensor::ones(&[4]).unwrap()).unwrap();
    assert!(matches!(gpu.add(&a, &b), Err(ComputeError::Shape)));
    assert!(matches!(gpu.mul(&a, &b), Err(ComputeError::Shape)));

    let edge = gpu.upload(&Tensor::scalar((1_u64 << 49) as f64)).unwrap();
    let product = gpu.mul(&edge, &edge).unwrap();
    assert_eq!(
        gpu.download(&product).unwrap().item().unwrap(),
        (1_u128 << 98) as f64
    );
    assert!(matches!(
        gpu.mul(&edge, &product),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.add(&product, &edge),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    assert!(matches!(
        gpu.mul(&product, &edge),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.add(&edge, &product),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let positive = gpu.relu(&product).unwrap();
    assert!(matches!(
        gpu.add(&edge, &positive),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let saturated = gpu.tanh(&positive).unwrap();
    assert_eq!(gpu.download(&saturated).unwrap().item().unwrap(), 1.0);

    let empty = gpu.upload(&Tensor::zeros(&[0, 3]).unwrap()).unwrap();
    let empty_sum = gpu.add(&empty, &empty).unwrap();
    assert_eq!(gpu.download(&empty_sum).unwrap().shape(), &[0, 3]);

    let foreign = Gpu::new().unwrap().upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(gpu.tanh(&foreign), Err(ComputeError::Transfer(_))));
    assert!(matches!(
        gpu.mul(&edge, &foreign),
        Err(ComputeError::Transfer(_))
    ));
    assert!(matches!(
        gpu.mul(&foreign, &edge),
        Err(ComputeError::Transfer(_))
    ));
}

#[test]
#[ignore = "requires a physical Metal adapter"]
fn accounts_for_subnormal_rounding_in_the_metadata() {
    let mut gpu = Gpu::new().unwrap();
    let tiny = f64::from(f32::from_bits(1));
    let x = gpu.upload(&Tensor::scalar(tiny)).unwrap();
    let y = gpu.mul(&x, &x).unwrap();
    assert!(y.magnitude_bound() >= f64::from(f32::MIN_POSITIVE));
    assert!(gpu.download(&y).unwrap().item().unwrap().abs() <= y.magnitude_bound());
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-gpu
cargo test -p deriva-gpu --test metal_elementwise -- --ignored
cargo test -p deriva-gpu --lib observes_raw_tanh_nan_predicate_and_max -- --ignored --nocapture
```

Four checked elementwise tests passed on the physical Apple M3. The raw test passed its finite control assertions and printed these lines in that configuration.

```text
Adapter: Apple M3
x=1e0 tanh=0.7615942 v!=v=0 max=1
x=5e1 tanh=NaN v!=v=0 max=50
x=8.8e1 tanh=NaN v!=v=0 max=88
x=1e2 tanh=NaN v!=v=0 max=100
x=-1e2 tanh=-1 v!=v=0 max=0
x=NaN tanh=NaN v!=v=0 max=0
x=inf tanh=NaN v!=v=0 max=inf
x=1e30 tanh=NaN v!=v=0 max=1000000000000000000000000000000
```

The NaN flag and max both returned zero for the NaN input. Large finite positive inputs returned NaN from built-in tanh. These are observations of WGSL executed via wgpu 30.0.2 on the measured Metal path. This probe does not pinpoint a lowering or optimization responsible for the results. The checked path separately exercises stable tanh, rejects host NaN before upload, and reports nonfinite download values. This part provides forward kernels only.

## Experiment and debugging

Predict what `gpu.add` does with shape `[65]` when only one workgroup is dispatched. Run the tail test to see why a missing output could look like a legitimate zero in another case. If you see binding validation errors at runtime, compare each WGSL binding with the exact entry order in `Job`.

## Completion criteria

- [ ] Explain which code rejects each invalid input and which code guards each tail invocation.
- [ ] Run the portable checks and the explicit checked and raw Metal tests.
- [ ] Describe the three observed raw outcomes and the separate fixes in the checked path.

## Next

[Reduction Kernels](./04-reduction-kernels) puts several invocations to work on one output.

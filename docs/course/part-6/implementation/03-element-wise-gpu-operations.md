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
| `tests/metal_elementwise.rs` | Verify the checked operations on a real adapter. |

**Overview only.** `gpu.add(&a, &b)?`, `gpu.mul(&a, &b)?`, `gpu.relu(&a)?`, and `gpu.tanh(&a)?` return resident tensors. Binary shapes must match exactly. Kernel operations borrow `&mut Gpu` to update the cache. Transfer methods still use a shared borrow.

## Step 1 — Store pipelines on their device

| Primitive or library API | Why this file uses it |
| --- | --- |
| `HashMap<&'static str, wgpu::ComputePipeline>` | The key is the embedded source because each shader uses the single entry point `main`. A pipeline belongs to the device that created it, so the map lives on the owning `Gpu`. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `HashMap::new()` | Start with an empty cache because no shader has been requested when the device opens. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) |
| `Arc<()>` | Keep the existing context token so resident buffers can prove they belong to this connection. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `pub(crate)` | Share device fields with sibling GPU modules while keeping handles and the cache out of the public API. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `OpenError` | Preserve the existing startup failures as typed values before exposing any new compute methods. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `Default::default()` | Start descriptors with the existing defaults so pipeline support does not change device features or limits. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `const BACKENDS` with `cfg!` | Keep the per-platform backend choice from lesson 1. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `pollster::block_on` | Complete asynchronous adapter and device requests within the existing synchronous constructor. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `submit([])` | Preserve the smoke check's empty submission so it exercises the queue without a shader. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |
| `poll` | Preserve the separate host wait so later batched work need not wait after every dispatch. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |

`Gpu::run` builds the shader module and pipeline on the first lookup for that source. If a shader exposed several entry points, the cache key would also need to include the selected entry point so distinct pipelines could share a source without colliding.

Recompiling every shader for every call would make repeated dispatch costs include repeated pipeline setup. A process-wide map would need both synchronization and per-device keys. A local `Mutex` would permit compute through `&Gpu` but would add locking to a path where this API can require an exclusive borrow.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a GPU adapter and open a headless compute device.

use std::{collections::HashMap, error::Error, fmt, sync::Arc};

/// Why a GPU device could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// The course selects no backend for this operating system.
    UnsupportedPlatform,
    /// wgpu found no adapter on the selected backends.
    Adapter(wgpu::RequestAdapterError),
    /// wgpu could not create the device and queue.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                f.write_str("the GPU lessons need macOS (Metal), Linux (Vulkan) or Windows")
            }
            Self::Adapter(error) => write!(f, "selecting a GPU adapter: {error}"),
            Self::Device(error) => write!(f, "opening the GPU device: {error}"),
        }
    }
}

impl Error for OpenError {}

/// The wgpu backends the course may select when built for this operating system:
/// Metal on macOS, Vulkan on Linux, Vulkan or Direct3D 12 on Windows, none elsewhere.
const BACKENDS: wgpu::Backends = if cfg!(target_os = "macos") {
    wgpu::Backends::METAL
} else if cfg!(target_os = "linux") {
    wgpu::Backends::VULKAN
} else if cfg!(target_os = "windows") {
    wgpu::Backends::VULKAN.union(wgpu::Backends::DX12)
} else {
    wgpu::Backends::empty()
};

/// A headless GPU device and its queue.
pub struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    pub(crate) identity: Arc<()>,
    pub(crate) pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
}

impl Gpu {
    /// Open a device on this platform's backend with the default limits and no
    /// optional features.
    pub fn new() -> Result<Self, OpenError> {
        if BACKENDS.is_empty() {
            return Err(OpenError::UnsupportedPlatform);
        }
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, OpenError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: BACKENDS,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                // Rank hardware GPUs before a CPU implementation such as lavapipe.
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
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
| `ComputeError` | Distinguish shape, arithmetic range and dispatch limit failures from errors in resident buffers. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `From<GpuError>` | Wrap the underlying transfer error so `?` can propagate it without a conversion at each call. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `Error` | Permit the compute error to be returned across ordinary Rust error boundaries. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `fmt::Display` | Give each error a readable explanation, including the rejected magnitude estimate. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `arithmetic_bound` | Refuse operands whose carried estimate exceeds the allowed arithmetic range before dispatch. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `magnitude_bound` | Read the existing host estimate without downloading the tensor. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `1_u64 << 49` | Set the admission limit to an exact power of two before widening to f64. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `f32::MIN_POSITIVE as f64` | Use the smallest normal f32 value as the additive reserve for subnormal rounding. Widening keeps host bound arithmetic in f64. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `div_ceil` | Cover a partial group without adding to the item count before dividing. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `u32::try_from` | Detect a group count that cannot fit the wgpu dispatch parameter. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `device.limits()` | Compare the converted count with the configured axis limit instead of assuming every device supports the same grid. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `Job<'a>` | Bundle the parameters and grid for one submission and keep the resource references tied to that job. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `&'static str` | Borrow fixed labels and embedded WGSL for the program's lifetime. The source doubles as the cache key without allocating a string at each lookup. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `&'a [&'a wgpu::Buffer]` | Pass a borrowed input list because the caller retains tensor and buffer ownership. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `[u32; 4]` | Carry one 16-byte uniform in the layout used by all of these shaders. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `HashMap::entry` | Look up the pipeline by its source and allow insertion through the same lookup. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) |
| `or_insert_with` | Create the missing pipeline only at its first use. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `create_shader_module` | Turn the embedded WGSL into a module that can be referenced by the descriptor. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) |
| `create_compute_pipeline` | Select `main` with default compilation options and infer the binding layout from the shader. [Pipeline cache](/course/part-6/theory/02-gpu-execution-model#pipeline-cache) · [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `create_buffer` | Give each job its own uniform allocation so its encoded commands keep their own parameter values. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `UNIFORM` | Declare that the shader reads the parameter buffer as a uniform. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `COPY_DST` | Permit the queue write that fills the uniform before the dispatch. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `iter` | Borrow each parameter word for serialization without moving the array. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `flat_map` | Flatten the individual byte arrays into the contiguous upload sequence. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `to_le_bytes` | Emit the byte order expected by the WGSL word layout. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `write_buffer` | Queue the parameter bytes so the next submission can use them. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `once` | Put each singleton buffer, the uniform and the output, into the iterator alongside the input list. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `chain` | Keep binding order deterministic: uniform first, then inputs, then output. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `copied` | Copy the input references without cloning their buffers. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `zip` | Pair the unbounded `0..` counter with the finite list so numbering stops with the final buffer. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `get_bind_group_layout(0)` | Obtain the inferred group-zero layout from the selected pipeline. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `create_bind_group` | Match the prepared resource entries to the shader layout for this dispatch. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `as_entire_binding` | Bind each full allocation because these jobs use dedicated buffers without subranges. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `create_command_encoder` | Record commands for a single submission. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `begin_compute_pass` | Open the compute pass in a nested scope so its mutable borrow ends before encoder finalization. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `set_pipeline` | Select the cached entry point and resource layout for the pass. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `set_bind_group` | Attach group zero with no dynamic offsets because the buffers are bound at their original offsets. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `dispatch_workgroups` | Use the checked x and y group counts and a depth of one. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| `finish` | Convert the encoder into the command buffer the queue accepts after the pass ends. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `submit` | Queue the work without waiting on the host so dependent resident operations can submit in order. [Ordered passes](/course/part-6/theory/09-gpu-synchronization#ordered-passes) |
| `#[cfg(test)]` | Compile the host-only grid checks with the tests. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `assert_eq!` | Verify exact integer group counts around workgroup boundaries. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| `matches!` | Check the error variant when a requested grid exceeds the limit. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) · [Patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |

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
| `include_str!` | Embed the WGSL at compile time so running the program does not require a shader file at a runtime path. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `#[repr(u32)]` | Keep the Rust operation discriminants in the type that the WGSL uniform expects. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `op as u32` | Encode the selected operation as the word used by the shader switch. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `check_device` | Reject either input if its ownership token differs from this device's token. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `a.shape() != b.shape()` | Check the full dimensions because equal lengths alone do not imply the same logical shape. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `arithmetic_bound` | Apply the tighter guard for binary arithmetic. ReLU and tanh check ownership and use the full admitted resident finite range. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `?` | Return on an admission error before creating any dispatch. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `2.0 * (a_bound + b_bound)` | Reserve normal rounding headroom above the real addition bound for downstream calls. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `2.0 * a_bound * b_bound` | Reserve normal rounding headroom above the real product bound for downstream calls. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `SUBNORMAL_MARGIN` | Add a small absolute allowance for rounding around the subnormal range. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `is_empty` | Preserve the input shape while avoiding a dispatch for zero elements. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `groups_for` | Check the rounded-up grid against the device's dispatch limit. [Dispatch arithmetic](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic) |
| `LANES` | Match the shader's width of 64 so the host covers every valid index. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `len as u32` | Encode the logical count exactly because the upload and allocation policy already limits it to 2²⁰. [Dispatch in Rust](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-rust) |
| `allocate` | Supply a fresh writable output so subsequent consumers can rely on unchanged inputs. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `Job` | Reuse the same binding layout for all operations. A unary operation supplies its input twice because both input slots are read-only. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |

Loading the WGSL from a file at runtime would make shader edits possible without recompiling Rust. The executable would then need a path to the deployed file and would have to report file-loading failures. In-place mutation would permit another reference to observe different values and require tracking buffer aliases. Per-operation shaders could use fewer bindings for unary work and avoid the shared switch, at the cost of four pipelines and another layout to teach. Broadcasting would require new index logic, while equal shapes let corresponding flat positions pair directly. Re-reading the output after every call to tighten its bound would force transfers and waits that defeat residence.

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
| `@group(0)` | Use the group index that the host sets for its dispatch. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `@binding` | Give every resource a slot number that matches the job encoder's entry. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `var<uniform>` | Share one parameter block with all invocations. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `vec4<u32>` | Match the host's four-word block. `.x` is the length and `.y` the operation code. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `var<storage, read>` | Keep the dense input allocations read-only so the host can bind one input twice for a unary operation. [Address spaces](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces) |
| `var<storage, read_write>` | Let each valid invocation write to its own output slot. [Address spaces](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces) |
| `array<f32>` | Index values directly in dense order with the precision supported by this backend. [Address spaces](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces) |
| `@compute` | Declare the function as a compute entry point. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `@workgroup_size(64)` | Give each group 64 independent lanes, matching the width used to compute the grid. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `global_invocation_id` | Get a dispatch-wide x-coordinate for the flat tensor index. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `return` | Stop padded invocations before storage access because no workgroup barrier waits for them. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `switch` | Select a case using the uniform operation tag shared across the dispatch. The default carries the private tanh code. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `+` | Add two values at the invocation's own index. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `*` | Multiply two values at that same index. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `max` | Implement ReLU for admitted finite input. The host path rejects NaN before it can be hidden by this built-in. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `fn` | Reuse a named helper to explain and test the stable tanh calculation. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `let` | Bind each intermediate once so the two uses of the exponential share the same value. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `f32` | Use the accepted shader scalar type for the tanh helper. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `abs` | Make the exponent depend on magnitude, with sign restored at the end. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `exp` | Evaluate a nonpositive exponent, which avoids overflow from a large positive input. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `x < 0.0` | Choose whether to reverse the sign using a finite comparison, which makes no guarantee about signed zero. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `select` | Choose the sign of an already-safe value because both arguments may be evaluated. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |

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
| `mod compute` | Compile the shared host machinery without exposing internal job construction. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `mod elementwise` | Compile the inherent arithmetic methods on the public `Gpu` type. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use compute::ComputeError` | Expose errors via the existing public crate entry point. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `#[cfg(test)]` | Keep the raw probe's private buffer access in test builds. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

A public unchecked upload convenience would undermine the range contract for downstream kernels. Mixing the probe into the library's normal dispatch path would introduce separate rules into every operation.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI GPU lessons.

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
| `#[ignore]` | Require an explicit opt-in before using the real GPU adapter. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `Gpu::new` | Run the probe through the real device and queue so it observes the selected backend, whose name it prints. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `include_str!` | Embed the diagnostic WGSL with the test binary. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `f32::NAN` | Send a NaN as runtime data for the predicate and maximum cases. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `f32::INFINITY` | Test an infinite runtime input alongside large finite controls. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `create_buffer` | Supply unchecked storage reserved for this probe because normal upload refuses exceptional inputs. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `write_buffer` | Queue the actual runtime bytes and avoid constant-expression evaluation in WGSL. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `into_iter` | Yield the copied f32 input array's values for little-endian encoding. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `flat_map` | Flatten the four-byte outputs of the encoder in input order. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `f32::to_le_bytes` | Supply the f32 words through storage in the shader's byte order. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `collect` | Materialize the byte vector needed by the upload call. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `Job` | Dispatch the probe with its own packed output layout. [Bindings](/course/part-6/theory/06-gpu-kernels#bindings) |
| `read_buffer` | Copy the raw result bytes to the host because normal download rejects non-finite results. [Readback](/course/part-6/theory/05-host-and-device-memory#readback) |
| `chunks_exact` | Partition the byte stream into whole four-byte output words. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `f32::from_le_bytes` | Decode observed values in the order they were written. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `zip` | Pair each original input with the three decoded values it produced. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `println!` | Record the adapter and observed outputs for reproducing the study. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `assert!` | Compare the finite control's tanh against a CPU result with a tolerance of `2e-5`, twice the absolute error WGSL allows built-in `tanh`, so any conforming backend passes. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `assert_eq!` | Check that the maximum and predicate columns for the finite control have their expected exact values. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |

Hard-coding NaN on every device as a required outcome would turn a backend observation into a portable claim. A host-only evaluation would test Rust floating-point behavior while missing shader translation and compilation. Supplying shader literals instead of storage values would introduce a different constant-evaluation path.

::: code-group

```rust [crates/deriva-gpu/src/probe.rs]
//! Local floating-point observations. This module exists only in tests.

use crate::{Gpu, compute::Job};

const SHADER: &str = include_str!("shaders/float_probe.wgsl");

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
    // WGSL allows built-in tanh an absolute error of 1e-5; 2e-5 leaves room for rounding.
    assert!((result[0] - 1.0_f32.tanh()).abs() < 2e-5);
    assert_eq!(&result[1..3], &[0.0, 1.0]);
}
```

:::

## Step 7 — Keep the three raw shader expressions visible

| WGSL primitive | Why this file uses it |
| --- | --- |
| `@workgroup_size(1)` | Assign one runtime sample to each group, without cooperative memory or synchronization. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `global_invocation_id` | Index the corresponding input by its dispatch-wide x-coordinate. [Invocation IDs](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| `return` | Skip storage access if an invocation falls outside the declared input count. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `array<f32>` | Keep separate input and output arrays so observations cannot overwrite the input samples. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `3u * i` | Give each invocation three adjacent result slots. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `tanh(v)` | Isolate the built-in used in the large-input observation. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `select(0.0, 1.0, v != v)` | Store the predicate as f32 to share the output layout with the arithmetic observations. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |
| `max(v, 0.0)` | Observe whether the built-in preserves or hides the supplied NaN on this backend. [Metal probe](/course/part-6/theory/06-gpu-kernels#metal-probe) |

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
| `Tensor::full` | Create uniform inputs, including 65 elements so an incomplete final workgroup is exercised. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `Tensor::vector` | Specify mixed signs and smaller arrays exactly for reference comparisons. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `Tensor::scalar` | Supply a single chosen value for checking the carried range and subnormal behavior. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `Tensor::zeros` | Construct an empty tensor with its intended shape. [Tail guards](/course/part-6/theory/03-threads-and-thread-blocks#tail-guards) |
| `Gpu::add` | Verify a same-shape kernel result and typed errors for invalid operands. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `Gpu::mul` | Exercise a resident operation chain and a large product that exceeds the next operation's admission bound. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `Gpu::relu` | Check finite activation and preservation of the carried input envelope. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `Gpu::tanh` | Check large finite and near-zero activations through the stable GPU implementation. [Stable tanh](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| `download` | Bring back the final values so tests can check the GPU results against the CPU. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `iter` | Visit each reference value without cloning the vector. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `zip` | Check pairwise obtained and expected values at corresponding positions. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Tensor::tanh` | Compute an independent CPU reference for the same activation. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `assert!` | Apply absolute tolerance near zero and verify the downloaded magnitude remains within the recorded bound. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `assert_eq!` | Check shapes and exactly representable fixtures. [Comparison](/course/part-6/theory/06-gpu-kernels#comparison) |
| `f32::from_bits(1)` | Use the smallest positive f32 subnormal without requiring a particular shader underflow result. [Float contract](/course/part-6/theory/06-gpu-kernels#float-contract) |
| `magnitude_bound` | Test the recorded estimate even when the actual value is zero after underflow. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `matches!` | Distinguish expected validation variants from other errors. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `#[ignore]` | Keep hardware-only tests outside the normal host suite. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `unwrap` | Fail an explicitly invoked test if device creation, dispatch or transfer cannot complete. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Testing only 64 elements would miss under-dispatch at 65. Comparing only the range of tanh could accept an implementation returning zero everywhere. Checking just the first operand's range and ownership would leave an equivalent bug in the other binding undetected.

::: code-group

```rust [crates/deriva-gpu/tests/metal_elementwise.rs]
//! Verify elementwise computation and its admission rules on the GPU.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn stable_tanh_saturates_and_matches_cpu_near_zero() {
    let mut gpu = Gpu::new().unwrap();
    let x = Tensor::vector(&[
        -1e30, -100.0, -1.0, -1e-4, -0.0, 1e-4, 1.0, 50.0, 88.0, 100.0, 1e30,
    ]);
    let input = gpu.upload(&x).unwrap();
    let y = gpu.tanh(&input).unwrap();
    for (got, want) in gpu.download(&y).unwrap().iter().zip(x.tanh().iter()) {
        assert!((got - want).abs() <= 2e-6, "got {got}, want {want}");
        assert!(got.abs() <= y.magnitude_bound(), "got {got}");
    }
    let relu = gpu.relu(&input).unwrap();
    assert_eq!(gpu.download(&relu).unwrap().to_vec()[0], 0.0);
    assert_eq!(
        gpu.download(&relu).unwrap().to_vec()[10],
        f64::from(1e30_f32)
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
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

Four checked elementwise tests passed on the physical Apple M3. The raw test passed its finite control assertions and printed these lines in that configuration, Metal on Apple M3. On another adapter or backend the exceptional rows can differ; only the first row is asserted ([why](/course/part-6/theory/06-gpu-kernels#metal-probe)).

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
- [ ] Run the portable checks and the explicit checked and raw hardware tests.
- [ ] Describe the three observed raw outcomes and the separate fixes in the checked path.

## Next

[Reduction Kernels](./04-reduction-kernels) puts several invocations to work on one output.

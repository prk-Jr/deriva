---
track: implementation
lesson: Part VI · Implementation lesson 1
status: available
prerequisites:
  - text: "Tensor Autograd"
    link: /course/part-3/implementation/06-tensor-autograd
  - text: "GPU Execution Model"
    link: /course/part-6/theory/02-gpu-execution-model
companions:
  - text: "GPU Execution Model"
    link: /course/part-6/theory/02-gpu-execution-model
---

# GPU Device Initialization

<LessonMeta />

::: info Platform and scope
GPU execution in Part VI requires macOS with a physical Metal adapter. The course tested it on Apple M3. The GPU path runs forward operations on `f32` tensors. Autograd stays on the CPU. Part VII uses this backend for its Metal examples and tests.

On other platforms the crate builds, the normal test suite skips the ignored hardware tests, and `Gpu::new()` returns `UnsupportedPlatform`. After [CPU/GPU Backend Comparison](/course/part-6/implementation/06-cpu-gpu-backend-comparison), you can run the CPU-only example with `cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu`. Run `rustup update` if Cargo reports that a GPU dependency requires Rust 1.87.
:::

A CPU tensor is already an object you can inspect. GPU execution begins a step earlier. First choose a backend, find an adapter, and obtain the device and queue that will own our work. This lesson opens a compute-only connection and submits an empty batch as a smoke check.

## Learning objective

Distinguish an instance, adapter, device and queue by the initialization call that produces each one. Assert that Metal was actually selected.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The existing workspace and glob for member crates | [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives) |
| Metal, wgpu and the distinction between an adapter and a device | [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack), [device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| Executing a future from a synchronous program | [Rust async and pollster](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| Propagating a typed error | [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |

Run Cargo commands from the **learner workspace**, where the Part III tensor crate and `scripts/check.sh` already live. The normal checks compile the Rust host code and skip the ignored hardware tests. Later lessons embed WGSL in Rust, and the explicit hardware commands compile and execute the shaders. Running an ignored test or a GPU example requires native macOS and access to a physical Metal adapter. The observed runs used Rust 1.99.1 on an Apple M3.

## What you will build

```text
crates/deriva-gpu/
├── Cargo.toml
├── src/device.rs
├── src/lib.rs
├── tests/metal_device.rs
└── examples/gpu_device.rs
```

**Overview only.** `Gpu::new()` initializes the connection. `adapter_info()` borrows its metadata and `check_queue()` submits and waits for an empty batch.

## Step 1 — The crate manifest

| Primitive or dependency | Why this file uses it |
| --- | --- |
| `version.workspace`, `edition.workspace`, `[lints]` | New crates inherit the existing package conventions and safe-Rust policy. The root's member glob discovers this manifest. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |
| Member `rust-version = "1.87"` | Both the installed wgpu 30.0.2 manifest and `cargo info --offline wgpu@30.0.2` declare 1.87.0. This records the member's dependency floor while earlier members retain their declared 1.85. The actual full workspace was tested on Rust 1.99.1. [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack) |
| Path dependency `deriva-tensor` | The transfer lesson converts existing logical tensor views and preserves their shapes. Part III remains the sole owner of host tensor behavior. [Backend boundary](/course/part-6/theory/01-cpu-vs-gpu-architecture#backend-boundary) |
| `wgpu = "=30.0.2"` with `std`, `wgsl`, `metal` | Pin the descriptor and mapping APIs used in the lessons. Enable standard-library support, WGSL translation and the tested native backend. The driver and shader toolchain still influence local results. [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack) |
| `pollster = "=1.0.1"` | A small blocking executor drives the adapter/device futures once during startup. The main thread can wait here because the program has no other work to schedule. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async) |

Using Apple's Metal bindings directly would require setting up native descriptors and translating or rewriting the WGSL kernels. Automatic selection from wgpu's complete backend set would expand the shader and runtime combinations under test. A Tokio runtime would introduce task scheduling for two startup futures completed serially.

::: code-group

```toml [crates/deriva-gpu/Cargo.toml]
[package]
name = "deriva-gpu"
description = "Metal compute lessons for Deriva tensors"
version.workspace = true
edition.workspace = true
rust-version = "1.87"

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }
pollster = "=1.0.1"
wgpu = { version = "=30.0.2", default-features = false, features = ["std", "wgsl", "metal"] }

[lints]
workspace = true
```

:::

## Step 2 — Open and identify the device

| Primitive or library API | Why this file uses it |
| --- | --- |
| `enum OpenError`, `#[derive(Debug)]`, `fmt::Display`, `std::error::Error` | Separate an unsupported target from adapter selection and device creation. Preserve wgpu's typed failure at each boundary and allow the executable's `?` to box it. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `cfg!(target_os = "macos")`, `pollster::block_on` | Return a clear error before asking a different platform for this backend. Initialize synchronously for the native executable while keeping wgpu's futures in one private `async fn`. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| `InstanceDescriptor`, struct update, `Backends::METAL` | Override the backend field of the headless descriptor. No display handle or render surface is needed when only the compute queue is used. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `request_adapter`, `request_device`, `.await`, `.map_err` and `?` | Await the selection and opening steps in order. Default options avoid requesting optional device features such as timestamps or f64 shader support. Map each failure before returning so its stage survives. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `Device`, `Queue`, `AdapterInfo` and `&wgpu::AdapterInfo` | Keep the handles that subsequent lessons use to allocate, submit and wait. The metadata getter lends a read-only reference to avoid cloning the name. Mark the operational handles `pub(crate)` for later sibling modules. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `submit([])`, `poll(PollType::wait_indefinitely())` | Exercise queue submission and progress without a shader. `poll` waits for submitted work and exposes the wait failure as a `PollError`. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |

A rendering tutorial might take a window and compatible surface to choose its adapter. That ties initialization to presentation and makes a headless compute test need a GUI. Opening a device on every operation would also lose per-device buffers and pipeline state. Collapsing errors into `None` would leave the learner unable to identify which request failed.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a Metal adapter and open a headless compute device.

use std::{error::Error, fmt};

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

## Step 3 — Expose the entry point

| Primitive | Why this file uses it |
| --- | --- |
| `mod device` | Include the implementation in the crate and keep the module private. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use device::{Gpu, OpenError}` | Give examples and integration tests the short public paths while retaining freedom to move the implementation. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

Putting initialization inside `lib.rs` would mix the public API index with backend details as future modules arrive. Declaring `pub mod device` would expose the internal module path for callers to depend on.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI Metal lessons.

mod device;

pub use device::{Gpu, OpenError};
```

:::

## Step 4 — Assert the selected backend

| Primitive or dependency | Why this file uses it |
| --- | --- |
| Integration test target and `use deriva_gpu::Gpu` | Exercise the same public entry point an external user can call. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `#[test]`, `#[ignore = "..."]`, `.unwrap()` | Opt into hardware execution explicitly. Once requested, a failure to obtain or use Metal fails this test at the responsible call. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `assert_eq!` and `assert!` | Check identity fields supplied by the real adapter. A booted process alone could conceal that another backend was selected. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |

A mock adapter could test the API shape while missing actual Metal availability. Catching initialization errors and returning early from the test would report success on a machine where a physical run never happened.

::: code-group

```rust [crates/deriva-gpu/tests/metal_device.rs]
//! Physical Metal integration check.

use deriva_gpu::Gpu;

#[test]
#[ignore = "requires a physical Metal adapter"]
fn opens_a_headless_metal_device() {
    let gpu = Gpu::new().unwrap();
    assert_eq!(gpu.adapter_info().backend, wgpu::Backend::Metal);
    assert!(!gpu.adapter_info().name.is_empty());
    gpu.check_queue().unwrap();
}
```

:::

## Step 5 — Print the actual adapter

| Primitive | Why this file uses it |
| --- | --- |
| `Result<(), Box<dyn std::error::Error>>` and `?` | The short executable can carry both startup and queue errors through one return type. The library keeps the concrete typed errors. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `println!` with `{}` and `{:?}` | Display the adapter's readable name and the enum variant for its backend. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `gpu.check_queue()` | Submit work before exiting so this exercise covers use of the queue handle as well as initialization. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |

Printing a constant backend label could mask a descriptor mistake. Unwrapping both fallible calls would turn an expected unavailable-adapter error into a panic in the executable. A custom example-level enum would duplicate conversions for a two-call program.

::: code-group

```rust [crates/deriva-gpu/examples/gpu_device.rs]
//! Open and identify the headless compute device.

use deriva_gpu::Gpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;
    let info = gpu.adapter_info();
    println!("Adapter: {}", info.name);
    println!("Backend: {:?}", info.backend);
    gpu.check_queue()?;
    Ok(())
}
```

:::

## Run and inspect

```bash
cargo check -p deriva-gpu --all-targets
cargo test -p deriva-gpu
cargo test -p deriva-gpu --test metal_device -- --ignored
cargo run --quiet -p deriva-gpu --example gpu_device
```

Normal `cargo test` reports the device test as ignored. The explicit hardware command passed one test on the tested adapter. The executable printed the following stdout on that same machine.

```text
Adapter: Apple M3
Backend: Metal
```

The name comes from the selected adapter. If selection fails with `Adapter(NotFound { ... })`, check whether the shell can access a physical Metal adapter. The sandbox used during authoring produced this error even though the same binary succeeded with device access.

## Experiment

Read the [cost model](/course/part-6/theory/01-cpu-vs-gpu-architecture#cost-model) and predict what timing this program would include. Explain how starting the process, selecting a device and waiting for an empty submission differ from timing arithmetic.

## Completion criteria

- [ ] Identify the four handles involved in initialization and the one used for submissions.
- [ ] Run the portable commands and, with Metal access, the explicit hardware commands.
- [ ] Explain what the normal ignored result establishes and what the physical test adds.

## Next

[Memory Transfers](./02-memory-transfers) sends actual tensor values through the queue.

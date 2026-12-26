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
GPU execution in Part VI needs a GPU adapter on one of three backends: Metal on macOS, Vulkan on Linux, or Vulkan or DX12 on Windows ([backends and portability](/course/part-6/theory/02-gpu-execution-model#portability)). Every recorded GPU result in this part comes from Metal on an Apple M3. A continuous-integration job is set up to run the hardware tests on Linux through lavapipe, a Vulkan driver that runs on the CPU; the course has not run DX12. The GPU path runs forward operations on `f32` tensors. Autograd stays on the CPU. Part VII uses this backend for its GPU examples and tests.

Without an adapter the crate still builds, the normal test suite skips the ignored hardware tests, and `Gpu::new()` returns an error: `UnsupportedPlatform` on other operating systems, or an adapter error. After [CPU/GPU Backend Comparison](/course/part-6/implementation/06-cpu-gpu-backend-comparison), you can run the CPU-only example with `cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu`. Run `rustup update` if Cargo reports that a GPU dependency requires Rust 1.87.
:::

A CPU tensor is already an object you can inspect. GPU execution begins a step earlier. First choose a backend, find an adapter, and obtain the device and queue that will own our work. This lesson opens a compute-only connection and submits an empty batch as a smoke check.

## Learning objective

Distinguish an instance, adapter, device and queue by the initialization call that produces each one. Assert that the backend expected for your operating system was actually selected.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The existing workspace and glob for member crates | [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives) |
| wgpu, its backends and the distinction between an adapter and a device | [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack), [device setup](/course/part-6/theory/02-gpu-execution-model#device-setup), [backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| Executing a future from a synchronous program | [Rust async and pollster](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| Propagating a typed error | [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |

Run Cargo commands from the **learner workspace**, where the Part III tensor crate and `scripts/check.sh` already live. The normal checks compile the Rust host code and skip the ignored hardware tests. Later lessons embed WGSL in Rust, and the explicit hardware commands compile and execute the shaders. Running an ignored test or a GPU example requires an adapter on your platform's backend: Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows. On Linux that means the Vulkan loader and a Vulkan driver for your GPU must be installed; Debian and Ubuntu package the loader as `libvulkan1` and Mesa's drivers, including the CPU driver lavapipe, as `mesa-vulkan-drivers`. The observed runs used Rust 1.99.1 on an Apple M3 with Metal.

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
| `version.workspace` | Inherit the common learner package version because the new crate belongs to the same workspace. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |
| `edition.workspace` | Inherit the workspace edition so member crates apply the same language rules. |
| `[lints]` | Inherit the workspace lint settings so the GPU crate follows the existing safe-Rust policy. |
| `rust-version = "1.87"` | Record the wgpu 30.0.2 dependency floor published in its manifest. Earlier members retain 1.85 and the complete workspace was tested on 1.99.1. [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack) |
| `deriva-tensor` | Use the workspace path dependency because transfer code must preserve Part III tensor shapes and logical values. [Backend boundary](/course/part-6/theory/01-cpu-vs-gpu-architecture#backend-boundary) |
| `wgpu = "=30.0.2"` | Pin the descriptor and mapping API used in the lessons because these signatures vary between versions. [The wgpu stack](/course/part-6/theory/02-gpu-execution-model#wgpu-stack) |
| `default-features = false` | Select backends explicitly instead of taking wgpu's defaults, which also include OpenGL ES and WebGPU in the browser. |
| `std` | Enable wgpu's standard-library support for this native application. |
| `wgsl` | Enable WGSL translation because the compute examples embed WGSL shaders. |
| `metal` | Compile the Metal backend, used on macOS. Every recorded GPU result in this part comes from it. Local driver and shader-toolchain versions still affect behavior. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `vulkan` | Compile the Vulkan backend, used on Linux and Windows. wgpu builds it only for those platforms (and Android), so it adds nothing to a macOS build. |
| `dx12` | Enable the Direct3D 12 backend, built only for Windows. The course has never built or run it. |
| `pollster = "=1.0.1"` | Drive startup futures because the main thread can block while the headless example opens a device. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async) |

Using Apple's Metal bindings directly would require setting up native descriptors and translating or rewriting the WGSL kernels. Taking wgpu's default feature set would also compile OpenGL ES, whose downlevel limits the course does not test. Enabling only `metal`, as the first version of this course did, keeps every observation on one stack but leaves Linux and Windows without a device. A Tokio runtime would introduce task scheduling for two startup futures completed serially.

::: code-group

```toml [crates/deriva-gpu/Cargo.toml]
[package]
name = "deriva-gpu"
description = "GPU compute lessons for Deriva tensors"
version.workspace = true
edition.workspace = true
rust-version = "1.87"
license.workspace = true

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }
pollster = "=1.0.1"
wgpu = { version = "=30.0.2", default-features = false, features = ["std", "wgsl", "metal", "vulkan", "dx12"] }

[lints]
workspace = true
```

:::

## Step 2 — Open and identify the device

| Primitive or library API | Why this file uses it |
| --- | --- |
| `OpenError` | Preserve the distinction between an unsupported platform, adapter selection and device opening. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `#[derive(Debug)]` | Give test failures a structured view of each startup error. |
| `fmt::Display` | Explain the failing stage because the underlying wgpu error alone would lose the course's context. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `std::error::Error` | Let the example use a boxed error while the library keeps its typed variants. |
| `const BACKENDS` with `cfg!` | Write out, per target operating system, which backends the instance may use: `METAL`, `VULKAN`, or `VULKAN \| DX12`. `cfg!` is a compile-time boolean, so the constant is fixed when the crate is built. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `Backends::union`, `Backends::empty` | Combine two flags, or name no backend, in a `const` context, where the `\|` operator is not available. |
| `BACKENDS.is_empty()` | Return `UnsupportedPlatform` before any request on an operating system the course does not support. |
| `pollster::block_on` | Expose a synchronous opening method because the executable has no other futures to schedule. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| `async fn` | Keep the two asynchronous wgpu requests in a private helper. |
| `InstanceDescriptor` | Describe a compute-only instance because startup does not need a display handle or render surface. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `..descriptor` | Override only the backend field and retain the headless defaults for the rest. [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `backends: BACKENDS` | Restrict the instance to this platform's backends. |
| `request_adapter` | Select one adapter from those backends, with no surface. |
| `PowerPreference::HighPerformance` | Rank hardware GPUs before a CPU implementation such as lavapipe when both are present. With the default, `None`, wgpu keeps the drivers' order. On a single-adapter Apple silicon Mac both give the same adapter. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `..Default::default()` | Keep the other request options, such as no compatible surface and no forced fallback adapter, at their defaults. |
| `request_device` | Open a logical device and queue on that adapter using default limits and no optional features. |
| `.await` | Wait for selection before opening because the device request needs the chosen adapter. |
| `.map_err` | Tag each failure with its opening stage before returning it. |
| `?` | Return a typed error immediately because later steps require a successful earlier result. |
| `Device` | Retain the handle used for allocation and polling. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |
| `Queue` | Retain the handle used to submit commands. |
| `AdapterInfo` | Retain identifying metadata because the example and hardware test need to inspect adapter selection. |
| `&wgpu::AdapterInfo` | Lend the existing metadata so callers can inspect it without cloning the name. [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `pub(crate)` | Give later sibling modules access to the device and queue while keeping those fields out of the public API. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `submit([])` | Exercise queue submission before a compute shader is introduced. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |
| `Device::poll` | Drive completion of submitted work and expose a possible poll error. |
| `PollType::wait_indefinitely()` | Ask the smoke check to wait for submitted work because it should finish before the test returns. |

`Backends::PRIMARY` would let wgpu pick from Vulkan, Metal, DX12 and browser WebGPU on every platform, so the course's choice per operating system would be implicit. Reading the `WGPU_BACKEND` environment variable through wgpu's helpers would let you override the choice, at the cost of a second configuration path to explain and test. A rendering tutorial might take a window and compatible surface to choose its adapter. That ties initialization to presentation and makes a headless compute test need a GUI. Opening a device on every operation would also lose per-device buffers and pipeline state. Collapsing errors into `None` would leave the learner unable to identify which request failed.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a GPU adapter and open a headless compute device.

use std::{error::Error, fmt};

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
| `mod device` | Include the implementation in the crate while keeping the module private. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use device::{Gpu, OpenError}` | Offer stable public paths because examples and integration tests import these types from the crate root. |

Putting initialization inside `lib.rs` would mix the public API index with backend details as future modules arrive. Declaring `pub mod device` would expose the internal module path for callers to depend on.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI GPU lessons.

mod device;

pub use device::{Gpu, OpenError};
```

:::

## Step 4 — Assert the selected backend

| Primitive or dependency | Why this file uses it |
| --- | --- |
| Integration test target | Exercise the API from outside the library crate, as an ordinary caller would. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `use deriva_gpu::Gpu` | Import through the public crate root so the test covers the published export. |
| `#[test]` | Register the smoke check with the Rust test harness. |
| `#[ignore]` | Require explicit hardware opt-in because the normal suite can run without a GPU adapter. |
| `expected_backends()` with `cfg!` | Write the expected backends per operating system a second time, independently of `device.rs`, so a wrong flag there fails here: Metal on macOS, Vulkan or DX12 on Windows, Vulkan otherwise. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `&'static [wgpu::Backend]` | Return a borrowed list of constants, because Windows has two acceptable answers. |
| `.unwrap()` | Fail at the opening or queue call if a device was requested but the operation failed. |
| `contains` and `assert!` with a message | Check the actual backend is one of the expected ones, and print it if not, because a successful open alone cannot prove backend selection. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `assert!` | Require a nonempty adapter name because the test exercises real adapter metadata. |

A mock adapter could test the API shape while missing actual adapter availability. Catching initialization errors and returning early from the test would report success on a machine where a physical run never happened. Comparing with the library's own `BACKENDS` would make the test agree with any mistake in it.

The file keeps the `metal_` prefix of the course's first, Metal-only version, as do the later `tests/metal_*.rs` files, so that commands and references elsewhere in the course stay valid. The tests themselves run on any of the three backends.

::: code-group

```rust [crates/deriva-gpu/tests/metal_device.rs]
//! Physical adapter integration check: the device opens on this platform's backend.

use deriva_gpu::Gpu;

/// The backends this operating system may select, written out independently of
/// the library so that a wrong choice in `device.rs` fails here.
fn expected_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "macos") {
        &[wgpu::Backend::Metal]
    } else if cfg!(target_os = "windows") {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Dx12]
    } else {
        &[wgpu::Backend::Vulkan]
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn opens_a_headless_device_on_the_platform_backend() {
    let gpu = Gpu::new().unwrap();
    let info = gpu.adapter_info();
    assert!(
        expected_backends().contains(&info.backend),
        "unexpected backend {:?}",
        info.backend
    );
    assert!(!info.name.is_empty());
    gpu.check_queue().unwrap();
}
```

:::

## Step 5 — Print the actual adapter

| Primitive | Why this file uses it |
| --- | --- |
| `Result<(), Box<dyn std::error::Error>>` | Give typed startup and queue errors one return type at the CLI boundary. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `?` | Return immediately at a failed call because there is no valid device or queue result to inspect. |
| `println!` | Display the readable adapter name with `{}`, and its backend and device type enum variants with `{:?}`. The device type tells a hardware GPU from a CPU implementation such as lavapipe. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `gpu.check_queue()` | Submit and wait before exiting so the exercise covers actual queue use. [Host commands](/course/part-6/theory/02-gpu-execution-model#host-commands) |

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
    println!("Device type: {:?}", info.device_type);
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

Normal `cargo test` reports the device test as ignored. The explicit hardware command passed one test on the tested adapter. The executable printed the following stdout on that same machine, an Apple M3 with Metal.

```text
Adapter: Apple M3
Backend: Metal
Device type: IntegratedGpu
```

The three lines name your own adapter, so they differ between machines: on Linux expect `Backend: Vulkan` and your GPU's name, or `Device type: Cpu` if the only Vulkan driver is lavapipe. If selection fails with `Adapter(NotFound { ... })`, check that the shell can access a GPU adapter and, on Linux, that a Vulkan driver is installed. The sandbox used during authoring produced this error even though the same binary succeeded with device access.

## Experiment

Read the [cost model](/course/part-6/theory/01-cpu-vs-gpu-architecture#cost-model) and predict what timing this program would include. Explain how starting the process, selecting a device and waiting for an empty submission differ from timing arithmetic.

## Completion criteria

- [ ] Identify the four handles involved in initialization and the one used for submissions.
- [ ] Run the portable commands and, with a GPU adapter, the explicit hardware commands.
- [ ] Explain which backend `Gpu::new` may select on macOS, Linux and Windows, and what the device test checks about it.
- [ ] Explain what the normal ignored result establishes and what the physical test adds.

## Next

[Memory Transfers](./02-memory-transfers) sends actual tensor values through the queue.

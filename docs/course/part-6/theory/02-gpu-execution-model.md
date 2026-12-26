---
track: theory
lesson: Part VI · Theory lesson 2
status: available
prerequisites:
  - text: CPU vs GPU Architecture
    link: /course/part-6/theory/01-cpu-vs-gpu-architecture
companions:
  - text: GPU Device Initialization
    link: /course/part-6/implementation/01-gpu-device-initialization
---

# GPU Execution Model

<LessonMeta />

Submitting work to a GPU is more like recording commands for another processor than entering a Rust function. To run one calculation, the host first asks which device can do the job, then specifies the program, its resources, and how much work to launch.

## Learning objectives

- Trace the path from a Rust call to a shader dispatch.
- Explain feature requests, limits and GPU setup failures.
- Choose a synchronization boundary suitable for a small native command-line program.

## 1. WebGPU, WGSL and the native stack {#wgpu-stack}

**WebGPU** specifies a device, queue, resource and command model. The Rust crate **wgpu** implements an API based on that model. It targets native graphics and compute interfaces such as Metal, Vulkan and Direct3D 12. **WGSL**, WebGPU Shading Language, describes the program that runs on the GPU. With WGSL input, wgpu validates the source through Naga, its shader translation infrastructure, and the selected backend and driver prepare the device program. The application can request a native compute device without creating a window or a rendering surface. [wgpu 30.0.2 crate documentation](https://docs.rs/wgpu/30.0.2/wgpu/), [WGSL specification](https://www.w3.org/TR/WGSL/).

Using raw Metal would expose Apple-specific capabilities directly. CUDA offers a mature compute stack on supported NVIDIA devices and requires its own toolchain and runtime. Direct Vulkan offers explicit allocation and synchronization control and makes those obligations the lesson's responsibility. wgpu keeps one host model and shader language, with build dependencies, runtime validation and backend-specific behavior as costs. A compiled backend still needs a usable runtime adapter.

## 2. Instance, adapter, device and queue {#device-setup}

An `Instance` is the entry point for selecting a graphics API backend. Its descriptor supplies backend flags and defaults for a headless process. An `Adapter` identifies a device candidate and exposes features, numerical limits and descriptive information. A power preference would be a selection hint. The course uses the default request options. Requesting a logical `Device` and `Queue` then establishes usable handles with a specific feature and limit contract.

| Primitive | Meaning and role |
| --- | --- |
| Cargo `version = "=..."`, `default-features = false`, `features` | An exact dependency release plus an explicit feature set gives learners the same API and builds only the selected feature surface. Cargo features enable library code at build time. |
| `rust-version` | The minimum compiler declared for a crate. Use the stable toolchain checked by the implementation commands. A crate can require a newer compiler than the Part I minimum. |
| `Backends::METAL` | Restricts adapter selection to the Metal backend. This explicit choice fixes the backend for the shader investigation. |
| `RequestAdapterOptions`, `DeviceDescriptor` | Request a candidate, then negotiate the device. A defaulted descriptor with selected fields keeps the decision visible. |
| `Features`, `Limits` | Features use flags, so bitwise `&` selects flags also supported by the adapter. A device requested with portable defaults can have lower effective limits than its adapter advertises. The course requests no optional features. |
| `Adapter::get_info` | Reports adapter metadata, including backend and device type. Record the actual adapter for experiments and distinguish an integrated or discrete GPU from a reported CPU device. |

Part VI pins wgpu 30.0.2 and pollster 1.0.1, declares a minimum Rust 1.87 for the GPU crate, and targets Metal on a suitable macOS system. `cfg!(target_os = "macos")` gives a target-specific boolean before the device request. It tests the target OS, while adapter selection tests whether a compatible device is actually available. Host Rust support and WGSL parsing are separate from the selected graphics API. The measurements in this part use a physical Apple M3. wgpu also supports Vulkan and Direct3D 12. A port would need to enable the relevant features, change the explicit Metal-only adapter selection and recheck behavior on that backend. [wgpu 30.0.2 feature flags](https://docs.rs/wgpu/30.0.2/wgpu/#feature-flags), [Adapter](https://docs.rs/wgpu/30.0.2/wgpu/struct.Adapter.html).

## 3. Async device requests in a synchronous program {#rust-async}

An `async fn` produces a `Future`, a state machine that can make progress when polled. Polling can give a final value or report that it is pending and arrange a wake-up. `.await` waits within an async context and lets that context yield when progress depends on something else. Adapter and device requests expose this pattern across targets.

`pollster::block_on` polls one future to completion, parking the calling thread while waiting for wake-up. A small CLI can use it for initialization while keeping one synchronous outer API. Propagating `async` to the application is a reasonable alternative for a GUI or service. A full async runtime would add scheduling and I/O facilities this CLI does not require. A loop that polls continuously could consume an entire CPU thread while the actual work is elsewhere. [pollster 1.0.1](https://docs.rs/pollster/1.0.1/pollster/).

## 4. Errors and resource validation {#rust-error-handling}

### Rust errors returned to the caller

An enum with typed variants and named fields keeps the reason and relevant data together. `Result<T, OpenError>` distinguishes startup failures from the `GpuError` and `ComputeError` returned by later operations. Deriva checks tensor shapes and numeric bounds before dispatch and reports failures through these types. `map_err` converts external errors, `?` propagates them, and `From<GpuError>` lets compute methods propagate transfer errors as `ComputeError`. The enums implement [`Display` and `Error`](/course/theory/08-rust-building-blocks#rust-error-formatting).

An application entry point can use `Box<dyn Error>` to report several concrete error types through one interface. The library exposes its specific enums so a caller can match the stage that failed.

### Validation errors reported by wgpu

wgpu validates resource creation and use at runtime. With the course's `std` feature enabled, each error goes to the innermost matching scope on that thread. If no scope matches, the uncaptured-error handler receives it. Applications can install their own handler. In native wgpu 30.0.2 the default handler panics. On Apple M3 Metal a shader that called an undeclared function produced this panic during module creation. [wgpu 30.0.2 error scopes](https://docs.rs/wgpu/30.0.2/wgpu/struct.Device.html#method.push_error_scope) · [Uncaptured-error handler](https://docs.rs/wgpu/30.0.2/wgpu/struct.Device.html#method.on_uncaptured_error)

For a hardware integration test, `#[test]` registers a Rust harness test and `#[ignore]` makes it an explicit opt-in. A test selected with `--ignored` must open and exercise the device or fail.

## 5. Record, finish, submit {#host-commands}

A **shader module** holds validated shader code. A **compute pipeline** configures an entry point and its resource layout for use by a compute pass. A **compute pass** records pipeline selection, resource bindings and dispatches. A command encoder builds the sequence and `finish` consumes it to produce a command buffer. The queue accepts that buffer through `submit`; the CPU can return while the device is still working. The queue and the [readback handshake](./09-gpu-synchronization#host-synchronization) give different ordering guarantees.

## 6. Reusing pipelines {#pipeline-cache}

Pipeline creation is setup work. Creating the pipeline on its first use and reusing it on the same device pays that cost once per pipeline the program actually uses. Creating every variant at device startup instead moves the cost out of later dispatches and can prepare variants that never run. [Element-wise GPU Operations](/course/part-6/implementation/03-element-wise-gpu-operations) shows where the course stores its pipelines and how it looks them up.

## Key ideas {#key-ideas}

- WebGPU specifies the device, queue, resource and command model; wgpu implements it on native backends such as Metal; WGSL describes the program that runs on the GPU.
- An `Adapter` is a device candidate with features and limits. Requesting a `Device` and `Queue` opens usable handles with a specific feature and limit contract, which can be lower than the adapter advertises.
- Device requests are `async`. `pollster::block_on` polls one future to completion, so a small CLI keeps a synchronous outer API.
- Deriva returns typed error enums so a caller can tell startup failures from later operation failures. wgpu also validates resource creation and use at runtime.
- A command encoder records compute passes; `finish` produces a command buffer and `submit` hands it to the queue. The CPU can return while the device is still working.
- Pipeline creation is setup work: creating a pipeline on first use and reusing it pays that cost once per pipeline.

## Common misconceptions

- **“A successful compile proves a graphics driver and compatible device are installed.”** Compilation checks the host program. Requesting an adapter and device tests availability at runtime.
- **“An adapter advertising timestamps automatically enables them on the device.”** The device request must explicitly enable the timestamp feature before the program can use it.
- **“Finishing the command encoder means the GPU is finished.”** Finishing produces a command buffer. Work can begin after submission, and the caller needs a separate completion signal.

## Knowledge check

**Conceptual.** Explain the adapter/device difference.

**Mathematical.** If the adapter allows 1024 invocations per workgroup and the device was requested with a limit of 256, which limit controls a dispatch through that device?

**Programming.** Why return an error enum from `Gpu::new` and use a one-future executor?

**Investigation.** Predict what adapter selection reports if there is no usable Metal device. How does this test differ from verifying device execution?

::: details Answers

The adapter describes a candidate, and the device is the opened resource context with granted features and limits. The requested device limit of 256 controls pipeline configuration. The enum preserves failure details, and the small executor drives initialization without making its caller async. Adapter selection fails at initialization. A device execution test has to open a suitable adapter, submit a shader and observe its result.
:::

## Completion criteria

- [ ] I can trace the route from instance to dispatch.
- [ ] I can distinguish Cargo features, adapter capabilities and enabled device features.
- [ ] I can explain why setup and execution require separate verification.

## Next

[Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks) continues the course.

New terms from this lesson: [WebGPU](/glossary/s-z#webgpu), [WGSL](/glossary/s-z#wgsl), [Adapter](/glossary/a-c#adapter), [Device](/glossary/d-f#device), [Compute pipeline](/glossary/a-c#compute-pipeline), [Compute pass](/glossary/a-c#compute-pass), [Command buffer](/glossary/a-c#command-buffer), [Command queue](/glossary/a-c#command-queue), [Future](/glossary/d-f#future).

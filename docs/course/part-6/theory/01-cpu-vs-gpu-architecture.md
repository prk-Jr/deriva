---
track: theory
lesson: Part VI · Theory lesson 1
status: available
prerequisites:
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism
companions:
  - text: GPU Device Initialization
    link: /course/part-6/implementation/01-gpu-device-initialization
---

# CPU vs GPU Architecture

<LessonMeta />

::: info Platform and scope
GPU execution in Part VI needs a GPU adapter on one of three backends: Metal on macOS, Vulkan on Linux, or Vulkan or DX12 on Windows ([backends and portability](/course/part-6/theory/02-gpu-execution-model#portability)). Every recorded GPU result in this part comes from Metal on an Apple M3. A continuous-integration job is set up to run the hardware tests on Linux through lavapipe, a Vulkan driver that runs on the CPU; the course has not run DX12. The GPU path runs forward operations on `f32` tensors. Autograd stays on the CPU. Part VII uses this backend for its GPU examples and tests.

Without an adapter the crate still builds, the normal test suite skips the ignored hardware tests, and `Gpu::new()` returns an error: `UnsupportedPlatform` on other operating systems, or an adapter error. After [CPU/GPU Backend Comparison](/course/part-6/implementation/06-cpu-gpu-backend-comparison), you can run the CPU-only example with `cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu`. Run `rustup update` if Cargo reports that a GPU dependency requires Rust 1.87.
:::

A linear layer can compute every output dot product from shared inputs. A few CPU workers can each compute a row, as in Part V. A graphics processing unit, or GPU, can instead run many copies of one small program, with each copy given the coordinates of an output. The opportunity is to divide a large workload into similar pieces that rarely have to wait for each other.

## Learning objectives

- Explain which portions of a neural-network operation expose parallel work.
- Separate latency, throughput and data movement when comparing devices.
- Explain why Part VI puts device execution behind an explicit tensor boundary.

## Vocabulary and why it is named that {#gpu-vocabulary}

- A **shader** is a program that runs on the GPU. The name refers to the graphics task of shading surfaces. A **compute shader** can perform general computation. A **kernel** is a focused routine for one operation, as with a [Part V CPU kernel](/course/part-5/theory/01-how-a-cpu-works#rust-kernels). [Cook, *Shade Trees*](https://doi.org/10.1145/800031.808602)
- A **dispatch** launches a grid of **workgroups**. Each **invocation** runs one copy of the shader entry point and gets its own indices. Invocations in a workgroup can share scratch memory and synchronize with a barrier.
- An **adapter** represents a device candidate and describes what features and limits it supports. A **queue** accepts submitted work in order. A **buffer** is a linear allocation of bytes that can hold input, output or staging data, subject to its declared usages. [WebGPU programming model](https://www.w3.org/TR/webgpu/#programming-model)
- A **lane** is one parallel position in a group executing an instruction. **SIMD width** counts those positions. CUDA calls its group a **warp**, a word also used for the lengthwise threads in weaving. Metal calls it a **SIMD-group**. NVIDIA documents 32 threads per CUDA warp, and Apple documents 32 per SIMD-group on Apple silicon. Check the device contract before assuming a width. [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html), [Apple GPU execution](https://developer.apple.com/videos/play/tech-talks/10876/)
- The GPU can schedule another resident group while one waits for memory. This is **latency hiding**. **Occupancy** compares the number of resident warps (SIMD-groups, the hardware's lockstep lanes) on a multiprocessor with the hardware's maximum. Registers and shared scratch used by each workgroup limit how many fit. [CUDA occupancy](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#occupancy)

## 1. Execution resources {#execution-resources}

A CPU balances tasks such as parsing, control flow, system calls and arithmetic. It uses caches, speculation and sophisticated instruction scheduling to reduce the latency of individual instruction streams. It also has SIMD lanes and can execute many host threads. A GPU devotes execution resources to high throughput across many similar pieces of work. It can schedule another ready group while one waits for memory, provided enough independent groups and enough registers and shared scratch memory are available. The relation between logical threads and physical execution lanes is hardware dependent.

A WGSL **subgroup** is a collection of invocations that can execute together and exchange values using subgroup operations when the feature is available. A WGSL workgroup is a programmer-defined group that can contain multiple subgroups. Workgroup dimensions alone do not identify the hardware's SIMD width. [WGSL subgroups](https://www.w3.org/TR/WGSL/#subgroups), [Apple's threadgroup and grid guide](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes).

**Branch divergence** occurs when invocations executing together take different branches. Hardware may execute both paths using lane masks, which enable the relevant lanes and leave the others idle. An element-wise ReLU applies the same rule to all values and has abundant independent work. A dynamic graph scheduler follows irregular dependencies and is a natural host-side responsibility in this part.

## 2. A cost model {#cost-model}

Let $W$ count floating-point operations, $B$ count bytes moved through the relevant memory interface, $P$ be achievable operations per second and $Q$ be achievable bytes per second. Compute takes about $W/P$ seconds and movement about $B/Q$. Their maximum gives an idealized lower bound if they overlap fully. Real execution also pays for preparing work, queuing it, ordering dependencies and returning results.

For one pass of element-wise addition of compact singles, each output needs one addition, two 4-byte reads and one 4-byte write. That is about $1/12$ operations per byte before accounting for caching, parameters or traffic at the host boundary. Tiled matrix multiplication can reuse each input many times per load. Both operations parallelize, but their limiting resources can differ.

Use the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector) to compare an element-wise map with a sum. Increase the item count while holding GPU workgroup size fixed. The map's outputs stay independent, while the sum has a dependency tree. The inspector shows ownership and dependencies. Actual launch latency and cache traffic have to be measured on a running backend.

## 3. Backend and tensor boundary {#backend-boundary}

A **backend** is an implementation of operations for a particular execution environment. Here a host `Tensor` is the existing strided and view-aware `f64` type. A `GpuTensor` is a device-associated handle and compact row-major `f32` data. The caller uploads at an explicit boundary, can chain several operations while values are resident, and downloads at another boundary. On an integrated device, host and GPU can share physical memory while retaining distinct resource usage and synchronization rules.

A common CPU/GPU trait would require a shared policy for device selection, layout, precision and errors. Keeping the two paths explicit lets the CPU remain a separately inspectable correctness reference and exposes conversion and transfer. This milestone exercises GPU operations and numeric comparisons. Part IV's training and tensor differentiation continue through their own existing execution path.

## Key ideas {#key-ideas}

- A dispatch launches a grid of workgroups, and each invocation runs one copy of the shader entry point with its own indices. Invocations in a workgroup can share scratch memory and synchronize with a barrier.
- A CPU reduces the latency of individual instruction streams; a GPU devotes its resources to throughput across many similar pieces of work, hiding memory latency by scheduling other resident groups.
- Workgroup dimensions do not identify the hardware's SIMD width. When invocations executing together take different branches, hardware may run both paths with lane masks.
- Compute takes about $W/P$ seconds and movement about $B/Q$; their maximum is an idealized lower bound, and real execution adds preparation, queuing and readback.
- Element-wise addition of `f32` values does about $1/12$ operations per byte, while tiled matrix multiplication reuses each input many times, so their limiting resources can differ.
- Part VI keeps an explicit boundary between the host `Tensor` (`f64`) and the device `GpuTensor` (compact row-major `f32`): upload, chain resident operations, then download.

## Common misconceptions

- **“A thousand invocations require a thousand physical cores.”** The GPU schedules logical invocations onto the lanes available, and those lanes can execute several groups over time.
- **“A shared memory chip makes a buffer immediately readable by both processors.”** Access still follows the resource usage and synchronization rules. Read back only after the copy and successful map have completed.
- **“A low-arithmetic map gets the same speedup as tiled matrix multiplication.”** A map can be limited by memory traffic and dispatch overhead. Tiled matrix multiplication can reuse operands and has a different balance of costs.

## Knowledge check

**Conceptual.** Why can a ReLU map expose more parallel work than a chain of dependent operations?

**Mathematical.** A three-kernel sequence reads and writes one 4-byte scalar per kernel and does six arithmetic operations in total per element. Ignoring caches, what is its arithmetic intensity?

**Programming.** Where would you apply three consecutive GPU operations without returning intermediate arrays to the CPU?

**Investigation.** In the Inspector, find one dependency in a reduction and an output in the map that has no other output as a dependency.

::: details Answers

The map can assign outputs independently. A chain must wait for each predecessor. The three kernels move 24 bytes per element, giving $6/24=0.25$ operations per byte. Upload once, execute the three operations on resident buffers, and download the final value. In the reduction, a parent partial sum needs its two child partials. Each map result can independently read its own input.
:::

## Completion criteria

- [ ] I can distinguish CPU threads, GPU lanes and GPU workgroups.
- [ ] I can identify compute, traffic and fixed costs in a GPU operation.
- [ ] I can explain which tensor crosses an explicit backend boundary.

## Next

[GPU Execution Model](/course/part-6/theory/02-gpu-execution-model) continues the course.

New terms from this lesson: [GPU](/glossary/g-m#gpu), [Subgroup](/glossary/s-z#subgroup), [Branch divergence](/glossary/a-c#branch-divergence), [Backend](/glossary/a-c#backend).

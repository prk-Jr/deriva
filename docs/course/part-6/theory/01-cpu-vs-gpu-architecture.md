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
GPU execution in Part VI requires macOS with a physical Metal adapter. The course tested it on Apple M3. The GPU path runs forward operations on `f32` tensors. Autograd stays on the CPU. Part VII uses this backend for its Metal examples and tests.

On other platforms the crate builds, the normal test suite skips the ignored hardware tests, and `Gpu::new()` returns `UnsupportedPlatform`. After [CPU/GPU Backend Comparison](/course/part-6/implementation/06-cpu-gpu-backend-comparison), you can run the CPU-only example with `cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu`. Run `rustup update` if Cargo reports that a GPU dependency requires Rust 1.87.
:::

A linear layer can compute every output dot product from shared inputs. A few CPU workers can each compute a row, as in Part V. A graphics processing unit, or GPU, can instead run many copies of one small program, with each copy given the coordinates of an output. The opportunity is to divide a large workload into similar pieces that rarely have to wait for each other.

## Learning objectives

- Explain which portions of a neural-network operation expose parallel work.
- Separate latency, throughput and data movement when comparing devices.
- Explain why Part VI puts device execution behind an explicit tensor boundary.

## 1. Execution resources {#execution-resources}

A CPU balances tasks such as parsing, control flow, system calls and arithmetic. It uses caches, speculation and sophisticated instruction scheduling to reduce the latency of individual instruction streams. It also has SIMD lanes and can execute many host threads. A GPU devotes execution resources to high throughput across many similar pieces of work. It can schedule another ready group while one waits for memory, provided enough independent groups and enough registers and shared scratch memory are available. The relation between logical threads and physical execution lanes is hardware dependent.

A **lane** is one parallel element position within a group executing an instruction. A **subgroup** is a collection of invocations that can execute together and can exchange values using subgroup operations when the feature is available. CUDA uses *warp* for its execution grouping. Metal uses *SIMD-group*. These names describe vendor models. WGSL workgroups are a separate, programmer-defined level that can contain several such groups. See [Apple's threadgroup and grid guide](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes).

**Branch divergence** occurs when invocations executing together take different branches. Hardware may execute both paths using lane masks, which enable the relevant lanes and leave the others idle. An element-wise ReLU applies the same rule to all values and has abundant independent work. A dynamic graph scheduler follows irregular dependencies and is a natural host-side responsibility in this part.

## 2. A cost model {#cost-model}

Let $W$ count floating-point operations, $B$ count bytes moved through the relevant memory interface, $P$ be achievable operations per second and $Q$ be achievable bytes per second. Compute takes about $W/P$ seconds and movement about $B/Q$. Their maximum gives an idealized lower bound if they overlap fully. Real execution also pays for preparing work, queuing it, ordering dependencies and returning results.

For one pass of element-wise addition of compact singles, each output needs one addition, two 4-byte reads and one 4-byte write. That is about $1/12$ operations per byte before accounting for caching, parameters or traffic at the host boundary. Tiled matrix multiplication can reuse each input many times per load. Both operations parallelize, but their limiting resources can differ.

Use the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector) to compare an element-wise map with a sum. Increase the item count while holding GPU workgroup size fixed. The map's outputs stay independent, while the sum has a dependency tree. The inspector shows ownership and dependencies. Actual launch latency and cache traffic have to be measured on a running backend.

## 3. Backend and tensor boundary {#backend-boundary}

A **backend** is an implementation of operations for a particular execution environment. Here a host `Tensor` is the existing strided and view-aware `f64` type. A `GpuTensor` is a device-associated handle and compact row-major `f32` data. The caller uploads at an explicit boundary, can chain several operations while values are resident, and downloads at another boundary. On an integrated device, host and GPU can share physical memory while retaining distinct resource usage and synchronization rules.

A common CPU/GPU trait would require a shared policy for device selection, layout, precision and errors. Keeping the two paths explicit lets the CPU remain a separately inspectable correctness reference and exposes conversion and transfer. This milestone exercises GPU operations and numeric comparisons. Part IV's training and tensor differentiation continue through their own existing execution path.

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

New terms from this lesson: [GPU](/glossary/#gpu), [Subgroup](/glossary/#subgroup), [Branch divergence](/glossary/#branch-divergence), [Backend](/glossary/#backend).

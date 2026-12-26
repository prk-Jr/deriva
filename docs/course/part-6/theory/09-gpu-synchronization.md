---
track: theory
lesson: Part VI · Theory lesson 9
status: available
prerequisites:
  - text: GPU Matrix Multiplication
    link: /course/part-6/theory/08-gpu-matrix-multiplication
companions:
  - text: Reduction Kernels
    link: /course/part-6/implementation/04-reduction-kernels
---

# GPU Synchronization

<LessonMeta />

Part V used thread joins and synchronization to make one CPU worker's results visible to another. The GPU version has several scopes. A workgroup can coordinate its own scratch writes. A queue orders distinct commands. A CPU waiting for mapped bytes needs a separate protocol.

## Learning objectives

- Explain the execution and memory scopes of a workgroup barrier.
- Write a uniform barrier schedule even when tensor indices are padded.
- Explain why host polling and receipt of a map status are each needed.

## 1. A barrier orders group-local scratch {#workgroup-barriers}

`workgroupBarrier()` is a collective. The invocations in one workgroup rendezvous and order their prior workgroup-memory accesses against later workgroup-memory accesses. For a reduction, scratch slots must be initialized before their first read, and each round's sums must be ready before other lanes combine them. For a tile, readers must all finish before the next load replaces scratch. `storageBarrier()` orders storage-memory accesses within the applicable workgroup execution scope. It does not rendezvous multiple workgroups. [WGSL synchronization built-ins](https://www.w3.org/TR/WGSL/#sync-builtin-functions).

## 2. Reach it in uniform control flow {#uniformity}

For a workgroup barrier, **uniform control flow** means every invocation in the workgroup executes that barrier, with the same sequence of barrier instances across loop iterations. Invocations can reach the rendezvous at different times. There can be lane-specific operations before the barrier. For example, only the first half of the lanes write sums, then all lanes reach the barrier after the branch. A loop over a shared strip count is uniform; a loop that exits when a specific lane's index stops being valid could leave a later barrier unmatched.

Avoid an early return for an out-of-range lane in a cooperative kernel. For a reduction, substitute zero for its input. For a matrix tile, guard each load separately and guard the store after the group work. WGSL requires the barrier to be in uniform control flow. In particular, an `if (local_id.x == 0u) { return; }` before the barrier leaves only some lanes to reach it. When all lanes need to synchronize, let them reach the barrier before their lane-specific exit. [WGSL uniformity analysis](https://www.w3.org/TR/WGSL/#uniformity).

In a pinned check, Naga 30.0.2 accepted both a shader that returned early from one lane before the barrier and a shader with the barrier directly inside the lane-dependent branch. wgpu 30.0.2 also accepted both at shader-module creation on Apple M3 Metal. The check did not dispatch either shader. A successful shader creation is insufficient evidence that invocations will all rendezvous.

## 3. Use the queue for cross-workgroup dependencies {#ordered-passes}

Workgroups may start in any order and need not all be scheduled simultaneously. One group spinning until another produces a value can waste execution resources and can block the producer from running. A workgroup barrier does not address that problem. Instead, the group that produced a partial writes its own output slot. A later dispatch on the same queue consumes the completed buffer. The command ordering and wgpu's resource tracking give the later dispatch the ordered dependency. A Rust host wait between every reduction pass would add synchronization without improving that dependency. [WebGPU timelines and queues](https://www.w3.org/TR/webgpu/#programming-model).

## 4. Use the device for host completion {#host-synchronization}

When the CPU needs results, first record and submit a copy from the result storage to a readable staging buffer. Request a read map and drive completion through `Device::poll`. On native wgpu, a wait mode can block for submitted work and invoke completed callbacks. The map callback still returns a `Result`. Successfully waiting for queue work and successfully mapping a particular buffer are distinct events. Read the view only after the map result says the map is ready.

The [upload-to-readback diagram](./05-host-and-device-memory#transfer-steps) puts these calls in context. The queue orders the work, while the channel delivers the separate map result to the caller.

wgpu requires CPU mapping and device use of a buffer to be exclusive. Copy the view to owned bytes before returning from the staging helper or drop it before explicitly unmapping. The readback helper explicitly releases the view, unmaps the buffer and returns the owned copy. [wgpu Buffer mapping](https://docs.rs/wgpu/30.0.2/wgpu/struct.Buffer.html#mapping-buffers), [wgpu Device polling](https://docs.rs/wgpu/30.0.2/wgpu/struct.Device.html#method.poll).

## 5. Bridge a callback to synchronous Rust {#rust-concurrency}

`std::sync::mpsc::channel` creates a sender and receiver for messages. The letters mean multiple producers, single consumer. Here there is one producer. A `move` closure gives the callback ownership of its sender so it can report a result after the call that registered it has returned. Have it send one status and finish promptly. A synchronous receiver can then handle both error layers after polling. wgpu can run callbacks on another thread that performs submission or polling. A nonblocking `try_recv` can therefore see an empty channel while the callback is on its way to send. Waiting for the message through `recv` after the device wait handles this scheduling difference. A receive failure describes the channel. A delivered error describes the map.

`PollType::wait_indefinitely()` requests a native wait without specifying a deadline. A blocking receive before the only polling call could wait for the very callback it prevents. A mutex-protected flag would need signaling and a separate status store. An async-aware channel would be useful in a nonblocking application, but this course needs one result in a synchronous native program. [Rust mpsc channel](https://doc.rust-lang.org/std/sync/mpsc/fn.channel.html).

A concurrent readback test uses `std::thread::scope` so spawned host workers can borrow the device and tensor while the scope waits for all of them to finish. It also gives those workers a `std::sync::Barrier` with the same participant count as the number of workers. Each call to `wait()` blocks its host thread until all participants reach the start line. This deliberately aligns the first readbacks to exercise overlapping host submission and polling. The Rust barrier has no relationship to the shader's `workgroupBarrier()`, which coordinates invocations and memory within one launched GPU workgroup. Spawning threads without a common start might rarely exercise the scheduling overlap. [Scoped threads](/course/part-5/theory/02-cores-and-threads#scoped-threads), [Rust Barrier](https://doc.rust-lang.org/std/sync/struct.Barrier.html).

## Key ideas {#key-ideas}

- `workgroupBarrier()` makes the invocations of one workgroup rendezvous and orders their workgroup-memory accesses. It does not coordinate different workgroups.
- A barrier must be in uniform control flow: every invocation in the workgroup executes the same sequence of barriers. Out-of-range lanes stay active and guard only their invalid accesses.
- Successful shader creation does not prove that invocations will all rendezvous: in a pinned check on Apple M3 Metal, Naga and wgpu 30.0.2 accepted, at shader-module creation, shaders with an early return or a barrier inside a lane-dependent branch.
- Dependencies between workgroups go through the queue: each group writes its own slot, and a later dispatch on the same queue consumes the completed buffer.
- Host readback needs `Device::poll` to complete the work and a separate check of the map callback's result. A channel carries that result to synchronous Rust, received with `recv` after polling.

## Common misconceptions

- **“A workgroup barrier waits for the host or for other workgroups.”** It synchronizes participating invocations in the same workgroup. Queue completion and inter-dispatch ordering use separate mechanisms.
- **“An early exit is safe whenever no tensor element belongs to a lane.”** If a later barrier needs that lane, keep the lane active and guard just the invalid accesses.
- **“A successful queue wait proves a buffer mapped successfully.”** The mapping callback reports its own result. Check that result before taking a mapped range.

## Knowledge check

**Conceptual.** Which ordering scope connects two reduction dispatches on the same queue?

**Mathematical.** In an eight-wide tree, how many invocations reach the barrier after lanes zero through three add?

**Programming.** Why put the callback send before returning from the callback and the blocking receive after polling?

**Investigation.** Use the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector) with eight lanes. Find a scratch value that would be stale if a barrier were missing and describe the resulting invalid read.

::: details Answers

Queue order provides the dependency between dispatches. All eight invocations reach the barrier. A short send communicates the status while the callback can run, and polling progresses callbacks before a receive blocks. For example, lane zero in round two can read lane two's slot before lane two finishes its round-one addition if the intervening barrier is omitted.
:::

## Completion criteria

- [ ] I can distinguish group, queue and host synchronization.
- [ ] I can explain why a bounds guard may enclose work without enclosing a barrier.
- [ ] I can trace callback delivery and buffer mapping errors.

## Next

[GPU Profiling](/course/part-6/theory/10-gpu-profiling) continues the course.

New terms from this lesson: [Uniform control flow](/glossary/s-z#uniform-control-flow), [Callback](/glossary/a-c#callback), [Channel](/glossary/a-c#channel).

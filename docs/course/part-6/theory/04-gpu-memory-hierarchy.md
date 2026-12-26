---
track: theory
lesson: Part VI · Theory lesson 4
status: available
prerequisites:
  - text: Threads and Thread Blocks
    link: /course/part-6/theory/03-threads-and-thread-blocks
companions:
  - text: Element-wise GPU Operations
    link: /course/part-6/implementation/03-element-wise-gpu-operations
---

# GPU Memory Hierarchy

<LessonMeta />

The CPU lessons distinguish registers, caches and main memory. On the GPU there are similar physical resources, but WGSL exposes an additional choice to the shader programmer. You can specify which invocations are allowed to see each variable.

## Learning objectives

- Distinguish a shader address space from the physical caches that may serve it.
- Match host byte offsets to shader array and parameter declarations.
- Explain when workgroup scratch space is worth using.

## 1. Shader address spaces {#address-spaces}

An **address space** specifies where a WGSL variable is visible and which accesses are allowed. A local variable declared inside a function belongs to one invocation. The compiler may keep it in a register or place it elsewhere. Workgroup variables are shared only within one group. The host creates uniform and storage buffers through the device and binds them for eligible invocations. The queue schedules work that uses those buffers, such as writes and compute dispatches. [wgpu 30.0.2 buffer creation](https://docs.rs/wgpu/30.0.2/wgpu/struct.Device.html#method.create_buffer) · [Queue submission](https://docs.rs/wgpu/30.0.2/wgpu/struct.Queue.html#method.submit)

| WGSL declaration | Access and role |
| --- | --- |
| A function-local `var` | Mutable private state such as a dot-product accumulator. |
| `var<workgroup>` | Group-local shared scratch memory. One invocation can write a value another reads after a suitable barrier. |
| `var<uniform>` | Read-only parameters such as a logical element count. The host must obey uniform alignment rules. |
| `var<storage, read>` | Read-only data such as an input tensor. |
| `var<storage, read_write>` | Storage that shader code may write, such as the output tensor. Each output needs a writer policy. |

Caches are automatic hardware resources. Reading a value twice can reuse cached data, but the source alone does not establish the cache level or the physical traffic. Workgroup scratch is explicitly allocated and indexed by shader code. [WGSL address spaces and access modes](https://www.w3.org/TR/WGSL/#address-spaces).

## 2. Storage layout and parameter packing {#storage-layout}

A compact storage `array<f32>` has a four-byte stride, so element $i$ starts at byte $4i$. In a row-major matrix of width $w$, row $r$ and column $c$ map to element $rw+c$. A data buffer has bytes. Declaring it as an array of singles gives those bytes their numeric interpretation.

**Alignment** is the requirement that an address or offset be a multiple of a number, such as four for an `f32` field. **Padding** reserves bytes so the next item can satisfy its alignment or so the buffer matches a declared layout. The lessons bind four unsigned words as `vec4<u32>`, four scalar components occupying 16 bytes in total with 16-byte alignment. Its `.x`, `.y`, `.z` and `.w` fields have offsets 0, 4, 8 and 12 bytes. A struct can give each field a domain name, but then its field types and padding also have to match the host encoding. A buffer binding describes a region and allowable use. Its shader declaration determines how bytes inside the region are interpreted. Directly copying an arbitrary Rust struct would additionally require a representation and padding proof. [WGSL alignment and size](https://www.w3.org/TR/WGSL/#alignment-and-size).

## 3. Workgroup scratch and capacity {#workgroup-storage}

A reduction can use a shared array of 64 singles, consuming $64\times4=256$ bytes per workgroup. Invocations write one value each, rendezvous, and then read pairs according to a tree. A matrix product can store two $8\times8$ tiles for $2\times8\times8\times4=512$ bytes, then reuse their values in several dot products. Fixed-size arrays let the compiler account for that scratch at pipeline creation.

Larger groups or tiles bring more participants and reuse potential. They also allocate more registers and scratch, may run fewer groups simultaneously, and can waste work on padded edges. A tuning claim requires measurements for the particular device, shape and kernel.

## 4. Nearby lanes and adjacent addresses {#memory-access}

If nearby lanes read adjacent elements, hardware can often service their requests using fewer memory transactions. This merging is **coalescing**. When all lanes read addresses a row apart, they may require many transactions even though they do the same arithmetic. Part V changed CPU loop order and packed panels to improve locality. A GPU tile makes the reuse explicit with cooperative loads and scratch. Using x as the column gives nearby x coordinates adjacent output addresses in row-major order. The portable execution model leaves the hardware transaction size and cache behavior implementation dependent.

## Key ideas {#key-ideas}

- A WGSL address space sets where a variable is visible and which accesses are allowed: function-local `var`, `var<workgroup>`, `var<uniform>` and `var<storage, ...>`.
- Caches are automatic hardware resources. Workgroup scratch is explicitly allocated and indexed by shader code.
- A compact `array<f32>` puts element $i$ at byte $4i$, and row $r$, column $c$ of a row-major matrix of width $w$ at element $rw+c$. The shader declaration, not the Rust type, decides how bytes are interpreted.
- Parameters are bound as one `vec4<u32>`: 16 bytes with fields at offsets 0, 4, 8 and 12, matching the host encoding.
- Workgroup scratch lets a reduction or a matrix tile reuse values. Larger groups or tiles use more registers and scratch, so tuning claims need measurements.
- When nearby lanes read adjacent elements, hardware can often merge their requests (coalescing). Using x as the column gives nearby x coordinates adjacent output addresses.

## Common misconceptions

- **“A WGSL local variable guarantees a hardware register.”** The compiler decides where to keep a value and may spill it to other storage.
- **“The shader interprets bytes using the Rust type that supplied them.”** The shader declaration determines layout and interpretation. The host must encode the bytes to match.
- **“Larger workgroups always improve throughput.”** They can improve reuse, but resource use per workgroup can reduce the number of groups that fit on the GPU. Measure the trade-off.

## Knowledge check

**Conceptual.** What distinguishes workgroup scratch from a cache?

**Mathematical.** In a row-major matrix with width 7, which byte offset holds row 2, column 3 as an `f32`?

**Programming.** Where would a shader store the output length and the mutable partial sums?

**Investigation.** Inspect the reduction in the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector). Mark the first step where an invocation reads a value from a slot it did not initialize.

::: details Answers

The shader controls scratch allocation, addressing and ordering. Hardware controls cache contents. The offset is $4(2\times7+3)=68$ bytes. Put the output length in a uniform parameter and the group-local partial sums in workgroup storage. In the first combination round, a lane reads the scratch entry from its partner lane.
:::

## Completion criteria

- [ ] I can explain the visibility and access of each address space used here.
- [ ] I can calculate byte offsets for compact storage.
- [ ] I can explain which values go in workgroup scratch and why.

## Next

[Host and Device Memory](/course/part-6/theory/05-host-and-device-memory) continues the course.

New terms from this lesson: [Address space](/glossary/a-c#address-space), [Alignment](/glossary/a-c#alignment), [Coalescing](/glossary/a-c#coalescing), [Uniform buffer](/glossary/s-z#uniform-buffer), [Storage buffer](/glossary/s-z#storage-buffer).

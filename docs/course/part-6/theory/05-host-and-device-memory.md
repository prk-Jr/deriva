---
track: theory
lesson: Part VI · Theory lesson 5
status: available
prerequisites:
  - text: GPU Memory Hierarchy
    link: /course/part-6/theory/04-gpu-memory-hierarchy
companions:
  - text: Memory Transfers
    link: /course/part-6/implementation/02-memory-transfers
---

# Host and Device Memory

<LessonMeta />

A CPU tensor carries shape and may represent a strided view. A GPU calculation needs bytes accessible to the device plus enough metadata to interpret their logical order. The upload and download operations make this change of representation explicit.

## Learning objectives

- Trace an upload and a readback, including the points where work waits.
- Convert a logical tensor view to compact row-major single-precision data.
- Explain the distinction between a cloned GPU handle and a duplicated tensor allocation.

## 1. Resident data and ownership {#resident-tensors}

**Host** means the processor running the Rust program. **Device** means the execution context that runs the shader. A discrete GPU may have its own memory, with transfers crossing an interconnect. Apple GPUs use unified physical memory. Visibility depends on the resource's storage mode and on synchronization, so the same memory chips do not eliminate queue commands and staging work. [Apple's resource storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus).

A **resident tensor** retains its storage buffer on the device for later operations. The host-side handle keeps the tensor's shape, element count and numeric bound. Cloning a wgpu buffer handle keeps the same allocation alive without copying its bytes. Each tensor belongs to the connection that created it, and operations check that ownership before encoding commands. New results get separate storage so later consumers can keep using either input. See the [ownership checks in Memory Transfers](../implementation/02-memory-transfers).

## 2. Trace the transfer {#transfer-steps}

1. Read the logical elements in row-major order. Logical traversal also handles transposed, narrowed and broadcast views, whose underlying storage order or element count can differ.
2. Validate and narrow the values, serialize each into four bytes, and write the bytes to a device buffer. Input/output tensor buffers declare the usages needed for storage and copies. A `COPY_DST` buffer allows queue writes.
3. A `Queue::write_buffer` copies input into staging storage before returning and schedules the actual GPU transfer for the next queue submission. Later passes in queue order can read the new tensor. Upload uses an empty command list to submit pending writes immediately, and it can return before the submitted transfer has completed.
4. To read a result, copy the device buffer to a separate staging buffer marked `COPY_DST | MAP_READ`. After the mapping is ready, copy out the mapped bytes and decode them into the existing CPU tensor type.

With the portable mapping usage rules, a readable staging buffer gives the application a host-readable view without making the shader buffer itself CPU-mapped. Allocating a staging buffer every time keeps its lifetime simple. Reusing a staging allocation needs coordination with outstanding GPU copies and CPU maps. A logical scalar has shape `[]` and one element. A shape with a zero axis has zero elements. Such an empty tensor has a four-byte allocation placeholder and bypasses byte transfer. [wgpu buffers](https://docs.rs/wgpu/30.0.2/wgpu/struct.Buffer.html), [wgpu queue writes](https://docs.rs/wgpu/30.0.2/wgpu/struct.Queue.html#method.write_buffer).

<figure style="margin: 1.5rem 0">
  <svg data-gpu-diagram="upload-readback" viewBox="0 0 320 368" role="img" aria-labelledby="upload-readback-title upload-readback-desc" style="display: block; width: 100%; max-width: 320px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="upload-readback-title">Upload, resident compute and readback</title>
    <desc id="upload-readback-desc">Host calls in order. Pack the host values as f32, call write_buffer, and submit the upload. Submit a resident kernel on the same queue. Submit the copy to a readable staging buffer. Register a map callback and poll the device. Receive and check the callback's result. Copy the mapped bytes, release the view, unmap, and decode the host tensor.</desc>
    <g fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5">
      <rect x="1" y="1" width="318" height="59" rx="8" />
      <rect x="1" y="78" width="318" height="47" rx="8" />
      <rect x="1" y="143" width="318" height="47" rx="8" />
      <rect x="1" y="208" width="318" height="60" rx="8" />
      <rect x="1" y="286" width="318" height="81" rx="8" />
    </g>
    <path d="M160 60v17m-5-5 5 5 5-5 M160 125v17m-5-5 5 5 5-5 M160 190v17m-5-5 5 5 5-5 M160 268v17m-5-5 5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <g fill="currentColor" text-anchor="middle">
      <g font-size="16" font-weight="600">
        <text x="160" y="19">Upload host values</text>
        <text x="160" y="98">Submit resident compute</text>
        <text x="160" y="163">Submit a staging copy</text>
        <text x="160" y="227">Request the map and poll</text>
        <text x="160" y="306">Receive and decode</text>
      </g>
      <g font-size="14">
        <text x="160" y="38">Pack f64 as f32, then write_buffer</text>
        <text x="160" y="54">submit([]) sends the queued upload</text>
        <text x="160" y="116">The same queue orders both submissions</text>
        <text x="160" y="181">Result buffer → readable staging buffer</text>
        <text x="160" y="246">map_async(Read), then Device::poll</text>
        <text x="160" y="262">The callback sends its map result</text>
        <text x="160" y="325">recv() checks delivery and map status</text>
        <text x="160" y="343">Copy bytes, drop the view, unmap</text>
        <text x="160" y="361">Decode f32 and widen to host f64</text>
      </g>
    </g>
  </svg>
  <figcaption>Follow the host calls for a nonempty tensor. The callback may run on another thread that advances device work. The host still checks its status before reading the staging buffer.</figcaption>
</figure>

## 3. Byte and iterator primitives {#rust-bytes}

| Primitive | Meaning and role here |
| --- | --- |
| `Tensor::iter()` | Walks logical elements, including reordered, offset or repeated entries in a view. |
| `Vec::with_capacity`, `extend_from_slice` | Reserve the checked byte count, then append each fixed-size encoding. · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `f32::to_le_bytes`, `f32::from_le_bytes` | Write and read the documented little-endian order. The least significant byte comes first. The array type guarantees four bytes. |
| `chunks_exact(4)`, `try_into` | Iterate without crossing element boundaries and convert a four-byte slice to the array expected by the decoder. Check any remainder when decoding an external buffer. The host chooses a complete number of words in the readback. |
| `u32::to_le_bytes`, `f32::to_bits` | Encode the integer words in shader parameter buffers. Check the bit pattern in tests when preserving a signed zero is part of the encoding behavior. Numeric equality compares both zero signs as equal. |

`enumerate` attaches each logical position to a value or readback word. `collect::<Result<Vec<_>, _>>()` returns a vector when every word succeeds and returns the first error otherwise. The index identifies the invalid value in the logical view. The cap of $2^{20}$ values bounds the byte length at 4 MiB before the host reserves memory or multiplies by the four-byte element width.

Serializing the small words explicitly gives a safe, inspectable interface. A casting library can eliminate some copies with the right alignment and plain-data constraints, but it adds proof and dependency obligations. A native-endian byte representation would make endianness part of the caller's implicit contract.

## 4. Binary64 to binary32 {#float-conversion}

A normal `f64` has 53 significant binary digits. A normal `f32` has 24, including the implicit leading digit. Rounding on upload can lose low-order bits. For example, $2^{24}+1$ lies halfway between the consecutive singles $2^{24}$ and $2^{24}+2$ and rounds to $2^{24}$ under Rust's nearest-even cast. Large numbers can exceed single-precision range. Extremely small values may round to zero, and shader arithmetic permits some subnormals to be flushed to zero.

Use `is_finite` before conversion to identify NaN and infinities in the original values. A bounded application policy can reject finite magnitudes well below overflow and keep room for later arithmetic. Use the absolute values of the converted numbers to track what the shader actually receives. Widening a finite `f32` through `f64::from` is exact as a representation conversion. It preserves the rounded single rather than recovering digits lost on upload. See [Rust numeric casts](https://doc.rust-lang.org/reference/expressions/operator-expr.html#numeric-cast) and [Part I on numbers inside a computer](/course/theory/06-numbers-inside-a-computer).

## 5. Readback depends on mapping completion {#readback}

`map_async` requests access and supplies a callback. On native wgpu, device polling can both wait for queued work and deliver callbacks. The callback sends the mapping result through a channel and returns. The waiting code checks both channel delivery and the status the callback sent before obtaining the mapped range. A view borrows the mapped bytes. Copying the view gives owned Rust data. Drop the view before calling `unmap` so mapping ends after the last access. The protocol is detailed in [Host synchronization](./09-gpu-synchronization#host-synchronization).

## Key ideas {#key-ideas}

- Apple GPUs use unified physical memory, but visibility still depends on the resource's storage mode and synchronization, so queue commands and staging work remain.
- A resident tensor keeps its storage buffer on the device for later operations. Cloning its handle keeps the same allocation alive without copying bytes.
- Upload walks the host tensor in logical order, validates and narrows each value, writes little-endian bytes and submits the queued write.
- Readback copies the result to a separate `COPY_DST | MAP_READ` staging buffer, maps it, copies the bytes out and decodes them.
- Converting `f64` to `f32` can lose low-order bits or range. Check `is_finite` before conversion; widening back with `f64::from` is exact but does not recover lost digits.
- `map_async` completes through device polling and a callback. The host checks the callback's status before reading, and drops the view before `unmap`.

## Common misconceptions

- **“Uploading a transpose copies physical storage and preserves the view automatically.”** The upload walks the host tensor in logical order and packs a compact device tensor with that same logical shape.
- **“Mapping is an instantaneous pointer conversion.”** The staging copy and successful mapping must complete before the host can read the mapped range.
- **“Downloading to `f64` restores `f64` precision.”** Widening preserves the stored `f32` value. Precision lost during conversion or device arithmetic cannot be recovered.

## Knowledge check

**Conceptual.** Why keep intermediate activations resident in a chain of operations?

**Mathematical.** Which byte count does a compact 3-by-5 tensor need in binary32 and in binary64?

**Programming.** A two-row matrix stores values `[1, 2, 3, 4, 5, 6]` with width 3. What values should upload encode for its transpose?

**Investigation.** Trace the buffer, queued command and map callback needed to see an output in Rust.

::: details Answers

Residency avoids repeated packing, staging and waiting. The matrix has 15 elements and needs 60 bytes in binary32 or 120 in binary64. The transpose encodes `[1, 4, 2, 5, 3, 6]`. The device buffer is copied in a submitted command to the staging buffer, and polling completes the mapping request. The CPU can read after a successful callback and then decode the bytes.
:::

## Completion criteria

- [ ] I can explain the transfer path on both discrete and integrated systems.
- [ ] I can describe layout and precision changes at the boundary.
- [ ] I can explain why cloning a handle does not duplicate its data.

## Next

[GPU Kernels](/course/part-6/theory/06-gpu-kernels) continues the course.

New terms from this lesson: [Host](/glossary/g-m#host), [Device memory](/glossary/d-f#device-memory), [Resident tensor](/glossary/n-r#resident-tensor), [Staging buffer](/glossary/s-z#staging-buffer), [Buffer mapping](/glossary/a-c#buffer-mapping), [Unified memory](/glossary/s-z#unified-memory).

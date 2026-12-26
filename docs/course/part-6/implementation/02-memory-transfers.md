---
track: implementation
lesson: Part VI · Implementation lesson 2
status: available
prerequisites:
  - text: "GPU Device Initialization"
    link: /course/part-6/implementation/01-gpu-device-initialization
  - text: "GPU Memory Hierarchy"
    link: /course/part-6/theory/04-gpu-memory-hierarchy
  - text: "Host and Device Memory"
    link: /course/part-6/theory/05-host-and-device-memory
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
companions:
  - text: "GPU Memory Hierarchy"
    link: /course/part-6/theory/04-gpu-memory-hierarchy
  - text: "Host and Device Memory"
    link: /course/part-6/theory/05-host-and-device-memory
  - text: "GPU Synchronization"
    link: /course/part-6/theory/09-gpu-synchronization
---

# Memory Transfers

<LessonMeta />

A Part III tensor can share storage with differently shaped views. The GPU lessons accept any valid host layout and pack its logical values into dense row-major f32 bytes. Readback reconstructs a new Part III tensor with the same shape.

## Learning objective

Trace each copy and wait in a round trip, and verify that a transposed view, an empty tensor and a scalar survive with the specified precision.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Tensor iteration, strides and logical order | [Part III layout and strides](/course/part-3/theory/03-memory-layout-and-strides#strides) |
| Buffer usages, layout and staging | [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout), [transfer steps](/course/part-6/theory/05-host-and-device-memory#transfer-steps) |
| f64 to f32 and byte conversion | [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion), [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| A callback that can be delivered by a different polling thread | [Rust synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency), [readback](/course/part-6/theory/05-host-and-device-memory#readback) |

Keep the lesson 1 manifest, test and example. Replace the crate root and device file in full and add the two new files shown below.

## What you will build

| File | Role |
| --- | --- |
| `src/device.rs` | Add an identity token to each device connection. |
| `src/transfer.rs` | Own tensor buffers and implement host conversion and queue transfers. |
| `src/lib.rs` | Publish the new types. |
| `tests/metal_transfers.rs` | Check packing, device ownership and callback delivery on a real adapter. |

**Overview only.** `let resident = gpu.upload(&host)?;` followed by `let restored = gpu.download(&resident)?;`. The metadata, including the size and a conservative magnitude bound, stays on the CPU. This lesson's buffers use at most four bytes per logical element, with a four-byte allocation even for an empty tensor.

## Step 1 — Label the connection that owns a buffer

The backend keeps the device handle private from callers. Each connection gets a fresh allocation whose payload is just `()`. Allocating a numeric ID instead would need an allocation and wraparound policy. When a tensor clones the token in Step 2, its reference keeps that allocation alive, so a new connection cannot reuse that identity while the tensor still exists.

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Arc<()>` | Let a resident tensor retain the device's identity even after the original connection is dropped. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) · [Arc and thread safety](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `Arc::new(())` | Give each opened connection a distinct allocation because two unit values have equal contents. |
| `pub(crate)` | Let sibling modules use the device, queue and token while excluding those handles from the public API. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `OpenError` | Keep startup failures separate from tensor and transfer errors. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `const BACKENDS` with `cfg!` | Keep lesson 1's per-platform backend choice and refuse unsupported operating systems before any request. [Backends and portability](/course/part-6/theory/02-gpu-execution-model#portability) |
| `pollster::block_on` | Keep the device-opening entry point synchronous because the executable can wait during setup. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| `.await` | Complete adapter selection before opening a logical device on that adapter. |
| `.map_err` | Tag wgpu failures with their stage so startup errors retain their origin. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `?` | Return immediately when a request or poll fails instead of proceeding with missing handles. |
| `InstanceDescriptor` | Describe a headless instance because compute needs no display surface. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `backends: BACKENDS` | Select this platform's backend: Metal, Vulkan, or Vulkan or DX12. |
| `PowerPreference::HighPerformance` | Keep lesson 1's ranking of hardware GPUs before CPU implementations; the other request options stay at their defaults, with no display surface. |
| `DeviceDescriptor::default()` | Keep the course's default device limits and avoid enabling optional features. |
| `submit([])` | Retain the queue smoke test from lesson 1. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |
| `Device::poll` | Drive progress for the queue wait, which later transfer code also calls. |

Comparing the raw wgpu device handles was tried. On the tested system two separately created instances produced handles that compared equal. The foreign download then reached encoder validation, which reported “Source and destination cannot be the same buffer.” A global atomic ID could give each connection a number, with shared state and a wraparound policy to maintain. A live owning token gives each allocation an identity without a process-wide counter. `Rc` could store a token on a single thread, but would rule out the shared concurrent readback exercised below.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a GPU adapter and open a headless compute device.

use std::{error::Error, fmt, sync::Arc};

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

## Step 2 — Transfer values and preserve shape

| Primitive or library API | Why this file uses it |
| --- | --- |
| `GpuTensor` | Keep the resident buffer and metadata together so subsequent kernels know its shape, length and numerical bound. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| Nonpublic fields | Restrict construction and storage access to the backend because public callers could otherwise fabricate metadata. |
| `Vec<usize>` | Store the dimensions at every Part III rank, including scalar and zero-sized shapes. |
| `shape.to_vec()` | Copy the dimensions because the GPU handle can outlive the borrowed host tensor. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `GpuTensor::shape` | Lend the logical dimensions without letting callers mutate them. |
| `GpuTensor::len` | Report the logical element count separately from the byte allocation size. |
| `GpuTensor::magnitude_bound` | Expose the numerical envelope needed by later kernels without exposing a setter. |
| `GpuTensor::is_empty` | Recognize zero logical elements so upload and download can skip a physical copy. |
| `Tensor::iter()` | Pack values in logical order because a transpose or broadcast can have nontrivial strides. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `enumerate()` | Identify the flat logical index in validation errors. |
| `Vec::with_capacity` | Reserve space once because the four-byte length of each encoded value is known. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `extend_from_slice` | Append the four encoded bytes of one value to the contiguous upload buffer. |
| `is_finite` | Reject NaN and infinity before upload or after readback because these GPU transfers accept only finite values. [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion) |
| `abs()` | Compare both signs to the same magnitude limit. |
| `1_u128 << 100` | Express the exact upload limit as a power of two that fits in finite single precision. [Range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `as f32` | Round only after admission because the GPU store uses single-precision values. |
| `max` | Keep the largest magnitude after rounding because subsequent checks need an envelope for the bytes actually uploaded. The prior input check and cap keep this comparison finite. |
| `to_le_bytes` | Encode each word in the byte order expected by the buffer format. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `chunks_exact(4)` | Decode one complete single-precision word at a time. |
| `try_into` | Supply the four-byte array type required by the decoder. Each complete chunk guarantees the length. |
| `f32::from_le_bytes` | Reconstruct the copied IEEE words without alignment casts or aliasing. |
| `f64::from` | Widen the rounded input for bound arithmetic and the decoded output for the host tensor. Finite single-precision values widen exactly. |
| `Result` | Return typed failure without using a sentinel value for invalid data. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) |
| `GpuError` | Distinguish admission, device ownership, polling, mapping, view and shape errors. [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `collect` | Assemble a host vector of decoded values or stop at the first nonfinite word. |
| `map_err` | Keep the originating poll, map, view or Part III shape error associated with its stage. |
| `check_len` | Reject oversized logical views before iterating or allocating for them. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `len as u64` | Express the capped length in wgpu's buffer-size type. The logical limit guarantees the conversion fits. |
| `* 4` | Convert the element count to bytes because each entry occupies four bytes. The logical cap keeps the multiplication in range. |
| `.max(4)` | Provide a positive allocation size even when the tensor holds zero values. |
| `Arc::clone` | Keep the same identity allocation alive for as long as a resident tensor retains it. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) · [Arc and thread safety](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `Arc::ptr_eq` | Check allocation identity before a transfer because all unit tokens compare equal by value. |
| `BufferDescriptor` | Specify each allocation's size, intended operations and initial mapping state. [Transfer steps](/course/part-6/theory/05-host-and-device-memory#transfer-steps) |
| `BufferUsages` | Authorize storage and both copy directions for resident bytes, or mapping and copy destination for staging bytes. |
| `\|` | Combine usage flags because the same allocation can serve the listed roles. |
| `Queue::write_buffer` | Stage the packed input for the destination storage buffer. |
| `submit([])` | Flush a queued upload even if no subsequent compute command uses it. |
| `create_command_encoder` | Start recording the readback copy because readback uses a distinct staging allocation. [Readback](/course/part-6/theory/05-host-and-device-memory#readback) |
| `copy_buffer_to_buffer` | Copy from storage into the buffer declared for mapping. |
| `finish` | End recording and return the command buffer ready for submission. |
| `submit` | Schedule that copy before requesting the staging map. |
| `slice(..)` | Select the whole staging range because its size already matches the requested readback. |
| `map_async` | Request CPU mapping only after the copy has been submitted. |
| `MapMode::Read` | Request read access because the CPU only consumes this copy. |
| `mpsc::channel` | Give each readback a distinct result channel so overlapping callbacks cannot deliver another readback's result. [Rust synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency) |
| `move` | Transfer the sender into its callback because the callback can run after the registration call returns. |
| `Gpu::wait()` | Poll for device progress before waiting for the map notification. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |
| `recv()` | Wait for the callback's result because another polling or submitting thread can deliver it. |
| `get_mapped_range` | Borrow the mapped bytes only after the map succeeds. [Readback](/course/part-6/theory/05-host-and-device-memory#readback) |
| `to_vec` | Create an owned copy because the mapped view must be given up before unmapping. [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `drop` | End the mapped view immediately rather than waiting for the surrounding scope to end. |
| `unmap` | Release CPU mapping after the view is gone. |
| `#[cfg(test)]` | Compile direct tests of conversion only in test builds, with no hardware dependency. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `matches!` | Assert precise variants and fields for admission and decoding failures. |
| `to_bits()` | Check the sign bit of zero because floating equality alone cannot distinguish its two signs. [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion) |

Sending the backing slice of a transposed tensor would serialize the original storage order and scramble the new shape. A byte-casting library or unsafe slice cast would narrow the implementation to particular layout and alignment conditions while obscuring the meaning of the four bytes. Mapping a compute storage buffer directly would require different usage and portability guarantees. Calling `try_recv` after waiting can still race a callback delivered by another thread. Calling `recv` before polling can wait forever because the required callback may need that very poll.

::: code-group

```rust [crates/deriva-gpu/src/transfer.rs]
//! A checked conversion between host tensors and resident f32 buffers.

use std::{
    error::Error,
    fmt,
    sync::{Arc, mpsc},
};

use deriva_tensor::{Tensor, TensorError};

use crate::Gpu;

/// Maximum number of logical elements in one GPU tensor.
pub const MAX_ELEMENTS: usize = 1 << 20;
const MAX_UPLOAD_ABS: f64 = (1_u128 << 100) as f64;

/// Why a tensor operation could not be completed.
#[derive(Debug)]
pub enum GpuError {
    /// The lesson's element cap would be exceeded.
    TooManyElements(usize),
    /// An upload value is nonfinite or its magnitude exceeds 2^100.
    InvalidInput {
        /// Flat logical index in row-major order.
        index: usize,
        /// Original host value.
        value: f64,
    },
    /// The tensor belongs to a different GPU connection.
    WrongDevice,
    /// A downloaded shader value is nonfinite.
    NonfiniteOutput(usize),
    /// wgpu could not wait for submitted work.
    Poll(wgpu::PollError),
    /// The map callback did not supply its result.
    MissingMapResult,
    /// wgpu could not map the staging allocation.
    Map(wgpu::BufferAsyncError),
    /// wgpu could not expose the mapped byte range.
    View(wgpu::MapRangeError),
    /// Host tensor construction failed.
    Tensor(TensorError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyElements(n) => write!(f, "{n} elements exceed the {MAX_ELEMENTS} cap"),
            Self::InvalidInput { index, value } => {
                write!(f, "unsupported input at {index}: {value}")
            }
            Self::WrongDevice => f.write_str("tensor belongs to another device"),
            Self::NonfiniteOutput(index) => write!(f, "nonfinite GPU output at {index}"),
            Self::Poll(error) => write!(f, "waiting for GPU: {error}"),
            Self::MissingMapResult => f.write_str("map callback produced no result"),
            Self::Map(error) => write!(f, "mapping readback: {error}"),
            Self::View(error) => write!(f, "viewing readback: {error}"),
            Self::Tensor(error) => write!(f, "building host tensor: {error}"),
        }
    }
}

impl Error for GpuError {}

/// Immutable row-major f32 values on one GPU device.
pub struct GpuTensor {
    pub(crate) buffer: wgpu::Buffer,
    shape: Vec<usize>,
    len: usize,
    bound: f64,
    owner: Arc<()>,
}

impl GpuTensor {
    /// The logical dimensions, stored on the host.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of logical values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Conservative upper bound on the magnitude of any value.
    pub fn magnitude_bound(&self) -> f64 {
        self.bound
    }

    /// Whether there are zero logical values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Gpu {
    /// Check and pack a host tensor, then submit its upload.
    pub fn upload(&self, tensor: &Tensor) -> Result<GpuTensor, GpuError> {
        check_len(tensor.len())?;
        let (bytes, bound) = pack(tensor)?;
        let gpu = self.allocate(tensor.shape(), tensor.len(), bound)?;
        if !gpu.is_empty() {
            self.queue.write_buffer(&gpu.buffer, 0, &bytes);
            self.queue.submit([]);
        }
        Ok(gpu)
    }

    /// Wait for readback and reconstruct a host f64 tensor.
    pub fn download(&self, tensor: &GpuTensor) -> Result<Tensor, GpuError> {
        self.check_device(tensor)?;
        let values = if tensor.is_empty() {
            Vec::new()
        } else {
            unpack(&self.read_buffer(&tensor.buffer, byte_len(tensor.len()))?)?
        };
        Tensor::from_vec(values, tensor.shape()).map_err(GpuError::Tensor)
    }

    pub(crate) fn check_device(&self, tensor: &GpuTensor) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.identity, &tensor.owner) {
            return Err(GpuError::WrongDevice);
        }
        Ok(())
    }

    pub(crate) fn allocate(
        &self,
        shape: &[usize],
        len: usize,
        bound: f64,
    ) -> Result<GpuTensor, GpuError> {
        check_len(len)?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tensor"),
            size: byte_len(len).max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Ok(GpuTensor {
            buffer,
            shape: shape.to_vec(),
            len,
            bound,
            owner: Arc::clone(&self.identity),
        })
    }

    pub(crate) fn read_buffer(
        &self,
        source: &wgpu::Buffer,
        size: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait().map_err(GpuError::Poll)?;
        receiver
            .recv()
            .map_err(|_| GpuError::MissingMapResult)?
            .map_err(GpuError::Map)?;
        let view = slice.get_mapped_range().map_err(GpuError::View)?;
        let bytes = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(bytes)
    }
}

pub(crate) fn check_len(len: usize) -> Result<(), GpuError> {
    if len > MAX_ELEMENTS {
        return Err(GpuError::TooManyElements(len));
    }
    Ok(())
}

fn byte_len(len: usize) -> u64 {
    len as u64 * 4
}

fn pack(tensor: &Tensor) -> Result<(Vec<u8>, f64), GpuError> {
    let mut bytes = Vec::with_capacity(tensor.len() * 4);
    let mut bound = 0.0_f64;
    for (index, value) in tensor.iter().enumerate() {
        if !value.is_finite() || value.abs() > MAX_UPLOAD_ABS {
            return Err(GpuError::InvalidInput { index, value });
        }
        let rounded = value as f32;
        bound = bound.max(f64::from(rounded.abs()));
        bytes.extend_from_slice(&rounded.to_le_bytes());
    }
    Ok((bytes, bound))
}

fn unpack(bytes: &[u8]) -> Result<Vec<f64>, GpuError> {
    bytes
        .chunks_exact(4)
        .enumerate()
        .map(|(index, chunk)| {
            let value = f32::from_le_bytes(chunk.try_into().expect("four byte f32"));
            if !value.is_finite() {
                return Err(GpuError::NonfiniteOutput(index));
            }
            Ok(f64::from(value))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_validates_before_narrowing() {
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            MAX_UPLOAD_ABS * 2.0,
        ] {
            assert!(matches!(
                pack(&Tensor::vector(&[1.0, value])),
                Err(GpuError::InvalidInput { index: 1, .. })
            ));
        }
        let data = Tensor::vector(&[-0.0, 0.1, f64::MIN_POSITIVE, MAX_UPLOAD_ABS]);
        let (bytes, bound) = pack(&data).unwrap();
        assert_eq!(bound, MAX_UPLOAD_ABS);
        let round_trip = unpack(&bytes).unwrap();
        assert_eq!(round_trip[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round_trip[1..], [f64::from(0.1_f32), 0.0, MAX_UPLOAD_ABS]);
        assert_eq!(pack(&Tensor::scalar(1.0)).unwrap().0, [0, 0, 128, 63]);
    }

    #[test]
    fn rejects_nonfinite_bytes_and_excess_length() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                unpack(&value.to_le_bytes()),
                Err(GpuError::NonfiniteOutput(0))
            ));
        }
        assert!(check_len(MAX_ELEMENTS).is_ok());
        assert!(matches!(
            check_len(MAX_ELEMENTS + 1),
            Err(GpuError::TooManyElements(_))
        ));
    }
}
```

:::

## Step 3 — Export the transfer types

| Primitive | Why this file uses it |
| --- | --- |
| `mod transfer` | Include the tensor and transfer code without exposing a module path as public API. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS}` | Publish the typed error, resident handle and logical cap at the crate root. |

A public `transfer` module would expose file organization in user code. Renaming the earlier public exports would break the device example when this file is replaced.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI GPU lessons.

mod device;
mod transfer;

pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};
```

:::

## Step 4 — Run on the queue

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::from_vec` | Give the transfer a small, known pattern that exposes an incorrect element order. [Part III layout](/course/part-3/theory/03-memory-layout-and-strides#strides) |
| `transpose(0, 1)` | Provide a non-contiguous view because this test checks logical row-major packing. |
| `Tensor::zeros` | Exercise a shape with a zero-length axis. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `Tensor::scalar` | Exercise shape `[]` containing one value. |
| `broadcast_to` | Create an oversized logical view without allocating that many source elements. |
| `unwrap` | Fail at the operation under test when a call expected to succeed returns an error. |
| `assert_eq!` | Compare restored shapes and values, including the expected single-precision rounding. [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion) |
| `to_bits` | Detect the sign of zero independently of numeric equality. |
| `matches!` | Distinguish invalid input, excessive length and foreign ownership errors. |
| `std::thread::scope` | Allow borrowed connection and tensor handles because all workers are joined before their borrows end. [Rust synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency) |
| `spawn` | Overlap independent readbacks so concurrent callback delivery is exercised. |
| `Barrier::new(12)` | Line up all workers at the start so they can enter the same readback path together. |
| `#[test]` | Register each check with the Rust test runner. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `#[ignore]` | Require explicit opt-in because these tests open a real GPU adapter. |

Only checking the length of the flat result would miss a transpose mapping bug and a changed rank. A fresh private buffer per thread would omit the shared-device path. Testing only NaN would fail to exercise ownership validation.

::: code-group

```rust [crates/deriva-gpu/tests/metal_transfers.rs]
//! Upload and download through the actual GPU queue.

use deriva_gpu::{Gpu, GpuError};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn transfers_logical_order_and_f32_values() {
    let gpu = Gpu::new().unwrap();
    let source = Tensor::from_vec(vec![0.1, 2.0, 3.0, 4.0, -0.0, 6.0], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let resident = gpu.upload(&source).unwrap();
    let restored = gpu.download(&resident).unwrap();
    assert_eq!(restored.shape(), &[3, 2]);
    assert_eq!(
        restored.to_vec(),
        [f64::from(0.1_f32), 4.0, 2.0, -0.0, 3.0, 6.0]
    );
    assert_eq!(restored.to_vec()[3].to_bits(), (-0.0_f64).to_bits());

    let empty = Tensor::zeros(&[2, 0, 3]).unwrap();
    let scalar = Tensor::scalar(5.0);
    assert_eq!(gpu.download(&gpu.upload(&empty).unwrap()).unwrap(), empty);
    assert_eq!(gpu.download(&gpu.upload(&scalar).unwrap()).unwrap(), scalar);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn rejects_nan_and_a_foreign_device() {
    let gpu = Gpu::new().unwrap();
    let other = Gpu::new().unwrap();
    assert!(matches!(
        gpu.upload(&Tensor::vector(&[0.0, f64::NAN])),
        Err(GpuError::InvalidInput { index: 1, .. })
    ));
    let resident = other.upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(
        gpu.download(&resident),
        Err(GpuError::WrongDevice)
    ));

    let large = Tensor::scalar(0.0).broadcast_to(&[1_048_577]).unwrap();
    assert!(matches!(
        gpu.upload(&large),
        Err(GpuError::TooManyElements(1_048_577))
    ));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn concurrent_readbacks_deliver_each_callback() {
    let gpu = Gpu::new().unwrap();
    let value = Tensor::vector(&[2.0, -3.0, 5.0]);
    let tensor = gpu.upload(&value).unwrap();

    let start = std::sync::Barrier::new(12);
    std::thread::scope(|scope| {
        for _ in 0..12 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..300 {
                    assert_eq!(gpu.download(&tensor).unwrap(), value);
                }
            });
        }
    });
}
```

:::

## Run and inspect

```bash
cargo test -p deriva-gpu --lib
cargo test -p deriva-gpu --test metal_transfers -- --ignored
```

The portable invocation runs two transfer unit tests at this stage. The hardware invocation runs `transfers_logical_order_and_f32_values`, `rejects_nan_and_a_foreign_device` and `concurrent_readbacks_deliver_each_callback`. All three passed on the Apple M3. The exact transferred values are `[0.10000000149011612, 4.0, 2.0, -0.0, 3.0, 6.0]` at shape `[3, 2]`. The test also inspects the sign bit at index 3.

## Experiment and debugging

Replace the test input with a noncontiguous slice or a broadcast view and predict the packed order. Report the shape and compare against values individually converted through f32. If a transfer ends with positive zero for a tiny nonzero f64 input, inspect the conversion before debugging the copy. If the callback never arrives, confirm that queue submission and the device wait occur before the channel receive.

## Completion criteria

- [ ] Show the logical row-major order of the transposed input.
- [ ] Explain why a transfer can preserve the sign of zero and round away a small nonzero value.
- [ ] Run the unit checks and, with a GPU adapter, the three ignored integration tests.

## Next

[Element-wise GPU Operations](./03-element-wise-gpu-operations) adds computation while the tensor stays on the device.

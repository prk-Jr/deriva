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
| `tests/metal_transfers.rs` | Check packing, device ownership and callback delivery on Metal. |

**Overview only.** `let resident = gpu.upload(&host)?;` followed by `let restored = gpu.download(&resident)?;`. The metadata, including the size and a conservative magnitude bound, stays on the CPU. This lesson's buffers use at most four bytes per logical element, with a four-byte allocation even for an empty tensor.

## Step 1 — Label the connection that owns a buffer

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Arc<()>`, `Arc::new(())` | Assign each opened connection a distinct allocation that can outlive the original `Gpu` while a tensor still holds it. In the next file `Arc::ptr_eq` checks the token by identity. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors), [`Arc` and thread safety](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `pub(crate)` and private metadata | Sibling modules need the connection and token to check ownership, while callers can only inspect adapter info. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `OpenError`, `cfg!`, `pollster::block_on`, `.await`, `map_err` and `?` | Preserve typed startup errors and synchronous entry through two serial wgpu futures. [Rust async](/course/part-6/theory/02-gpu-execution-model#rust-async), [host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| Headless `InstanceDescriptor`, Metal `Backends`, default adapter/device descriptors | Choose the compute target and retain its real device, queue and adapter metadata. [Device setup](/course/part-6/theory/02-gpu-execution-model#device-setup) |
| `submit([])` and `poll` | Continue to support the hardware smoke check, and expose the queue wait needed at readback. [Host synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |

Comparing the raw wgpu device handles was tried. On the tested system two separately created instances produced handles that compared equal. The foreign download then reached encoder validation, which reported “Source and destination cannot be the same buffer.” A global atomic ID could give each connection a number, with shared state and a wraparound policy to maintain. A live owning token gives each allocation an identity without a process-wide counter. `Rc` could store a token on a single thread, but would rule out the shared concurrent readback exercised below.

::: code-group

```rust [crates/deriva-gpu/src/device.rs]
//! Find a Metal adapter and open a headless compute device.

use std::{error::Error, fmt, sync::Arc};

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
    pub(crate) identity: Arc<()>,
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
| `GpuTensor`, private fields, `shape.to_vec()` and accessors | Own buffer metadata independently of the source tensor's lifetime. `Vec<usize>` permits every Part III rank, including scalar and zero-sized axes. No public method can mutate the storage or fabricate the bound. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Tensor::iter().enumerate()`, `Vec::with_capacity` and `extend_from_slice` | Traverse logical values so shape and strides work for transposes and broadcasts. Allocate one byte vector up front and report validation errors at the first flat logical index. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout), [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `is_finite`, `abs`, the `1_u128 << 100` cap and `as f32` | Reject NaN, infinity and out-of-range magnitudes on the host before rounding. The power of two gives an exact f32-safe magnitude limit. After rounding, `f64::from(rounded.abs())` and `max` record the envelope of the bytes actually uploaded. [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion), [range validation](/course/part-6/theory/06-gpu-kernels#range-validation) |
| `to_le_bytes`, `chunks_exact(4)`, `try_into`, `f32::from_le_bytes`, `f64::from` | Encode a fixed little-endian byte order and decode complete four-byte words without aliasing or alignment casts. `try_into` expects exactly four bytes supplied by each chunk. Widening a finite f32 to f64 is exact. [Rust bytes](/course/part-6/theory/05-host-and-device-memory#rust-bytes) |
| `Result`, error variants, iterator `collect` and `map_err` | Preserve stage-specific failures. On readback the iterator collects `Result<Vec<_>, _>` and stops on the first nonfinite output. Shape reconstruction retains a typed Part III error. [Host errors](/course/part-6/theory/02-gpu-execution-model#rust-error-handling) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `check_len`, `as u64 * 4` and `.max(4)` | Reject oversized logical views before allocating or iterating. The element cap guarantees the cast and multiplication fit and stays within the default storage limits used here. Reserve a positive buffer size for zero elements and issue no transfer for them. [Storage layout](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout) |
| `Arc::clone` and `Arc::ptr_eq` | Associate each allocation with the token from step 1. A wrong-device error occurs before submitting commands against that buffer. [Resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors), [`Arc` and thread safety](/course/part-5/theory/02-cores-and-threads#thread-safety) |
| `BufferDescriptor`, `BufferUsages` with `\|`, `write_buffer` and `submit([])` | Announce kernel storage and both copy directions. Submit an empty batch to flush the queued upload even if no compute call follows. [Transfer steps](/course/part-6/theory/05-host-and-device-memory#transfer-steps) |
| `create_command_encoder`, `copy_buffer_to_buffer`, `finish`, `submit` | Copy from storage into a distinct `MAP_READ \| COPY_DST` staging allocation. The command is issued before the map is requested. [Readback](/course/part-6/theory/05-host-and-device-memory#readback) |
| `slice(..)`, `map_async(MapMode::Read)`, `mpsc::channel`, `move`, `poll` and `recv()` | Move the result sender into the one-shot callback. Poll before receiving to drive device progress. A different submitter or poller can execute a callback, so receive waits for that notification after the device wait. [Rust synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency) |
| `get_mapped_range`, `to_vec`, `drop` and `unmap` | Make a host-owned copy of the mapped bytes, release the borrowed view and only then unmap GPU staging memory. [Readback](/course/part-6/theory/05-host-and-device-memory#readback) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `#[cfg(test)]`, `matches!` and `to_bits()` | Exercise conversion without a device. Match the typed failures and compare the sign bit of zero directly since both zeros compare equal. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests), [float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion) |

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

/// Immutable row-major f32 values on one Metal device.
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
| `mod transfer`, `pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS}` | Preserve a narrow public API while making the errors, resident handle and published size cap usable by tests. [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

A public `transfer` module would expose file organization in user code. Renaming the earlier public exports would break the device example when this file is replaced.

::: code-group

```rust [crates/deriva-gpu/src/lib.rs]
//! Compute kernels for the Part VI Metal lessons.

mod device;
mod transfer;

pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};
```

:::

## Step 4 — Run on the queue

| Primitive or library API | Why this file uses it |
| --- | --- |
| `Tensor::from_vec`, `transpose(0, 1)`, `Tensor::zeros`, `Tensor::scalar`, `broadcast_to` | Create a logical reordering without a contiguous copy, distinct zero-size and scalar shapes, and a cheap oversized view. [Part III layout](/course/part-3/theory/03-memory-layout-and-strides#strides), [resident tensors](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| `unwrap`, `assert_eq!`, `to_bits`, `matches!` | Fail at the exact unexpected result. Check shape and rounded values, confirm that transfer retains the zero sign bit, and distinguish length and input rejection from foreign ownership. [Float conversion](/course/part-6/theory/05-host-and-device-memory#float-conversion) |
| `std::thread::scope`, `spawn`, `Barrier::new(12)` and repeated downloads | Overlap readbacks using borrowed GPU and tensor handles, line up the workers at one starting point and join them before their borrows expire. Each invocation must receive its own callback. [Rust synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency) |
| `#[test]` and `#[ignore]` | Run all these checks against physical Metal only on explicit request. [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Only checking the length of the flat result would miss a transpose mapping bug and a changed rank. A fresh private buffer per thread would omit the shared-device path. Testing only NaN would fail to exercise ownership validation.

::: code-group

```rust [crates/deriva-gpu/tests/metal_transfers.rs]
//! Upload and download through the actual Metal queue.

use deriva_gpu::{Gpu, GpuError};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a physical Metal adapter"]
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
#[ignore = "requires a physical Metal adapter"]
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
#[ignore = "requires a physical Metal adapter"]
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
- [ ] Run the unit checks and, with Metal access, the three ignored integration tests.

## Next

[Element-wise GPU Operations](./03-element-wise-gpu-operations) adds computation while the tensor stays on the device.

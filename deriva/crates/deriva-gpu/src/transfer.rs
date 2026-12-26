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

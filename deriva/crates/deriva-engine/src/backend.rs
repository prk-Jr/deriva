//! Forward execution contracts and concrete CPU and Metal implementations.

use std::{error::Error, fmt};

use deriva_cpu::matmul::{Method, matmul_with};
use deriva_gpu::{ComputeError, Gpu, GpuError, GpuTensor};
use deriva_tensor::{Tensor, TensorError};

/// Which f64 kernel supplies the CPU matrix product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuBackend {
    /// The original Part III reference.
    Reference,
    /// One of the explicit Part V kernels.
    PartV(Method),
}

impl CpuBackend {
    /// Selects a CPU function pointer with the Part III matrix product contract.
    pub fn kernel(self) -> fn(&Tensor, &Tensor) -> Result<Tensor, TensorError> {
        match self {
            Self::Reference => Tensor::matmul,
            Self::PartV(Method::Textbook) => |a, b| matmul_with(Method::Textbook, a, b),
            Self::PartV(Method::Rows) => |a, b| matmul_with(Method::Rows, a, b),
            Self::PartV(Method::Blocked) => |a, b| matmul_with(Method::Blocked, a, b),
            Self::PartV(Method::Packed) => |a, b| matmul_with(Method::Packed, a, b),
            Self::PartV(Method::ParallelRows) => |a, b| matmul_with(Method::ParallelRows, a, b),
            Self::PartV(Method::ParallelPacked) => |a, b| matmul_with(Method::ParallelPacked, a, b),
        }
    }
}

/// A forward operation failed on the selected backend.
#[derive(Debug)]
pub enum ForwardError {
    /// The CPU detected invalid tensor dimensions or capacity.
    Tensor(TensorError),
    /// The Metal boundary rejected a host transfer or its readback failed.
    Transfer(GpuError),
    /// A resident Metal operation rejected the operands or dispatch.
    Compute(ComputeError),
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(e) => write!(f, "CPU tensor: {e}"),
            Self::Transfer(e) => write!(f, "Metal transfer: {e}"),
            Self::Compute(e) => write!(f, "Metal compute: {e}"),
        }
    }
}

impl Error for ForwardError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Transfer(e) => Some(e),
            Self::Compute(e) => Some(e),
        }
    }
}

/// A host-to-host forward boundary with backend-specific intermediate storage.
///
/// Element-wise binary operands have equal shapes and matrix products are rank
/// two. The CPU and Metal share operation names and shapes. Their precision
/// and accepted value ranges differ.
pub trait ForwardBackend {
    /// An owned value for this backend.
    type Value;

    /// Starts using the supplied host tensor.
    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError>;

    /// Produces a host tensor from one selected value.
    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError>;

    /// A same-shape element-wise sum.
    fn add(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// A same-shape element-wise product.
    fn mul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// An element-wise rectifier.
    fn relu(&mut self, x: &Self::Value) -> Result<Self::Value, ForwardError>;

    /// A rank-two matrix product.
    fn matmul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, ForwardError>;
}

pub(crate) fn same_shape(a: &Tensor, b: &Tensor, op: &'static str) -> Result<(), ForwardError> {
    if a.shape() != b.shape() {
        return Err(ForwardError::Tensor(TensorError::ShapeMismatch {
            op,
            left: a.shape().to_vec(),
            right: b.shape().to_vec(),
        }));
    }
    Ok(())
}

impl ForwardBackend for CpuBackend {
    type Value = Tensor;

    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError> {
        Ok(host.clone())
    }

    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError> {
        Ok(value)
    }

    fn add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        same_shape(a, b, "forward add")?;
        a.try_add(b).map_err(ForwardError::Tensor)
    }

    fn mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        same_shape(a, b, "forward multiply")?;
        a.try_mul(b).map_err(ForwardError::Tensor)
    }

    fn relu(&mut self, x: &Tensor) -> Result<Tensor, ForwardError> {
        Ok(x.relu())
    }

    fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, ForwardError> {
        self.kernel()(a, b).map_err(ForwardError::Tensor)
    }
}

impl ForwardBackend for Gpu {
    type Value = GpuTensor;

    fn load(&mut self, host: &Tensor) -> Result<Self::Value, ForwardError> {
        self.upload(host).map_err(ForwardError::Transfer)
    }

    fn finish(&mut self, value: Self::Value) -> Result<Tensor, ForwardError> {
        self.download(&value).map_err(ForwardError::Transfer)
    }

    fn add(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::add(self, a, b).map_err(ForwardError::Compute)
    }

    fn mul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::mul(self, a, b).map_err(ForwardError::Compute)
    }

    fn relu(&mut self, x: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::relu(self, x).map_err(ForwardError::Compute)
    }

    fn matmul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ForwardError> {
        Gpu::matmul(self, a, b).map_err(ForwardError::Compute)
    }
}

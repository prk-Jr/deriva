//! Compute kernels for the Part VI Metal lessons.

mod compute;
mod device;
mod elementwise;
mod matmul;
mod reduction;
mod transfer;

pub use compute::ComputeError;
pub use device::{Gpu, OpenError};
pub use transfer::{GpuError, GpuTensor, MAX_ELEMENTS};

#[cfg(test)]
mod probe;

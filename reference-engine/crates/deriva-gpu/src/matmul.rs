//! Tiled rank-two matrix multiplication.

use deriva_tensor::shape::element_count;

use crate::{
    ComputeError, Gpu, GpuError, GpuTensor,
    compute::{Job, SUBNORMAL_MARGIN, arithmetic_bound},
};

const TILE: usize = 8;
const SHADER: &str = include_str!("shaders/matmul.wgsl");

impl Gpu {
    /// Multiply resident row-major [m, k] and [k, n] matrices.
    pub fn matmul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(a)?;
        self.check_device(b)?;
        let (&[m, k], &[inner, n]) = (a.shape(), b.shape()) else {
            return Err(ComputeError::Shape);
        };
        if k != inner {
            return Err(ComputeError::Shape);
        }

        let shape = [m, n];
        let len = element_count(&shape).map_err(GpuError::Tensor)?;
        crate::transfer::check_len(len)?;
        if len == 0 || k == 0 {
            return Ok(self.allocate(&shape, len, 0.0)?);
        }

        let bound = 4.0 * k as f64 * arithmetic_bound(a)? * arithmetic_bound(b)? + SUBNORMAL_MARGIN;
        let groups = [self.groups_for(n, TILE)?, self.groups_for(m, TILE)?];
        let output = self.allocate(&shape, len, bound)?;
        self.run(Job {
            label: "tiled matmul",
            source: SHADER,
            params: [m as u32, k as u32, n as u32, 0],
            inputs: &[&a.buffer, &b.buffer],
            output: &output.buffer,
            groups,
        });
        Ok(output)
    }
}

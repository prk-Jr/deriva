//! Same-shape arithmetic and unary activation kernels.

use crate::{
    ComputeError, Gpu, GpuTensor,
    compute::{Job, LANES, SUBNORMAL_MARGIN, arithmetic_bound},
};

const SHADER: &str = include_str!("shaders/elementwise.wgsl");

#[repr(u32)]
enum Op {
    Add = 0,
    Mul = 1,
    Relu = 2,
    Tanh = 3,
    AddRelu = 4,
}

impl Gpu {
    /// Add resident tensors of exactly equal shape.
    pub fn add(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::Add, a, b, sum_bound(a_bound, b_bound))
    }

    /// Add equal-shape resident tensors and apply ReLU in one dispatch.
    ///
    /// Ownership, shape and operand bounds are checked as in [`Self::add`].
    pub fn add_relu(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::AddRelu, a, b, sum_bound(a_bound, b_bound))
    }

    /// Multiply resident tensors of exactly equal shape, one element at a time.
    pub fn mul(&mut self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        let (a_bound, b_bound) = self.binary_bounds(a, b)?;
        self.elementwise(Op::Mul, a, b, 2.0 * a_bound * b_bound + SUBNORMAL_MARGIN)
    }

    /// Replace negative values with zero on the device.
    pub fn relu(&mut self, x: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(x)?;
        self.elementwise(Op::Relu, x, x, x.magnitude_bound())
    }

    /// Apply the bounded-exponent tanh on the device.
    pub fn tanh(&mut self, x: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(x)?;
        self.elementwise(Op::Tanh, x, x, 2.0)
    }

    fn binary_bounds(&self, a: &GpuTensor, b: &GpuTensor) -> Result<(f64, f64), ComputeError> {
        self.check_device(a)?;
        self.check_device(b)?;
        if a.shape() != b.shape() {
            return Err(ComputeError::Shape);
        }
        Ok((arithmetic_bound(a)?, arithmetic_bound(b)?))
    }

    fn elementwise(
        &mut self,
        op: Op,
        a: &GpuTensor,
        b: &GpuTensor,
        bound: f64,
    ) -> Result<GpuTensor, ComputeError> {
        if a.is_empty() {
            return Ok(self.allocate(a.shape(), 0, 0.0)?);
        }
        let groups = self.groups_for(a.len(), LANES)?;
        let output = self.allocate(a.shape(), a.len(), bound)?;
        self.run(Job {
            label: "elementwise",
            source: SHADER,
            params: [a.len() as u32, op as u32, 0, 0],
            inputs: &[&a.buffer, &b.buffer],
            output: &output.buffer,
            groups: [groups, 1],
        });
        Ok(output)
    }
}

fn sum_bound(a: f64, b: f64) -> f64 {
    2.0 * (a + b) + SUBNORMAL_MARGIN
}

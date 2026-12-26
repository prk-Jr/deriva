//! Hierarchical sum of a resident tensor.

use crate::{
    ComputeError, Gpu, GpuTensor,
    compute::{Job, LANES, SUBNORMAL_MARGIN, arithmetic_bound},
};

const SHADER: &str = include_str!("shaders/sum.wgsl");

impl Gpu {
    /// Sum all elements into a resident scalar, with zero for an empty input.
    pub fn sum(&mut self, input: &GpuTensor) -> Result<GpuTensor, ComputeError> {
        self.check_device(input)?;
        if input.is_empty() {
            return Ok(self.allocate(&[], 1, 0.0)?);
        }
        let bound = 2.0 * input.len() as f64 * arithmetic_bound(input)? + SUBNORMAL_MARGIN;
        let mut previous: Option<GpuTensor> = None;
        loop {
            let current = previous.as_ref().unwrap_or(input);
            let groups = self.groups_for(current.len(), LANES)?;
            let partial_shape = [groups as usize];
            let shape = if groups == 1 { &[][..] } else { &partial_shape };
            let output = self.allocate(shape, groups as usize, bound)?;
            self.run(Job {
                label: "sum pass",
                source: SHADER,
                params: [current.len() as u32, 0, 0, 0],
                inputs: &[&current.buffer],
                output: &output.buffer,
                groups: [groups, 1],
            });
            if groups == 1 {
                return Ok(output);
            }
            previous = Some(output);
        }
    }
}

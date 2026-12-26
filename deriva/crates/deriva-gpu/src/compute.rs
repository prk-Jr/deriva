//! Shared dispatch machinery and arithmetic admission checks.

use std::{error::Error, fmt};

use crate::{Gpu, GpuError, GpuTensor};

pub(crate) const LANES: usize = 64;
pub(crate) const SUBNORMAL_MARGIN: f64 = f32::MIN_POSITIVE as f64;
const MAX_ARITHMETIC_ABS: f64 = (1_u64 << 49) as f64;

/// Why a compute request could not be dispatched.
#[derive(Debug)]
pub enum ComputeError {
    /// A buffer or host tensor operation failed.
    Transfer(GpuError),
    /// Incompatible tensor shapes for this operation.
    Shape,
    /// The arithmetic operand's conservative bound exceeds the course cap.
    ArithmeticRange {
        /// Upper bound on the operand's absolute values.
        bound: f64,
    },
    /// A dispatch axis exceeds the device limit.
    DispatchLimit,
}

impl From<GpuError> for ComputeError {
    fn from(error: GpuError) -> Self {
        Self::Transfer(error)
    }
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transfer(error) => write!(f, "{error}"),
            Self::Shape => f.write_str("incompatible tensor shapes"),
            Self::ArithmeticRange { bound } => {
                write!(f, "arithmetic operand bound {bound} exceeds 2^49")
            }
            Self::DispatchLimit => f.write_str("too many workgroups along one axis"),
        }
    }
}

impl Error for ComputeError {}

pub(crate) fn arithmetic_bound(tensor: &GpuTensor) -> Result<f64, ComputeError> {
    let bound = tensor.magnitude_bound();
    if bound > MAX_ARITHMETIC_ABS {
        return Err(ComputeError::ArithmeticRange { bound });
    }
    Ok(bound)
}

pub(crate) fn groups_for(items: usize, width: usize, limit: u32) -> Result<u32, ComputeError> {
    let groups = u32::try_from(items.div_ceil(width)).map_err(|_| ComputeError::DispatchLimit)?;
    if groups > limit {
        return Err(ComputeError::DispatchLimit);
    }
    Ok(groups)
}

pub(crate) struct Job<'a> {
    pub(crate) label: &'static str,
    pub(crate) source: &'static str,
    pub(crate) params: [u32; 4],
    pub(crate) inputs: &'a [&'a wgpu::Buffer],
    pub(crate) output: &'a wgpu::Buffer,
    pub(crate) groups: [u32; 2],
}

impl Gpu {
    pub(crate) fn groups_for(&self, items: usize, width: usize) -> Result<u32, ComputeError> {
        groups_for(
            items,
            width,
            self.device.limits().max_compute_workgroups_per_dimension,
        )
    }

    pub(crate) fn run(&mut self, job: Job<'_>) {
        let pipeline = self.pipelines.entry(job.source).or_insert_with(|| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(job.label),
                    source: wgpu::ShaderSource::Wgsl(job.source.into()),
                });
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(job.label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });

        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parameters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bytes: Vec<u8> = job
            .params
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        self.queue.write_buffer(&params, 0, &bytes);

        let buffers = std::iter::once(&params)
            .chain(job.inputs.iter().copied())
            .chain(std::iter::once(job.output));
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(job.label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(job.groups[0], job.groups[1], 1);
        }
        self.queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_up_and_checks_dispatch_limits() {
        assert_eq!(groups_for(0, LANES, 2).unwrap(), 0);
        assert_eq!(groups_for(64, LANES, 2).unwrap(), 1);
        assert_eq!(groups_for(65, LANES, 2).unwrap(), 2);
        assert!(matches!(
            groups_for(129, LANES, 2),
            Err(ComputeError::DispatchLimit)
        ));
        assert!(matches!(
            groups_for(usize::MAX, LANES, 65_535),
            Err(ComputeError::DispatchLimit)
        ));
    }
}

//! Local floating-point observations. This module exists only in tests.

use crate::{Gpu, compute::Job};

const SHADER: &str = include_str!("shaders/float_probe.wgsl");

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn observes_raw_tanh_nan_predicate_and_max() {
    let mut gpu = Gpu::new().unwrap();
    let values = [
        1.0_f32,
        50.0,
        88.0,
        100.0,
        -100.0,
        f32::NAN,
        f32::INFINITY,
        1e30,
    ];
    let input = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unchecked probe input"),
        size: values.len() as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    gpu.queue.write_buffer(&input, 0, &bytes);
    let output = gpu
        .allocate(&[values.len(), 3], values.len() * 3, 0.0)
        .unwrap();
    gpu.run(Job {
        label: "raw float probe",
        source: SHADER,
        params: [values.len() as u32, 0, 0, 0],
        inputs: &[&input],
        output: &output.buffer,
        groups: [values.len() as u32, 1],
    });
    let bytes = gpu
        .read_buffer(&output.buffer, output.len() as u64 * 4)
        .unwrap();
    let result: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();

    println!("Adapter: {}", gpu.adapter_info().name);
    for (x, row) in values.into_iter().zip(result.chunks_exact(3)) {
        println!("x={x:e} tanh={} v!=v={} max={}", row[0], row[1], row[2]);
    }

    // The ordinary finite control checks wiring. Exceptional rows are observations.
    // WGSL allows built-in tanh an absolute error of 1e-5; 2e-5 leaves room for rounding.
    assert!((result[0] - 1.0_f32.tanh()).abs() < 2e-5);
    assert_eq!(&result[1..3], &[0.0, 1.0]);
}

//! Physical Metal integration check.

use deriva_gpu::Gpu;

#[test]
#[ignore = "requires a physical Metal adapter"]
fn opens_a_headless_metal_device() {
    let gpu = Gpu::new().unwrap();
    assert_eq!(gpu.adapter_info().backend, wgpu::Backend::Metal);
    assert!(!gpu.adapter_info().name.is_empty());
    gpu.check_queue().unwrap();
}

//! Physical adapter integration check: the device opens on this platform's backend.

use deriva_gpu::Gpu;

/// The backends this operating system may select, written out independently of
/// the library so that a wrong choice in `device.rs` fails here.
fn expected_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "macos") {
        &[wgpu::Backend::Metal]
    } else if cfg!(target_os = "windows") {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Dx12]
    } else {
        &[wgpu::Backend::Vulkan]
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn opens_a_headless_device_on_the_platform_backend() {
    let gpu = Gpu::new().unwrap();
    let info = gpu.adapter_info();
    assert!(
        expected_backends().contains(&info.backend),
        "unexpected backend {:?}",
        info.backend
    );
    assert!(!info.name.is_empty());
    gpu.check_queue().unwrap();
}

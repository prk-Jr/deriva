//! Upload and download through the actual GPU queue.

use deriva_gpu::{Gpu, GpuError};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn transfers_logical_order_and_f32_values() {
    let gpu = Gpu::new().unwrap();
    let source = Tensor::from_vec(vec![0.1, 2.0, 3.0, 4.0, -0.0, 6.0], &[2, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let resident = gpu.upload(&source).unwrap();
    let restored = gpu.download(&resident).unwrap();
    assert_eq!(restored.shape(), &[3, 2]);
    assert_eq!(
        restored.to_vec(),
        [f64::from(0.1_f32), 4.0, 2.0, -0.0, 3.0, 6.0]
    );
    assert_eq!(restored.to_vec()[3].to_bits(), (-0.0_f64).to_bits());

    let empty = Tensor::zeros(&[2, 0, 3]).unwrap();
    let scalar = Tensor::scalar(5.0);
    assert_eq!(gpu.download(&gpu.upload(&empty).unwrap()).unwrap(), empty);
    assert_eq!(gpu.download(&gpu.upload(&scalar).unwrap()).unwrap(), scalar);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn rejects_nan_and_a_foreign_device() {
    let gpu = Gpu::new().unwrap();
    let other = Gpu::new().unwrap();
    assert!(matches!(
        gpu.upload(&Tensor::vector(&[0.0, f64::NAN])),
        Err(GpuError::InvalidInput { index: 1, .. })
    ));
    let resident = other.upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(
        gpu.download(&resident),
        Err(GpuError::WrongDevice)
    ));

    let large = Tensor::scalar(0.0).broadcast_to(&[1_048_577]).unwrap();
    assert!(matches!(
        gpu.upload(&large),
        Err(GpuError::TooManyElements(1_048_577))
    ));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn concurrent_readbacks_deliver_each_callback() {
    let gpu = Gpu::new().unwrap();
    let value = Tensor::vector(&[2.0, -3.0, 5.0]);
    let tensor = gpu.upload(&value).unwrap();

    let start = std::sync::Barrier::new(12);
    std::thread::scope(|scope| {
        for _ in 0..12 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..300 {
                    assert_eq!(gpu.download(&tensor).unwrap(), value);
                }
            });
        }
    });
}

//! Reduce resident tensors on a physical adapter.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn sums_empty_scalar_and_multi_pass_inputs() {
    let mut gpu = Gpu::new().unwrap();
    for n in [0, 1, 2, 63, 64, 65, 4096, 4097] {
        let data: Vec<f64> = (0..n).map(|i| f64::from(i % 7 - 2)).collect();
        let cpu = Tensor::vector(&data);
        let input = gpu.upload(&cpu).unwrap();
        let sum = gpu.sum(&input).unwrap();
        let host = gpu.download(&sum).unwrap();
        assert!(host.shape().is_empty());
        assert_eq!(host.item().unwrap(), cpu.sum(), "length {n}");
    }
    let scalar = gpu.upload(&Tensor::scalar(-3.0)).unwrap();
    let sum = gpu.sum(&scalar).unwrap();
    assert_eq!(gpu.download(&sum).unwrap().item().unwrap(), -3.0);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn bounded_reductions_can_chain_and_reject_large_operands() {
    let mut gpu = Gpu::new().unwrap();
    let cpu = Tensor::full(&[257], 0.001).unwrap();
    let input = gpu.upload(&cpu).unwrap();
    let total = gpu.sum(&input).unwrap();
    let squared = gpu.mul(&total, &total).unwrap();
    let got = gpu.download(&squared).unwrap().item().unwrap();
    assert!((got - cpu.sum().powi(2)).abs() < 2e-7);

    let limit = (1_u64 << 49) as f64;
    let edge = gpu.upload(&Tensor::vector(&[limit, limit])).unwrap();
    let total = gpu.sum(&edge).unwrap();
    assert_eq!(gpu.download(&total).unwrap().item().unwrap(), 2.0 * limit);
    // The bound must grow with the length: four values of 2^48 add to 2^50.
    let four = gpu
        .upload(&Tensor::full(&[4], limit / 2.0).unwrap())
        .unwrap();
    let total = gpu.sum(&four).unwrap();
    let got = gpu.download(&total).unwrap().item().unwrap();
    assert_eq!(got, 2.0 * limit);
    assert!(got <= total.magnitude_bound());
    assert!(matches!(
        gpu.sum(&total),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    let large = gpu.upload(&Tensor::scalar((1_u64 << 50) as f64)).unwrap();
    assert!(matches!(
        gpu.sum(&large),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let foreign = Gpu::new().unwrap().upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(gpu.sum(&foreign), Err(ComputeError::Transfer(_))));
}

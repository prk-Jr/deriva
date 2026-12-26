//! Verify elementwise computation and its admission rules on the GPU.

use deriva_gpu::{ComputeError, Gpu};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn round_up_and_chain_device_operations() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::full(&[65], -3.0).unwrap()).unwrap();
    let b = gpu.upload(&Tensor::full(&[65], 2.0).unwrap()).unwrap();
    let sum = gpu.add(&a, &b).unwrap();
    assert_eq!(gpu.download(&sum).unwrap().to_vec(), vec![-1.0; 65]);
    let product = gpu.mul(&a, &sum).unwrap();
    assert_eq!(gpu.download(&product).unwrap().to_vec(), vec![3.0; 65]);
    let values = gpu.relu(&sum).unwrap();
    assert_eq!(gpu.download(&values).unwrap().to_vec(), vec![0.0; 65]);
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn stable_tanh_saturates_and_matches_cpu_near_zero() {
    let mut gpu = Gpu::new().unwrap();
    let x = Tensor::vector(&[
        -1e30, -100.0, -1.0, -1e-4, -0.0, 1e-4, 1.0, 50.0, 88.0, 100.0, 1e30,
    ]);
    let input = gpu.upload(&x).unwrap();
    let y = gpu.tanh(&input).unwrap();
    for (got, want) in gpu.download(&y).unwrap().iter().zip(x.tanh().iter()) {
        assert!((got - want).abs() <= 2e-6, "got {got}, want {want}");
        assert!(got.abs() <= y.magnitude_bound(), "got {got}");
    }
    let relu = gpu.relu(&input).unwrap();
    assert_eq!(gpu.download(&relu).unwrap().to_vec()[0], 0.0);
    assert_eq!(
        gpu.download(&relu).unwrap().to_vec()[10],
        f64::from(1e30_f32)
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn validates_shape_range_and_ownership() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::ones(&[2, 2]).unwrap()).unwrap();
    let b = gpu.upload(&Tensor::ones(&[4]).unwrap()).unwrap();
    assert!(matches!(gpu.add(&a, &b), Err(ComputeError::Shape)));
    assert!(matches!(gpu.mul(&a, &b), Err(ComputeError::Shape)));

    let edge = gpu.upload(&Tensor::scalar((1_u64 << 49) as f64)).unwrap();
    let product = gpu.mul(&edge, &edge).unwrap();
    assert_eq!(
        gpu.download(&product).unwrap().item().unwrap(),
        (1_u128 << 98) as f64
    );
    assert!(matches!(
        gpu.mul(&edge, &product),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.add(&product, &edge),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    assert!(matches!(
        gpu.mul(&product, &edge),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.add(&edge, &product),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let positive = gpu.relu(&product).unwrap();
    assert!(matches!(
        gpu.add(&edge, &positive),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let saturated = gpu.tanh(&positive).unwrap();
    assert_eq!(gpu.download(&saturated).unwrap().item().unwrap(), 1.0);

    let empty = gpu.upload(&Tensor::zeros(&[0, 3]).unwrap()).unwrap();
    let empty_sum = gpu.add(&empty, &empty).unwrap();
    assert_eq!(gpu.download(&empty_sum).unwrap().shape(), &[0, 3]);

    let foreign = Gpu::new().unwrap().upload(&Tensor::scalar(1.0)).unwrap();
    assert!(matches!(gpu.tanh(&foreign), Err(ComputeError::Transfer(_))));
    assert!(matches!(
        gpu.mul(&edge, &foreign),
        Err(ComputeError::Transfer(_))
    ));
    assert!(matches!(
        gpu.mul(&foreign, &edge),
        Err(ComputeError::Transfer(_))
    ));
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn accounts_for_subnormal_rounding_in_the_metadata() {
    let mut gpu = Gpu::new().unwrap();
    let tiny = f64::from(f32::from_bits(1));
    let x = gpu.upload(&Tensor::scalar(tiny)).unwrap();
    let y = gpu.mul(&x, &x).unwrap();
    assert!(y.magnitude_bound() >= f64::from(f32::MIN_POSITIVE));
    assert!(gpu.download(&y).unwrap().item().unwrap().abs() <= y.magnitude_bound());
}

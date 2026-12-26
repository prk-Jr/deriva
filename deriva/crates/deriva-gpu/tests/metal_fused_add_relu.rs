//! Numerical and admission checks for the fused GPU kernel.

use deriva_gpu::{ComputeError, Gpu, GpuError};
use deriva_tensor::Tensor;

const ABS_TOLERANCE: f64 = 5e-7;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn fused_add_relu_agrees_with_cpu_and_two_pass_metal() {
    let left = [0.1, -0.2, 1.25, 0.6].repeat(17);
    let right = [0.2, -0.1, -1.25, 0.7].repeat(17);
    let a = Tensor::vector(&left[..65]);
    let b = Tensor::vector(&right[..65]);
    let cpu = a.try_add(&b).unwrap().relu();
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&a).unwrap();
    let b = gpu.upload(&b).unwrap();

    let intermediate = gpu.add(&a, &b).unwrap();
    let staged = gpu.relu(&intermediate).unwrap();
    let fused = gpu.add_relu(&a, &b).unwrap();

    for output in [staged, fused] {
        let observed = gpu.download(&output).unwrap();
        assert_eq!(observed.shape(), &[65]);
        for (index, (actual, expected)) in observed.iter().zip(cpu.iter()).enumerate() {
            assert!(actual.is_finite(), "lane {index} was non-finite");
            assert!(
                (actual - expected).abs() <= ABS_TOLERANCE,
                "lane {index}: actual {actual}, CPU {expected}"
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn fused_add_relu_preserves_admission_and_shape() {
    let mut gpu = Gpu::new().unwrap();
    let scalar = gpu.upload(&Tensor::scalar(1.0)).unwrap();
    let vector = gpu.upload(&Tensor::vector(&[1.0])).unwrap();
    assert!(matches!(
        gpu.add_relu(&scalar, &vector),
        Err(ComputeError::Shape)
    ));

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            gpu.upload(&Tensor::scalar(invalid)),
            Err(GpuError::InvalidInput { .. })
        ));
    }

    let too_large = gpu.upload(&Tensor::scalar(2_f64.powi(50))).unwrap();
    for (a, b) in [(&too_large, &scalar), (&scalar, &too_large)] {
        assert!(matches!(
            gpu.add_relu(a, b),
            Err(ComputeError::ArithmeticRange { .. })
        ));
    }

    let within_cap = gpu.upload(&Tensor::scalar(2_f64.powi(48))).unwrap();
    let fused = gpu.add_relu(&within_cap, &within_cap).unwrap();
    assert!(matches!(
        gpu.add(&fused, &scalar),
        Err(ComputeError::ArithmeticRange { .. })
    ));

    let empty = gpu.upload(&Tensor::zeros(&[0, 65]).unwrap()).unwrap();
    let fused = gpu.add_relu(&empty, &empty).unwrap();
    assert_eq!(gpu.download(&fused).unwrap().shape(), &[0, 65]);

    let other = Gpu::new().unwrap();
    let foreign = other.upload(&Tensor::scalar(1.0)).unwrap();
    for (a, b) in [(&foreign, &scalar), (&scalar, &foreign)] {
        assert!(matches!(
            gpu.add_relu(a, b),
            Err(ComputeError::Transfer(GpuError::WrongDevice))
        ));
    }
}

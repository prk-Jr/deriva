//! Forward backend contract and physical GPU integration tests.

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    backend::{ForwardBackend, ForwardError},
};
use deriva_gpu::{Gpu, GpuError};
use deriva_tensor::Tensor;

fn matrix(values: &[f64]) -> Tensor {
    Tensor::from_vec(values.to_vec(), &[2, 2]).unwrap()
}

#[test]
fn cpu_methods_are_reference_equal_on_finite_views() {
    let a = matrix(&[0.1, -0.5, 0.125, 0.875]).transpose(0, 1).unwrap();
    let b = matrix(&[0.2, 0.75, -0.25, -0.375]);
    let expected = a
        .matmul(&b)
        .unwrap()
        .iter()
        .map(f64::to_bits)
        .collect::<Vec<_>>();
    for method in Method::ALL {
        let mut backend = CpuBackend::PartV(method);
        let result = ForwardBackend::matmul(&mut backend, &a, &b).unwrap();
        assert_eq!(
            result.iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn cpu_elementwise_checks_shapes_and_preserves_nan() {
    let mut cpu = CpuBackend::Reference;
    let a = Tensor::vector(&[f64::NAN, -0.0]);
    let b = Tensor::vector(&[0.5, 2.0]);
    let c = Tensor::scalar(2.0);
    assert!(matches!(cpu.add(&a, &c), Err(ForwardError::Tensor(_))));
    assert!(matches!(cpu.mul(&a, &c), Err(ForwardError::Tensor(_))));
    assert!(cpu.add(&a, &b).unwrap().get(&[0]).unwrap().is_nan());
    assert!(cpu.mul(&a, &b).unwrap().get(&[0]).unwrap().is_nan());
    assert!(cpu.relu(&a).unwrap().get(&[0]).unwrap().is_nan());
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12); run the documented hardware command"]
fn metal_retains_intermediates_and_checks_host_inputs() {
    let a = matrix(&[0.1, -0.5, 0.125, 0.875]).transpose(0, 1).unwrap();
    let b = matrix(&[0.2, 0.75, -0.25, -0.375]);
    let mut cpu = CpuBackend::Reference;
    let mut gpu = Gpu::new().expect("a physical GPU adapter is required");
    let ga = gpu.load(&a).unwrap();
    let gb = gpu.load(&b).unwrap();
    let gc = ForwardBackend::matmul(&mut gpu, &ga, &gb).unwrap();
    let gc = ForwardBackend::add(&mut gpu, &gc, &gb).unwrap();
    let gc = ForwardBackend::mul(&mut gpu, &gc, &ga).unwrap();
    let gc = ForwardBackend::relu(&mut gpu, &gc).unwrap();
    let actual = gpu.finish(gc).unwrap();
    let expected = cpu.matmul(&a, &b).unwrap();
    let expected = cpu.add(&expected, &b).unwrap();
    let expected = cpu.mul(&expected, &a).unwrap();
    let expected = cpu.relu(&expected).unwrap();
    assert_eq!(actual.shape(), expected.shape());
    for (got, want) in actual.iter().zip(expected.iter()) {
        assert!((got - want).abs() <= 2.0e-6, "{got} differs from {want}");
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            gpu.load(&Tensor::scalar(invalid)),
            Err(ForwardError::Transfer(GpuError::InvalidInput {
                index: 0,
                ..
            }))
        ));
    }
}

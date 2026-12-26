//! Check matrix values, tile tails, and degenerate shapes on the GPU.

use deriva_gpu::{ComputeError, Gpu, GpuError, MAX_ELEMENTS};
use deriva_tensor::Tensor;

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn rectangular_tiles_match_the_cpu_reference() {
    let mut gpu = Gpu::new().unwrap();
    let a = Tensor::from_vec((0..153).map(|i| f64::from(i % 9 - 3)).collect(), &[17, 9])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let b = Tensor::from_vec((0..187).map(|i| f64::from(i % 7 - 2)).collect(), &[17, 11]).unwrap();
    let resident_a = gpu.upload(&a).unwrap();
    let resident_b = gpu.upload(&b).unwrap();
    let result = gpu.matmul(&resident_a, &resident_b).unwrap();
    let host = gpu.download(&result).unwrap();
    assert_eq!(host.shape(), &[9, 11]);
    assert_eq!(host, a.matmul(&b).unwrap());

    for (m, k, n) in [(17, 9, 23), (97, 257, 101)] {
        let a_data = (0..m * k)
            .map(|i| f64::from((13 * (i / k) + 3 * (i % k)) % 17 - 8))
            .collect();
        let b_data = (0..k * n)
            .map(|i| f64::from((5 * (i / n) + 9 * (i % n)) % 19 - 9))
            .collect();
        let left = Tensor::from_vec(a_data, &[m as usize, k as usize]).unwrap();
        let right = Tensor::from_vec(b_data, &[k as usize, n as usize]).unwrap();
        let left_gpu = gpu.upload(&left).unwrap();
        let right_gpu = gpu.upload(&right).unwrap();
        let product = gpu.matmul(&left_gpu, &right_gpu).unwrap();
        assert_eq!(
            gpu.download(&product).unwrap(),
            left.matmul(&right).unwrap()
        );
    }

    let a = a.mul_scalar(0.013);
    let b = b.mul_scalar(0.21);
    let resident_a = gpu.upload(&a).unwrap();
    let resident_b = gpu.upload(&b).unwrap();
    let result = gpu.matmul(&resident_a, &resident_b).unwrap();
    for (got, want) in gpu
        .download(&result)
        .unwrap()
        .iter()
        .zip(a.matmul(&b).unwrap().iter())
    {
        assert!((got - want).abs() <= 2e-6 + 2e-6 * want.abs());
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn handles_both_kinds_of_empty_product() {
    let mut gpu = Gpu::new().unwrap();
    for (m, k, n) in [(0, 3, 5), (2, 3, 0), (2, 0, 3)] {
        let a = gpu.upload(&Tensor::zeros(&[m, k]).unwrap()).unwrap();
        let b = gpu.upload(&Tensor::zeros(&[k, n]).unwrap()).unwrap();
        let got = gpu.matmul(&a, &b).unwrap();
        assert_eq!(gpu.download(&got).unwrap(), Tensor::zeros(&[m, n]).unwrap());
    }
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12)"]
fn validates_shapes_output_size_dispatch_and_range() {
    let mut gpu = Gpu::new().unwrap();
    let a = gpu.upload(&Tensor::ones(&[1, 2]).unwrap()).unwrap();
    assert!(matches!(gpu.matmul(&a, &a), Err(ComputeError::Shape)));
    let b = gpu.upload(&Tensor::vector(&[1.0, 2.0])).unwrap();
    assert!(matches!(gpu.matmul(&a, &b), Err(ComputeError::Shape)));

    let a = gpu
        .upload(&Tensor::zeros(&[MAX_ELEMENTS, 0]).unwrap())
        .unwrap();
    let b = gpu.upload(&Tensor::zeros(&[0, 2]).unwrap()).unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::Transfer(GpuError::TooManyElements(_)))
    ));

    let a = gpu
        .upload(&Tensor::zeros(&[usize::MAX, 0]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::Transfer(GpuError::Tensor(_)))
    ));

    let a = gpu.upload(&Tensor::ones(&[1, 1]).unwrap()).unwrap();
    let b = gpu
        .upload(&Tensor::zeros(&[1, 8 * 65_535 + 1]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::DispatchLimit)
    ));

    let b = gpu
        .upload(&Tensor::full(&[1, 1], (1_u64 << 50) as f64).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &b),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    assert!(matches!(
        gpu.matmul(&b, &a),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    let limit = gpu
        .upload(&Tensor::full(&[1, 1], (1_u64 << 49) as f64).unwrap())
        .unwrap();
    let product = gpu.matmul(&limit, &limit).unwrap();
    assert_eq!(
        gpu.download(&product).unwrap().item().unwrap(),
        (1_u128 << 98) as f64
    );
    assert!(matches!(
        gpu.matmul(&product, &a),
        Err(ComputeError::ArithmeticRange { .. })
    ));
    // The bound must grow with k: eight products of 2^48 add to 2^51.
    let row = gpu
        .upload(&Tensor::full(&[1, 8], (1_u64 << 48) as f64).unwrap())
        .unwrap();
    let column = gpu.upload(&Tensor::ones(&[8, 1]).unwrap()).unwrap();
    let dot = gpu.matmul(&row, &column).unwrap();
    let got = gpu.download(&dot).unwrap().item().unwrap();
    assert_eq!(got, (1_u64 << 51) as f64);
    assert!(got <= dot.magnitude_bound());

    let foreign = Gpu::new()
        .unwrap()
        .upload(&Tensor::ones(&[1, 1]).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.matmul(&a, &foreign),
        Err(ComputeError::Transfer(GpuError::WrongDevice))
    ));

    assert!(matches!(
        gpu.matmul(&foreign, &a),
        Err(ComputeError::Transfer(GpuError::WrongDevice))
    ));
}

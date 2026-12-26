//! Compare two CPU kernels behind the same forward boundary.

use deriva_cpu::matmul::Method;
use deriva_engine::{CpuBackend, backend::ForwardBackend};
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let b = Tensor::from_vec(vec![1.0, 0.0, 2.0, 1.0], &[2, 2])?;
    for (label, mut backend) in [
        ("reference", CpuBackend::Reference),
        ("parallel packed", CpuBackend::PartV(Method::ParallelPacked)),
    ] {
        let a_value = backend.load(&a)?;
        let b_value = backend.load(&b)?;
        let product = backend.matmul(&a_value, &b_value)?;
        println!("{label}: {:?}", backend.finish(product)?.to_vec());
    }
    Ok(())
}

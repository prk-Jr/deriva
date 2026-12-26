//! Compare a checked Metal product against the Part III CPU reference.

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])?;
    let cpu = a.matmul(&b)?;
    println!("CPU shape: {:?}", cpu.shape());
    println!("CPU values: {:?}", cpu.to_vec());
    if std::env::args().nth(1).as_deref() == Some("--cpu") {
        return Ok(());
    }

    let mut gpu = Gpu::new()?;
    let a = gpu.upload(&a)?;
    let b = gpu.upload(&b)?;
    let product = gpu.matmul(&a, &b)?;
    let actual = gpu.download(&product)?;
    assert_eq!(actual, cpu, "small integer example must be exact");
    println!("GPU values: {:?}", actual.to_vec());
    Ok(())
}

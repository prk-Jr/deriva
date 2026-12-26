//! Compare a composed add and ReLU with one Metal dispatch.

use std::error::Error;

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn first_four(tensor: &Tensor) -> String {
    tensor
        .iter()
        .take(4)
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() -> Result<(), Box<dyn Error>> {
    let left = [0.1, -0.2, 1.25, 0.6].repeat(17);
    let right = [0.2, -0.1, -1.25, 0.7].repeat(17);
    let a = Tensor::vector(&left[..65]);
    let b = Tensor::vector(&right[..65]);
    let cpu = a.try_add(&b)?.relu();
    println!("{} elements", cpu.len());
    println!("CPU reference, first four: {}", first_four(&cpu));

    if std::env::args().nth(1).as_deref() == Some("--metal") {
        let mut gpu = Gpu::new()?;
        let a = gpu.upload(&a)?;
        let b = gpu.upload(&b)?;
        let intermediate = gpu.add(&a, &b)?;
        let staged = gpu.relu(&intermediate)?;
        let fused = gpu.add_relu(&a, &b)?;
        println!("Metal adapter: {}", gpu.adapter_info().name);
        println!(
            "Two-pass Metal, first four: {}",
            first_four(&gpu.download(&staged)?)
        );
        println!(
            "Fused Metal, first four: {}",
            first_four(&gpu.download(&fused)?)
        );
    }
    Ok(())
}

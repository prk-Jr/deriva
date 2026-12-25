//! Host-wall measurements with explicit transfer and wait boundaries.

use std::{error::Error, hint::black_box, time::Instant};

use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

fn micros<T, E>(run: impl FnOnce() -> Result<T, E>) -> Result<f64, E> {
    let start = Instant::now();
    let result = run()?;
    let time = start.elapsed().as_secs_f64() * 1e6;
    drop(black_box(result));
    Ok(time)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut gpu = Gpu::new()?;
    println!("Adapter: {}", gpu.adapter_info().name);
    println!("n,trial,cpu_us,upload_us,resident_us,readback_us,end_to_end_us");
    for n in [32, 4_096, 262_144] {
        let a = Tensor::full(&[n], 2.0)?;
        let b = Tensor::full(&[n], 3.0)?;
        let expected = a.try_add(&b)?;

        let resident_a = gpu.upload(&a)?;
        let resident_b = gpu.upload(&b)?;
        let resident_out = gpu.add(&resident_a, &resident_b)?;
        assert_eq!(gpu.download(&resident_out)?, expected);

        for trial in 1..=5 {
            let cpu = micros(|| a.try_add(&b))?;
            let upload = micros(|| -> Result<_, Box<dyn Error>> {
                let inputs = (gpu.upload(&a)?, gpu.upload(&b)?);
                gpu.wait()?;
                Ok(inputs)
            })?;
            let resident = micros(|| -> Result<_, Box<dyn Error>> {
                let result = gpu.add(&resident_a, &resident_b)?;
                gpu.wait()?;
                Ok(result)
            })?;
            let readback = micros(|| gpu.download(&resident_out))?;
            let end_to_end = micros(|| -> Result<_, Box<dyn Error>> {
                let left = gpu.upload(&a)?;
                let right = gpu.upload(&b)?;
                let result = gpu.add(&left, &right)?;
                Ok(gpu.download(&result)?)
            })?;
            println!(
                "{n},{trial},{cpu:.3},{upload:.3},{resident:.3},{readback:.3},{end_to_end:.3}"
            );
        }
    }
    Ok(())
}

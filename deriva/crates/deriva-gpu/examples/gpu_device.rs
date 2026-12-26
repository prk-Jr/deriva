//! Open and identify the headless compute device.

use deriva_gpu::Gpu;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;
    let info = gpu.adapter_info();
    println!("Adapter: {}", info.name);
    println!("Backend: {:?}", info.backend);
    println!("Device type: {:?}", info.device_type);
    gpu.check_queue()?;
    Ok(())
}

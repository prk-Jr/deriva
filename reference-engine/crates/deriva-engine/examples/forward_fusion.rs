//! Observe a local fusion without measuring timing.

use deriva_engine::{
    CpuBackend,
    graph::{Graph, Op},
};
use deriva_tensor::Tensor;

fn main() -> Result<(), deriva_engine::graph::GraphError> {
    let graph = Graph::new(
        vec![Op::Input(0), Op::Input(1), Op::Mul(0, 1), Op::Add(2, 0)],
        3,
    )?;
    let inputs = [Tensor::vector(&[-2.0, 3.0]), Tensor::vector(&[0.5, 2.0])];
    let ordinary = graph.execute(&mut CpuBackend::Reference, &inputs)?;
    let fused = graph.execute_fused_cpu(CpuBackend::Reference, &inputs)?;
    println!("fused pairs: {}", graph.fusion_count());
    println!("ordinary: {:?}", ordinary.to_vec());
    println!("fused: {:?}", fused.to_vec());
    Ok(())
}

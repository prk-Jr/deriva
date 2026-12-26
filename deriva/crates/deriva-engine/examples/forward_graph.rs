//! Execute a small, reusable ordered graph.

use deriva_engine::{
    CpuBackend,
    graph::{Graph, Op},
};
use deriva_tensor::Tensor;

fn main() -> Result<(), deriva_engine::graph::GraphError> {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Add(2, 0),
            Op::Relu(3),
        ],
        4,
    )?;
    let mut cpu = CpuBackend::Reference;
    let scale = Tensor::vector(&[0.5, 2.0]);
    for input in [Tensor::vector(&[-2.0, 3.0]), Tensor::vector(&[2.0, -3.0])] {
        println!(
            "graph: {:?}",
            graph.execute(&mut cpu, &[input, scale.clone()])?.to_vec()
        );
    }
    Ok(())
}

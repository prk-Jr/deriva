//! Compare retained results with last-use release.

use deriva_engine::{
    CpuBackend,
    graph::{Graph, Op},
};
use deriva_tensor::Tensor;

fn main() -> Result<(), deriva_engine::graph::GraphError> {
    let nodes = vec![
        Op::Input(0),
        Op::Relu(0),
        Op::Relu(1),
        Op::Relu(2),
        Op::Relu(3),
    ];
    let retained = nodes.len();
    let graph = Graph::new(nodes, 4)?;
    let inputs = [Tensor::vector(&[-1.0, 2.0])];
    let ordinary = graph.execute(&mut CpuBackend::Reference, &inputs)?;
    let (planned, stats) = graph.execute_planned(&mut CpuBackend::Reference, &inputs)?;
    println!("all-retained peak: {retained}");
    println!("last-use peak: {}", stats.peak_live_values);
    println!("ordinary: {:?}", ordinary.to_vec());
    println!("planned: {:?}", planned.to_vec());
    Ok(())
}

//! Ordered graph execution and validation at the public boundary.

use deriva_engine::{
    CpuBackend,
    graph::{Graph, GraphError, Op},
};
use deriva_tensor::Tensor;

#[test]
fn ordered_graph_reuses_input_and_returns_selected_node() {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Add(2, 0),
            Op::Relu(3),
        ],
        3,
    )
    .unwrap();
    let a = Tensor::vector(&[-2.0, 3.0]);
    let b = Tensor::vector(&[0.5, 2.0]);
    let got = graph.execute(&mut CpuBackend::Reference, &[a, b]).unwrap();
    assert_eq!(got.to_vec(), [-3.0, 9.0]);
}

#[test]
fn rejects_invalid_output_and_non_predecessor_references() {
    assert!(matches!(
        Graph::new(vec![], 0),
        Err(GraphError::BadOutput(0))
    ));
    assert!(matches!(
        Graph::new(vec![Op::Input(0), Op::Add(0, 1)], 1),
        Err(GraphError::BadOperand {
            node: 1,
            operand: 1
        })
    ));
    assert!(matches!(
        Graph::new(vec![Op::Relu(1), Op::Input(0)], 1),
        Err(GraphError::BadOperand {
            node: 0,
            operand: 1
        })
    ));
}

#[test]
fn reports_missing_input_and_unselected_errors() {
    let graph = Graph::new(vec![Op::Input(0), Op::Input(1), Op::MatMul(0, 1)], 0).unwrap();
    assert!(matches!(
        graph.execute(&mut CpuBackend::Reference, &[Tensor::scalar(1.0)]),
        Err(GraphError::MissingInput(1))
    ));
    assert!(matches!(
        graph.execute(
            &mut CpuBackend::Reference,
            &[Tensor::scalar(1.0), Tensor::scalar(2.0)]
        ),
        Err(GraphError::Backend(_))
    ));
}

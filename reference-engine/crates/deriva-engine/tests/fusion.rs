//! Fused loop arithmetic, ordering and eligibility.

use deriva_engine::{
    CpuBackend,
    backend::ForwardError,
    graph::{Graph, GraphError, Op},
};
use deriva_tensor::{Tensor, TensorError};

fn vector(xs: &[f64]) -> Tensor {
    Tensor::vector(xs)
}

#[test]
fn eligible_pair_preserves_both_add_orders_and_avoids_fma() {
    // The rounded product is 1. A fused multiply-add instruction would leave
    // the exact product's residual after adding -1.
    let step = f64::EPSILON;
    let inputs = [
        vector(&[1.0 + step, f64::NAN, -0.0]),
        vector(&[1.0 - step, 2.0, 1.0]),
        vector(&[-1.0, 3.0, -0.0]),
    ];
    for op in [Op::Add(3, 2), Op::Add(2, 3)] {
        let g = Graph::new(
            vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Mul(0, 1), op],
            4,
        )
        .unwrap();
        assert_eq!(g.fusion_count(), 1);
        let ordinary = g.execute(&mut CpuBackend::Reference, &inputs).unwrap();
        let fused = g.execute_fused_cpu(CpuBackend::Reference, &inputs).unwrap();
        assert_eq!(fused.shape(), ordinary.shape());
        for (got, want) in fused.iter().zip(ordinary.iter()) {
            if want.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }
    // A pair later in the graph must continue with the node after the pair.
    let late = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Input(2),
            Op::Mul(0, 1),
            Op::Add(3, 2),
            Op::Relu(4),
        ],
        5,
    )
    .unwrap();
    assert_eq!(late.fusion_count(), 1);
    let inputs = [
        vector(&[2.0, 2.0]),
        vector(&[3.0, -3.0]),
        vector(&[1.0, 1.0]),
    ];
    let fused = late
        .execute_fused_cpu(CpuBackend::Reference, &inputs)
        .unwrap();
    assert_eq!(fused.to_vec(), [7.0, 0.0]);
}

#[test]
fn product_is_retained_for_repeated_use_or_selection() {
    let ops = vec![Op::Input(0), Op::Input(1), Op::Mul(0, 1), Op::Add(2, 2)];
    let g = Graph::new(ops, 3).unwrap();
    assert_eq!(g.fusion_count(), 0);
    let g = Graph::new(
        vec![Op::Input(0), Op::Input(1), Op::Mul(0, 1), Op::Add(2, 0)],
        2,
    )
    .unwrap();
    assert_eq!(g.fusion_count(), 0);
    let result = g
        .execute_fused_cpu(CpuBackend::Reference, &[vector(&[2.0]), vector(&[3.0])])
        .unwrap();
    assert_eq!(result.to_vec(), [6.0]);
}

#[test]
fn nonadjacent_operations_are_not_fused() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Relu(0),
            Op::Add(2, 1),
        ],
        4,
    )
    .unwrap();
    assert_eq!(g.fusion_count(), 0);
}

#[test]
fn fused_validation_rejects_both_shape_mismatches() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Input(2),
            Op::Mul(0, 1),
            Op::Add(3, 2),
        ],
        4,
    )
    .unwrap();
    let valid = vector(&[1.0, 2.0]);
    let wrong = vector(&[1.0]);
    for (inputs, expected_op) in [
        (
            [valid.clone(), wrong.clone(), valid.clone()],
            "forward multiply",
        ),
        ([valid.clone(), valid, wrong], "forward add"),
    ] {
        assert!(matches!(
            g.execute_fused_cpu(CpuBackend::Reference, &inputs),
            Err(GraphError::Backend(ForwardError::Tensor(TensorError::ShapeMismatch { op, left, right })))
                if op == expected_op && left == [2] && right == [1]
        ));
    }
}

#[test]
fn fused_diagnostic_keeps_the_graph_add_operand_order() {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Input(2),
            Op::Mul(0, 1),
            Op::Add(2, 3),
        ],
        4,
    )
    .unwrap();
    let inputs = [vector(&[1.0, 2.0]), vector(&[1.0, 2.0]), vector(&[1.0])];
    assert!(matches!(
        graph.execute_fused_cpu(CpuBackend::Reference, &inputs),
        Err(GraphError::Backend(ForwardError::Tensor(TensorError::ShapeMismatch { op: "forward add", left, right })))
            if left == [1] && right == [2]
    ));
}

#[test]
fn empty_equal_shapes_remain_empty() {
    let graph = Graph::new(
        vec![Op::Input(0), Op::Input(1), Op::Mul(0, 1), Op::Add(2, 0)],
        3,
    )
    .unwrap();
    let tensor = Tensor::zeros(&[0, 3]).unwrap();
    let result = graph
        .execute_fused_cpu(CpuBackend::Reference, &[tensor.clone(), tensor])
        .unwrap();
    assert_eq!(result.shape(), [0, 3]);
    assert!(result.is_empty());
}

#[test]
fn adjacent_add_must_consume_the_product() {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Add(0, 1),
            Op::Relu(2),
        ],
        4,
    )
    .unwrap();
    let inputs = [vector(&[2.0]), vector(&[3.0])];
    assert_eq!(graph.fusion_count(), 0);
    assert_eq!(
        graph
            .execute_fused_cpu(CpuBackend::Reference, &inputs)
            .unwrap()
            .to_vec(),
        [6.0]
    );
}

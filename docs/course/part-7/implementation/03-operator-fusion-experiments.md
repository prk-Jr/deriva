---
track: implementation
lesson: Part VII · Implementation lesson 3
status: available
prerequisites:
  - text: Graph Optimization
    link: /course/part-7/theory/03-graph-optimization
  - text: Operator Fusion
    link: /course/part-7/theory/04-operator-fusion
  - text: Graph Execution
    link: /course/part-7/implementation/02-graph-execution
companions:
  - text: Graph Optimization
    link: /course/part-7/theory/03-graph-optimization
  - text: Operator Fusion
    link: /course/part-7/theory/04-operator-fusion
---

# Operator Fusion Experiments

<LessonMeta />

Recognize a single CPU rewrite and replace two loops with one traversal. The multiplication and addition still round separately.

## Learning objective

Identify an eligible pair and explain why repeated use, output selection or explicit single-rounding arithmetic would change the rewrite.

## Before you start

Continue in the learner workspace from [Graph Execution](/course/part-7/implementation/02-graph-execution). Run all commands from its root.

| Prerequisite | What you use |
| --- | --- |
| [Observable behavior](/course/part-7/theory/03-graph-optimization#safe-rewrite) | Check whether a rewrite changes the selected output or erases a value used elsewhere. |
| [Count uses by edges](/course/part-7/theory/03-graph-optimization#use-counts) | Count both operands even when they name the same producer. |
| [Operator Fusion](/course/part-7/theory/04-operator-fusion) | Fuse the traversal while preserving the separate rounding of multiplication and addition. |

## What you will build

Paste the complete files below into `crates/deriva-engine/`. The tree shows only files you create or replace in this lesson.

```text
crates/deriva-engine/
├── examples/
│   └── forward_fusion.rs
├── src/
│   ├── fusion.rs
│   └── lib.rs
└── tests/
    └── fusion.rs
```

This experiment adds an optional CPU loop rewrite. The ordinary executor, Metal shaders and autograd remain independent of this rewrite.

## Step 1 — `src/lib.rs` {#file-1}

Expose the CPU rewrite alongside the original graph execution.

| Primitive or library | Why this file uses it |
| --- | --- |
| `pub mod` | Compile the fusion implementation for the existing graph while preserving the original public paths. |
| `pub use backend::CpuBackend` | Keep one short and consistent selector import for the examples and training. |

Fusing inside the original executor would remove a controlled baseline. A separate graph type would require validating the same instructions again.

[Safe rewrite](/course/part-7/theory/03-graph-optimization#safe-rewrite) · [Single-consumer rule](/course/part-7/theory/04-operator-fusion#single-consumer) · [Rust fusion](/course/part-7/theory/04-operator-fusion#rust-fusion)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;
pub mod fusion;
pub mod graph;

pub use backend::CpuBackend;
```

:::

## Step 2 — `src/fusion.rs` {#file-2}

Recognize one rewrite and remove the intermediate product allocation while retaining the two original roundings.

| Primitive or library | Why this file uses it |
| --- | --- |
| `use_counts()` and `Op::operands()` | Count operand occurrences, including a node referenced twice in the same addition. |
| `Pair`, `get(i + 1)` and `let ... else` | Recognize only adjacent multiply and add instructions where the add reads the product. Capture the side of the product for value and error ordering. · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `Vec<Option<Tensor>>` | Keep original indices while leaving the elided product slot empty. |
| `Tensor::iter`, `zip`, `collect` and `from_vec` | Read logical values from all three operands and collect the new tensor. Explicit shape checks prevent silent iterator truncation. |
| Separate multiplication and ordered addition | Keep the two rounding points and preserve NaN as NaN. The contract leaves NaN payload identity unspecified. |

Using `mul_add` would round once and could retain a tiny residual that the original product rounds away. Inlining a product that has multiple consumers repeats work. Fusing across an intervening operation can change which invalid instruction reports an error first.

[Safe rewrite](/course/part-7/theory/03-graph-optimization#safe-rewrite) · [Single-consumer rule](/course/part-7/theory/04-operator-fusion#single-consumer) · [Rust fusion](/course/part-7/theory/04-operator-fusion#rust-fusion)

::: code-group

```rust [crates/deriva-engine/src/fusion.rs]
//! A local CPU loop fusion that preserves the original two rounding points.

use deriva_tensor::Tensor;

use crate::backend::{CpuBackend, ForwardError, same_shape};
use crate::graph::{Graph, GraphError, Op, evaluate};

#[derive(Clone, Copy)]
struct Pair {
    product_inputs: (usize, usize),
    residual: usize,
    product_first: bool,
}

impl Graph {
    pub(crate) fn use_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.nodes.len()];
        for &op in &self.nodes {
            for operand in op.operands() {
                counts[operand] += 1;
            }
        }
        counts
    }

    fn pair_at(&self, i: usize, counts: &[usize]) -> Option<Pair> {
        let Op::Mul(a, b) = self.nodes[i] else {
            return None;
        };
        if counts[i] != 1 || i == self.output {
            return None;
        }
        let &Op::Add(left, right) = self.nodes.get(i + 1)? else {
            return None;
        };
        let (residual, product_first) = if left == i {
            (right, true)
        } else if right == i {
            (left, false)
        } else {
            return None;
        };
        Some(Pair {
            product_inputs: (a, b),
            residual,
            product_first,
        })
    }

    /// Counts the adjacent, single-use products eligible for fusion.
    pub fn fusion_count(&self) -> usize {
        let counts = self.use_counts();
        (0..self.nodes.len())
            .filter(|&i| self.pair_at(i, &counts).is_some())
            .count()
    }

    /// Executes the graph on the CPU, fusing eligible multiply-then-add loops.
    ///
    /// # Errors
    ///
    /// Returns the same input and operation errors as ordinary CPU evaluation.
    pub fn execute_fused_cpu(
        &self,
        mut backend: CpuBackend,
        inputs: &[Tensor],
    ) -> Result<Tensor, GraphError> {
        let counts = self.use_counts();
        let mut values: Vec<Option<Tensor>> = Vec::with_capacity(self.nodes.len());
        let mut i = 0;
        while i < self.nodes.len() {
            let value = |id: usize| values[id].as_ref().expect("validated use of a result");
            if let Some(pair) = self.pair_at(i, &counts) {
                let (a, b) = pair.product_inputs;
                let next =
                    multiply_add(value(a), value(b), value(pair.residual), pair.product_first)?;
                values.push(None);
                values.push(Some(next));
                i += 2;
            } else {
                let next = evaluate(&mut backend, inputs, self.nodes[i], value)?;
                values.push(Some(next));
                i += 1;
            }
        }
        Ok(values[self.output]
            .take()
            .expect("the selected output is retained"))
    }
}

fn multiply_add(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    product_first: bool,
) -> Result<Tensor, ForwardError> {
    same_shape(a, b, "forward multiply")?;
    if product_first {
        same_shape(a, c, "forward add")?;
    } else {
        same_shape(c, a, "forward add")?;
    }
    let values = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| {
            let product = x * y;
            let (left, right) = if product_first {
                (product, z)
            } else {
                (z, product)
            };
            left + right
        })
        .collect();
    Tensor::from_vec(values, a.shape()).map_err(ForwardError::Tensor)
}
```

:::

## Step 3 — `tests/fusion.rs` {#file-3}

Test rewrite eligibility, arithmetic and observable errors separately.

| Primitive or library | Why this file uses it |
| --- | --- |
| `f64::EPSILON` and `to_bits()` | Build a case where one rounding leaves a nonzero residual and two roundings give zero. Check signed zero by bit pattern. |
| `is_nan()` and `matches!` | Keep NaN visible without assuming a payload. Check the addition error retains original left and right operand shapes. |
| Repeated use, selected result, unrelated add and intervening operation | Force the optimizer to reject patterns that would lose values or change order. |
| `Tensor::zeros(&[0, 3])` | Check that the fused result preserves the empty shape even when all iterators immediately end. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

Standard equality cannot distinguish signed zeros. Checking only final values would also allow a planner that never fuses, so the tests check the eligible pair count.

[Safe rewrite](/course/part-7/theory/03-graph-optimization#safe-rewrite) · [Single-consumer rule](/course/part-7/theory/04-operator-fusion#single-consumer) · [Rust fusion](/course/part-7/theory/04-operator-fusion#rust-fusion)

::: code-group

```rust [crates/deriva-engine/tests/fusion.rs]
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
```

:::

## Step 4 — `examples/forward_fusion.rs` {#file-4}

Make this stage observable on a small CPU input.

| Primitive or library | Why this file uses it |
| --- | --- |
| `fusion_count()` | Show that an eligible pair really was found. |
| `execute` and `execute_fused_cpu` | Observe the same input through the baseline and rewrite. |
| Shared input array | Control the input so the rewrite is the only changed variable. |

Printing one output would hide whether it came from fusion. Timing alone would not show whether the optimizer recognized a pair or preserved the values.

[Safe rewrite](/course/part-7/theory/03-graph-optimization#safe-rewrite) · [Single-consumer rule](/course/part-7/theory/04-operator-fusion#single-consumer) · [Rust fusion](/course/part-7/theory/04-operator-fusion#rust-fusion)

::: code-group

```rust [crates/deriva-engine/examples/forward_fusion.rs]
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
```

:::

## Run and inspect

```bash
cargo test -p deriva-engine --test fusion
cargo run --quiet -p deriva-engine --example forward_fusion
```

Expect `test result: ok. 7 passed; 0 failed; 0 ignored` from `tests/fusion.rs`. The example prints these deterministic values.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example forward_fusion]
fused pairs: 1
ordinary: [-3.0, 9.0]
fused: [-3.0, 9.0]
```

:::

## Experiment

Add a second consumer of the product while retaining the old output selection. Predict the eligibility count and compare the ordinary and fused results.

## Common mistakes and debugging

If the product is selected as output or read again, it must retain a slot. Use the baseline when checking whether a proposed rule preserves both values and errors.

## Completion criteria

- [ ] I pasted each complete file and ran the checks from the learner workspace.
- [ ] Identify an eligible pair and explain why repeated use, output selection or explicit single-rounding arithmetic would change the rewrite.
- [ ] I restored the baseline after the experiment.

## Next

Continue with [Memory Optimization](/course/part-7/implementation/04-memory-optimization).

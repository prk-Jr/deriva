---
track: implementation
lesson: Part VII · Implementation lesson 2
status: available
prerequisites:
  - text: Dynamic vs Static Computational Graphs
    link: /course/part-7/theory/02-dynamic-vs-static-computational-graphs
  - text: Execution Backend Abstraction
    link: /course/part-7/implementation/01-execution-backend-abstraction
companions:
  - text: Dynamic vs Static Computational Graphs
    link: /course/part-7/theory/02-dynamic-vs-static-computational-graphs
---

# Graph Execution

<LessonMeta />

Build a forward executor whose ordered instructions stay stable while inputs change. The same program can run through the CPU or Metal backend interface. A Metal plan uploads once per input instruction and downloads only the selected result. Reusing the same node avoids another upload. Two input instructions can still name the same host argument.

## Learning objective

Explain why every operand index must be lower than its consumer. Run one plan with two argument lists.

## Before you start

Continue in the learner workspace from [Execution Backend Abstraction](/course/part-7/implementation/01-execution-backend-abstraction). Run all commands from its root.

| Prerequisite | What you use |
| --- | --- |
| [An ordered plan](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) | Each instruction consumes only values produced by lower indices. |
| [One plan, several executions](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#execution-contract) | The same instruction sequence can consume different arguments and run against either backend. |

## What you will build

Paste the complete files below into `crates/deriva-engine/`. The tree shows only files you create or replace in this lesson.

```text
crates/deriva-engine/
├── examples/
│   └── forward_graph.rs
├── src/
│   ├── graph.rs
│   └── lib.rs
└── tests/
    └── graph.rs
```

## Step 1 — `src/lib.rs` {#file-1}

Expose the graph module alongside the backend.

| Primitive or library | Why this file uses it |
| --- | --- |
| `pub mod` | Keep graph operations, construction and errors grouped while retaining the earlier CPU selector import. |
| `pub use backend::CpuBackend` | Keep one short and consistent selector import for the examples and training. |

A second crate would need both modules as dependencies and require another package before they can cooperate. Putting the graph in the backend module would mix structural validation with kernel selection.

[Ordered plan](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) · [Rust plan types](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#rust-plan-types)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;
pub mod graph;

pub use backend::CpuBackend;
```

:::

## Step 2 — `src/graph.rs` {#file-2}

Store a reusable instruction list, validate its edges, and evaluate every instruction in index order.

| Primitive or library | Why this file uses it |
| --- | --- |
| `Op` and `operands()` | Match the operand count to each instruction. Flatten a two-element optional array into the index iterator used by validation and later planners. |
| `Vec<Op>`, private fields and `enumerate()` | Give each instruction a stable index. At construction, prove every referenced operand has a lower index. |
| Generic `evaluate` and an `impl Fn` lookup | Share one operation dispatcher across storage policies. Each executor borrows a completed value from its own slots. |
| `get`, `From`, `?` and `swap_remove` | Report absent input safely and preserve native backend errors. Move the selected result out only after every node executes, when reordering old slots is harmless. |

A recursive evaluator would accept arbitrary ordering but would need cycle detection and memoization to avoid recomputing reused nodes. Running only ancestors of the output would also suppress errors in unused instructions. The ordered baseline deliberately exposes those errors.

[Ordered plan](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) · [Rust plan types](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#rust-plan-types)

::: code-group

```rust [crates/deriva-engine/src/graph.rs]
//! Ordered forward graphs and structure validation.

use std::{error::Error, fmt};

use deriva_tensor::Tensor;

use crate::backend::{ForwardBackend, ForwardError};

/// One instruction in an ordered graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// The host input at this argument index.
    Input(usize),
    /// Sum of the two named predecessor values.
    Add(usize, usize),
    /// Element-wise product of the named predecessor values.
    Mul(usize, usize),
    /// Rectification of one predecessor.
    Relu(usize),
    /// Matrix product of a left predecessor and a right predecessor.
    MatMul(usize, usize),
}

impl Op {
    pub(crate) fn operands(self) -> impl Iterator<Item = usize> {
        match self {
            Self::Input(_) => [None, None],
            Self::Relu(x) => [Some(x), None],
            Self::Add(a, b) | Self::Mul(a, b) | Self::MatMul(a, b) => [Some(a), Some(b)],
        }
        .into_iter()
        .flatten()
    }
}

/// Why a graph could not be built or executed.
#[derive(Debug)]
pub enum GraphError {
    /// The requested result index is outside the instruction list.
    BadOutput(usize),
    /// An operand is not a strict predecessor.
    BadOperand {
        /// The index being validated.
        node: usize,
        /// The referenced operand.
        operand: usize,
    },
    /// An input instruction names a missing host argument.
    MissingInput(usize),
    /// The selected backend returned a failure.
    Backend(ForwardError),
}

impl From<ForwardError> for GraphError {
    fn from(error: ForwardError) -> Self {
        Self::Backend(error)
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadOutput(i) => write!(f, "no graph output at index {i}"),
            Self::BadOperand { node, operand } => {
                write!(
                    f,
                    "node {node} must reference an earlier node, got {operand}"
                )
            }
            Self::MissingInput(i) => write!(f, "no host input at index {i}"),
            Self::Backend(e) => e.fmt(f),
        }
    }
}

impl Error for GraphError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Backend(e) => Some(e),
            _ => None,
        }
    }
}

/// A validated, forward-only sequence with one selected result.
pub struct Graph {
    pub(crate) nodes: Vec<Op>,
    pub(crate) output: usize,
}

impl Graph {
    /// Validates the result and the predecessor rule.
    ///
    /// # Errors
    ///
    /// A selected result must exist and an operand must precede its user.
    pub fn new(nodes: Vec<Op>, output: usize) -> Result<Self, GraphError> {
        if output >= nodes.len() {
            return Err(GraphError::BadOutput(output));
        }
        for (node, op) in nodes.iter().enumerate() {
            for operand in op.operands() {
                if operand >= node {
                    return Err(GraphError::BadOperand { node, operand });
                }
            }
        }
        Ok(Self { nodes, output })
    }

    /// Executes every instruction in index order and retains all its results.
    ///
    /// # Errors
    ///
    /// An input can be absent or the backend can reject an operation.
    pub fn execute<B: ForwardBackend>(
        &self,
        backend: &mut B,
        inputs: &[Tensor],
    ) -> Result<Tensor, GraphError> {
        let mut values = Vec::with_capacity(self.nodes.len());
        for &op in &self.nodes {
            let next = evaluate(backend, inputs, op, |i| &values[i])?;
            values.push(next);
        }
        Ok(backend.finish(values.swap_remove(self.output))?)
    }
}

pub(crate) fn evaluate<'a, B: ForwardBackend>(
    backend: &mut B,
    inputs: &[Tensor],
    op: Op,
    value: impl Fn(usize) -> &'a B::Value,
) -> Result<B::Value, GraphError>
where
    B::Value: 'a,
{
    Ok(match op {
        Op::Input(i) => backend.load(inputs.get(i).ok_or(GraphError::MissingInput(i))?)?,
        Op::Add(a, b) => backend.add(value(a), value(b))?,
        Op::Mul(a, b) => backend.mul(value(a), value(b))?,
        Op::Relu(x) => backend.relu(value(x))?,
        Op::MatMul(a, b) => backend.matmul(value(a), value(b))?,
    })
}
```

:::

## Step 3 — `tests/graph.rs` {#file-3}

Check validation, argument binding, execution order and selected-result behavior.

| Primitive or library | Why this file uses it |
| --- | --- |
| `matches!` with the variant fields | Distinguish a nonexistent output from self-references, forward references and missing host inputs. |
| Reuse of an input and earlier result selection | Assert the output belongs to the selected index instead of assuming the final node is the result. |
| An unused invalid `MatMul` | Check that a later backend failure remains visible when the result was selected earlier. |

Final-output-only straight-line tests could miss the selected-index bug. A test for malformed graph edges alone would leave host and backend errors untested.

[Ordered plan](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) · [Rust plan types](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#rust-plan-types)

::: code-group

```rust [crates/deriva-engine/tests/graph.rs]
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
```

:::

## Step 4 — `examples/forward_graph.rs` {#file-4}

Make this stage observable on a small CPU input.

| Primitive or library | Why this file uses it |
| --- | --- |
| Owned `Graph` and an input slice | Reuse the same plan with different arguments. |
| Clone of the scale tensor | Reuse immutable storage for the common input. |
| `to_vec()` and formatted output | Show logical row-major values after each run. · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

Constructing a plan inside the loop would obscure reuse across inputs. Printing only an aggregate would hide which positions become zero.

[Ordered plan](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) · [Rust plan types](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#rust-plan-types)

::: code-group

```rust [crates/deriva-engine/examples/forward_graph.rs]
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
```

:::

## Run and inspect

```bash
cargo test -p deriva-engine --test graph
cargo run --quiet -p deriva-engine --example forward_graph
```

Expect `test result: ok. 3 passed; 0 failed; 0 ignored` from `tests/graph.rs`. The example prints these deterministic values.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example forward_graph]
graph: [0.0, 9.0]
graph: [3.0, 0.0]
```

:::

## Experiment

Select node 3 instead of 4. Predict which negative value becomes visible on the first run. Point a node at itself and inspect the constructor error.

## Common mistakes and debugging

Fix the instruction order if an operand names its own node or a later node. A graph that passes structural validation can still fail a backend shape check.

## Completion criteria

- [ ] I pasted each complete file and ran the checks from the learner workspace.
- [ ] Explain why every operand index must be lower than its consumer. Run one plan with two argument lists.
- [ ] I restored the baseline after the experiment.

## Next

Continue with [Operator Fusion Experiments](/course/part-7/implementation/03-operator-fusion-experiments).

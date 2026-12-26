---
track: implementation
lesson: Part VII · Implementation lesson 4
status: available
prerequisites:
  - text: Memory Planning
    link: /course/part-7/theory/05-memory-planning
  - text: Operator Fusion Experiments
    link: /course/part-7/implementation/03-operator-fusion-experiments
companions:
  - text: Memory Planning
    link: /course/part-7/theory/05-memory-planning
---

# Memory Optimization

<LessonMeta />

Keep the selected result and release the other handles once their last consumers finish. Compare the peak against the retain-all executor.

## Learning objective

Trace the five-node chain. Explain why two handles coexist and how to count repeated uses or an early output.

## Before you start

Continue in the learner workspace from [Operator Fusion Experiments](/course/part-7/implementation/03-operator-fusion-experiments). Run all commands from its root.

| Prerequisite | What you use |
| --- | --- |
| [Live values and last use](/course/part-7/theory/05-memory-planning#last-use) | Release an intermediate handle once its last consumer has finished. |
| [Account for both operand edges](/course/part-7/theory/05-memory-planning#edge-accounting) | Count repeated uses and keep the selected result live. |
| [Optional owned slots](/course/part-7/theory/05-memory-planning#rust-slots) | Represent a released value with an empty slot without shifting the instruction indices. |

## What you will build

Paste the complete files below into `crates/deriva-engine/`. The tree shows only files you create or replace in this lesson.

```text
crates/deriva-engine/
├── examples/
│   └── forward_memory.rs
├── src/
│   ├── lib.rs
│   └── memory.rs
└── tests/
    └── memory.rs
```

This executor uses last-use release independently of fusion. It counts owned handles in its slots. Host inputs, shared storage and GPU submissions can retain allocations beyond those handles.

## Step 1 — `src/lib.rs` {#file-1}

Expose the release plan and its stats.

| Primitive or library | Why this file uses it |
| --- | --- |
| `pub mod` | Compile the memory planner as another implementation of methods on the same graph. |
| `pub use backend::CpuBackend` | Keep one short and consistent selector import for the examples and training. |

Replacing the original executor would hide the retain-all comparison. Duplicating the graph representation would let the validated indices drift between implementations.

[Last use](/course/part-7/theory/05-memory-planning#last-use) · [Rust slots](/course/part-7/theory/05-memory-planning#rust-slots)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;
pub mod fusion;
pub mod graph;
pub mod memory;

pub use backend::CpuBackend;
```

:::

## Step 2 — `src/memory.rs` {#file-2}

Reuse the graph evaluator with a storage policy that releases each handle after its last use.

| Primitive or library | Why this file uses it |
| --- | --- |
| `Vec<Option<B::Value>>` and iterator initialization | Keep slots aligned with instruction indices and allow early release without requiring the Metal value to implement `Clone`. |
| `remaining` and the selected-output lease | Consume one count per operand occurrence after the operation. Retain one extra count for the selected result until it can be returned. |
| `Option::take` and `drop` | Move exhausted handles out after the consumer returns. A successful zero-use result is released immediately. Its instruction still runs. |
| `MemoryStats` and insertion-before-release sampling | Count occupied slots at the instant a new value and its used operands can coexist. This measures handles, not bytes or allocator behavior. |

Retain-all storage is simpler and allows later inspection, but requires one live slot per evaluated instruction. Reusing a single mutable buffer would require aliasing, shape and GPU queue rules. Here the runtimes remain responsible for when allocations are reclaimed.

[Last use](/course/part-7/theory/05-memory-planning#last-use) · [Rust slots](/course/part-7/theory/05-memory-planning#rust-slots)

::: code-group

```rust [crates/deriva-engine/src/memory.rs]
//! Last-use release and logical live-value accounting.

use deriva_tensor::Tensor;

use crate::backend::ForwardBackend;
use crate::graph::{Graph, GraphError, evaluate};

/// Measurements of this execution's owned result handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStats {
    /// Largest number of occupied slots after inserting a result and before
    /// releasing exhausted operands. This is not a byte or allocator metric.
    pub peak_live_values: usize,
}

impl Graph {
    /// Executes in index order and releases values after their last consumer.
    ///
    /// # Errors
    ///
    /// An input can be absent or the backend can reject an operation.
    pub fn execute_planned<B: ForwardBackend>(
        &self,
        backend: &mut B,
        inputs: &[Tensor],
    ) -> Result<(Tensor, MemoryStats), GraphError> {
        let mut remaining = self.use_counts();
        remaining[self.output] += 1; // one additional lease until finish
        let mut slots: Vec<Option<B::Value>> = (0..self.nodes.len()).map(|_| None).collect();
        let (mut live, mut peak) = (0, 0);
        for (i, &op) in self.nodes.iter().enumerate() {
            let next = evaluate(backend, inputs, op, |id| {
                slots[id].as_ref().expect("an unread operand is still live")
            })?;
            slots[i] = Some(next);
            live += 1;
            peak = peak.max(live);
            for used in op.operands() {
                remaining[used] -= 1;
                if remaining[used] == 0 {
                    drop(slots[used].take());
                    live -= 1;
                }
            }
            if remaining[i] == 0 {
                drop(slots[i].take());
                live -= 1;
            }
        }
        let output = slots[self.output]
            .take()
            .expect("the selected output has a lease");
        Ok((
            backend.finish(output)?,
            MemoryStats {
                peak_live_values: peak,
            },
        ))
    }
}
```

:::

## Step 3 — `tests/memory.rs` {#file-3}

Check the handle count against actual drops and run a resident plan on Metal.

| Primitive or library | Why this file uses it |
| --- | --- |
| `Rc<Meter>`, `Cell<usize>` and `Drop` | Measure independent backend handle lifetimes rather than relying on the executor’s arithmetic. |
| Repeated use, earlier selected output and dead nodes | Check use occurrence counts, the selected-output lease and immediate release of successful zero-use results. |
| `#[ignore]` and a CPU comparison | Require an explicit hardware run and use approximate comparison for dispatched f32 operations. |

A test of the reported count alone would miss a decrement without a drop. A numerical test alone would miss retained buffers because longer lifetimes can still give the right values.

[Last use](/course/part-7/theory/05-memory-planning#last-use) · [Rust slots](/course/part-7/theory/05-memory-planning#rust-slots)

::: code-group

```rust [crates/deriva-engine/tests/memory.rs]
//! Last-use plans and logical live-value accounting.

use std::{cell::Cell, rc::Rc};

use deriva_engine::{
    CpuBackend,
    backend::{ForwardBackend, ForwardError},
    graph::{Graph, Op},
};
use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

#[test]
fn chain_drops_previous_values_only_after_consumer_finishes() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Relu(0),
            Op::Relu(1),
            Op::Relu(2),
            Op::Relu(3),
        ],
        4,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0])];
    let (got, stats) = g
        .execute_planned(&mut CpuBackend::Reference, &inputs)
        .unwrap();
    assert_eq!(got.to_vec(), [0.0, 2.0]);
    assert_eq!(stats.peak_live_values, 2);
}

#[test]
fn repeated_operands_and_old_output_are_kept() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Add(2, 2),
            Op::Relu(3),
            Op::Relu(4),
        ],
        0,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-2.0, 3.0]), Tensor::vector(&[0.5, 2.0])];
    let (got, stats) = g
        .execute_planned(&mut CpuBackend::Reference, &inputs)
        .unwrap();
    assert_eq!(got.to_vec(), [-2.0, 3.0]);
    assert_eq!(stats.peak_live_values, 3);
}

#[test]
fn unused_results_are_dropped_and_unused_errors_are_kept() {
    let g = Graph::new(vec![Op::Input(0), Op::Relu(0), Op::Relu(0), Op::Relu(0)], 0).unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0])];
    let mut measured = Metered::default();
    let (got, stats) = g.execute_planned(&mut measured, &inputs).unwrap();
    assert_eq!(got.to_vec(), [-1.0, 2.0]);
    assert_eq!(stats.peak_live_values, 2);
    assert_eq!(measured.0.peak.get(), 2);
    assert_eq!(measured.0.live.get(), 0);
    let g = Graph::new(vec![Op::Input(0), Op::MatMul(0, 0)], 0).unwrap();
    assert!(
        g.execute_planned(&mut CpuBackend::Reference, &inputs)
            .is_err()
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12); run the documented hardware command"]
fn metal_last_use_preserves_public_gpu_result() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::MatMul(0, 1),
            Op::Add(2, 1),
            Op::Mul(3, 0),
            Op::Relu(4),
        ],
        5,
    )
    .unwrap();
    let inputs = [
        Tensor::from_vec(vec![0.1, -0.5, 0.125, 0.875], &[2, 2]).unwrap(),
        Tensor::from_vec(vec![0.2, 0.75, -0.25, -0.375], &[2, 2]).unwrap(),
    ];
    let mut gpu = Gpu::new().expect("a physical GPU adapter is required");
    let (got, stats) = g.execute_planned(&mut gpu, &inputs).unwrap();
    let cpu = g.execute(&mut CpuBackend::Reference, &inputs).unwrap();
    assert_eq!(stats.peak_live_values, 4);
    assert_eq!(got.shape(), cpu.shape());
    for (got, want) in got.iter().zip(cpu.iter()) {
        assert!((got - want).abs() <= 2.0e-6, "{got} differs from {want}");
    }
}

#[derive(Default)]
struct Meter {
    live: Cell<usize>,
    peak: Cell<usize>,
}

#[derive(Default)]
struct Metered(Rc<Meter>);

struct Held {
    tensor: Tensor,
    meter: Rc<Meter>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.meter.live.set(self.meter.live.get() - 1);
    }
}

impl Metered {
    fn hold(&self, tensor: Tensor) -> Held {
        let next = self.0.live.get() + 1;
        self.0.live.set(next);
        self.0.peak.set(self.0.peak.get().max(next));
        Held {
            tensor,
            meter: Rc::clone(&self.0),
        }
    }
}

impl ForwardBackend for Metered {
    type Value = Held;

    fn load(&mut self, host: &Tensor) -> Result<Held, ForwardError> {
        Ok(self.hold(host.clone()))
    }

    fn finish(&mut self, value: Held) -> Result<Tensor, ForwardError> {
        Ok(value.tensor.clone())
    }

    fn add(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .add(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn mul(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .mul(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn relu(&mut self, x: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .relu(&x.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn matmul(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .matmul(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }
}

#[test]
fn actual_handle_drops_match_slot_bookkeeping() {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Relu(0),
            Op::Add(2, 2),
            Op::Relu(4),
            Op::Relu(5),
        ],
        6,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0]), Tensor::vector(&[2.0, 3.0])];
    let mut backend = Metered::default();
    let (value, stats) = graph.execute_planned(&mut backend, &inputs).unwrap();
    assert_eq!(value.to_vec(), [0.0, 12.0]);
    assert_eq!(stats.peak_live_values, 3);
    assert_eq!(backend.0.peak.get(), 3);
    assert_eq!(backend.0.live.get(), 0);
}
```

:::

## Step 4 — `examples/forward_memory.rs` {#file-4}

Make this stage observable on a small CPU input.

| Primitive or library | Why this file uses it |
| --- | --- |
| `nodes.len()` before graph construction | Count the baseline peak because each operation succeeds and the baseline retains all node results. |
| `execute_planned` and `MemoryStats` | Measure peak occupied slots before releasing last-use operands. |
| Separate result prints | Show that the storage policy preserves output values. |

Resident-set size includes other allocations and allocator policy. The example isolates logical ownership, so the output follows from the five instructions.

[Last use](/course/part-7/theory/05-memory-planning#last-use) · [Rust slots](/course/part-7/theory/05-memory-planning#rust-slots)

::: code-group

```rust [crates/deriva-engine/examples/forward_memory.rs]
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
```

:::

## Run and inspect

```bash
cargo test -p deriva-engine --test memory
cargo run --quiet -p deriva-engine --example forward_memory
```

Expect `test result: ok. 4 passed; 0 failed; 1 ignored` from `tests/memory.rs`. The Metal test is ignored in this run. The example prints these deterministic values.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example forward_memory]
all-retained peak: 5
last-use peak: 2
ordinary: [0.0, 2.0]
planned: [0.0, 2.0]
```

:::

Run the hardware test directly on a machine with a GPU adapter (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows; the course recorded its runs on Apple M3 with Metal).

```bash
cargo test -p deriva-engine --test memory metal_last_use_preserves_public_gpu_result -- --ignored
```

For this two-by-two chain, inputs have magnitudes below one, the dot product has two terms, and all ideal intermediates have magnitudes below three. Let $u=2^{-24}$ be the binary32 unit roundoff. In a round-to-nearest estimate, each uploaded input differs by at most $u$ in absolute value. Allow about $4u$ per converted and rounded product and $2u$ to add two such products. Allow about $4u$ more for the next addition, including its uploaded operand, then about $7u$ for the final multiplication, including its uploaded operand. This fixture uses an absolute tolerance of `2e-6`, about $34u$, above the resulting estimate. ReLU cannot increase an absolute difference between two finite inputs. The test checks shape separately and compares values approximately. Larger operands or longer dot products need their own error budget. [GPU tolerance](/course/part-7/theory/07-mixed-precision#gpu-tolerance)

## Experiment

Select the input as the result without changing the full chain. Trace the extra lease through the graph and compare the manually counted peak.

## Common mistakes and debugging

Count every use occurrence before freeing a slot, and retain the extra lease for the selected result. Measure after inserting the result and before releasing completed operands.

## Completion criteria

- [ ] I pasted each complete file and ran the checks from the learner workspace.
- [ ] Trace the five-node chain. Explain why two handles coexist and how to count repeated uses or an early output.
- [ ] I restored the baseline after the experiment.

## Next

Continue with [Model Serialization](/course/part-7/implementation/05-model-serialization).

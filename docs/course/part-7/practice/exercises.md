---
track: practice
lesson: Part VII · Practice
status: available
prerequisites:
  - text: Execution Engines
    link: /course/part-7/theory/01-execution-engines
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
companions:
  - text: Part VII Checkpoint
    link: /course/part-7/practice/checkpoint
---

# Systems Exercises

<LessonMeta />

Use the CPU reference for your predictions. Record the input, shape, backend and observed result when you run a check.

## 1. Predict the schedule {#predict-schedule}

Let $a$ and $b$ be input tensors of the same shape. The graph computes $p=a\odot b$, $q=p+a$, and $r=p+q$. The symbol `⊙` means element-wise multiplication.

- Write a dependency order for the three operations.
- Compute the number of consumers for each intermediate.
- Identify the last place each intermediate is needed.
- Suppose the output changes from $r$ to $q$. Explain why pruning at the output and reclaiming a consumed value solve different problems.

::: details Answer
Execute the product, then `q`, then `r`. The product has two consumers and stays live through the final addition. The value `q` has one consumer, also the final addition. Keep `r` for the caller. With `q` selected, the caller no longer requests `r` but this runner still executes it to preserve any error. A separate pruning policy would decide whether removing `r` is legal. Reclaiming frees values after their last use within the operations that execute.
:::

## 2. Decide whether fusion is legal {#decide-fusion}

Consider $y=(a\odot b)+c$, with three equally shaped tensors. What can a CPU loop avoid allocating if the product has one consumer? What additional condition must hold if the loop uses a hardware fused multiply-add instruction? Consider the result when the product is also a requested output.

::: details Answer
One loop can multiply a pair of inputs, round the product to the working precision, add the third input and write the result. This avoids materializing the product tensor. A hardware fused multiply-add rounds only once, so using it requires a contract that permits the resulting numerical differences. A product requested by the caller must still be retained or recomputed explicitly. A single-consumer rule makes that distinction easy to check.
:::

## 3. Trace the two backward products {#backward-products}

A batch `A` has shape `[2, 3]` and a weight matrix `B` has shape `[3, 4]`. Their output receives gradient `G` of shape `[2, 4]`.

1. Give the order of operands and the output shape for each backward product.
2. In a sum loss, a NaN in `A` can reach the weight gradient even when the corresponding input gradient is finite. Explain how.
3. Repeat the reasoning for a NaN in `B`.

::: details Answer
The input gradient is `G @ Bᵀ` with shape `[2, 3]`. The weight gradient is `Aᵀ @ G` with shape `[3, 4]`. In a sum loss, each output has a seed of one. A NaN in `A` participates in the weight product, whose other operand is `G`. The input product only uses `G` and `B`, so it can be finite for finite `B`. A NaN in `B` instead participates in the input gradient. The other gradient can remain finite.
:::

## 4. Compare precision contracts {#compare-precision-contracts}

A CPU prediction is a small nonzero residual of two large terms. A GPU prediction is zero after rounding its inputs to `f32`.

- Why would rounding only the CPU output fail to model this difference?
- Why does an absolute margin matter near zero?
- What should the application do if a supplied input is NaN?

::: details Answer
The GPU rounds the inputs before doing arithmetic. A CPU result rounded only after the subtraction still incorporates all the original input bits. Relative error divides by the reference magnitude and becomes unstable near zero. An absolute margin sets a scale for this case. The checked host boundary reports a non-finite input before upload. Quietly replacing it with zero would change the computation and mask the bad input.
:::

## 5. Save and restore optimizer state {#format-extension}

Design a separate training-checkpoint format that can reproduce the next update of an interrupted fit. Start with a single fixed batch and Adam. In a scratch learner project, add a way to save and reload the optimizer state alongside the model file.

1. Run two updates uninterrupted and save the final parameters as a reference.
2. Restart from the same seed, run one update and save the model and optimizer state. Load both and run the second update. Compare the final parameter bits against the uninterrupted run.
3. Repeat with a fresh optimizer and explain any difference. Use a fixture where the first and second updates have different gradients.
4. Attempt to restore a state tensor with the wrong shape. Require the loader to reject it before assigning state. Explain which extra records would be needed for shuffled batches or early stopping.

Exercises [10](#worked-momentum) to [12](#scratch-resume-fit) below build a smaller, tested version of this design with a momentum optimizer; do them first if you prefer to start from acceptance tests.

::: details Answer
For the course’s Adam, store both moment tensors for every parameter, both running beta powers and the optimizer settings. Preserve the powers’ bits for exact replay. Preserve the parameter order and validate each state tensor against its parameter shape. Replaying a shuffled training loop also needs the random state, the epoch and position within the shuffled batches. Schedule and early-stopping state matter if they govern the next update. Give the training format its own identifier or a compatible versioned envelope with explicit record kinds. Validate lengths and bounds before allocating state.
:::

## 6. Explain what a timing measures {#timing-boundary}

Two runs select different CPU matmul implementations and produce identical final weights. The parallel run takes longer on your small input. Give two costs that could explain the measurement and one change to the experiment that would help distinguish them.

::: details Answer
Scheduling and joining tasks take time even on cores with spare capacity. Packing or normalizing tensor views also moves data before multiplication. Keep the same model, data and seeds, compare several shapes, and measure individual products as well as the complete training loop. A controlled pool size and repeated trials help distinguish an overhead that is roughly fixed from a cost that grows with the operands.
:::

## Writing engine code {#writing-engine-code}

The next sections ask you to write code, in two progressions: static analysis of a graph's memory, then optimizer state that makes an interrupted fit resumable. Exercise 5 above asks for the second as an open design; here it becomes a sequence of concrete, tested steps. Each progression starts with a worked example, then a faded version with parts missing, then a task from scratch.

Each task gives a complete acceptance-test file under `crates/deriva-engine/tests/`. The test file loads your solution from `crates/deriva-engine/tests/exercises/` with a `#[path]` attribute; Cargo does not treat that folder as a test of its own. Paste the acceptance file, write the solution, then run the command shown. Everything here runs on the CPU, on any machine.

A test crate sees only the public API. `Graph` keeps its instruction list private, so the analysis functions take the same `&[Op]` slice you pass to `Graph::new`. `Op` and its variants are public, so you can `match` on them.

## 7. Worked example: count consumers {#worked-consumer-counts}

`execute_planned` releases a value once its last consumer has run. The first thing it needs is how many times each value is read. A node that reads the same value twice, such as `Add(2, 2)`, counts twice, because the planner decrements once per operand.

::: code-group

```rust [crates/deriva-engine/tests/exercise_consumer_counts.rs]
//! Worked example: how many operand slots read each node.

use deriva_engine::graph::Op;

/// The operands of one instruction, in order. Inputs have none.
fn operands(op: Op) -> Vec<usize> {
    match op {
        Op::Input(_) => vec![],
        Op::Relu(x) => vec![x],
        Op::Add(a, b) | Op::Mul(a, b) | Op::MatMul(a, b) => vec![a, b],
    }
}

/// `counts[i]` is the number of operand slots that name node `i`.
fn consumer_counts(nodes: &[Op]) -> Vec<usize> {
    let mut counts = vec![0; nodes.len()];
    for &op in nodes {
        for operand in operands(op) {
            counts[operand] += 1;
        }
    }
    counts
}

#[test]
fn the_exercise_1_graph() {
    // a, b, p = a * b, q = p + a, r = p + q
    let nodes = [
        Op::Input(0),
        Op::Input(1),
        Op::Mul(0, 1),
        Op::Add(2, 0),
        Op::Add(2, 3),
    ];
    assert_eq!(consumer_counts(&nodes), [2, 1, 2, 1, 0]);
}

#[test]
fn a_repeated_operand_counts_twice() {
    let nodes = [Op::Input(0), Op::Add(0, 0), Op::Relu(1)];
    assert_eq!(consumer_counts(&nodes), [2, 1, 0]);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_consumer_counts
```

Two tests pass. The result for exercise 1 matches the answer you gave there: the product and the input `a` have two consumers each, `q` one, and the result `r` none.

## 8. Faded: find each last use {#faded-last-uses}

To release a value you need the index of its last consumer, not just how many consumers it has. Write `last_uses`, which returns `Some(index)` of the last instruction that reads each node, or `None` for a node that nothing reads.

Here is `crates/deriva-engine/tests/exercises/last_uses.rs` with the loop body missing.

```rust
//! The last instruction that reads each node.

use deriva_engine::graph::Op;

/// `uses[i]` is the index of the last instruction reading node `i`.
pub fn last_uses(nodes: &[Op]) -> Vec<Option<usize>> {
    let mut uses = vec![None; nodes.len()];
    for (index, &op) in nodes.iter().enumerate() {
        // TODO: for every operand of `op`, record `index` as its latest use.
        // Instructions are visited in order, so a later one overwrites.
        todo!("operands of node {index}: {op:?}, so far {uses:?}")
    }
    uses
}
```

::: code-group

```rust [crates/deriva-engine/tests/exercise_last_uses.rs]
//! Acceptance tests for last-use analysis.

#[path = "exercises/last_uses.rs"]
mod last_uses;

use deriva_engine::graph::Op;
use last_uses::last_uses;

#[test]
fn the_exercise_1_graph() {
    let nodes = [
        Op::Input(0),
        Op::Input(1),
        Op::Mul(0, 1),
        Op::Add(2, 0),
        Op::Add(2, 3),
    ];
    assert_eq!(
        last_uses(&nodes),
        [Some(3), Some(2), Some(4), Some(4), None]
    );
}

#[test]
fn chains_dead_nodes_and_repeated_operands() {
    let chain = [Op::Input(0), Op::Relu(0), Op::Relu(1), Op::Relu(2)];
    assert_eq!(last_uses(&chain), [Some(1), Some(2), Some(3), None]);

    let dead = [Op::Input(0), Op::Relu(0), Op::Relu(0), Op::Mul(0, 0)];
    assert_eq!(last_uses(&dead), [Some(3), None, None, None]);
}

#[test]
fn matrix_products_read_both_operands() {
    let nodes = [Op::Input(0), Op::Input(1), Op::MatMul(1, 0), Op::Relu(1)];
    assert_eq!(last_uses(&nodes), [Some(2), Some(3), None, None]);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_last_uses
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-engine/tests/exercises/last_uses.rs]
//! The last instruction that reads each node.

use deriva_engine::graph::Op;

/// `uses[i]` is the index of the last instruction reading node `i`.
pub fn last_uses(nodes: &[Op]) -> Vec<Option<usize>> {
    let mut uses = vec![None; nodes.len()];
    for (index, &op) in nodes.iter().enumerate() {
        let operands = match op {
            Op::Input(_) => [None, None],
            Op::Relu(x) => [Some(x), None],
            Op::Add(a, b) | Op::Mul(a, b) | Op::MatMul(a, b) => [Some(a), Some(b)],
        };
        for operand in operands.into_iter().flatten() {
            uses[operand] = Some(index);
        }
    }
    uses
}
```

:::

A fixed-size array of two `Option`s, flattened, avoids allocating a `Vec` per instruction; the crate's private `Op::operands` uses the same trick. Note what the function does not know: which node is the output. The planner treats the output separately, which is what the next task has to reproduce.

::::

## 9. From scratch: predict the peak {#scratch-predict-peak}

`execute_planned` reports `peak_live_values`, the largest number of results held at once. Write `predicted_peak(nodes: &[Op], output: usize) -> usize` in `crates/deriva-engine/tests/exercises/peak.rs` that computes it without running anything. Reproduce the planner's accounting exactly, as written in `memory.rs`:

- the output gets one extra lease, so it is never released before the caller receives it;
- after each instruction, the new result is counted, the peak is updated, then each operand slot decrements its node's remaining count and releases the node at zero;
- a result that nothing reads (and is not the output) is released right after it is counted.

Your `last_uses` is not required, but you may reuse it: the acceptance file loads it too. The tests compare your prediction with the real `execute_planned` on several graphs, including repeated operands, dead nodes and an output that is still read later.

::: code-group

```rust [crates/deriva-engine/tests/exercise_predicted_peak.rs]
//! Acceptance tests: a static peak prediction against `execute_planned`.

#[path = "exercises/last_uses.rs"]
mod last_uses;
#[path = "exercises/peak.rs"]
mod peak;

use deriva_engine::CpuBackend;
use deriva_engine::graph::{Graph, Op};
use deriva_tensor::Tensor;
use peak::predicted_peak;

/// Runs the planner and checks the prediction against its measurement.
fn check(nodes: Vec<Op>, output: usize, inputs: &[Tensor], expected: usize) {
    let predicted = predicted_peak(&nodes, output);
    let graph = Graph::new(nodes, output).unwrap();
    let (_, stats) = graph
        .execute_planned(&mut CpuBackend::Reference, inputs)
        .unwrap();
    assert_eq!(stats.peak_live_values, expected, "the planner changed");
    assert_eq!(predicted, expected);
}

fn vector() -> Tensor {
    Tensor::vector(&[-1.0, 2.0])
}

#[test]
fn a_chain_holds_two_values() {
    let nodes = vec![Op::Input(0), Op::Relu(0), Op::Relu(1), Op::Relu(2)];
    check(nodes, 3, &[vector()], 2);
}

#[test]
fn the_exercise_1_graph() {
    let nodes = vec![
        Op::Input(0),
        Op::Input(1),
        Op::Mul(0, 1),
        Op::Add(2, 0),
        Op::Add(2, 3),
    ];
    check(nodes, 4, &[vector(), vector()], 3);
}

#[test]
fn an_early_output_stays_live() {
    let nodes = vec![
        Op::Input(0),
        Op::Input(1),
        Op::Mul(0, 1),
        Op::Add(2, 2),
        Op::Relu(3),
        Op::Relu(4),
    ];
    check(nodes, 0, &[vector(), vector()], 3);
}

#[test]
fn an_output_read_by_the_next_node_stays_until_the_end() {
    // Without its extra lease, node 1 would be released once node 2 reads it.
    let nodes = vec![
        Op::Input(0),
        Op::Relu(0),
        Op::Relu(1),
        Op::Relu(2),
        Op::Relu(3),
    ];
    check(nodes, 1, &[vector()], 3);
}

#[test]
fn dead_results_are_counted_then_released() {
    let nodes = vec![Op::Input(0), Op::Relu(0), Op::Relu(0), Op::Relu(0)];
    check(nodes, 0, &[vector()], 2);
}

#[test]
fn a_wide_fan_in() {
    let square = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
    let nodes = vec![
        Op::Input(0),
        Op::Relu(0),
        Op::Relu(0),
        Op::Relu(0),
        Op::MatMul(1, 2),
        Op::Add(4, 3),
    ];
    check(nodes, 5, &[square], 4);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_predicted_peak
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-engine/tests/exercises/peak.rs]
//! A static prediction of `execute_planned`'s peak live values.

use deriva_engine::graph::Op;

use crate::last_uses::last_uses;

/// The planner's `peak_live_values` for this graph and output.
pub fn predicted_peak(nodes: &[Op], output: usize) -> usize {
    let mut remaining = vec![0usize; nodes.len()];
    for &op in nodes {
        for operand in operands(op) {
            remaining[operand] += 1;
        }
    }
    remaining[output] += 1;
    // Only nodes that something reads, or the output, survive their own step.
    debug_assert!(
        last_uses(nodes)
            .iter()
            .enumerate()
            .all(|(i, last)| last.is_some() || remaining[i] <= 1)
    );

    let (mut live, mut peak) = (0, 0);
    for (index, &op) in nodes.iter().enumerate() {
        live += 1;
        peak = peak.max(live);
        for operand in operands(op) {
            remaining[operand] -= 1;
            if remaining[operand] == 0 {
                live -= 1;
            }
        }
        if remaining[index] == 0 {
            live -= 1;
        }
    }
    peak
}

fn operands(op: Op) -> impl Iterator<Item = usize> {
    match op {
        Op::Input(_) => [None, None],
        Op::Relu(x) => [Some(x), None],
        Op::Add(a, b) | Op::Mul(a, b) | Op::MatMul(a, b) => [Some(a), Some(b)],
    }
    .into_iter()
    .flatten()
}
```

:::

The prediction is a copy of the planner's counting with the tensors removed, which is the point: the peak depends only on the graph's structure and the output, never on values or shapes. Order matters in two places. The peak is taken after counting the new result and before releasing its operands, because an operation's inputs and output exist at the same time. And a repeated operand, as in `Add(2, 2)`, must decrement twice, or node 2 would never reach zero and the prediction would be too high from then on.

In the wide fan-in, the peak of four comes when node 3 is computed: the input and its three rectified copies all exist at once, and only then does the input's last read release it. For exercise 1 the peak is three, not five: the product releases input `b`, and `q` releases input `a`. The `debug_assert!` uses `last_uses` only as a consistency check; you could remove it and the `mod last_uses` line together.

::::

## 10. Worked example: a momentum optimizer {#worked-momentum}

`deriva-nn`'s `Sgd` keeps its velocity private, so a test crate cannot save or restore it. This file writes a small momentum optimizer that implements the public `Optimizer` trait. For each parameter $p$ with gradient $g$ and velocity $v$ (starting at 0): $v \leftarrow \beta v + g$, then $p \leftarrow p - \eta v$, where $\beta$ is the momentum and $\eta$ the learning rate ([optimizers](/course/part-4/theory/06-optimizers)).

::: code-group

```rust [crates/deriva-engine/tests/exercise_momentum.rs]
//! Worked example: a momentum optimizer with inspectable velocity.

use deriva_nn::{NnError, Optimizer};
use deriva_tensor::{Tensor, Var};

struct Momentum {
    parameters: Vec<Var>,
    velocity: Vec<Tensor>,
    learning_rate: f64,
    momentum: f64,
}

impl Momentum {
    fn new(parameters: Vec<Var>, learning_rate: f64, momentum: f64) -> Result<Self, NnError> {
        let velocity = parameters
            .iter()
            .map(|p| Tensor::zeros(&p.shape()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            parameters,
            velocity,
            learning_rate,
            momentum,
        })
    }
}

impl Optimizer for Momentum {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        // Check every gradient first, so a missing one updates nothing.
        let grads = self
            .parameters
            .iter()
            .enumerate()
            .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
            .collect::<Result<Vec<_>, _>>()?;
        for ((p, g), v) in self.parameters.iter().zip(grads).zip(&mut self.velocity) {
            *v = v.mul_scalar(self.momentum).try_add(&g)?;
            p.set_value(p.value().try_sub(&v.mul_scalar(self.learning_rate))?)?;
        }
        Ok(())
    }
}

/// One update on the loss `sum(p * p)`, whose gradient is `2p`.
fn square_step(optimizer: &mut Momentum) {
    let p = &optimizer.parameters()[0];
    p.try_mul(p).unwrap().sum().backward().unwrap();
    optimizer.step().unwrap();
    optimizer.zero_grad();
}

#[test]
fn two_steps_by_hand() {
    let p = Var::new(Tensor::vector(&[1.0]));
    let mut optimizer = Momentum::new(vec![p.clone()], 0.25, 0.5).unwrap();
    // g = 2, v = 2, p = 1 - 0.25 * 2 = 0.5
    square_step(&mut optimizer);
    assert_eq!(p.value().to_vec(), [0.5]);
    // g = 1, v = 0.5 * 2 + 1 = 2, p = 0.5 - 0.25 * 2 = 0
    square_step(&mut optimizer);
    assert_eq!(p.value().to_vec(), [0.0]);
    assert_eq!(optimizer.velocity[0].to_vec(), [2.0]);
}

#[test]
fn a_missing_gradient_updates_nothing() {
    let p = Var::new(Tensor::vector(&[1.0]));
    let mut optimizer = Momentum::new(vec![p.clone()], 0.25, 0.5).unwrap();
    assert_eq!(
        optimizer.step(),
        Err(NnError::MissingGradient { parameter: 0 })
    );
    assert_eq!(p.value().to_vec(), [1.0]);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_momentum
```

Two tests pass. The second step shows why the velocity is state: the gradient halved from 2 to 1, but the step size stayed the same, because half of the previous velocity carried over. A restarted optimizer with zero velocity would move $p$ by only $0.25$ on that step. That difference is what the next two tasks make visible.

## 11. Faded: export and restore the state {#faded-momentum-state}

Add two methods to the optimizer: `state`, which returns a copy of the velocity, and `restore`, which replaces it. `restore` must validate everything before it assigns anything: the number of tensors, then each tensor's shape against its parameter's shape. A half-applied restore would leave an optimizer that matches neither the old state nor the new one.

Here is `crates/deriva-engine/tests/exercises/momentum_state.rs` with `restore` unfinished. The rest is the worked example, unchanged except that items are `pub` so other modules can use them.

```rust
//! A momentum optimizer whose velocity can be saved and restored.

use deriva_nn::{NnError, Optimizer};
use deriva_tensor::{Tensor, Var};

/// Momentum SGD: `v = momentum * v + g`, then `p = p - learning_rate * v`.
pub struct Momentum {
    parameters: Vec<Var>,
    velocity: Vec<Tensor>,
    learning_rate: f64,
    momentum: f64,
}

impl Momentum {
    /// An optimizer with zero velocity for these parameters.
    ///
    /// # Errors
    ///
    /// If a parameter's shape is too large to allocate.
    pub fn new(parameters: Vec<Var>, learning_rate: f64, momentum: f64) -> Result<Self, NnError> {
        let velocity = parameters
            .iter()
            .map(|p| Tensor::zeros(&p.shape()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            parameters,
            velocity,
            learning_rate,
            momentum,
        })
    }

    /// A copy of the velocity, one tensor per parameter, in parameter order.
    pub fn state(&self) -> Vec<Tensor> {
        self.velocity.clone()
    }

    /// Replaces the velocity after checking the count and every shape.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] with op `"momentum state count"` or
    /// `"momentum state"`; the velocity is then unchanged.
    pub fn restore(&mut self, state: Vec<Tensor>) -> Result<(), NnError> {
        // TODO: compare `state.len()` with the number of parameters, then each
        // state shape with its parameter's shape. Only then assign.
        todo!("restore {} tensors", state.len())
    }
}

impl Optimizer for Momentum {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let grads = self
            .parameters
            .iter()
            .enumerate()
            .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
            .collect::<Result<Vec<_>, _>>()?;
        for ((p, g), v) in self.parameters.iter().zip(grads).zip(&mut self.velocity) {
            *v = v.mul_scalar(self.momentum).try_add(&g)?;
            p.set_value(p.value().try_sub(&v.mul_scalar(self.learning_rate))?)?;
        }
        Ok(())
    }
}
```

::: code-group

```rust [crates/deriva-engine/tests/exercise_momentum_state.rs]
//! Acceptance tests for saving and restoring momentum state.

#[path = "exercises/momentum_state.rs"]
mod momentum_state;

use deriva_nn::{NnError, Optimizer};
use deriva_tensor::{Tensor, Var};
use momentum_state::Momentum;

fn square_step(optimizer: &mut Momentum) {
    for p in optimizer.parameters() {
        p.try_mul(p).unwrap().sum().backward().unwrap();
    }
    optimizer.step().unwrap();
    optimizer.zero_grad();
}

fn setup() -> (Var, Var, Momentum) {
    let w = Var::new(Tensor::from_vec(vec![1.0, -2.0], &[1, 2]).unwrap());
    let b = Var::new(Tensor::vector(&[3.0]));
    let optimizer = Momentum::new(vec![w.clone(), b.clone()], 0.25, 0.5).unwrap();
    (w, b, optimizer)
}

#[test]
fn a_restored_state_continues_exactly() {
    let (w, b, mut uninterrupted) = setup();
    square_step(&mut uninterrupted);
    let saved = uninterrupted.state();
    square_step(&mut uninterrupted);
    let expected = w.value();
    let expected_bias = b.value();

    let (w2, b2, mut resumed) = setup();
    square_step(&mut resumed);
    let parameters_after_one = (w2.value(), b2.value());
    let (w3, b3, mut fresh) = setup();
    w3.set_value(parameters_after_one.0).unwrap();
    b3.set_value(parameters_after_one.1).unwrap();
    fresh.restore(saved).unwrap();
    square_step(&mut fresh);
    assert_eq!(w3.value(), expected);
    // Every velocity tensor is restored, not only the first.
    assert_eq!(b3.value(), expected_bias);
}

#[test]
fn without_the_state_the_second_step_differs() {
    let (w, _, mut uninterrupted) = setup();
    square_step(&mut uninterrupted);
    let after_one = w.value();
    square_step(&mut uninterrupted);

    let (w2, _, mut fresh) = setup();
    w2.set_value(after_one).unwrap();
    square_step(&mut fresh);
    assert_ne!(w2.value(), w.value());
}

#[test]
fn a_wrong_count_or_shape_changes_nothing() {
    let (_, _, mut optimizer) = setup();
    square_step(&mut optimizer);
    let before = optimizer.state();

    let short = vec![Tensor::zeros(&[1, 2]).unwrap()];
    assert!(matches!(
        optimizer.restore(short),
        Err(NnError::Shape {
            op: "momentum state count",
            ..
        })
    ));
    // The first tensor fits; the second has the wrong shape.
    let wrong = vec![
        Tensor::zeros(&[1, 2]).unwrap(),
        Tensor::zeros(&[2]).unwrap(),
    ];
    assert!(matches!(
        optimizer.restore(wrong),
        Err(NnError::Shape {
            op: "momentum state",
            ..
        })
    ));
    assert_eq!(optimizer.state(), before);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_momentum_state
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-engine/tests/exercises/momentum_state.rs]
//! A momentum optimizer whose velocity can be saved and restored.

use deriva_nn::{NnError, Optimizer};
use deriva_tensor::{Tensor, Var};

/// Momentum SGD: `v = momentum * v + g`, then `p = p - learning_rate * v`.
pub struct Momentum {
    parameters: Vec<Var>,
    velocity: Vec<Tensor>,
    learning_rate: f64,
    momentum: f64,
}

impl Momentum {
    /// An optimizer with zero velocity for these parameters.
    ///
    /// # Errors
    ///
    /// If a parameter's shape is too large to allocate.
    pub fn new(parameters: Vec<Var>, learning_rate: f64, momentum: f64) -> Result<Self, NnError> {
        let velocity = parameters
            .iter()
            .map(|p| Tensor::zeros(&p.shape()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            parameters,
            velocity,
            learning_rate,
            momentum,
        })
    }

    /// A copy of the velocity, one tensor per parameter, in parameter order.
    pub fn state(&self) -> Vec<Tensor> {
        self.velocity.clone()
    }

    /// Replaces the velocity after checking the count and every shape.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] with op `"momentum state count"` or
    /// `"momentum state"`; the velocity is then unchanged.
    pub fn restore(&mut self, state: Vec<Tensor>) -> Result<(), NnError> {
        if state.len() != self.parameters.len() {
            return Err(NnError::Shape {
                op: "momentum state count",
                expected: vec![self.parameters.len()],
                actual: vec![state.len()],
            });
        }
        for (p, v) in self.parameters.iter().zip(&state) {
            if p.shape() != v.shape() {
                return Err(NnError::Shape {
                    op: "momentum state",
                    expected: p.shape(),
                    actual: v.shape().to_vec(),
                });
            }
        }
        self.velocity = state;
        Ok(())
    }
}

impl Optimizer for Momentum {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let grads = self
            .parameters
            .iter()
            .enumerate()
            .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
            .collect::<Result<Vec<_>, _>>()?;
        for ((p, g), v) in self.parameters.iter().zip(grads).zip(&mut self.velocity) {
            *v = v.mul_scalar(self.momentum).try_add(&g)?;
            p.set_value(p.value().try_sub(&v.mul_scalar(self.learning_rate))?)?;
        }
        Ok(())
    }
}
```

:::

Validation happens in a loop that only reads, and the assignment is a single move at the end, so there is no point at which some tensors are new and others old. `restore` takes the `Vec` by value: the caller hands over the tensors, and the optimizer stores them without copying. The shape test with a correct first tensor is what catches an implementation that assigns as it validates.

::::

## 12. From scratch: resume a fit exactly {#scratch-resume-fit}

A training checkpoint needs both halves: the parameter values and the optimizer state. Write `crates/deriva-engine/tests/exercises/checkpoint.rs` with:

- `pub struct TrainingCheckpoint` holding copies of the parameter values and the velocity, in parameter order;
- `TrainingCheckpoint::capture(model: &dyn Layer, optimizer: &Momentum) -> TrainingCheckpoint`;
- `resume(&self, model: &dyn Layer, optimizer: &mut Momentum) -> Result<(), NnError>`, which writes the values into the model's parameters and the velocity into the optimizer. It must check every parameter shape (op `"checkpoint parameter"`, plus a count check with op `"checkpoint parameter count"`) and leave both objects unchanged on any error. Use `Var::set_value` for the parameters.

Use the `Momentum` from the previous task with `use crate::momentum_state::Momentum;`. The acceptance file trains a `deriva_nn::Linear` layer on a fixed batch with mean squared error, three updates in a row, and requires the interrupted run to give the same bits.

::: code-group

```rust [crates/deriva-engine/tests/exercise_resume_fit.rs]
//! Acceptance tests: an interrupted fit resumes to the same bits.

#[path = "exercises/checkpoint.rs"]
mod checkpoint;
#[path = "exercises/momentum_state.rs"]
mod momentum_state;

use checkpoint::TrainingCheckpoint;
use deriva_nn::{
    Activation, Init, Layer, Linear, NnError, Optimizer, Random, Sequential, mean_squared_error,
};
use deriva_tensor::{Tensor, Var};
use momentum_state::Momentum;

/// A model and optimizer that start from the given weights.
fn start(weights: [f64; 2], bias: f64) -> (Linear, Momentum) {
    let model = Linear::from_tensors(
        Tensor::from_vec(weights.to_vec(), &[2, 1]).unwrap(),
        Tensor::vector(&[bias]),
    )
    .unwrap();
    let optimizer = Momentum::new(model.parameters(), 0.05, 0.9).unwrap();
    (model, optimizer)
}

/// One full-batch update on a fixed regression problem.
fn train_step(model: &Linear, optimizer: &mut Momentum) {
    let x = Tensor::from_vec(vec![1.0, 2.0, -1.0, 0.5, 3.0, -2.0], &[3, 2]).unwrap();
    let y = Tensor::from_vec(vec![1.0, -0.5, 2.0], &[3, 1]).unwrap();
    let loss = mean_squared_error(&model.forward(&Var::constant(x)).unwrap(), &y).unwrap();
    loss.backward().unwrap();
    optimizer.step().unwrap();
    optimizer.zero_grad();
}

fn bits(model: &Linear) -> Vec<u64> {
    model
        .parameters()
        .iter()
        .flat_map(|p| p.value().to_vec())
        .map(f64::to_bits)
        .collect()
}

#[test]
fn an_interrupted_fit_matches_the_uninterrupted_one() {
    let (model, mut optimizer) = start([0.3, -0.2], 0.1);
    for _ in 0..3 {
        train_step(&model, &mut optimizer);
    }
    let expected = bits(&model);

    let (first, mut first_optimizer) = start([0.3, -0.2], 0.1);
    train_step(&first, &mut first_optimizer);
    let saved = TrainingCheckpoint::capture(&first, &first_optimizer);
    drop((first, first_optimizer));

    // A different starting point proves that resume overwrites everything.
    let (model, mut optimizer) = start([5.0, 5.0], -5.0);
    saved.resume(&model, &mut optimizer).unwrap();
    train_step(&model, &mut optimizer);
    train_step(&model, &mut optimizer);
    assert_eq!(bits(&model), expected);
}

#[test]
fn parameters_without_velocity_do_not_resume_exactly() {
    let (model, mut optimizer) = start([0.3, -0.2], 0.1);
    for _ in 0..3 {
        train_step(&model, &mut optimizer);
    }

    let (first, mut first_optimizer) = start([0.3, -0.2], 0.1);
    train_step(&first, &mut first_optimizer);
    let mut fresh = Momentum::new(first.parameters(), 0.05, 0.9).unwrap();
    train_step(&first, &mut fresh);
    train_step(&first, &mut fresh);
    assert_ne!(bits(&first), bits(&model));
}

#[test]
fn a_checkpoint_for_another_shape_changes_nothing() {
    let wide =
        Linear::from_tensors(Tensor::zeros(&[3, 1]).unwrap(), Tensor::vector(&[0.0])).unwrap();
    let wide_optimizer = Momentum::new(wide.parameters(), 0.05, 0.9).unwrap();
    let saved = TrainingCheckpoint::capture(&wide, &wide_optimizer);

    let (model, mut optimizer) = start([0.3, -0.2], 0.1);
    train_step(&model, &mut optimizer);
    let (before, velocity) = (bits(&model), optimizer.state());
    assert!(matches!(
        saved.resume(&model, &mut optimizer),
        Err(NnError::Shape {
            op: "checkpoint parameter",
            ..
        })
    ));
    assert_eq!(bits(&model), before);
    assert_eq!(optimizer.state(), velocity);
}

#[test]
fn a_checkpoint_with_another_parameter_count_changes_nothing() {
    let deep = Sequential::mlp(
        &[2, 3, 1],
        Activation::Tanh,
        Init::Xavier,
        &mut Random::new(1),
    )
    .unwrap();
    let deep_optimizer = Momentum::new(deep.parameters(), 0.05, 0.9).unwrap();
    let saved = TrainingCheckpoint::capture(&deep, &deep_optimizer);

    let (model, mut optimizer) = start([0.3, -0.2], 0.1);
    train_step(&model, &mut optimizer);
    let (before, velocity) = (bits(&model), optimizer.state());
    assert!(matches!(
        saved.resume(&model, &mut optimizer),
        Err(NnError::Shape {
            op: "checkpoint parameter count",
            ..
        })
    ));
    assert_eq!(bits(&model), before);
    assert_eq!(optimizer.state(), velocity);
}

/// Two parameters with chosen shapes: the first matches a 2-input model's
/// weight, the second does not match its bias.
struct Pair(Var, Var);

impl Layer for Pair {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        Ok(input.clone())
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.0.clone(), self.1.clone()]
    }

    fn describe(&self) -> String {
        "pair".to_string()
    }
}

#[test]
fn a_later_shape_mismatch_writes_nothing_before_it() {
    let (model, optimizer) = start([0.3, -0.2], 0.1);
    let saved = TrainingCheckpoint::capture(&model, &optimizer);
    let pair = Pair(
        Var::new(Tensor::zeros(&[2, 1]).unwrap()),
        Var::new(Tensor::zeros(&[3]).unwrap()),
    );
    let mut pair_optimizer = Momentum::new(pair.parameters(), 0.05, 0.9).unwrap();
    assert!(matches!(
        saved.resume(&pair, &mut pair_optimizer),
        Err(NnError::Shape {
            op: "checkpoint parameter",
            ..
        })
    ));
    // The first parameter matched, but nothing may be written before every check passes.
    assert_eq!(pair.0.value().to_vec(), [0.0, 0.0]);
}
```

:::

```bash
cargo test -p deriva-engine --test exercise_resume_fit
```

:::: details Reference solution

::: code-group

```rust [crates/deriva-engine/tests/exercises/checkpoint.rs]
//! Everything needed to continue a momentum fit: values and velocity.

use deriva_nn::{Layer, NnError};
use deriva_tensor::Tensor;

use crate::momentum_state::Momentum;

/// Copies of a model's parameter values and its optimizer's velocity.
pub struct TrainingCheckpoint {
    parameters: Vec<Tensor>,
    velocity: Vec<Tensor>,
}

impl TrainingCheckpoint {
    /// Copies the current state, in parameter order.
    pub fn capture(model: &dyn Layer, optimizer: &Momentum) -> Self {
        Self {
            parameters: model.parameters().iter().map(|p| p.value()).collect(),
            velocity: optimizer.state(),
        }
    }

    /// Writes the saved state back after checking every shape.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for a different number or shape of parameters, or
    /// of velocity tensors; nothing is changed then.
    pub fn resume(&self, model: &dyn Layer, optimizer: &mut Momentum) -> Result<(), NnError> {
        let parameters = model.parameters();
        if parameters.len() != self.parameters.len() {
            return Err(NnError::Shape {
                op: "checkpoint parameter count",
                expected: vec![parameters.len()],
                actual: vec![self.parameters.len()],
            });
        }
        for (p, saved) in parameters.iter().zip(&self.parameters) {
            if p.shape() != saved.shape() {
                return Err(NnError::Shape {
                    op: "checkpoint parameter",
                    expected: p.shape(),
                    actual: saved.shape().to_vec(),
                });
            }
        }
        // Restore validates the velocity against the same shapes and changes
        // nothing on error; only then are the parameters written.
        optimizer.restore(self.velocity.clone())?;
        for (p, saved) in parameters.iter().zip(&self.parameters) {
            p.set_value(saved.clone())?;
        }
        Ok(())
    }
}
```

:::

The ordering inside `resume` is the design. Shapes are checked first, then the optimizer, whose `restore` is all-or-nothing, then the parameters. After the shape checks, `set_value` cannot fail for a shape reason, so the model is never half-written. `Tensor::clone` is cheap here: tensors share their storage, so the checkpoint keeps its own values without copying elements.

The second test shows the cost of saving only the model: the parameters after the run without velocity differ from the uninterrupted ones. This is exactly what exercise 5 asked you to predict for Adam, which has two moment tensors per parameter and two running powers instead of one velocity. Shuffled batches or early stopping would add the random state and the schedule position to the checkpoint.

::::

## 13. Break it: drop the output lease {#break-output-lease}

In a scratch copy of the Part VII project, delete this line from `execute_planned` in `crates/deriva-engine/src/memory.rs`:

```rust
remaining[self.output] += 1; // one additional lease until finish
```

Predict what happens for an output that nothing reads, and for an output that a later node reads. Then run `cargo test -p deriva-engine --no-fail-fast` and restore the line.

::: details Observed result

Every planned execution now releases its output: an unread output immediately after it is computed, a read output after its last consumer. The final `take` then finds an empty slot and panics with `the selected output has a lease`.

On the reference run, all four non-ignored tests in `tests/memory.rs` failed with that panic: `chain_drops_previous_values_only_after_consumer_finishes`, `repeated_operands_and_old_output_are_kept`, `unused_results_are_dropped_and_unused_errors_are_kept` and `actual_handle_drops_match_slot_bookkeeping`. The fifth, `metal_last_use_preserves_public_gpu_result`, is ignored without `--ignored`. Every other test binary in the crate passed (with your `tests/exercise_*` files moved aside; your peak predictor's acceptance tests also call `execute_planned` and would fail with the same panic), because only `execute_planned` uses the lease. The bug is a panic rather than a wrong number because the slot is an `Option` and the code says what it expects with `expect`; a planner that indexed into a plain `Vec` of reused buffers could instead return a value that had already been overwritten.

:::

## 14. Review from earlier parts {#review-earlier-parts}

Answer from memory first. Each question joins an earlier part to the engine.

1. **Part II and Part VII.** Part II computed a topological order before backward. `Graph::new` instead requires every operand to be an earlier index. What does that rule guarantee, and which work does it save at execution time?
2. **Part III and Part VII.** `CpuBackend::add` refuses shapes `[2, 3]` and `[3]` even though the tensor beneath it would broadcast them. Give one reason for this stricter contract in an engine that also has a Metal backend.
3. **Part IV and Part VII.** A training checkpoint saves the parameters and the momentum velocity. Which piece of Part IV's data pipeline must also be saved to resume a fit that shuffles its batches?
4. **Part V and Part VII.** `fit_with_backend` can choose `ParallelRows` or `Reference` for every matrix product. Why can the two runs end with identical weights, and which Part V property would have to fail for them to differ?

::: details Answers

1. The instruction list is already a topological order, so execution is one forward pass with no sorting, no visited set and no cycle check. It also makes cycles impossible to express.
2. The two backends must accept the same programs. The Metal kernels require equal shapes, so a CPU-only broadcast would let a graph pass on the CPU and fail on the device. Broadcasting can also hide a modelling error, as Part IV's MSE shape check showed.
3. The state of the random number generator that shuffles the examples, together with the epoch and the position within it. Without them the resumed run sees the batches in a different order, so its gradients differ even with exact parameters and velocity.
4. Each output cell of the Part V kernels is computed with the same arithmetic order as the reference, so the products agree bit for bit on the tested build, and identical products give identical gradients and updates. They would differ if a kernel changed the summation order of a cell, for example by splitting the inner dimension across threads.

:::

## Completion criteria

- [ ] I can compute the last use of each tensor in a short graph.
- [ ] I can explain why the chosen CPU kernel has to cover both gradient products.
- [ ] I can reason about non-finite inputs at the CPU and Metal boundaries.
- [ ] I can distinguish a model file from the state required to resume a fit.
- [ ] Pass the acceptance tests of exercises 8, 9, 11 and 12 with your own code before opening the references.

## Next {#next}

Continue to [Systems Experiments](/course/part-7/practice/experiments).

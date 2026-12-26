---
track: practice
lesson: Part VII · Checkpoint
status: available
prerequisites:
  - text: Graph Execution
    link: /course/part-7/implementation/02-graph-execution
  - text: Model Serialization
    link: /course/part-7/implementation/05-model-serialization
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
companions:
  - text: Systems Exercises
    link: /course/part-7/practice/exercises
---

# Part VII Checkpoint

<LessonMeta />

## 1. Explain without the lessons {#explain-without-lessons}

- How does an ordered forward plan differ from the eager training graph?
- When is it safe to combine an element-wise multiply and add? When can the intermediate be released?
- Why does the training path keep its CPU matmul choice with the saved operands?
- What changes when a loaded model starts training with a fresh Adam optimizer?

::: details Check your explanation
The forward plan schedules explicit value dependencies without constructing gradient history. A product used once can be combined with its add when the numerical order and input rules are preserved. Last-use accounting can release a value after its final consumer. The training node saves the matmul choice with the forward operands so it can invoke that same function during differentiation even after the scope ends. A loaded model supplies weights. A fresh Adam optimizer begins with zero moments and beta powers reset to one.
:::

## 2. Verify dispatch independently {#verify-dispatch}

For `A @ B` with shapes `[2, 3]` and `[3, 4]`, apply a non-uniform output seed with shape `[2, 4]`. Use a scoped hook to count the three distinct operand-shape pairs. Construct the result under your hook and run backward after it has gone out of scope. Run one more matmul with the default choice and confirm the counter stays the same.

Before running the reference, calculate the two expected gradients. Each uses the same seed but a different saved operand. See [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation).

Write it as the example `crates/deriva-engine/examples/systems_checkpoint.rs`. Besides `main`, the example must provide the hook and its counter with these signatures, so that the acceptance tests can drive them:

```rust
pub(crate) fn trace(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError>
pub(crate) fn counts() -> [usize; 3] // forward, input gradient, weight gradient
```

The **acceptance test file** below includes your example as a module, builds its own product under your hook, and checks the counts after the forward pass, after backward outside the scope, and after a default matmul. It compares the gradients with the default kernel's rather than with fixed numbers, so your hand calculation stays yours. Save it and run:

::: code-group

```rust [crates/deriva-engine/tests/checkpoint_dispatch.rs]
//! Acceptance tests for the Part VII checkpoint: verifying dispatch.
//!
//! They include your `examples/systems_checkpoint.rs` as a module, so it must
//! define `pub(crate) fn trace(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError>`
//! (the counting hook) and `pub(crate) fn counts() -> [usize; 3]` (calls so far
//! on this thread: forward `[2, 3] @ [3, 4]`, input gradient, weight gradient).
//! Gradients are compared with the default kernel's, never with fixed numbers.

#[allow(dead_code)] // the example's `main` is not called here
#[path = "../examples/systems_checkpoint.rs"]
mod systems_checkpoint;

use deriva_tensor::{Tensor, TensorError, Var};
use systems_checkpoint::{counts, trace};

/// Calls counted since `before`, slot by slot.
fn since(before: [usize; 3]) -> [usize; 3] {
    let now = counts();
    [now[0] - before[0], now[1] - before[1], now[2] - before[2]]
}

/// Fresh `[2, 3]` and `[3, 4]` leaves and a `[2, 4]` seed.
fn fixture() -> Result<(Var, Var, Var), TensorError> {
    let input = Var::new(Tensor::from_vec(
        vec![2.0, -1.0, 0.5, 3.0, 1.0, -2.0],
        &[2, 3],
    )?);
    let weights = Var::new(Tensor::from_vec(
        (0..12).map(|i| f64::from(i % 5) - 1.5).collect(),
        &[3, 4],
    )?);
    let seed = Var::constant(Tensor::from_vec(
        vec![0.5, 2.0, -1.0, 1.0, 3.0, -0.5, 0.0, 1.5],
        &[2, 4],
    )?);
    Ok((input, weights, seed))
}

/// The gradients of `sum(seed * (input @ weights))` with the default kernel.
fn default_gradients() -> Result<(Vec<f64>, Vec<f64>), TensorError> {
    let (input, weights, seed) = fixture()?;
    input.matmul(&weights)?.try_mul(&seed)?.sum().backward()?;
    Ok((
        input.grad().unwrap().to_vec(),
        weights.grad().unwrap().to_vec(),
    ))
}

#[test]
fn the_hook_counts_the_forward_product_and_returns_the_same_values() -> Result<(), TensorError> {
    let (input, weights, _) = fixture()?;
    let before = counts();
    let hooked = Var::with_matmul_kernel(trace, || input.matmul(&weights))?;
    assert_eq!(since(before), [1, 0, 0]);
    assert_eq!(hooked.value(), input.value().matmul(&weights.value())?);
    Ok(())
}

#[test]
fn backward_after_the_scope_still_uses_the_hook() -> Result<(), TensorError> {
    let (input, weights, seed) = fixture()?;
    let before = counts();
    let prediction = Var::with_matmul_kernel(trace, || input.matmul(&weights))?;
    prediction.try_mul(&seed)?.sum().backward()?;
    assert_eq!(since(before), [1, 1, 1]);
    let (input_gradient, weight_gradient) = default_gradients()?;
    assert_eq!(input.grad().unwrap().to_vec(), input_gradient);
    assert_eq!(weights.grad().unwrap().to_vec(), weight_gradient);
    Ok(())
}

#[test]
fn the_default_choice_does_not_call_the_hook() -> Result<(), TensorError> {
    let before = counts();
    default_gradients()?;
    assert_eq!(since(before), [0, 0, 0]);
    Ok(())
}
```

:::

```bash
cargo test -p deriva-engine --test checkpoint_dispatch
```

:::: details Reference solution

| Primitive | Why this file uses it |
| --- | --- |
| `thread_local!` and `Cell<[usize; 3]>` | A function pointer cannot capture local counters. The three copyable counts track calls made on the current training thread without locks. · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| Shape-pattern `match` | Distinguish the forward product from the input and weight gradient products. The asymmetric fixture makes each pair unique. |
| `CpuBackend::PartV(Method::ParallelRows).kernel()` | Count the call and delegate the multiplication to Part V. The hook observes scheduling without changing arithmetic. |
| `Var::with_matmul_kernel`, `Var::constant` and `sum` | Scope the customization around graph construction. A fixed seed and a scalar objective supply the desired output gradient. |
| `assert_eq!` and `grad().unwrap()` | Check integer-valued fixtures against hand arithmetic and require both tracked leaves to have gradients. |

A single square matrix size would leave the three call shapes indistinguishable. Running backward inside the selection scope could hide a rule that reads the current kernel instead of retaining the original one. A global counter would mingle calls when other tests run concurrently.

::: code-group

```rust [crates/deriva-engine/examples/systems_checkpoint.rs]
//! Verify the products used by a CPU-dispatched matmul.

use std::cell::Cell;

use deriva_cpu::matmul::Method;
use deriva_engine::CpuBackend;
use deriva_tensor::{Tensor, TensorError, Var};

thread_local! {
    static COUNTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
}

/// Counts one call in the slot for its operand shapes, then multiplies with Part V.
pub(crate) fn trace(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let slot = match (a.shape(), b.shape()) {
        ([2, 3], [3, 4]) => 0,
        ([2, 4], [4, 3]) => 1,
        ([3, 2], [2, 4]) => 2,
        _ => panic!(
            "unexpected operand shapes: {:?} and {:?}",
            a.shape(),
            b.shape()
        ),
    };
    COUNTS.with(|counts| {
        let mut value = counts.get();
        value[slot] += 1;
        counts.set(value);
    });
    (CpuBackend::PartV(Method::ParallelRows).kernel())(a, b)
}

/// Calls counted so far on this thread: forward, input gradient, weight gradient.
pub(crate) fn counts() -> [usize; 3] {
    COUNTS.with(Cell::get)
}

fn main() -> Result<(), TensorError> {
    let input = Var::new(Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[2, 3],
    )?);
    let weights = Var::new(Tensor::from_vec(
        vec![1.0, 0.0, 2.0, -1.0, 0.0, 1.0, 3.0, 2.0, 2.0, -1.0, 0.0, 1.0],
        &[3, 4],
    )?);
    let seed = Var::constant(Tensor::from_vec(
        vec![1.0, -1.0, 2.0, 0.0, 0.0, 2.0, -1.0, 3.0],
        &[2, 4],
    )?);

    let prediction = Var::with_matmul_kernel(trace, || input.matmul(&weights))?;
    let before = counts();
    prediction.try_mul(&seed)?.sum().backward()?;
    let after = counts();

    assert_eq!(before, [1, 0, 0]);
    assert_eq!(after, [1, 1, 1]);
    let input_gradient = input.grad().unwrap().to_vec();
    let weight_gradient = weights.grad().unwrap().to_vec();
    assert_eq!(input_gradient, vec![5.0, 5.0, 3.0, -5.0, 5.0, 1.0]);
    assert_eq!(
        weight_gradient,
        vec![
            1.0, 7.0, -2.0, 12.0, 2.0, 8.0, -1.0, 15.0, 3.0, 9.0, 0.0, 18.0
        ]
    );

    input.matmul(&weights)?.sum().backward()?;
    assert_eq!(counts(), after);
    println!("forward, input gradient, weight gradient calls: {after:?}");
    println!("input gradient: {input_gradient:?}");
    println!("weight gradient: {weight_gradient:?}");
    println!("default backend restored: true");
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example systems_checkpoint
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example systems_checkpoint]
forward, input gradient, weight gradient calls: [1, 1, 1]
input gradient: [5.0, 5.0, 3.0, -5.0, 5.0, 1.0]
weight gradient: [1.0, 7.0, -2.0, 12.0, 2.0, 8.0, -1.0, 15.0, 3.0, 9.0, 0.0, 18.0]
default backend restored: true
```

:::

::::

## 3. Debug two changes {#debug-dispatch}

Try each change in a scratch learner project and run the checkpoint example. Restore the change before trying the next one. Write down which assertion failed and why.

1. Build the prediction directly with the default `matmul`, then apply the scoped kernel only around `backward`.
2. In the autograd backward rule, call the original tensor reference directly for the weight gradient while leaving dispatch active for the input gradient. The rule is the `Op::MatMul` arm in `crates/deriva-tensor/src/backward.rs`: replace its second line, `kernel(&a.transpose(0, 1)?, g)?,`, by `a.transpose(0, 1)?.matmul(g)?,`.

::: details Verified diagnoses
1. The forward count assertion reports `[0, 0, 0]` against `[1, 0, 0]`. The default node never called the trace hook. Beginning a scope during backward cannot change the saved selection.
2. The three-product count assertion reports `[1, 1, 0]` against `[1, 1, 1]`. The reference multiplication can still produce the correct weight gradient, so value comparison alone would miss this dispatch defect.
:::

## 4. Justify the boundary {#justify-boundary}

Explain what would have to change to run backward on Metal. Cover where saved tensors live, how to choose precision for backward and why copying every intermediate across the host boundary changes the workload.

Then explain how a different file format could store optimizer state, random state and the point in the training schedule. Use [Systems Exercises](/course/part-7/practice/exercises#format-extension) to check your design.

## Completion criteria

- [ ] I can trace the dependency order and a release point in a forward graph.
- [ ] I can prove that the CPU selection covers all three matrix products, and my hook passes the acceptance tests.
- [ ] I can distinguish weight restoration from equivalent training resumption.
- [ ] I can explain the CPU reference and Metal precision boundary.

## Next {#next}

Continue to [Reading Research Papers](/course/part-8/research-foundations/reading-research-papers).

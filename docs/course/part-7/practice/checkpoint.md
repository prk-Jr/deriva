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

fn trace(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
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
    let before = COUNTS.with(Cell::get);
    prediction.try_mul(&seed)?.sum().backward()?;
    let after = COUNTS.with(Cell::get);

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
    assert_eq!(COUNTS.with(Cell::get), after);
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
2. In the autograd backward rule, call the original tensor reference directly for the weight gradient while leaving dispatch active for the input gradient.

::: details Verified diagnoses
1. The forward count assertion reports `[0, 0, 0]` against `[1, 0, 0]`. The default node never called the trace hook. Beginning a scope during backward cannot change the saved selection.
2. The three-product count assertion reports `[1, 1, 0]` against `[1, 1, 1]`. The reference multiplication can still produce the correct weight gradient, so value comparison alone would miss this dispatch defect.
:::

## 4. Justify the boundary {#justify-boundary}

Explain what would have to change to run backward on Metal. Cover where saved tensors live, how to choose precision for backward and why copying every intermediate across the host boundary changes the workload.

Then explain how a different file format could store optimizer state, random state and the point in the training schedule. Use [Systems Exercises](/course/part-7/practice/exercises#format-extension) to check your design.

## Completion criteria

- [ ] I can trace the dependency order and a release point in a forward graph.
- [ ] I can prove that the CPU selection covers all three matrix products.
- [ ] I can distinguish weight restoration from equivalent training resumption.
- [ ] I can explain the CPU reference and Metal precision boundary.

## Next {#next}

Continue to [Reading Research Papers](/course/part-8/research-foundations/reading-research-papers).

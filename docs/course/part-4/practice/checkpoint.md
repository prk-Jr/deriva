---
title: Part IV Checkpoint
---

# Part IV Checkpoint

Complete [Neural Network Exercises](/course/part-4/practice/exercises) and [Training Experiments](/course/part-4/practice/experiments). Attempt every task before consulting its reference. This checkpoint tests explanation, independent implementation, debugging and architectural judgment.

## 1. Explain without opening the lessons

Explain a neuron, the distinction between an affine map and a linear map, why weights are shared across a batch, why activations matter, how cross-entropy uses logits, and what the optimizer stores. Then draw one full training step, including gradient clearing and the graph lifecycle.

::: details Reference points
A neuron forms a weighted sum plus bias, then optionally applies a nonlinearity. A nonzero bias makes the map affine rather than strictly linear. One weight matrix is reused for every example, so gradients sum across rows. Without nonlinearity, a stack remains affine. Cross-entropy consumes raw scores and computes log probabilities stably. SGD momentum and Adam moments are optimizer state, not differentiable graph nodes. Each batch rebuilds the graph; parameters remain the same leaves. Clear old gradients, run backward, and update the parameter values. Evaluation makes no update and does not call backward.
:::

## 2. Implement a weighted squared loss independently

Given predictions $p_i$, targets $t_i$ and nonnegative finite weights $w_i$, implement

$$L=\frac{\sum_i w_i(p_i-t_i)^2}{\sum_i w_i}.$$

Here $i$ indexes every element, all three tensors must have exactly the same shape, and total weight must be finite and positive. Targets and weights are constants. Do not normalize by the number of elements: nonuniform weights change the denominator.

For prediction `[1,3]`, target `[0,1]` and weights `[1,3]`, predict loss, both gradients, and one SGD step at rate 0.1. Also reject zero total weight, negative or NaN weights, an overflowing total, and shape mismatch. Save your implementation and tests as `crates/deriva-nn/tests/nn_checkpoint.rs`.

:::: details Complete verified reference solution

If you already wrote a solution, back it up outside `crates/deriva-nn/tests/` before copying this reference to `crates/deriva-nn/tests/nn_checkpoint.rs`. The commands below select that filename. From the learner workspace root, `cargo test -p deriva-nn --test nn_checkpoint` runs three tests.

::: code-group

```rust [crates/deriva-nn/tests/nn_checkpoint.rs]
//! Independent reference task: weighted squared error and one gradient step.
use deriva_nn::{NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};

fn weighted_squared_error(
    prediction: &Var,
    target: &Tensor,
    weights: &Tensor,
) -> Result<Var, NnError> {
    for (op, tensor) in [
        ("weighted loss target", target),
        ("weighted loss weights", weights),
    ] {
        if prediction.shape() != tensor.shape() {
            return Err(NnError::Shape {
                op,
                expected: prediction.shape(),
                actual: tensor.shape().to_vec(),
            });
        }
    }
    let total = weights.sum();
    if !weights.iter().all(|w| w.is_finite() && w >= 0.0) || !(total.is_finite() && total > 0.0) {
        return Err(NnError::InvalidSetting {
            name: "total weight",
            value: total,
        });
    }
    let error = prediction.try_sub(&Var::constant(target.clone()))?;
    let normalized = weights.try_div(&Tensor::scalar(total))?;
    Ok(error
        .try_mul(&error)?
        .try_mul(&Var::constant(normalized))?
        .sum())
}

#[test]
fn weighted_loss_value_and_gradient() {
    let p = Var::new(Tensor::vector(&[1.0, 3.0]));
    let loss = weighted_squared_error(
        &p,
        &Tensor::vector(&[0.0, 1.0]),
        &Tensor::vector(&[1.0, 3.0]),
    )
    .unwrap();
    assert_eq!(loss.value().item(), Some(3.25));
    loss.backward().unwrap();
    assert_eq!(p.grad().unwrap().to_vec(), [0.5, 3.0]);
    let mut optimizer = Sgd::new(vec![p.clone()], SgdSettings::default()).unwrap();
    optimizer.step().unwrap();
    assert_eq!(p.value().to_vec(), [0.95, 2.7]);
}

#[test]
fn invalid_weighted_losses_are_errors() {
    let p = Var::new(Tensor::vector(&[1.0, 3.0]));
    let target = Tensor::vector(&[0.0, 1.0]);
    for weights in [[0.0, 0.0], [1.0, -1.0], [1.0, f64::NAN], [1e308, 1e308]] {
        assert!(weighted_squared_error(&p, &target, &Tensor::vector(&weights)).is_err());
    }
    assert!(weighted_squared_error(&p, &target, &Tensor::scalar(1.0)).is_err());
    assert_eq!(
        weighted_squared_error(&p, &Tensor::scalar(0.0), &Tensor::vector(&[1.0, 3.0])).err(),
        Some(NnError::Shape {
            op: "weighted loss target",
            expected: vec![2],
            actual: vec![]
        })
    );
}

#[test]
fn tiny_positive_weights_do_not_overflow_a_reciprocal() {
    let p = Var::new(Tensor::vector(&[1.0, 2.0]));
    let loss = weighted_squared_error(
        &p,
        &Tensor::vector(&[0.0, 0.0]),
        &Tensor::vector(&[1e-320, 1e-320]),
    )
    .unwrap();
    assert_eq!(loss.value().item(), Some(2.5));
    loss.backward().unwrap();
    assert_eq!(p.grad().unwrap().to_vec(), [1.0, 2.0]);
}
```

:::

The weighted error sum is 13, total weight is 4, loss is 3.25, gradients are [0.5,3], and updated prediction parameters are [0.95,2.7]. Normalize weights with direct division before multiplying squared errors. Forming the reciprocal of a tiny positive total can overflow even when each normalized weight is representable; the third test catches this case. The earlier reciprocal version failed at loss infinity instead of 2.5 for weights [1e-320,1e-320]. This is a reference task, not a new exported library API. For very large finite prediction errors, the square may overflow; like the ordinary MSE, this leaves a nonfinite result visible.

::::

## 3. Debug failures that were actually observed

Work on a scratch copy of the learner project. Make one deliberate change at a time, run its test, then restore the complete original file before the next change.

### A. Wrong normalization

In your weighted-loss reference file, replace `let normalized = weights.try_div(&Tensor::scalar(total))?;` with `let normalized = weights.clone();`. Run:

```bash
cargo test -p deriva-nn --test nn_checkpoint
```

::: details Observed failure and repair
The test `weighted_loss_value_and_gradient` failed at the loss assertion:

```text
assertion `left == right` failed
  left: Some(13.0)
 right: Some(3.25)
```

The tiny-weight regression also failed (5e-320 versus 2.5); the invalid-input test passed. Restore direct normalization by total weight. All three tests then pass. Dividing by two instead would still be wrong: these weights sum to four, not two.
:::

### B. Missing zero-total validation

Replace the final validation condition `!(total.is_finite() && total > 0.0)` with `!total.is_finite()`, keeping the per-weight checks. Run the same test command.

::: details Observed failure and repair
The test `invalid_weighted_losses_are_errors` failed:

```text
assertion failed: weighted_squared_error(&p, &target, &Tensor::vector(&weights)).is_err()
```

Both valid-data tests passed. With all-zero weights, division gives an invalid loss rather than an error. Restore the positive-total check; a test of only nonzero weights would miss this defect.
:::

### C. Stale gradients entering training

In the complete `train.rs` from [Training Loop](/course/part-4/implementation/06-training-loop), omit `optimizer.zero_grad()` and run:

```bash
cargo test -p deriva-nn --test training every_batch_clears_the_previous_batchs_gradient
```

::: details Observed failure and repair
The regression adds a deliberately large stale weight gradient before a second epoch, then compares against an otherwise identical clean model. With clearing omitted, the test failed and the weight vectors differed:

```text
left: [-200.28701964213548, -199.71298035786455]
right: [-0.1900924693150669, 0.1900924693150669]
```

These are the numeric payloads of the observed Tensor assertion. Restoring gradient clearing makes the test pass. Merely checking that a training run eventually learns would be weaker: this mutation initially survived the less targeted tests.
:::

## 4. Justify the architecture

Explain why the course uses tensor autograd instead of writing another derivative engine, why Layer uses Box and dyn, why parameter cloning shares handles, why losses validate shapes more strictly than tensor arithmetic, and why model restoration alone is not a resumable Adam checkpoint.

::: details Reference reasoning
Tensor operations already record the chain rule and broadcasting reductions. Composing them avoids two competing derivative implementations. Box gives heterogeneous layer objects one known pointer size, and dyn dispatch selects their methods at runtime. Cloning Var handles lets the optimizer update the exact leaves the network uses. A general tensor broadcast can be mathematically legal while comparing the wrong examples, so losses enforce modelling contracts. Restoring model values without moment estimates, powers, RNG state and data order does not reconstruct the earlier training state. Keeping these limitations explicit is preferable to silently changing Part III's graph design.
:::

## Completion criteria

- [ ] Explain a full training step without notes.
- [ ] Implement the weighted loss before opening its solution.
- [ ] Verify value, gradients, update and invalid-input cases.
- [ ] Observe each deliberate failure, restore the original files, and run `scripts/check.sh`.
- [ ] Explain which measurements use validation and which use untouched test rows.

Continue with [Part V — How a CPU Works](/course/part-5/theory/01-how-a-cpu-works), then [Sequential Tensor Operations](/course/part-5/implementation/01-sequential-tensor-operations).

## Next {#next}

Continue to [How a CPU Works](/course/part-5/theory/01-how-a-cpu-works).

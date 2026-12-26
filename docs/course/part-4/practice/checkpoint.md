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

For prediction `[1,3]`, target `[0,1]` and weights `[1,3]`, predict loss, both gradients, and one SGD step at rate 0.1. Also reject zero total weight, negative or NaN weights, an overflowing total, and shape mismatch.

Save your implementation and your own tests as `crates/deriva-nn/tests/weighted_loss/mod.rs`, with this signature:

```rust
pub fn weighted_squared_error(
    prediction: &Var,
    target: &Tensor,
    weights: &Tensor,
) -> Result<Var, NnError>
```

A file in a subfolder of `tests/` is not a test program of its own. The **acceptance test file** below declares it with `mod weighted_loss;`, calls your function and runs your tests with its own. It compares values with the formula computed element by element and gradients with finite differences, so it does not give away the numbers you are asked to predict. Save it next to the folder and run:

::: code-group

```rust [crates/deriva-nn/tests/checkpoint_weighted_loss.rs]
//! Acceptance tests for the Part IV checkpoint: weighted squared error.
//!
//! Your solution goes in `tests/weighted_loss/mod.rs` and must define
//! `pub fn weighted_squared_error(prediction: &Var, target: &Tensor,
//! weights: &Tensor) -> Result<Var, NnError>`. Values are compared with the
//! formula computed element by element, and gradients with finite differences.

mod weighted_loss;

use deriva_core::central_difference;
use deriva_tensor::{Tensor, Var};
use weighted_loss::weighted_squared_error;

/// The task's formula, computed directly from the numbers.
fn by_hand(prediction: &[f64], target: &[f64], weights: &[f64]) -> f64 {
    let mut weighted = 0.0;
    for ((p, t), w) in prediction.iter().zip(target).zip(weights) {
        weighted += w * (p - t) * (p - t);
    }
    weighted / weights.iter().sum::<f64>()
}

fn loss_value(prediction: &Tensor, target: &Tensor, weights: &Tensor) -> f64 {
    let p = Var::new(prediction.clone());
    let loss = weighted_squared_error(&p, target, weights).unwrap();
    assert!(loss.shape().is_empty(), "the loss must be a scalar");
    loss.value().item().unwrap()
}

fn matrix(values: &[f64]) -> Tensor {
    Tensor::from_vec(values.to_vec(), &[2, 3]).unwrap()
}

const PREDICTION: [f64; 6] = [0.5, -1.0, 2.0, 0.0, 1.5, -0.25];
const TARGET: [f64; 6] = [1.0, 1.0, 1.5, -0.5, 1.5, 0.75];
const WEIGHTS: [f64; 6] = [0.5, 2.0, 0.0, 1.0, 3.0, 0.25];

#[test]
fn the_value_matches_the_formula() {
    let value = loss_value(&matrix(&PREDICTION), &matrix(&TARGET), &matrix(&WEIGHTS));
    let expected = by_hand(&PREDICTION, &TARGET, &WEIGHTS);
    assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
}

#[test]
fn equal_weights_give_the_ordinary_mean_squared_error() {
    let value = loss_value(&matrix(&PREDICTION), &matrix(&TARGET), &matrix(&[7.0; 6]));
    let expected = by_hand(&PREDICTION, &TARGET, &[1.0; 6]);
    assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
}

#[test]
fn the_gradient_matches_finite_differences() {
    let p = Var::new(matrix(&PREDICTION));
    let loss = weighted_squared_error(&p, &matrix(&TARGET), &matrix(&WEIGHTS)).unwrap();
    loss.backward().unwrap();
    let grad = p.grad().expect("the prediction receives a gradient");
    assert_eq!(grad.shape(), &[2, 3]);
    for (i, &computed) in grad.to_vec().iter().enumerate() {
        let at = |x: f64| {
            let mut values = PREDICTION;
            values[i] = x;
            loss_value(&matrix(&values), &matrix(&TARGET), &matrix(&WEIGHTS))
        };
        let estimate = central_difference(at, PREDICTION[i], 1e-5).unwrap();
        assert!(
            (computed - estimate).abs() < 1e-7,
            "element {i}: autograd {computed}, finite difference {estimate}"
        );
    }
}

#[test]
fn an_element_with_zero_weight_does_not_matter() {
    let mut moved = PREDICTION;
    moved[2] = 1000.0; // WEIGHTS[2] is 0
    let before = loss_value(&matrix(&PREDICTION), &matrix(&TARGET), &matrix(&WEIGHTS));
    let after = loss_value(&matrix(&moved), &matrix(&TARGET), &matrix(&WEIGHTS));
    assert_eq!(before, after);
}

#[test]
fn tiny_positive_weights_still_give_a_finite_loss() {
    let tiny = Tensor::vector(&[1e-320, 1e-320]);
    let value = loss_value(
        &Tensor::vector(&[3.0, 1.0]),
        &Tensor::vector(&[0.0, 0.0]),
        &tiny,
    );
    assert!((value - 5.0).abs() < 1e-12, "{value}");
}

#[test]
fn invalid_weights_are_errors() {
    let p = Var::new(Tensor::vector(&[1.0, 3.0]));
    let target = Tensor::vector(&[0.0, 1.0]);
    for weights in [
        [0.0, 0.0],           // zero total
        [1.0, -1.0],          // negative
        [3.0, -1.0],          // negative, with a positive total
        [1.0, f64::NAN],      // NaN
        [1.0, f64::INFINITY], // infinite
        [f64::MAX, f64::MAX], // the total overflows
    ] {
        assert!(
            weighted_squared_error(&p, &target, &Tensor::vector(&weights)).is_err(),
            "weights {weights:?} were accepted"
        );
    }
}

#[test]
fn shape_mismatches_are_errors() {
    let p = Var::new(Tensor::vector(&[1.0, 3.0]));
    let two = Tensor::vector(&[1.0, 1.0]);
    let three = Tensor::vector(&[1.0, 1.0, 1.0]);
    let column = Tensor::from_vec(vec![1.0, 1.0], &[2, 1]).unwrap();
    for (target, weights) in [
        (&three, &two),
        (&two, &three),
        (&column, &two),
        (&two, &column),
        (&Tensor::scalar(1.0), &two),
        (&two, &Tensor::scalar(1.0)),
    ] {
        assert!(
            weighted_squared_error(&p, target, weights).is_err(),
            "target {:?} and weights {:?} were accepted",
            target.shape(),
            weights.shape()
        );
    }
}
```

:::

```bash
cargo test -p deriva-nn --test checkpoint_weighted_loss
```

:::: details Complete verified reference solution

If you already wrote a solution, back it up outside `crates/deriva-nn/tests/` before copying this reference to `crates/deriva-nn/tests/weighted_loss/mod.rs`. With the acceptance file in place, `cargo test -p deriva-nn --test checkpoint_weighted_loss` runs ten tests: seven acceptance tests and the reference's three.

::: code-group

```rust [crates/deriva-nn/tests/weighted_loss/mod.rs]
//! Part IV checkpoint reference: weighted squared error.
//!
//! `tests/checkpoint_weighted_loss.rs` declares this file with
//! `mod weighted_loss;` and calls [`weighted_squared_error`].

use deriva_nn::{NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};

/// The weighted mean of squared errors, `Σ wᵢ(pᵢ - tᵢ)² / Σ wᵢ`.
///
/// # Errors
///
/// [`NnError::Shape`] when `target` or `weights` differs in shape from
/// `prediction`, and [`NnError::InvalidSetting`] when a weight is negative or
/// not finite, or the total weight is not finite and positive.
pub fn weighted_squared_error(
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
fn invalid_weighted_losses_name_the_problem() {
    let p = Var::new(Tensor::vector(&[1.0, 3.0]));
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

The weighted error sum is 13, total weight is 4, loss is 3.25, gradients are [0.5,3], and updated prediction parameters are [0.95,2.7]. Normalize weights with direct division before multiplying squared errors. Forming the reciprocal of a tiny positive total can overflow even when each normalized weight is representable; the third reference test and the tiny-weight acceptance test catch this case. The earlier reciprocal version failed at loss infinity instead of 2.5 for weights [1e-320,1e-320]. This is a reference task, not a new exported library API. For very large finite prediction errors, the square may overflow; like the ordinary MSE, this leaves a nonfinite result visible.

::::

## 3. Debug failures that were actually observed

Work on a scratch copy of the learner project. Make one deliberate change at a time, run its test, then restore the complete original file before the next change.

### A. Wrong normalization

In your weighted-loss reference file, replace `let normalized = weights.try_div(&Tensor::scalar(total))?;` with `let normalized = weights.clone();`. Run:

```bash
cargo test -p deriva-nn --test checkpoint_weighted_loss
```

::: details Observed failure and repair
Five of the ten tests failed. The reference test `weighted_loss::weighted_loss_value_and_gradient` failed at the loss assertion:

```text
assertion `left == right` failed
  left: Some(13.0)
 right: Some(3.25)
```

The reference's tiny-weight regression also failed (5e-320 versus 2.5), and so did three acceptance tests: `the_value_matches_the_formula`, `equal_weights_give_the_ordinary_mean_squared_error` and `tiny_positive_weights_still_give_a_finite_loss`. The finite-difference gradient test passed: autograd differentiates the loss you wrote, so it agrees with finite differences of the wrong loss too. Only a value check catches a wrong formula. Restore direct normalization by total weight; all ten tests then pass. Dividing by two instead would still be wrong: these weights sum to four, not two.
:::

### B. Missing zero-total validation

Replace the final validation condition `!(total.is_finite() && total > 0.0)` with `!total.is_finite()`, keeping the per-weight checks. Run the same test command.

::: details Observed failure and repair
Only the acceptance test `invalid_weights_are_errors` failed:

```text
weights [0.0, 0.0] were accepted
```

The other nine tests passed. With all-zero weights, division gives an invalid loss rather than an error. Restore the positive-total check; a test of only nonzero weights would miss this defect.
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

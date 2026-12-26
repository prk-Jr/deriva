---
track: implementation
lesson: Part IV · Implementation lesson 4
status: available
prerequisites:
  - text: "Loss Functions"
    link: /course/part-4/theory/05-loss-functions
companions:
  - text: "Loss Functions"
    link: /course/part-4/theory/05-loss-functions
---

# Loss Functions

<LessonMeta />

Compute MSE and stable multiclass cross-entropy, then check gradients with finite differences. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Compute MSE and stable multiclass cross-entropy, then check gradients with finite differences.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Loss Functions](/course/part-4/theory/05-loss-functions) | Reduce predictions to a scalar with correct normalization and stable logits. |

Complete [Multilayer Perceptron](/course/part-4/implementation/03-multilayer-perceptron) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  src/loss.rs
  tests/loss.rs
  examples/nn_losses.rs
```

**Overview only:** `mean_squared_error`, `log_softmax`, `cross_entropy` and `loss::one_hot`.

## Step 1 — Expose this stage

Add the loss module to the crate root while preserving the earlier model imports.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Expose `loss` so callers can reach specialist helpers such as `loss::one_hot`. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Give the three main loss and log-probability routines direct import paths without putting every helper at the root. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `//!` and the Rust documentation test | Check from the documented import path that a batch of four rows entering a two-input layer returns shape `[4, 3]`. | [Documentation tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

**Alternatives.** Re-exporting `one_hot` too would give a low-level encoding helper the same visibility in root imports as the common loss routines. Keeping the module private would require a separate re-export before callers could use the helper at all.

After copying this lesson’s files, run `cargo test -p deriva-nn --doc`. The documentation test asserts the shape `[4, 3]` and prints no model values.

::: code-group

```rust [crates/deriva-nn/src/lib.rs]
//! Neural networks on the tensor engine.
//!
//! ```
//! use deriva_nn::{Layer, Linear};
//! use deriva_tensor::{Tensor, Var};
//! let model = Linear::from_tensors(Tensor::zeros(&[2, 3])?, Tensor::zeros(&[3])?)?;
//! assert_eq!(model.forward(&Var::constant(Tensor::zeros(&[4, 2])?))?.shape(), [4, 3]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod activation;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod random;
pub mod sequential;

pub use activation::Activation;
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use random::Random;
pub use sequential::Sequential;
```

:::

## Step 2 — src/loss.rs

Reduce model errors to one differentiable scalar while validating target shape and class labels.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Var::constant` for targets and one-hot weights | Keep supervision outside the trainable parameter set. | [Explanation](/course/part-4/theory/05-loss-functions#cross-entropy) |
| `try_sub`, `try_mul`, `mean` | Build squared error from the tensor chain rule and normalize over all elements. | [Explanation](/course/part-4/theory/05-loss-functions#mean-squared-error) |
| `max_axis` and detached constant shift | Avoid exponentiating large positive logits without differentiating a maximum. | [Explanation](/course/part-4/theory/05-loss-functions#stability) |
| `exp`, `sum_axis(..., true)`, `ln` | Compute log-sum-exp while preserving row dimensions for broadcasting. | [Explanation](/course/part-4/theory/05-loss-functions#stability) |
| Checked counts, shape checks and finite checks | Reject overflow, unintended target broadcasting and unrepresentable shifted logits. | [Explanation](/course/part-4/theory/05-loss-functions#stability) |
| `one_hot`, `try_mul` and `sum` | Select the labeled log-probability from each row with the existing differentiable tensor operations, then average across examples. | [Class selection](/course/part-4/theory/05-loss-functions#cross-entropy) |

**Alternatives and limits.** MSE broadcasting can compare every row against every other row by accident, so exact target shape is required. Computing softmax then taking ln can underflow to ln(0). Shift logits first and subtract log(sum(exp(shifted))). The detached maximum has cancelling derivative because a row shift leaves log-softmax unchanged. Nonfinite shifted logits are an explicit error, including finite inputs whose difference overflows. Gathering one indexed value per row would avoid allocating the dense one-hot matrix but would need a differentiable gather or a manual backward rule.

::: code-group

```rust [crates/deriva-nn/src/loss.rs]
//! Single numbers that say how wrong predictions are.

use deriva_tensor::{Tensor, TensorError, Var};

use crate::NnError;

/// The mean of the squared differences over all elements.
///
/// # Errors
///
/// [`NnError::Shape`] unless both shapes are equal: broadcasting here would
/// silently compare the wrong numbers. An empty batch has no mean.
pub fn mean_squared_error(prediction: &Var, target: &Tensor) -> Result<Var, NnError> {
    let shape = prediction.shape();
    if shape != target.shape() {
        return Err(NnError::Shape {
            op: "mean_squared_error target",
            expected: shape,
            actual: target.shape().to_vec(),
        });
    }
    let error = prediction.try_sub(&Var::constant(target.clone()))?;
    Ok(error.try_mul(&error)?.mean()?)
}

/// `ln` of the softmax of every row, shifting before exponentiation.
///
/// Each row is shifted so that its largest value is 0 before exponentials are
/// taken. The shift is a constant: it changes neither result nor gradient.
///
/// # Errors
///
/// If the logits are not a matrix with at least one column, and
/// [`NnError::NotFinite`] if a logit is not finite or a row's shifted logits
/// are not representable (for example `[1e308, -1e308]`).
pub fn log_softmax(logits: &Var) -> Result<Var, NnError> {
    let value = logits.value();
    if value.rank() != 2 {
        return Err(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: value.rank(),
        }));
    }
    let largest = Var::constant(value.max_axis(1, true)?);
    let shifted = logits.try_sub(&largest)?;
    if !shifted.value().iter().all(f64::is_finite) {
        return Err(NnError::NotFinite {
            what: "shifted logits",
        });
    }
    let log_total = shifted.exp().sum_axis(1, true)?.ln();
    Ok(shifted.try_sub(&log_total)?)
}

/// A matrix with a 1 in each row at the column of its label, otherwise 0.
///
/// # Errors
///
/// [`NnError::LabelOutOfRange`], or [`TensorError::SizeOverflow`] (inside
/// [`NnError::Tensor`]) before anything is allocated if the matrix is too
/// large to store.
pub fn one_hot(labels: &[usize], classes: usize) -> Result<Tensor, NnError> {
    let count = deriva_tensor::shape::element_count(&[labels.len(), classes])?;
    let mut data = vec![0.0; count];
    for (row, &label) in labels.iter().enumerate() {
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        data[row * classes + label] = 1.0;
    }
    Ok(Tensor::from_vec(data, &[labels.len(), classes])?)
}

/// Softmax cross-entropy: the mean over the rows of minus the log of the
/// probability given to the correct class. Takes logits, not probabilities,
/// and needs them to be finite.
///
/// # Errors
///
/// If the logits are not a matrix, the number of labels differs from the
/// number of rows or is 0, or a label is out of range. [`NnError::NotFinite`]
/// as for [`log_softmax`].
pub fn cross_entropy(logits: &Var, labels: &[usize]) -> Result<Var, NnError> {
    let log_p = log_softmax(logits)?;
    let shape = log_p.shape();
    if shape[0] != labels.len() {
        return Err(NnError::LabelCount {
            examples: shape[0],
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    let chosen = log_p.try_mul(&Var::constant(one_hot(labels, shape[1])?))?;
    Ok(chosen.sum().mul_scalar(-1.0 / labels.len() as f64))
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_losses` for the exact stdout shown below.

## Step 3 — tests/loss.rs

Check MSE normalization, strict shapes, class-label validation, log-softmax shift invariance, cross-entropy values, every logit gradient and nonfinite-input errors.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Hand-computed expected loss and gradients | Test the reduction and selected-class sign independently. | [Explanation](/course/part-4/theory/05-loss-functions#gradient) |
| `check_gradients` on `[3, 4]` logits and a transposed MSE target | Check multirow normalization and every class position. The target also exercises logical indexing through a non-contiguous view. | [Explanation](/course/part-4/theory/05-loss-functions#cross-entropy) |
| Extreme finite and nonfinite fixtures | Distinguish useful underflow from unrepresentable shifted differences. | [Explanation](/course/part-4/theory/05-loss-functions#stability) |

**Alternatives and limits.** With equal logits, choosing the wrong label produces the same loss, so a separate unequal-logit case checks the expected gradient at each class. A one-row finite-difference check would miss an omitted batch divisor. Moderate score gaps also let a naive exponential implementation pass, so the suite includes extreme logits and explicitly checks when a shifted value overflows.

::: code-group

```rust [crates/deriva-nn/tests/loss.rs]
//! Losses: values, gradients, extremes, NaN and errors.

mod support;

use deriva_nn::{NnError, cross_entropy, log_softmax, mean_squared_error};
use deriva_tensor::{Tensor, TensorError, Var};
use support::{check_gradients, mixed, weighted_sum};

fn row(values: &[f64]) -> Var {
    Var::new(Tensor::from_vec(values.to_vec(), &[1, values.len()]).unwrap())
}

fn number(v: &Var) -> f64 {
    v.value().item().unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn squared_error_is_the_mean_over_all_elements() {
    let prediction = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap());
    let target = Tensor::from_vec(vec![1.0, 0.0, 6.0, 4.0], &[2, 2]).unwrap();
    let loss = mean_squared_error(&prediction, &target).unwrap();
    assert_eq!(number(&loss), 3.25); // (0 + 4 + 9 + 0) / 4
}

#[test]
fn squared_error_refuses_to_broadcast() {
    let prediction = Var::new(mixed(&[4, 1]));
    let error = mean_squared_error(&prediction, &mixed(&[4])).err();
    let expected = NnError::Shape {
        op: "mean_squared_error target",
        expected: vec![4, 1],
        actual: vec![4],
    };
    assert_eq!(error, Some(expected));
}

#[test]
fn gradients_match_finite_differences() {
    let z = Var::new(mixed(&[3, 4]));
    let variables = [z.clone()];
    let target = mixed(&[4, 3]).transpose(0, 1).unwrap();
    check_gradients("mean_squared_error", &variables, || {
        mean_squared_error(&z, &target)
    });
    check_gradients("log_softmax", &variables, || {
        weighted_sum(&log_softmax(&z)?)
    });
    check_gradients("cross_entropy", &variables, || {
        cross_entropy(&z, &[2, 0, 3])
    });
}

#[test]
fn the_gradient_of_cross_entropy_is_probability_minus_one_hot() {
    let z = row(&[0.0, 1.0, 3.0]);
    cross_entropy(&z, &[1]).unwrap().backward().unwrap();
    let total: f64 = [0.0_f64, 1.0, 3.0].iter().map(|z| z.exp()).sum();
    let expected = [1.0 / total, 1_f64.exp() / total - 1.0, 3_f64.exp() / total];
    let grad = z.grad().unwrap().to_vec();
    assert!(grad.iter().zip(expected).all(|(&a, b)| close(a, b)));
}

#[test]
fn equal_logits_give_the_log_of_the_number_of_classes() {
    let loss = cross_entropy(&Var::new(Tensor::zeros(&[2, 5]).unwrap()), &[0, 3]);
    assert!(close(number(&loss.unwrap()), 5_f64.ln()));
}

#[test]
fn log_softmax_is_the_log_of_probabilities_that_add_to_one() {
    let z = Var::new(mixed(&[3, 4]));
    let log_p = log_softmax(&z).unwrap();
    let sums = log_p.value().exp().sum_axis(1, false).unwrap().to_vec();
    assert!(sums.iter().all(|&s| close(s, 1.0)));
    let direct = z.value().exp();
    let totals = direct.sum_axis(1, true).unwrap();
    let direct = direct.try_div(&totals).unwrap().ln().to_vec();
    let found = log_p.value().to_vec();
    assert!(found.iter().zip(direct).all(|(&a, b)| close(a, b)));
}

#[test]
fn adding_a_constant_to_a_row_changes_nothing() {
    let a = log_softmax(&row(&[1.0, 2.0, 4.0]))
        .unwrap()
        .value()
        .to_vec();
    let b = log_softmax(&row(&[101.0, 102.0, 104.0])).unwrap();
    assert!(a.iter().zip(b.value().to_vec()).all(|(&a, b)| close(a, b)));
}

#[test]
fn extreme_logits_neither_overflow_nor_lose_the_loss() {
    for (logits, label, expected) in [
        ([1000.0, 0.0], 0, 0.0),
        ([1000.0, 0.0], 1, 1000.0),
        ([-1000.0, -2000.0], 1, 1000.0),
        ([-1e300, 0.0], 0, 1e300),
    ] {
        let z = row(&logits);
        let loss = cross_entropy(&z, &[label]).unwrap();
        assert_eq!(number(&loss), expected, "{logits:?}");
        loss.backward().unwrap();
        let grad = z.grad().unwrap().to_vec();
        assert!(grad.iter().all(|g| g.is_finite()), "{logits:?}: {grad:?}");
    }
}

#[test]
fn nan_stays_visible_in_values_and_gradients() {
    for values in [[f64::NAN, 1.0], [1.0, f64::NAN]] {
        for label in [0, 1] {
            let z = row(&values);
            assert!(cross_entropy(&z, &[label]).is_err());
        }
        let z = row(&values);
        let target = Tensor::zeros(&[1, 2]).unwrap();
        let loss = mean_squared_error(&z, &target).unwrap();
        assert!(number(&loss).is_nan());
        loss.backward().unwrap();
        let grad = z.grad().unwrap().to_vec();
        assert_eq!(grad[0].is_nan(), values[0].is_nan());
        assert_eq!(grad[1].is_nan(), values[1].is_nan());
    }
    // An infinite logit has no meaningful loss: it must not look like a number.
    assert!(cross_entropy(&row(&[f64::INFINITY, 0.0]), &[0]).is_err());
}

#[test]
fn unusable_input_is_reported() {
    let z = Var::new(mixed(&[2, 3]));
    let out_of_range = NnError::LabelOutOfRange {
        label: 3,
        classes: 3,
    };
    assert_eq!(cross_entropy(&z, &[0, 3]).err(), Some(out_of_range));
    let count = NnError::LabelCount {
        examples: 2,
        labels: 1,
    };
    assert_eq!(cross_entropy(&z, &[0]).err(), Some(count));
    let empty = Var::new(Tensor::zeros(&[0, 3]).unwrap());
    let no_examples = NnError::Zero { what: "examples" };
    assert_eq!(cross_entropy(&empty, &[]).err(), Some(no_examples));
    let vector = Var::new(Tensor::zeros(&[3]).unwrap());
    let rank = NnError::Tensor(TensorError::RankMismatch {
        expected: 2,
        actual: 1,
    });
    assert_eq!(log_softmax(&vector).err(), Some(rank));
    let no_classes = Var::new(Tensor::zeros(&[2, 0]).unwrap());
    assert!(cross_entropy(&no_classes, &[0, 0]).is_err());
    let empty = Tensor::zeros(&[0, 1]).unwrap();
    assert!(mean_squared_error(&Var::new(empty.clone()), &empty).is_err());
}

#[test]
fn unrepresentable_shifted_logits_are_reported() {
    let z = row(&[1e308, -1e308]);
    for label in [0, 1] {
        assert!(cross_entropy(&z, &[label]).is_err());
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_losses` for the exact stdout shown below.

## Step 4 — Run and inspect

The example assigns logits [1000,0] to label 1: loss is 1000, gradient [1,-1]. The loss remains useful even though exp(-1000) rounds to zero. An unrepresentable shifted difference such as -1e308-1e308 is rejected instead of being presented as stable.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Var::new` and a plain target tensor | Track gradients for the MSE prediction and keep its supervision fixed. Use a separate trainable leaf for the logits. | [Mean squared error](/course/part-4/theory/05-loss-functions#mean-squared-error) |
| `[1, 2]` logits and class slice `&[1]` | Supply one example and select its second score as the correct class. This asks the loss to penalize the class scored far below its rival. | [Cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `backward()?` and `grad().unwrap().to_vec()` | Seed each of the two independent scalar losses and display the gradient of its own prediction or logit tensor in element order. | [Loss gradients](/course/part-4/theory/05-loss-functions#gradient) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `loss.value().item().unwrap()` | Read the single number each loss promises to return. The unwrap exposes a violation of that invariant in this fixed example. | [The objective](/course/part-4/theory/05-loss-functions#objective) |

**Alternatives.** Printing losses alone would confirm that the extreme score gap produces a finite penalty but would hide which logit the gradient pushes upwards. Choosing class 0 would show the confident, correct case with a rounded loss of zero. Class 1 reveals that the loss and learning signal remain visible when the target probability would round to zero.

::: code-group

```rust [crates/deriva-nn/examples/nn_losses.rs]
//! Stable loss computation and the cross-entropy gradient.
use deriva_nn::{NnError, cross_entropy, mean_squared_error};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let prediction = Var::new(Tensor::vector(&[1.0, 3.0]));
    let loss = mean_squared_error(&prediction, &Tensor::vector(&[0.0, 1.0]))?;
    loss.backward()?;
    println!(
        "MSE: {:.6}; gradient: {:?}",
        loss.value().item().unwrap(),
        prediction.grad().unwrap().to_vec()
    );
    let logits = Var::new(Tensor::from_vec(vec![1000.0, 0.0], &[1, 2])?);
    let loss = cross_entropy(&logits, &[1])?;
    loss.backward()?;
    println!(
        "cross-entropy: {:.6}; gradient: {:?}",
        loss.value().item().unwrap(),
        logits.grad().unwrap().to_vec()
    );
    Ok(())
}
```

:::

Run from the learner workspace root:

```bash
cargo test -p deriva-nn
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run --quiet --example nn_losses
```

::: code-group

```text [Output of: cargo run --quiet --example nn_losses]
MSE: 2.500000; gradient: [1.0, 2.0]
cross-entropy: 1000.000000; gradient: [1.0, -1.0]
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `tests/loss.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Change the selected class from 1 to 0 in the extreme-logit example. Predict loss and gradient. Replace 1000 by 1e308 and 0 by -1e308; predict whether the shifted representation is finite before running.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

**Class index out of range.** Change `cross_entropy(&logits, &[1])` to `cross_entropy(&logits, &[2])` in `nn_losses.rs` and run `cargo run --quiet --example nn_losses`. The classifier reports:

> `Error: LabelOutOfRange { label: 2, classes: 2 }`

Two logit columns admit labels 0 and 1. Restore label 1 to check the intended large loss. A separate `NotFinite` error for shifted logits points to a difference too large for the representation, even when both input logits are finite.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [Optimizers](/course/part-4/implementation/05-optimizers).

---
track: implementation
lesson: Part XII · Implementation lesson 2
status: available
prerequisites:
  - text: Square Roots, Maxima and Gathers
    link: /course/part-12/theory/01-square-roots-maxima-and-gathers
  - text: Loss Functions
    link: /course/part-4/implementation/04-loss-functions
companions:
  - text: Square Roots, Maxima and Gathers
    link: /course/part-12/theory/01-square-roots-maxima-and-gathers
---

# Losses from the New Operations

<LessonMeta />

Create the crate `deriva-train`, which holds everything else in this part. Its first file is a softmax cross-entropy that picks each row's correct log-probability with `gather` instead of multiplying by a one-hot matrix. Two comparisons follow. One compares this loss with Part IV's, in value and gradient. The other compares a `gather` embedding lookup with the one-hot product Part X uses. Continue in the workspace of [New Autograd Operations](/course/part-12/implementation/01-new-autograd-operations).

## Learning objective {#l2-objective}

Write a cross-entropy with the same contract as Part IV's: the same function, the same errors, in the same order. Show that its gradient is bit-identical, and that its value can differ only in the last bits. Explain both facts.

## Before you start {#l2-before}

| Theory | Used for |
| --- | --- |
| [The cross-entropy pick](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-pick) | The flat positions $i\cdot C + y_i$. |
| [Log-sum-exp with a differentiable max](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-logsumexp) | Why the shipped loss keeps Part IV's constant max. |
| [Softmax cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) | The formula and the errors. |

## What you will build {#l2-build}

```text
crates/deriva-train/
  Cargo.toml
  src/lib.rs                  this lesson's version: only the loss
  src/loss.rs                 cross_entropy
  tests/loss.rs
  examples/train_losses.rs
```

**Overview only:**

```rust
pub fn cross_entropy(logits: &Var, labels: &[usize]) -> Result<Var, NnError>;
```

## Step 1 — Cargo.toml {#l2-cargo}

A new crate that depends on the tensor engine and Part IV's networks. `deriva-core` is a dev-dependency, for the finite differences in the tests. `deriva-train` does not depend on `deriva-engine`, so it does not compile `wgpu`, and it needs only the workspace's minimum Rust version. Lesson 6 adds two more dev-dependencies for its experiments.

::: code-group

```toml [crates/deriva-train/Cargo.toml]
[package]
name = "deriva-train"
description = "Learning-rate schedules, gradient clipping, dropout, batch normalization and a gather-based loss for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }

[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

The root `Cargo.toml` already lists `crates/*` as members, so the new folder joins the workspace without any other change.

## Step 2 — src/loss.rs {#l2-loss}

The function calls Part IV's `log_softmax` unchanged. That keeps the constant row maximum and the check for logits that are not finite. Then it checks the labels in the same order as Part IV, reshapes the `[rows, classes]` log-probabilities to one axis, and gathers one entry per row.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `deriva_nn::log_softmax` | The same shifted, finite-checked log-probabilities as Part IV, so the two losses can only differ in the pick. | [Softmax cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) |
| `reshape(&[rows * classes])` then `gather(0, &positions)` | One index per row on a flat axis picks one entry per row. `Var::gather` selects whole slices, so the flat view turns "one entry per row" into "one slice per index". | [The cross-entropy pick](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-pick) |
| `NnError::LabelOutOfRange` checked before gathering | The same error and order as Part IV's `one_hot`. `gather` would report `IndexOutOfBounds` on the flat axis, which is harder to read. | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |

**Alternatives not chosen.**

- *Keeping the maximum in the graph with `Var::max_axis`.* The loss is the same. The gradient through the maximum cancels and costs extra nodes, so the shipped function detaches it. The tests keep the in-graph version as evidence.
- *Writing a new log-softmax.* Part IV's is verified, and reusing it keeps the comparison honest.

::: code-group

```rust [crates/deriva-train/src/loss.rs]
//! Softmax cross-entropy that picks each row's correct log-probability with
//! `gather` instead of multiplying by a one-hot matrix.

use deriva_nn::{NnError, log_softmax};
use deriva_tensor::Var;

/// The mean over the rows of minus the log of the probability given to the
/// correct class. The same function as [`deriva_nn::cross_entropy`], with the
/// same errors in the same order; only the pick differs.
///
/// The row maximum is subtracted as a constant inside
/// [`deriva_nn::log_softmax`]. Keeping it in the graph (with
/// `Var::max_axis`) would give the same gradient at a higher cost.
///
/// # Errors
///
/// If the logits are not a matrix, a logit is not finite, the number of
/// labels differs from the number of rows or is 0, or a label is out of range.
pub fn cross_entropy(logits: &Var, labels: &[usize]) -> Result<Var, NnError> {
    let log_p = log_softmax(logits)?;
    let shape = log_p.shape();
    let (rows, classes) = (shape[0], shape[1]);
    if rows != labels.len() {
        return Err(NnError::LabelCount {
            examples: rows,
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    let mut positions = Vec::with_capacity(rows);
    for (row, &label) in labels.iter().enumerate() {
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        positions.push(row * classes + label);
    }
    // One axis of rows * classes entries, so one index picks one entry.
    let chosen = log_p.reshape(&[rows * classes])?.gather(0, &positions)?;
    Ok(chosen.sum().mul_scalar(-1.0 / rows as f64))
}
```

:::

## Step 3 — src/lib.rs {#l2-lib}

This lesson's crate root has one module. Each of the next three lessons replaces it with a version that declares its new modules. The last block for a path wins, so you will paste the file again.

::: code-group

```rust [crates/deriva-train/src/lib.rs]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod loss;

pub use loss::cross_entropy;
```

:::

## Step 4 — tests/loss.rs {#l2-tests}

The tests check four things:

- the values agree within four units in the last place, and the gradients are identical;
- finite differences agree with the gradient;
- the errors are Part IV's, in Part IV's order (the labels `[3]` for two rows are both too few and out of range, so they show which check runs first);
- a maximum kept in the graph changes the gradient by less than $10^{-15}$.

| Primitive or library | Why here |
| --- | --- |
| `f64::EPSILON * a.abs()` | One unit in the last place near `a`. Four of them allow for two different summation orders. |
| `assert_eq!(ga, gb)` on tensors | Exact equality. Both losses put $-1/B$ on the same entries, and everything after that is the same code. |

::: code-group

```rust [crates/deriva-train/tests/loss.rs]
//! The gather-based cross-entropy against Part IV's one-hot version.

use deriva_core::central_difference;
use deriva_nn::{NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use deriva_train::cross_entropy;

fn logits(rows: usize, classes: usize, seed: u64) -> Tensor {
    let mut random = Random::new(seed);
    let values = (0..rows * classes).map(|_| 3.0 * random.normal()).collect();
    Tensor::from_vec(values, &[rows, classes]).unwrap()
}

fn loss_and_gradient(
    f: fn(&Var, &[usize]) -> Result<Var, NnError>,
    x: &Tensor,
    labels: &[usize],
) -> (f64, Tensor) {
    let v = Var::new(x.clone());
    let loss = f(&v, labels).unwrap();
    loss.backward().unwrap();
    (loss.value().item().unwrap(), v.grad().unwrap())
}

#[test]
fn values_agree_to_rounding_and_gradients_exactly() {
    let x = logits(8, 5, 1);
    let labels = [0, 4, 2, 2, 1, 3, 0, 4];
    let (a, ga) = loss_and_gradient(cross_entropy, &x, &labels);
    let (b, gb) = loss_and_gradient(deriva_nn::cross_entropy, &x, &labels);
    // Different summation orders: equal up to a few units in the last place.
    assert!((a - b).abs() <= 4.0 * f64::EPSILON * a.abs(), "{a} vs {b}");
    // -1/B lands on the same entries either way, then the same log_softmax.
    assert_eq!(ga, gb);
}

#[test]
fn gradient_matches_finite_differences() {
    let x = logits(3, 4, 2);
    let labels = [3, 0, 1];
    let (_, grad) = loss_and_gradient(cross_entropy, &x, &labels);
    let values = x.to_vec();
    for (i, &computed) in grad.to_vec().iter().enumerate() {
        let at = |t: f64| {
            let mut changed = values.clone();
            changed[i] = t;
            let v = Var::new(Tensor::from_vec(changed, &[3, 4]).unwrap());
            cross_entropy(&v, &labels).unwrap().value().item().unwrap()
        };
        let estimate = central_difference(at, values[i], 1e-5).unwrap();
        assert!(
            (computed - estimate).abs() < 1e-8,
            "{i}: {computed} vs {estimate}"
        );
    }
}

#[test]
fn errors_match_part_iv_in_the_same_order() {
    let x = Var::new(logits(2, 3, 3));
    // `[3]` has both a wrong count and an out-of-range label, so it
    // fixes which check comes first.
    let cases: [&[usize]; 4] = [&[0], &[3], &[0, 3], &[]];
    for labels in cases {
        assert_eq!(
            cross_entropy(&x, labels).err(),
            deriva_nn::cross_entropy(&x, labels).err(),
            "labels {labels:?}"
        );
    }
    let empty = Var::new(Tensor::zeros(&[0, 3]).unwrap());
    assert_eq!(
        cross_entropy(&empty, &[]).err(),
        Some(NnError::Zero { what: "examples" })
    );
    let vector = Var::new(Tensor::vector(&[1.0, 2.0]));
    assert_eq!(
        cross_entropy(&vector, &[0]).err(),
        Some(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: 1
        }))
    );
    let infinite = Var::new(Tensor::from_vec(vec![f64::INFINITY, 0.0], &[1, 2]).unwrap());
    assert!(matches!(
        cross_entropy(&infinite, &[0]),
        Err(NnError::NotFinite { .. })
    ));
}

#[test]
fn a_max_kept_in_the_graph_gives_the_same_gradient_up_to_rounding() {
    let x = logits(4, 6, 4);
    let labels = [5, 1, 1, 0];
    let (_, detached) = loss_and_gradient(cross_entropy, &x, &labels);
    let v = Var::new(x);
    let largest = v.max_axis(1, true).unwrap();
    let shifted = v.try_sub(&largest).unwrap();
    let log_total = shifted.exp().sum_axis(1, true).unwrap().ln();
    let log_p = shifted.try_sub(&log_total).unwrap();
    let positions: Vec<usize> = labels.iter().enumerate().map(|(r, &c)| r * 6 + c).collect();
    let loss = log_p.reshape(&[24]).unwrap().gather(0, &positions).unwrap();
    loss.sum().mul_scalar(-0.25).backward().unwrap();
    for (a, b) in v.grad().unwrap().iter().zip(detached.iter()) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
}
```

:::

Run them:

```bash
cargo test -p deriva-train --test loss
```

The command reports `test result: ok. 4 passed`.

## Step 5 — examples/train_losses.rs {#l2-example}

One random batch with both losses, then an embedding lookup of tokens 4, 1 and 4, done by `gather` and by a one-hot product.

::: code-group

```rust [crates/deriva-train/examples/train_losses.rs]
//! Cross-entropy picked by `gather` against Part IV's one-hot product, and
//! an embedding lookup by `gather` against a one-hot matrix product.
use deriva_nn::{NnError, Random};
use deriva_tensor::{Tensor, Var};
use deriva_train::cross_entropy;

fn main() -> Result<(), NnError> {
    let mut random = Random::new(1);
    let values = (0..40).map(|_| 3.0 * random.normal()).collect();
    let logits = Tensor::from_vec(values, &[8, 5])?;
    let labels = [0, 4, 2, 2, 1, 3, 0, 4];

    let (a, b) = (Var::new(logits.clone()), Var::new(logits));
    let picked = cross_entropy(&a, &labels)?;
    let one_hot = deriva_nn::cross_entropy(&b, &labels)?;
    picked.backward()?;
    one_hot.backward()?;
    let (x, y) = (
        picked.value().item().unwrap(),
        one_hot.value().item().unwrap(),
    );
    let ulps = (x.to_bits() as i64 - y.to_bits() as i64).abs();
    println!("cross-entropy of 8 rows, 5 classes");
    // Different summation orders may round the last bits differently.
    println!(
        "  values agree within 4 units in the last place: {}",
        ulps <= 4
    );
    println!("  gradients identical: {}", a.grad() == b.grad());

    // A table of 5 vectors of width 3; look up tokens 4, 1, 4.
    let table = Tensor::from_vec((0..15).map(f64::from).collect(), &[5, 3])?;
    let tokens = [4, 1, 4];
    let (t1, t2) = (Var::new(table.clone()), Var::new(table));
    let by_gather = t1.gather(0, &tokens)?;
    let chooser = Var::constant(deriva_nn::loss::one_hot(&tokens, 5)?);
    let by_product = chooser.matmul(&t2)?;
    let weights = Var::constant(Tensor::from_vec((1..=9).map(f64::from).collect(), &[3, 3])?);
    by_gather.try_mul(&weights)?.sum().backward()?;
    by_product.try_mul(&weights)?.sum().backward()?;
    println!("embedding lookup of tokens {tokens:?}");
    println!("  rows: {:?}", by_gather.value().to_vec());
    println!("  same values: {}", by_gather.value() == by_product.value());
    println!("  table gradient: {:?}", t1.grad().unwrap().to_vec());
    println!("  same gradient: {}", t1.grad() == t2.grad());
    Ok(())
}
```

:::

```bash
cargo run --quiet --example train_losses
```

::: code-group

```text [Output of: cargo run --quiet --example train_losses]
cross-entropy of 8 rows, 5 classes
  values agree within 4 units in the last place: true
  gradients identical: true
embedding lookup of tokens [4, 1, 4]
  rows: [12.0, 13.0, 14.0, 3.0, 4.0, 5.0, 12.0, 13.0, 14.0]
  same values: true
  table gradient: [0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 10.0, 12.0]
  same gradient: true
```

:::

What the lines show:

- **Bit-identical gradients.** The pick's backward pass writes $-1/8$ into the 8 chosen entries. Part IV's one-hot product multiplies $-1/8$ by a mask of ones and zeros, which gives the same numbers. Both continue through the same `log_softmax`.
- **Values that agree only within a few units in the last place.** Part IV sums 40 products, 32 of them $0\cdot x$. The pick sums 8 numbers. Pairwise summation groups them differently, so the last bit can differ. On this batch it did not. The example prints a check rather than the count, because the count depends on the platform's `exp` and `ln`.
- **The embedding gradient.** Row 4 was chosen twice. Its gradient is the sum of the two weight rows $[1, 2, 3] + [7, 8, 9] = [8, 10, 12]$. Row 1 gets $[4, 5, 6]$, and the unused rows get exactly 0.

## Experiments {#l2-experiments}

- **The other order.** Swap the label check and the `LabelCount` check in `cross_entropy`. Which test fails, and why does the order matter to a user?
- **Cost.** Practice experiment E6 times `gather` against the one-hot product for larger vocabularies.

## Common mistakes and debugging {#l2-mistakes}

**Gathering on axis 1 of the matrix.** `log_p.gather(1, labels)` returns a `[rows, rows]` matrix: every row with every label's column. The loss then sums all of them, and both `values_agree_to_rounding_and_gradients_exactly` and `a_max_kept_in_the_graph_gives_the_same_gradient_up_to_rounding` fail. Pick on the flat axis.

**Using `rows * label + row`.** The row-major flat position is `row * classes + label`. The other formula indexes as if the matrix were stored column by column, and the same two tests fail.

## Completion criteria {#l2-completion}

- [ ] `cargo test -p deriva-train --test loss` passes all 4 tests.
- [ ] My `train_losses` output matches the one above.
- [ ] I can explain why the gradients are identical but the values may not be.

## Next {#l2-next}

[Schedules and Clipping](/course/part-12/implementation/03-schedules-and-clipping) changes the learning rate during training and caps the size of each step.

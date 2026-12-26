---
track: implementation
lesson: Part IV · Implementation lesson 6
status: available
prerequisites:
  - text: "Training and Evaluation"
    link: /course/part-4/theory/07-training-and-evaluation
  - text: "Overfitting and Regularization"
    link: /course/part-4/theory/08-overfitting-and-regularization
companions:
  - text: "Training and Evaluation"
    link: /course/part-4/theory/07-training-and-evaluation
---

# Training Loop

<LessonMeta />

Train with shuffled minibatches, report validation metrics, and restore the best parameters using explicit early stopping. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Train with shuffled minibatches, report validation metrics, and restore the best parameters using explicit early stopping.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Training and Evaluation](/course/part-4/theory/07-training-and-evaluation) | Order minibatch updates and reserve validation/test data correctly. |
| [Overfitting and Regularization](/course/part-4/theory/08-overfitting-and-regularization) | Implement coupled decay and parameter-only early stopping with stated limitations. |

Complete [Optimizers](/course/part-4/implementation/05-optimizers) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  src/data.rs
  src/metrics.rs
  src/synthetic.rs
  src/train.rs
  tests/data.rs
  tests/training.rs
  tests/edge_cases.rs
  examples/nn_training.rs
```

**Overview only:** `Dataset`, `Standardizer`, `train_epoch`, `evaluate`, `fit`, `metrics` and `synthetic::spirals`.

## Step 1 — Expose this stage

The crate root registers the data, metrics, synthetic-data and training modules. It keeps the existing layer and optimizer imports stable as the learner adds training.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Make related helper functions discoverable under paths such as `metrics::predictions` and `synthetic::spirals`. | [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Put the common training names such as `Dataset`, `FitSettings` and `fit` at the crate root. | [Visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| Crate-level doctest | Check that an external caller can import `Layer` and `Linear` and produce shape `[4, 3]` through the public API. | [Kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Putting the implementations inline in `lib.rs` would mix data handling and the training loop into the public API index. Exposing only the module paths would require existing callers to rewrite imports such as `deriva_nn::Linear` and would tie those calls to the layout of the source files.

So that you can run something after each file, start with a crate root that adds only the data module. Save it as `crates/deriva-nn/src/lib.rs` (the `(milestone 1)` in the tab title only marks it as an intermediate version); the milestones below extend it, and Step 5 gives the complete file shown in this table.

::: code-group

```rust [crates/deriva-nn/src/lib.rs (milestone 1)]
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
pub mod adam;
pub mod data;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod optimizer;
pub mod random;
pub mod sequential;
pub mod sgd;

pub use activation::Activation;
pub use adam::{Adam, AdamSettings};
pub use data::{Dataset, Standardizer};
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use optimizer::Optimizer;
pub use random::Random;
pub use sequential::Sequential;
pub use sgd::{Sgd, SgdSettings};
```

:::

## Step 2 — src/data.rs

Bind feature rows to labels, choose disjoint row subsets, and fit preprocessing only on training data.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Vec<usize>` labels beside a feature `Tensor` | Give each feature row one class index while keeping features ready for matrix operations. | [Class labels](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `to_contiguous`, `to_vec`, `extend_from_slice` | Accept views at construction and gather complete logical rows in the requested order, including repeated indices. | [Tensor contiguity](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#contiguous) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `saturating_add` and `ok_or` | Report a one-based requested row count without overflowing the diagnostic at `usize::MAX`. A failed bounds lookup returns the typed error before any slice access. | [Collections and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `get`, `try_fold` with `checked_add`, checked element counts | Reject an invalid row before slicing and catch overflow in split totals or feature counts before indexing or allocation. | [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `shuffle` and row subsets | Deal one shuffled index list into disjoint ranges so features and labels travel together. | [Data splits](/course/part-4/theory/07-training-and-evaluation#data-splits) |
| Separate `fit` and `apply` methods | Measure preprocessing statistics on training data and reuse them unchanged elsewhere. Check the feature width before broadcasting, since a size-one axis could otherwise hide a mismatch. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization), [accidental broadcasting](/course/part-3/theory/05-broadcasting#accidental) |
| `mean_axis(0, true)`, `zip_with`, `sqrt`, `is_finite` | Keep mean and variance at shape `[1, width]` for broadcasting. Reject overflow before taking square roots and use each feature's mean to set its near-constant threshold. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization), [keeping the axis](/course/part-3/theory/07-reductions#keep-dim) |

Independent feature and label shuffles could pair a row with the wrong class. Representing every subset as a tensor view would work for a contiguous range but could not express a shuffled index list with repeats. Fitting a scaler on all rows would let validation and test values influence preprocessing. The fitted scaler uses population variance, which divides by the training row count, and gives a near-constant feature scale 1 so division stays well defined.

::: code-group

```rust [crates/deriva-nn/src/data.rs]
//! Labelled examples, and how to divide and scale them.

use deriva_tensor::{Tensor, TensorError};

use crate::{NnError, Random};

/// Examples as the rows of a matrix, with one class label per row.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    features: Tensor,
    labels: Vec<usize>,
    classes: usize,
}

impl Dataset {
    /// A dataset of labelled rows.
    ///
    /// # Errors
    ///
    /// If the features are not a matrix, there are no examples, the number of
    /// labels differs from the number of rows, a label is not below
    /// `classes`, or a feature is not finite.
    pub fn new(features: Tensor, labels: Vec<usize>, classes: usize) -> Result<Self, NnError> {
        let &[examples, _] = features.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: features.rank(),
            }));
        };
        if examples == 0 {
            return Err(NnError::Zero { what: "examples" });
        }
        if examples != labels.len() {
            let labels = labels.len();
            return Err(NnError::LabelCount { examples, labels });
        }
        if let Some(&label) = labels.iter().find(|&&label| label >= classes) {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        if !features.iter().all(f64::is_finite) {
            return Err(NnError::NotFinite { what: "a feature" });
        }
        Ok(Self {
            features: features.to_contiguous(),
            labels,
            classes,
        })
    }

    /// The examples, one per row.
    pub fn features(&self) -> &Tensor {
        &self.features
    }

    /// The class of each example.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// The number of classes.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The number of examples.
    pub fn examples(&self) -> usize {
        self.labels.len()
    }

    /// The number of features of each example.
    pub fn width(&self) -> usize {
        self.features.shape()[1]
    }

    /// The chosen rows, in the given order.
    ///
    /// # Errors
    ///
    /// [`NnError::NotEnoughExamples`] for a row that does not exist, and
    /// [`NnError::Zero`] if no rows are chosen.
    pub fn subset(&self, rows: &[usize]) -> Result<Self, NnError> {
        let (available, width) = (self.examples(), self.width());
        let values = self.features.to_vec();
        let count = deriva_tensor::shape::element_count(&[rows.len(), width])?;
        let mut data = Vec::with_capacity(count);
        let mut labels = Vec::with_capacity(rows.len());
        for &row in rows {
            let requested = row.saturating_add(1);
            let label = *self.labels.get(row).ok_or(NnError::NotEnoughExamples {
                requested,
                available,
            })?;
            labels.push(label);
            data.extend_from_slice(&values[row * width..requested * width]);
        }
        let features = Tensor::from_vec(data, &[rows.len(), width])?;
        Self::new(features, labels, self.classes)
    }

    /// Shuffles the rows and deals them into parts that share no row.
    ///
    /// # Errors
    ///
    /// [`NnError::NotEnoughExamples`] if the sizes add to more rows than there
    /// are, and [`NnError::Zero`] if a size is 0.
    pub fn split(&self, sizes: &[usize], random: &mut Random) -> Result<Vec<Self>, NnError> {
        let available = self.examples();
        let requested = sizes
            .iter()
            .try_fold(0_usize, |sum, &size| sum.checked_add(size))
            .ok_or(NnError::NotEnoughExamples {
                requested: usize::MAX,
                available,
            })?;
        if requested > available {
            return Err(NnError::NotEnoughExamples {
                requested,
                available,
            });
        }
        let mut order: Vec<usize> = (0..available).collect();
        random.shuffle(&mut order);
        let mut start = 0;
        let mut parts = Vec::new();
        for size in sizes {
            parts.push(self.subset(&order[start..start + size])?);
            start += size;
        }
        Ok(parts)
    }
}

/// Shifts and scales each feature to mean 0 and variance 1.
///
/// Fit it on the training set only, then apply it to every set.
#[derive(Debug, Clone, PartialEq)]
pub struct Standardizer {
    mean: Tensor,
    std: Tensor,
}

impl Standardizer {
    /// Measures the mean and standard deviation of each feature.
    ///
    /// # Errors
    ///
    /// If a tensor operation fails, and [`NnError::NotFinite`] if a mean or
    /// variance overflows (for example for features of ±1e200).
    pub fn fit(data: &Dataset) -> Result<Self, NnError> {
        let x = data.features();
        let mean = x.mean_axis(0, true)?;
        let spread = x.try_sub(&mean)?;
        let variance = spread.try_mul(&spread)?.mean_axis(0, true)?;
        if !mean.iter().chain(variance.iter()).all(f64::is_finite) {
            return Err(NnError::NotFinite {
                what: "standardization statistics",
            });
        }
        // A constant feature has no spread beyond rounding: divide it by 1.
        let std = variance.zip_with(&mean, "standardize", |variance, mean| {
            let std = variance.sqrt();
            if std <= 1e-12 * mean.abs() { 1.0 } else { std }
        })?;
        Ok(Self { mean, std })
    }

    /// The dataset with every feature shifted and scaled.
    ///
    /// # Errors
    ///
    /// If the dataset has another number of features, and
    /// [`NnError::NotFinite`] if a standardized feature is not finite.
    pub fn apply(&self, data: &Dataset) -> Result<Dataset, NnError> {
        if data.width() != self.mean.len() {
            return Err(NnError::Shape {
                op: "standardize",
                expected: vec![data.examples(), self.mean.len()],
                actual: data.features().shape().to_vec(),
            });
        }
        let scaled = data.features().try_sub(&self.mean)?.try_div(&self.std)?;
        Dataset::new(scaled, data.labels().to_vec(), data.classes())
    }
}
```

:::

### Milestone 1: split and standardize a dataset {#milestone-dataset}

Run the data module before writing anything else. Save this short program as `crates/deriva-nn/examples/nn_training.rs`; Step 9 replaces it with the complete training example.

::: code-group

```rust [crates/deriva-nn/examples/nn_training.rs (milestone 1)]
//! A first look at a dataset: rows stay with their labels when split, and
//! the standardizer fitted on training rows is reused for validation rows.
use deriva_nn::{Dataset, NnError, Random, Standardizer};
use deriva_tensor::Tensor;

fn main() -> Result<(), NnError> {
    // Row i is [i, 10i] with label i % 2, so the first column names the row.
    let rows = 6;
    let data = (0..rows)
        .flat_map(|i| [i as f64, 10.0 * i as f64])
        .collect();
    let labels = (0..rows).map(|i| i % 2).collect();
    let all = Dataset::new(Tensor::from_vec(data, &[rows, 2])?, labels, 2)?;
    println!(
        "examples: {}; width: {}; classes: {}",
        all.examples(),
        all.width(),
        all.classes()
    );
    let parts = all.split(&[4, 2], &mut Random::new(3))?;
    for (name, part) in ["train", "validation"].into_iter().zip(&parts) {
        let ids: Vec<f64> = part.features().to_vec().into_iter().step_by(2).collect();
        println!("{name}: rows {ids:?}; labels {:?}", part.labels());
    }
    let scaler = Standardizer::fit(&parts[0])?;
    let scaled = scaler.apply(&parts[1])?.features().to_vec();
    let shown: Vec<String> = scaled.iter().map(|v| format!("{v:.3}")).collect();
    println!("validation, standardized: [{}]", shown.join(", "));
    Ok(())
}
```

:::

Run it from the learner workspace root. Every row keeps its label after the shuffle (odd row numbers have label 1), and the validation rows are scaled with the mean and spread measured on the four training rows, so they need not come out at mean 0:

```bash
cargo run --quiet --example nn_training
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example nn_training]
examples: 6; width: 2; classes: 2
train: rows [1.0, 4.0, 5.0, 2.0]; labels [1, 0, 1, 0]
validation: rows [3.0, 0.0]; labels [1, 0]
validation, standardized: [0.000, 0.000, -1.897, -1.897]
```

:::

## Step 3 — src/metrics.rs

Convert scores into class decisions and summarize mistakes separately from the differentiable loss.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Tensor::to_vec`, `chunks_exact` and row-wise argmax | Read logical rows even for a tensor view. Matrix shape and positive class count give one complete chunk per row. A strict `>` keeps the earliest column among tied scores. | [Tensor contiguity](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#contiguous), [prediction](/course/part-4/theory/07-training-and-evaluation#evaluation) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `is_nan` | Reject unordered scores before the argmax scan. The standalone metric can rank infinities, which training loss rejects. | [Evaluation](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `zip`, `filter`, `count` | Count pairs with the same predicted and true label after verifying that the slices have equal, positive lengths. | [Iterators](/course/part-3/theory/06-element-wise-operations#iterators), [accuracy](/course/part-4/theory/05-loss-functions#metrics) |
| `Vec<Vec<usize>>` | Store integer confusion counts so `counts[actual][predicted]` reads in the documented order. Check both class indices before indexing. | [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |

Taking softmax first would add exponentiation and normalization even though finite logits already determine the largest class score. A flat confusion buffer would also work but would require translating each class pair to an offset. Zipping unchecked inputs would silently ignore unmatched predictions or labels.

The confusion-matrix helper is intended for the small class counts in these exercises. It checks that the two label slices have equal, nonzero lengths, then allocates the dense `classes`-by-`classes` result before checking individual class indices. The quadratic allocation has no preflight size check and can fail before an out-of-range label is reported. An API that accepts arbitrary class counts would need a checked cell and byte budget before allocation, plus a way to report allocation failure.

::: code-group

```rust [crates/deriva-nn/src/metrics.rs]
//! Numbers for people: how often predictions are right, and how they fail.

use deriva_tensor::{Tensor, TensorError};

use crate::NnError;

/// The column of the largest score in each row. Ties go to the first.
///
/// # Errors
///
/// If the scores are not a matrix with at least one column, or a score is NaN.
pub fn predictions(scores: &Tensor) -> Result<Vec<usize>, NnError> {
    let &[_, classes] = scores.shape() else {
        return Err(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: scores.rank(),
        }));
    };
    if classes == 0 {
        return Err(NnError::Zero { what: "classes" });
    }
    if scores.iter().any(f64::is_nan) {
        return Err(NnError::NotFinite { what: "a score" });
    }
    let values = scores.to_vec();
    let best = |row: &[f64]| {
        let mut best = 0;
        for (column, &score) in row.iter().enumerate() {
            if score > row[best] {
                best = column;
            }
        }
        best
    };
    Ok(values.chunks_exact(classes).map(best).collect())
}

/// The fraction of predictions equal to their label.
///
/// # Errors
///
/// If the lengths differ or are 0.
pub fn accuracy(predicted: &[usize], labels: &[usize]) -> Result<f64, NnError> {
    check_lengths(predicted, labels)?;
    let right = predicted.iter().zip(labels).filter(|(p, l)| p == l).count();
    Ok(right as f64 / labels.len() as f64)
}

/// Counts by class: row = true class, column = predicted class.
///
/// # Errors
///
/// If the lengths differ or are 0, or a class is out of range.
pub fn confusion_matrix(
    predicted: &[usize],
    labels: &[usize],
    classes: usize,
) -> Result<Vec<Vec<usize>>, NnError> {
    check_lengths(predicted, labels)?;
    let mut counts = vec![vec![0; classes]; classes];
    for (&p, &l) in predicted.iter().zip(labels) {
        let label = p.max(l);
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        counts[l][p] += 1;
    }
    Ok(counts)
}

fn check_lengths(predicted: &[usize], labels: &[usize]) -> Result<(), NnError> {
    if predicted.len() != labels.len() {
        return Err(NnError::LabelCount {
            examples: predicted.len(),
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    Ok(())
}
```

:::

Milestone 2, after the next step, runs this file.

## Step 4 — src/synthetic.rs

Generate labelled spiral points locally so no download, personal data or external dataset is needed.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Nested range loops and midpoint radii | Give each class exactly `per_class` points. Sampling at the middle of each radial interval avoids placing every arm's first point at the origin. | [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `sin`, `cos`, `TAU` | Convert radius and angle to features `[x, y]`. The fraction of a full turn offsets the arms by equal angles before each turns with radius. | [Floating-point methods and full turns](/course/part-4/theory/09-weight-initialization#rust-random) |
| `&mut Random` and two `normal` calls per point | Let callers choose a reproducible noise stream and draw a separate perturbation for each coordinate. The `noise` argument scales each draw. | [Randomness](/course/part-4/theory/09-weight-initialization#randomness), [experiment streams](/course/part-4/theory/07-training-and-evaluation#reproducibility) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Checked element counts and `Dataset::new` | Validate space for two coordinates per point before reserving storage. Apply the ordinary shape, label and finite-value checks to the generated data. | [Checked counts](/course/part-4/theory/09-weight-initialization#rust-random), [dataset validation](/course/part-4/theory/07-training-and-evaluation#rust-data) |

Three nonoverlapping vertical bands with 60 points each would support the same train, validation and test sizes as the classification example. A linear classifier could assign classes by horizontal position alone. Interleaved spiral arms give the classifier a reason to learn curved decision boundaries, which those bands would leave untested. XOR also exercises nonlinearity, but its four distinct rows are too few for this split. The spiral results describe the formula-generated task and its particular split.

::: code-group

```rust [crates/deriva-nn/src/synthetic.rs]
//! Datasets generated from a formula, so that everyone has the same data.

use deriva_tensor::Tensor;

use crate::{Dataset, NnError, Random};

/// Points on interleaved spiral arms in the plane, one arm per class, with
/// normal noise added to both coordinates. Straight lines cannot separate them.
///
/// # Errors
///
/// [`NnError::Zero`] without points or classes, and
/// [`NnError::InvalidSetting`] for noise that is negative or not finite.
pub fn spirals(
    per_class: usize,
    classes: usize,
    noise: f64,
    random: &mut Random,
) -> Result<Dataset, NnError> {
    for (what, count) in [("points per class", per_class), ("classes", classes)] {
        if count == 0 {
            return Err(NnError::Zero { what });
        }
    }
    if !(noise.is_finite() && noise >= 0.0) {
        let name = "noise";
        return Err(NnError::InvalidSetting { name, value: noise });
    }
    let count = deriva_tensor::shape::element_count(&[per_class, classes, 2])?;
    let mut data = Vec::with_capacity(count);
    let mut labels = Vec::with_capacity(per_class * classes);
    for class in 0..classes {
        let start = std::f64::consts::TAU * class as f64 / classes as f64;
        for point in 0..per_class {
            // Along the arm the radius grows to 1 while the angle turns by 4.
            let t = (point as f64 + 0.5) / per_class as f64;
            let angle = start + 4.0 * t;
            data.push(t * angle.cos() + noise * random.normal());
            data.push(t * angle.sin() + noise * random.normal());
            labels.push(class);
        }
    }
    let features = Tensor::from_vec(data, &[per_class * classes, 2])?;
    Dataset::new(features, labels, classes)
}
```

:::

### Milestone 2: metrics and the spiral dataset {#milestone-metrics}

Expose the two new modules, then run a second short version of the example. Replace `crates/deriva-nn/src/lib.rs` with this version (Step 5 completes it):

::: code-group

```rust [crates/deriva-nn/src/lib.rs (milestone 2)]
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
pub mod adam;
pub mod data;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod metrics;
pub mod optimizer;
pub mod random;
pub mod sequential;
pub mod sgd;
pub mod synthetic;

pub use activation::Activation;
pub use adam::{Adam, AdamSettings};
pub use data::{Dataset, Standardizer};
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use optimizer::Optimizer;
pub use random::Random;
pub use sequential::Sequential;
pub use sgd::{Sgd, SgdSettings};
```

:::

Then replace `crates/deriva-nn/examples/nn_training.rs` with this program, which scores four fixed examples and counts the spiral points; Step 9 replaces it again:

::: code-group

```rust [crates/deriva-nn/examples/nn_training.rs (milestone 2)]
//! Metrics on fixed scores, and the size of the generated spiral dataset.
use deriva_nn::metrics::{accuracy, confusion_matrix, predictions};
use deriva_nn::synthetic::spirals;
use deriva_nn::{NnError, Random};
use deriva_tensor::Tensor;

fn main() -> Result<(), NnError> {
    // Four examples, three class scores each; the largest score wins.
    let scores = Tensor::from_vec(
        vec![
            2.0, 1.0, 0.0, // class 0
            0.0, 3.0, 1.0, // class 1
            1.0, 1.0, 0.5, // a tie between 0 and 1 goes to 0
            0.0, 0.0, 4.0, // class 2
        ],
        &[4, 3],
    )?;
    let predicted = predictions(&scores)?;
    let labels = [0, 1, 2, 2];
    println!("predicted: {predicted:?}; labels: {labels:?}");
    println!("accuracy: {:.3}", accuracy(&predicted, &labels)?);
    println!("confusion (row = true class, column = predicted):");
    for row in confusion_matrix(&predicted, &labels, 3)? {
        println!("  {row:?}");
    }
    let spiral = spirals(60, 3, 0.1, &mut Random::new(7))?;
    let per_class: Vec<usize> = (0..spiral.classes())
        .map(|class| spiral.labels().iter().filter(|&&l| l == class).count())
        .collect();
    println!(
        "spirals: {} examples of width {}; per class {per_class:?}",
        spiral.examples(),
        spiral.width()
    );
    Ok(())
}
```

:::

Run `cargo run --quiet --example nn_training`. Three of the four predictions are right, the tie in the third row goes to class 0, and the spiral generator gives 60 two-feature points per class:

```bash
cargo run --quiet --example nn_training
```

::: code-group

```text [Output of (milestone 2): cargo run --quiet --example nn_training]
predicted: [0, 1, 0, 2]; labels: [0, 1, 2, 2]
accuracy: 0.750
confusion (row = true class, column = predicted):
  [1, 0, 0]
  [0, 1, 0]
  [1, 0, 1]
spirals: 180 examples of width 2; per class [60, 60, 60]
```

:::

## Step 5 — src/train.rs

Keep forward, finite-loss check, zero_grad, backward and update in an inspectable order; keep validation separate.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `&dyn Layer`, `&mut dyn Optimizer` | Reuse one loop for linear layers and networks and for both optimizers. The mutable optimizer borrow allows state to advance with each batch. | [Trait objects](/course/part-4/theory/04-layers-and-networks#rust-layers), [optimizer state](/course/part-4/theory/06-optimizers#rust-state) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `chunks(batch_size)` | Include the final short batch rather than silently dropping examples. | [Explanation](/course/part-4/theory/07-training-and-evaluation#batching) |
| `Var::constant`, `item` and `is_finite` | Mark input features as fixed and extract a valid scalar cross-entropy before clearing gradients or updating parameters. | [Gradient shape](/course/part-3/theory/10-tensor-differentiation#gradient-shape), [training loop](/course/part-4/theory/07-training-and-evaluation#training-loop) |
| Example-weighted sum and `Vec<EpochRecord>` | Accumulate the sum of individual losses by multiplying each batch mean by its row count. Save numbers for later inspection and let each batch graph drop. | [Training loop](/course/part-4/theory/07-training-and-evaluation#training-loop), [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `Option<usize>` and `is_some_and` | Separate disabled stopping from a positive patience count. | [Explanation](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| Shared-storage `Tensor` snapshots and `set_value` | Hold the best parameter values while later updates replace them, then restore those values on the existing parameter handles. | [Early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) |

A simple mean of batch means would give a short final batch as much influence as a full one. Keeping only the last epoch's parameters would discard a better validation epoch when loss rises during patience. A full checkpoint could resume from the selected epoch but would also need optimizer state, gradients and the random stream. This routine restores parameter values for evaluation. Evaluation drops its transient graph without calling backward. Earlier batches remain applied if a later batch returns an error.

::: code-group

```rust [crates/deriva-nn/src/train.rs]
//! The training loop and honest evaluation.

use deriva_tensor::{Tensor, Var};

use crate::loss::cross_entropy;
use crate::metrics::{accuracy, predictions};
use crate::{Dataset, Layer, NnError, Optimizer, Random};

/// How a model does on one dataset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation {
    /// The mean cross-entropy.
    pub loss: f64,
    /// The fraction classified correctly.
    pub accuracy: f64,
}

/// Measures a model. Changes nothing.
///
/// # Errors
///
/// If the model cannot use the data, or produces NaN.
pub fn evaluate(model: &dyn Layer, data: &Dataset) -> Result<Evaluation, NnError> {
    let logits = model.forward(&Var::constant(data.features().clone()))?;
    let loss = cross_entropy(&logits, data.labels())?;
    let predicted = predictions(&logits.value())?;
    Ok(Evaluation {
        loss: finite_loss(&loss)?,
        accuracy: accuracy(&predicted, data.labels())?,
    })
}

/// Updates the model once per batch, going through all examples once in a
/// random order. Returns the mean training loss, each batch measured just
/// before its update.
///
/// # Errors
///
/// [`NnError::NotFinite`] if the loss stops being a finite number; that batch
/// makes no update. [`NnError::Zero`] for a batch size of 0.
pub fn train_epoch(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    data: &Dataset,
    batch_size: usize,
    random: &mut Random,
) -> Result<f64, NnError> {
    if batch_size == 0 {
        let what = "examples in a batch";
        return Err(NnError::Zero { what });
    }
    let mut order: Vec<usize> = (0..data.examples()).collect();
    random.shuffle(&mut order);
    let mut total = 0.0;
    for rows in order.chunks(batch_size) {
        let batch = data.subset(rows)?;
        let logits = model.forward(&Var::constant(batch.features().clone()))?;
        let loss = cross_entropy(&logits, batch.labels())?;
        // The last batch can be smaller, so weight each by its examples.
        total += finite_loss(&loss)? * rows.len() as f64;
        optimizer.zero_grad();
        loss.backward()?;
        optimizer.step()?;
    }
    Ok(total / data.examples() as f64)
}

/// How long to train.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitSettings {
    /// The most passes over the training set.
    pub epochs: usize,
    /// Examples per update.
    pub batch_size: usize,
    /// With `Some(n)`: stop after `n` epochs without a lower validation loss,
    /// and restore the best parameters. With `None`: run every epoch and keep
    /// the last parameters.
    pub patience: Option<usize>,
}

/// One epoch of a training run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpochRecord {
    /// Counted from 1.
    pub epoch: usize,
    /// Mean loss of the epoch's batches, while the model was changing.
    pub train_loss: f64,
    /// The model on the validation set, after the epoch.
    pub validation: Evaluation,
}

/// Trains, measuring the validation set after every epoch. Returns the
/// records of all epochs run.
///
/// # Errors
///
/// As [`train_epoch`] and [`evaluate`]; [`NnError::Zero`] for a patience of 0.
pub fn fit(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    train: &Dataset,
    validation: &Dataset,
    settings: FitSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    if settings.patience == Some(0) {
        return Err(NnError::Zero { what: "patience" });
    }
    let parameters = model.parameters();
    let mut records = Vec::new();
    let mut best = Best::new(&parameters);
    for epoch in 1..=settings.epochs {
        let train_loss = train_epoch(model, optimizer, train, settings.batch_size, random)?;
        let validation = evaluate(model, validation)?;
        records.push(EpochRecord {
            epoch,
            train_loss,
            validation,
        });
        if validation.loss < best.loss {
            best = Best {
                loss: validation.loss,
                epoch,
                values: snapshot(&parameters),
            };
        }
        if settings.patience.is_some_and(|n| epoch - best.epoch >= n) {
            break;
        }
    }
    if settings.patience.is_some() {
        for (parameter, value) in parameters.iter().zip(best.values) {
            parameter.set_value(value)?;
        }
    }
    Ok(records)
}

/// The epoch with the lowest validation loss so far.
struct Best {
    loss: f64,
    epoch: usize,
    values: Vec<Tensor>,
}

impl Best {
    fn new(parameters: &[Var]) -> Self {
        Self {
            loss: f64::INFINITY,
            epoch: 0,
            values: snapshot(parameters),
        }
    }
}

/// Cheap: tensors are immutable and share their storage.
fn snapshot(parameters: &[Var]) -> Vec<Tensor> {
    parameters.iter().map(Var::value).collect()
}

/// The loss as a plain number, or an error if training has blown up.
fn finite_loss(loss: &Var) -> Result<f64, NnError> {
    match loss.value().item() {
        Some(value) if value.is_finite() => Ok(value),
        _ => Err(NnError::NotFinite { what: "the loss" }),
    }
}
```

:::

### The complete crate root {#training-crate-root}

With `train.rs` in place, replace `crates/deriva-nn/src/lib.rs` with the complete version that Step 1 describes. It adds the `train` module and puts the training names at the crate root:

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
pub mod adam;
pub mod data;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod metrics;
pub mod optimizer;
pub mod random;
pub mod sequential;
pub mod sgd;
pub mod synthetic;
pub mod train;

pub use activation::Activation;
pub use adam::{Adam, AdamSettings};
pub use data::{Dataset, Standardizer};
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use optimizer::Optimizer;
pub use random::Random;
pub use sequential::Sequential;
pub use sgd::{Sgd, SgdSettings};
pub use train::{EpochRecord, Evaluation, FitSettings, evaluate, fit, train_epoch};
```

:::

## Step 6 — tests/data.rs

Check row/label pairing, disjoint reproducible splits, noncontiguous feature views, rejected datasets, training-only standardization, constant features and the synthetic spiral formula.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Numbered rows, labels computed with `% 3`, and a `HashSet` | Reconstruct the expected label from the row ID, then count unique IDs across all splits to catch omissions and duplicates. | [HashSet](/course/part-2/theory/08-topological-sorting#hash-set), [data splits](/course/part-4/theory/07-training-and-evaluation#data-splits) |
| `transpose` and explicit row values | Check that subsetting reads the logical row of a noncontiguous view. | [Tensor views](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) |
| Known means and variances | Check that the training data scales to mean zero and variance one, then use a deliberately different row to verify reuse of the fitted statistics. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization) |
| Fixed seeds, zero-noise reference and bounded tolerances | Repeat a split with the same seed and subtract unperturbed spiral coordinates to compare the noise's empirical mean square with the intended scale squared. | [Randomness checks](/course/part-4/theory/09-weight-initialization#checks) |

A shape-only split test could pass after a row was duplicated or paired with the wrong label. Testing the scaler only on its fitting data could pass even if `apply` recalculated statistics on every input. Measuring the spread of the noisy coordinates directly would mix the shape of the spiral with the perturbations.

::: code-group

```rust [crates/deriva-nn/tests/data.rs]
//! Datasets: validation, splitting without leaks, and standardizing.

use std::collections::HashSet;

use deriva_nn::synthetic::spirals;
use deriva_nn::{Dataset, NnError, Random, Standardizer};
use deriva_tensor::Tensor;

/// Row `i` is `[i, 2i]` with label `i % 3`.
fn numbered(n: usize) -> Dataset {
    let data = (0..n).flat_map(|i| [i as f64, 2.0 * i as f64]).collect();
    let features = Tensor::from_vec(data, &[n, 2]).unwrap();
    Dataset::new(features, (0..n).map(|i| i % 3).collect(), 3).unwrap()
}

#[test]
fn a_subset_keeps_rows_and_labels_together() {
    let part = numbered(5).subset(&[4, 1, 1]).unwrap();
    assert_eq!(part.features().to_vec(), [4.0, 8.0, 1.0, 2.0, 1.0, 2.0]);
    assert_eq!(part.labels(), [1, 1, 1]);
    assert_eq!((part.examples(), part.width(), part.classes()), (3, 2, 3));
}

#[test]
fn a_split_shuffles_and_shares_no_row() {
    let data = numbered(30);
    let parts = data.split(&[20, 6, 4], &mut Random::new(1)).unwrap();
    let mut seen = Vec::new();
    for (part, size) in parts.iter().zip([20, 6, 4]) {
        assert_eq!(part.examples(), size);
        for row in 0..size {
            let id = part.features().get(&[row, 0]).unwrap();
            assert_eq!(part.labels()[row], id as usize % 3);
            seen.push(id as usize);
        }
    }
    assert_eq!(seen.iter().collect::<HashSet<_>>().len(), 30);
    assert_ne!(seen, (0..30).collect::<Vec<_>>());
    let again = data.split(&[20, 6, 4], &mut Random::new(1)).unwrap();
    assert_eq!(parts, again);
}

#[test]
fn views_are_accepted_as_features() {
    let features = Tensor::arange(6).reshape(&[2, 3]).unwrap();
    let features = features.transpose(0, 1).unwrap();
    let data = Dataset::new(features, vec![0, 1, 0], 2).unwrap();
    assert_eq!(data.subset(&[1]).unwrap().features().to_vec(), [1.0, 4.0]);
}

#[test]
fn unusable_data_is_refused() {
    let make = |shape: &[usize], labels: Vec<usize>, fill: f64| {
        Dataset::new(Tensor::full(shape, fill).unwrap(), labels, 2).err()
    };
    assert!(make(&[2, 1], vec![0, 1], 0.0).is_none());
    assert!(make(&[2], vec![0, 1], 0.0).is_some());
    let empty = NnError::Zero { what: "examples" };
    assert_eq!(make(&[0, 1], vec![], 0.0), Some(empty));
    let count = NnError::LabelCount {
        examples: 2,
        labels: 1,
    };
    assert_eq!(make(&[2, 1], vec![0], 0.0), Some(count));
    let range = NnError::LabelOutOfRange {
        label: 2,
        classes: 2,
    };
    assert_eq!(make(&[2, 1], vec![0, 2], 0.0), Some(range));
    for bad in [f64::NAN, f64::INFINITY] {
        let not_finite = NnError::NotFinite { what: "a feature" };
        assert_eq!(make(&[2, 1], vec![0, 1], bad), Some(not_finite));
    }
    let data = numbered(3);
    assert!(data.subset(&[3]).is_err());
    assert!(data.subset(&[usize::MAX]).is_err());
    assert!(data.subset(&[]).is_err());
    assert!(data.split(&[2, 2], &mut Random::new(1)).is_err());
    assert!(data.split(&[3, 0], &mut Random::new(1)).is_err());
}

#[test]
fn a_standardizer_uses_only_what_it_was_fitted_on() {
    let train = numbered(5);
    let scaler = Standardizer::fit(&train).unwrap();
    let x = scaler.apply(&train).unwrap().features().clone();
    let mean = x.mean_axis(0, false).unwrap().to_vec();
    let variance = x.map(|v| v * v).mean_axis(0, false).unwrap().to_vec();
    assert!(mean.iter().all(|m| m.abs() < 1e-12));
    assert!(variance.iter().all(|v| (v - 1.0).abs() < 1e-12));
    // Training mean 2 and variance 2 for the first feature.
    let other = Dataset::new(Tensor::full(&[1, 2], 12.0).unwrap(), vec![0], 3).unwrap();
    let scaled = scaler.apply(&other).unwrap().features().to_vec();
    assert!((scaled[0] - 10.0 / 2_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn a_constant_feature_becomes_zero_and_not_nan() {
    let data = Dataset::new(Tensor::full(&[7, 1], 0.1).unwrap(), vec![0; 7], 1).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    assert!(scaled.features().iter().all(|x| x.abs() < 1e-12));
    // A tiny spread around a mean of zero is still a spread, not a constant.
    let tiny = Tensor::from_vec(vec![1e-13, -1e-13], &[2, 1]).unwrap();
    let data = Dataset::new(tiny, vec![0, 1], 2).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    assert_eq!(scaled.features().to_vec(), [1.0, -1.0]);
    // A small spread around a large mean is a spread too.
    let offset = Tensor::from_vec(vec![1000.0, 1000.5, 999.5], &[3, 1]).unwrap();
    let data = Dataset::new(offset, vec![0; 3], 1).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    let variance = scaled.features().map(|x| x * x).mean().unwrap();
    assert!((variance - 1.0).abs() < 1e-12, "{variance}");
    let wide = numbered(2);
    assert!(Standardizer::fit(&data).unwrap().apply(&wide).is_err());
}

#[test]
fn spirals_are_balanced_and_lie_on_their_arms() {
    let data = spirals(10, 3, 0.0, &mut Random::new(1)).unwrap();
    assert_eq!((data.examples(), data.width(), data.classes()), (30, 2, 3));
    for class in 0..3 {
        assert_eq!(data.labels().iter().filter(|&&l| l == class).count(), 10);
    }
    // Point 0 of arm 0: radius 0.05 at angle 0.2.
    let first = data.subset(&[0]).unwrap().features().to_vec();
    assert!((first[0] - 0.05 * 0.2_f64.cos()).abs() < 1e-12);
    assert!((first[1] - 0.05 * 0.2_f64.sin()).abs() < 1e-12);
    // The last point of arm 1 has radius 0.95 and starts a third of a turn on.
    let last = data.subset(&[19]).unwrap().features().to_vec();
    let angle = std::f64::consts::TAU / 3.0 + 4.0 * 0.95;
    assert!((last[0] - 0.95 * angle.cos()).abs() < 1e-12);
    assert!((last[1] - 0.95 * angle.sin()).abs() < 1e-12);
}

#[test]
fn noise_moves_points_by_about_its_size() {
    let make = |noise| spirals(1000, 2, noise, &mut Random::new(1)).unwrap();
    let moved = make(0.1).features().try_sub(make(0.0).features()).unwrap();
    let variance = moved.map(|x| x * x).mean().unwrap();
    assert!((variance - 0.01).abs() < 0.001, "variance {variance}");
    assert!(spirals(0, 2, 0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 0, 0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 2, -0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 2, f64::NAN, &mut Random::new(1)).is_err());
}
```

:::

### Milestone 3: run the data tests {#milestone-data-tests}

Every module now exists, so the crate builds with its complete root. Run the dataset tests you just saved; all eight pass (the order of the `test` lines and the timing can differ):

```bash
cargo test -p deriva-nn --test data
```

::: code-group

```text [Output of (milestone 3): cargo test -p deriva-nn --test data]

running 8 tests
test a_split_shuffles_and_shares_no_row ... ok
test a_standardizer_uses_only_what_it_was_fitted_on ... ok
test a_constant_feature_becomes_zero_and_not_nan ... ok
test a_subset_keeps_rows_and_labels_together ... ok
test unusable_data_is_refused ... ok
test spirals_are_balanced_and_lie_on_their_arms ... ok
test views_are_accepted_as_features ... ok
test noise_moves_points_by_about_its_size ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

The remaining tests and the complete example follow. After each of them, `cargo test -p deriva-nn` checks the new file in context.

## Step 7 — tests/training.rs

Check metrics, last-batch weighting, one-step SGD equivalence, deterministic training, early stopping, evaluation immutability, nonfinite-loss errors and stale-gradient clearing.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Cell<usize>` | Let the optimizer wrapper increment a copyable counter through a shared reference so the test can check the step count separately. | [Interior mutation](/course/part-2/theory/03-computational-graphs#cell) |
| `RefCell<Vec<Vec<f64>>>` | Let a layer with `forward(&self, ...)` append the feature values of each batch before calling the real linear layer. | [Borrow guards](/course/part-2/theory/03-computational-graphs#refcell) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Contradictory validation labels | Force worsening validation and test that best values are restored. | [Explanation](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) |
| A contribution of 1000 added by `backward()` | After the first epoch, add this contribution to the weight's stored gradient. After the next epoch, compare parameter values with a clean model that started that epoch at the same values and used the same shuffle. | [Training loop](/course/part-4/theory/07-training-and-evaluation#training-loop) |
| Very small learning rate | Let each batch produce nearly the same predictions it would under the fixed starting model, so the expected whole-set loss checks weighting without appreciable update drift. | [Batching](/course/part-4/theory/07-training-and-evaluation#batching) |

A convergence test on easy labels could still pass if gradients accumulate between updates. Counting steps alone could miss repeated or skipped rows when the batch count stays the same. Making training and validation labels agree on this simple fixture could leave the final epoch as the best, so a missing restore would then go unnoticed.

::: code-group

```rust [crates/deriva-nn/tests/training.rs]
//! Metrics, batches, evaluation, early stopping and failures.

use std::cell::{Cell, RefCell};

use deriva_nn::metrics::{accuracy, confusion_matrix, predictions};
use deriva_nn::{
    Activation, Dataset, FitSettings, Init, Layer, Linear, NnError, Optimizer, Random, Sequential,
    Sgd, SgdSettings, evaluate, fit, train_epoch,
};
use deriva_tensor::{Tensor, Var};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

/// One feature; class 1 exactly when it is positive.
fn signs(n: usize) -> Dataset {
    let xs: Vec<f64> = (0..n).map(|i| i as f64 - n as f64 / 2.0 + 0.5).collect();
    let labels = xs.iter().map(|&x| usize::from(x > 0.0)).collect();
    Dataset::new(matrix(&xs, &[n, 1]), labels, 2).unwrap()
}

fn sgd(model: &dyn Layer, learning_rate: f64) -> Sgd {
    let settings = SgdSettings {
        learning_rate,
        ..SgdSettings::default()
    };
    Sgd::new(model.parameters(), settings).unwrap()
}

fn zero_model() -> Linear {
    let zeros = |shape: &[usize]| Tensor::zeros(shape).unwrap();
    Linear::from_tensors(zeros(&[1, 2]), zeros(&[2])).unwrap()
}

/// Counts updates and passes them on.
struct Counting<'a> {
    inner: Sgd,
    steps: &'a Cell<usize>,
}

impl Optimizer for Counting<'_> {
    fn parameters(&self) -> &[Var] {
        self.inner.parameters()
    }

    fn step(&mut self) -> Result<(), NnError> {
        self.steps.set(self.steps.get() + 1);
        self.inner.step()
    }
}

/// Remembers every batch it is given.
struct Recording {
    inner: Linear,
    batches: RefCell<Vec<Vec<f64>>>,
}

impl Layer for Recording {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.batches.borrow_mut().push(input.value().to_vec());
        self.inner.forward(input)
    }

    fn parameters(&self) -> Vec<Var> {
        self.inner.parameters()
    }

    fn describe(&self) -> String {
        "Recording".into()
    }
}

#[test]
fn predictions_pick_the_largest_score() {
    let scores = matrix(&[1.0, 3.0, 2.0, -5.0, -9.0, -5.0], &[2, 3]);
    assert_eq!(predictions(&scores).unwrap(), [1, 0]); // a tie goes to the first
    for nan_at in 0..3 {
        let mut values = [1.0, 2.0, 3.0];
        values[nan_at] = f64::NAN;
        assert!(predictions(&matrix(&values, &[1, 3])).is_err());
    }
    assert!(predictions(&Tensor::vector(&[1.0])).is_err());
    assert!(predictions(&Tensor::zeros(&[2, 0]).unwrap()).is_err());
}

#[test]
fn accuracy_and_confusion_count_the_same_mistakes() {
    let (predicted, labels) = ([0, 1, 1, 2], [0, 1, 2, 2]);
    assert_eq!(accuracy(&predicted, &labels).unwrap(), 0.75);
    let counts = confusion_matrix(&predicted, &labels, 3).unwrap();
    assert_eq!(counts, [[1, 0, 0], [0, 1, 0], [0, 1, 1]]);
    assert!(confusion_matrix(&predicted, &labels, 2).is_err());
    assert!(accuracy(&[0], &[0, 1]).is_err());
    assert!(accuracy(&[], &[]).is_err());
}

#[test]
fn an_epoch_uses_every_example_once_in_shuffled_batches() {
    let model = Recording {
        inner: zero_model(),
        batches: RefCell::new(Vec::new()),
    };
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let data = signs(10);
    let mut random = Random::new(1);
    train_epoch(&model, &mut optimizer, &data, 4, &mut random).unwrap();
    let first = model.batches.take();
    assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), [4, 4, 2]);
    assert_eq!(steps.get(), 3);
    let order = first.concat();
    let mut sorted = order.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(sorted, data.features().to_vec());
    assert_ne!(order, sorted);
    train_epoch(&model, &mut optimizer, &data, 4, &mut random).unwrap();
    assert_ne!(model.batches.take().concat(), order);
}

#[test]
fn the_epoch_loss_weights_batches_by_their_size() {
    // With a tiny rate the model barely changes, so the epoch's loss must
    // equal the loss of the whole set, even with batches of 4, 4 and 2.
    let w = Tensor::from_vec(vec![0.3, -0.2], &[1, 2]).unwrap();
    let model = Linear::from_tensors(w, Tensor::vector(&[0.5, 0.0])).unwrap();
    let data = signs(10);
    let expected = evaluate(&model, &data).unwrap().loss;
    let mut optimizer = sgd(&model, 1e-12);
    let loss = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    assert!((loss - expected).abs() < 1e-9, "{loss} {expected}");
}

#[test]
fn a_full_batch_epoch_is_one_step_of_gradient_descent() {
    let data = signs(4); // -1.5, -0.5, 0.5, 1.5
    let model = zero_model();
    let mut optimizer = sgd(&model, 0.1);
    // Stale gradients must not count.
    model
        .forward(&Var::constant(data.features().clone()))
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    let loss = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    assert!((loss - 2_f64.ln()).abs() < 1e-12);
    // p = 1/2 everywhere, so each |x| contributes |x| / 2: mean 0.5.
    let w = model.weight().value().to_vec();
    assert!((w[0] + 0.05).abs() < 1e-12 && (w[1] - 0.05).abs() < 1e-12);
}

#[test]
fn evaluation_reports_loss_and_accuracy_and_changes_nothing() {
    let w = matrix(&[0.0, 2.0], &[1, 2]);
    let model = Linear::from_tensors(w.clone(), Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = Dataset::new(matrix(&[1.0, -1.0, 3.0], &[3, 1]), vec![1, 0, 0], 2).unwrap();
    let result = evaluate(&model, &data).unwrap();
    assert!((result.accuracy - 2.0 / 3.0).abs() < 1e-12);
    let expected = [-2.0, -2.0, 6.0].map(|z: f64| (1.0 + z.exp()).ln());
    assert!((result.loss - expected.iter().sum::<f64>() / 3.0).abs() < 1e-12);
    assert_eq!(model.weight().value(), w);
    assert!(model.parameters().iter().all(|p| p.grad().is_none()));
}

#[test]
fn training_learns_and_repeats_exactly() {
    let run = || {
        let mut random = Random::new(3);
        let sizes = [1, 4, 2];
        let model = Sequential::mlp(&sizes, Activation::Tanh, Init::Xavier, &mut random).unwrap();
        let data = signs(20);
        let mut optimizer = sgd(&model, 0.1);
        let settings = FitSettings {
            epochs: 30,
            batch_size: 5,
            patience: None,
        };
        fit(&model, &mut optimizer, &data, &data, settings, &mut random).unwrap()
    };
    let records = run();
    assert_eq!(records.len(), 30);
    assert_eq!((records[0].epoch, records[29].epoch), (1, 30));
    assert!(records[29].train_loss < 0.2 * records[0].train_loss);
    assert_eq!(records[29].validation.accuracy, 1.0);
    assert_eq!(records, run());
}

/// The validation labels contradict the training labels, so every update
/// makes the validation loss worse.
fn contradicting() -> (Dataset, Dataset) {
    let train = signs(6);
    let flipped = train.labels().iter().map(|l| 1 - l).collect();
    let validation = Dataset::new(train.features().clone(), flipped, 2).unwrap();
    (train, validation)
}

#[test]
fn early_stopping_restores_the_best_parameters() {
    let (train, validation) = contradicting();
    let model = zero_model();
    let settings = FitSettings {
        epochs: 50,
        batch_size: 6,
        patience: Some(3),
    };
    let mut optimizer = sgd(&model, 0.01);
    let mut random = Random::new(1);
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )
    .unwrap();
    // Epoch 1 is the best there is; epochs 2, 3 and 4 bring nothing better.
    assert_eq!(records.len(), 4);
    let restored = evaluate(&model, &validation).unwrap().loss;
    assert_eq!(restored, records[0].validation.loss);

    // A tie is not an improvement: with zero features every loss is equal, so
    // patience counts from the first epoch and training stops after epoch 3.
    let flat = Dataset::new(matrix(&[0.0, 0.0], &[2, 1]), vec![0, 1], 2).unwrap();
    let model = Linear::from_tensors(
        Tensor::zeros(&[1, 2]).unwrap(),
        Tensor::zeros(&[2]).unwrap(),
    )
    .unwrap();
    let mut optimizer = sgd(&model, 0.1);
    let settings = FitSettings {
        epochs: 10,
        batch_size: 2,
        patience: Some(2),
    };
    let records = fit(
        &model,
        &mut optimizer,
        &flat,
        &flat,
        settings,
        &mut Random::new(1),
    )
    .unwrap();
    assert_eq!(records.len(), 3);
}

#[test]
fn without_patience_every_epoch_runs_and_the_last_parameters_stay() {
    let (train, validation) = contradicting();
    let model = zero_model();
    let settings = FitSettings {
        epochs: 8,
        batch_size: 6,
        patience: None,
    };
    let mut optimizer = sgd(&model, 0.01);
    let mut random = Random::new(1);
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )
    .unwrap();
    assert_eq!(records.len(), 8);
    let now = evaluate(&model, &validation).unwrap().loss;
    assert_eq!(now, records[7].validation.loss);
}

#[test]
fn a_loss_that_is_not_finite_stops_training_before_the_update() {
    let weight = matrix(&[f64::NAN, 0.0], &[1, 2]);
    let model = Linear::from_tensors(weight, Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = signs(4);
    let not_finite = NnError::NotFinite {
        what: "shifted logits",
    };
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let result = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1));
    assert_eq!(result, Err(not_finite));
    assert_eq!(steps.get(), 0);
    assert_eq!(model.bias().value().to_vec(), [0.0, 0.0]);
    assert!(evaluate(&model, &data).is_err());

    // Finite logits can still give a loss that overflows when the examples are
    // summed: each loss here is 1.7e308.
    let weight = matrix(&[0.0, -1.7e308], &[1, 2]);
    let model = Linear::from_tensors(weight, Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = Dataset::new(matrix(&[1.0, 1.0], &[2, 1]), vec![1, 1], 2).unwrap();
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let result = train_epoch(&model, &mut optimizer, &data, 2, &mut Random::new(1));
    assert_eq!(result, Err(NnError::NotFinite { what: "the loss" }));
    assert_eq!(steps.get(), 0);
}

#[test]
fn impossible_settings_are_reported() {
    let (model, data) = (zero_model(), signs(4));
    let mut optimizer = sgd(&model, 0.1);
    let mut random = Random::new(1);
    assert!(train_epoch(&model, &mut optimizer, &data, 0, &mut random).is_err());
    let settings = FitSettings {
        epochs: 1,
        batch_size: 2,
        patience: Some(0),
    };
    let result = fit(&model, &mut optimizer, &data, &data, settings, &mut random);
    assert_eq!(result.err(), Some(NnError::Zero { what: "patience" }));
}

#[test]
fn every_batch_clears_the_previous_batchs_gradient() {
    let model = zero_model();
    let data = signs(4);
    let mut optimizer = sgd(&model, 0.1);
    train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    // Carry a deliberately enormous stale gradient into a second epoch.
    model.weight().mul_scalar(1000.0).sum().backward().unwrap();
    let original = model.weight().value();
    let reference = Linear::from_tensors(original, model.bias().value()).unwrap();
    let mut clean_optimizer = sgd(&reference, 0.1);
    train_epoch(
        &reference,
        &mut clean_optimizer,
        &data,
        2,
        &mut Random::new(9),
    )
    .unwrap();
    train_epoch(&model, &mut optimizer, &data, 2, &mut Random::new(9)).unwrap();
    assert_eq!(model.weight().value(), reference.weight().value());
    assert_eq!(model.bias().value(), reference.bias().value());
}
```

:::

After copying it, run `cargo test -p deriva-nn` to check this file in context; Step 9 gives the complete example and its exact output.

## Step 8 — tests/edge_cases.rs

Regress previously observed errors at public boundaries: size overflow, empty explicit layers, nonleaf optimizer parameters, overflowing split counts and nonfinite standardization statistics.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `usize::MAX` sizes | Exercise checked arithmetic before allocation can begin. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) |
| `matches!` on the initializer's nested error | Require the public `SizeOverflow` variant and allow its diagnostic fields to vary. | [Error variants](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| Mixed leaf and computed `Var` constructor inputs | Verify both optimizers reject the computed parameter while the leaf still holds its original value. | [Optimizer validation](/course/part-4/theory/06-optimizers#validation) |
| Zero-width and zero-output shapes | Exercise each invalid dimension independently with a bias of the matching output size. | [Layer shapes](/course/part-4/theory/04-layers-and-networks#shape-trace) |
| Large finite features of opposite signs | Pass the dataset's finite-input check and trigger overflow when the standardizer squares deviations. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization) |

Ordinary-size fixtures leave checked count arithmetic unexercised. A panic expectation could pass if indexing or allocation failed elsewhere and would miss the initializer's typed error contract. Feeding NaN to the standardizer test would fail at dataset construction and never exercise its variance check.

::: code-group

```rust [crates/deriva-nn/tests/edge_cases.rs]
//! Regression coverage for validation at API boundaries.
use deriva_nn::{Adam, AdamSettings, Init, Linear, NnError, Random, Sgd, SgdSettings};
use deriva_tensor::{Tensor, TensorError, Var};

#[test]
fn initializer_reports_size_overflow_before_sampling() {
    let error = Init::He.sample(usize::MAX, 2, &mut Random::new(1)).err();
    assert!(matches!(
        error,
        Some(NnError::Tensor(TensorError::SizeOverflow { .. }))
    ));
}

#[test]
fn explicit_layers_refuse_empty_dimensions() {
    for shape in [[0, 2], [2, 0]] {
        assert!(
            Linear::from_tensors(
                Tensor::zeros(&shape).unwrap(),
                Tensor::zeros(&[shape[1]]).unwrap()
            )
            .is_err()
        );
    }
}

#[test]
fn optimizers_refuse_computed_parameters_before_updating_anything() {
    let leaf = Var::new(Tensor::scalar(2.0));
    let computed = leaf.mul_scalar(2.0);
    assert!(Sgd::new(vec![leaf.clone(), computed.clone()], SgdSettings::default()).is_err());
    assert!(Adam::new(vec![leaf.clone(), computed], AdamSettings::default()).is_err());
    assert_eq!(leaf.value().item(), Some(2.0));
}

#[test]
fn one_hot_reports_shape_overflow() {
    assert!(deriva_nn::loss::one_hot(&[0, 0], usize::MAX).is_err());
    // The count fits in usize, but that many f64s would not fit in memory.
    assert!(matches!(
        deriva_nn::loss::one_hot(&[0], usize::MAX / 8),
        Err(NnError::Tensor(TensorError::SizeOverflow { .. }))
    ));
}

#[test]
fn splitting_reports_count_overflow() {
    let data = deriva_nn::Dataset::new(Tensor::zeros(&[1, 1]).unwrap(), vec![0], 1).unwrap();
    assert!(data.split(&[usize::MAX, 1], &mut Random::new(1)).is_err());
}

#[test]
fn synthetic_data_reports_shape_overflow() {
    assert!(deriva_nn::synthetic::spirals(usize::MAX, 2, 0.0, &mut Random::new(1)).is_err());
}

#[test]
fn overflowing_standardization_does_not_turn_huge_features_into_zero() {
    let x = Tensor::from_vec(vec![1e308, -1e308], &[2, 1]).unwrap();
    let data = deriva_nn::Dataset::new(x, vec![0, 1], 2).unwrap();
    assert!(deriva_nn::Standardizer::fit(&data).is_err());
}
```

:::

After copying it, run `cargo test -p deriva-nn` to check this file in context; Step 9 gives the complete example and its exact output.

## Step 9 — Run and inspect

The example has four rows and batch size three, so the last batch has one row. The reported epoch training loss is an average of losses evaluated at changing parameters; validation loss uses one final parameter snapshot. They are different measurements.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `fn main() -> Result<(), NnError>` and `?` | Return shape, dataset or training errors directly through the example's entry point. | [Error handling](/course/theory/08-rust-building-blocks) |
| `iter().map(...).collect()` and `usize::from(v > 0.0)` | Build one label per feature value in the same order. The Boolean expression becomes class 1 for positive values and class 0 otherwise. | [Rust iterators](/course/part-3/theory/06-element-wise-operations#iterators), [class labels](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| Zero-valued `Linear`, default `Sgd` and `Random::new(3)` | Start both class logits equal, apply the lesson's default SGD update and replay the same batch ordering on the same setup. | [Optimizers](/course/part-4/theory/06-optimizers#sgd), [reproducibility](/course/part-4/theory/07-training-and-evaluation#reproducibility) |
| `Dataset`, `fit`, `evaluate` and `println!` | Keep the validation rows separate and print their before/after loss to six decimals. | [Training loop](/course/part-4/theory/07-training-and-evaluation#training-loop), [evaluation](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `Dataset::examples`, `FitSettings` and `usize::div_ceil` | Count one update per batch, including a short final batch. `FitSettings` implements `Copy`, so the example uses the same batch size after `fit` returns successfully and has validated that size. | [Batching](/course/part-4/theory/07-training-and-evaluation#batching), [`usize::div_ceil` documentation](https://doc.rust-lang.org/std/primitive.usize.html#method.div_ceil) |

Hard-coding two label lists would let the labels drift out of sync when a feature value changes sign. Using one full batch would eliminate the short batch this example is meant to exercise. Ordinary integer division would round four rows divided by three down to one, omitting that short batch from the count. Hard-coding two updates would leave the display wrong when you change the batch size. Reusing the training rows for validation would hide the separation between the two datasets.

::: code-group

```rust [crates/deriva-nn/examples/nn_training.rs]
//! A full training loop, with a separate validation set.
use deriva_nn::{
    Dataset, FitSettings, Layer, Linear, NnError, Random, Sgd, SgdSettings, evaluate, fit,
};
use deriva_tensor::Tensor;
fn data(values: &[f64]) -> Result<Dataset, NnError> {
    let labels = values.iter().map(|&v| usize::from(v > 0.0)).collect();
    Dataset::new(
        Tensor::from_vec(values.to_vec(), &[values.len(), 1])?,
        labels,
        2,
    )
}
fn main() -> Result<(), NnError> {
    let train = data(&[-2.0, -1.0, 1.0, 2.0])?;
    let validation = data(&[-1.5, -0.5, 0.5, 1.5])?;
    let model = Linear::from_tensors(Tensor::zeros(&[1, 2])?, Tensor::zeros(&[2])?)?;
    let mut optimizer = Sgd::new(model.parameters(), SgdSettings::default())?;
    println!("before: {:.6}", evaluate(&model, &validation)?.loss);
    let settings = FitSettings {
        epochs: 40,
        batch_size: 3,
        patience: None,
    };
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut Random::new(3),
    )?;
    let updates_per_epoch = train.examples().div_ceil(settings.batch_size);
    println!(
        "epochs: {}; updates per epoch: {updates_per_epoch}",
        records.len()
    );
    let result = evaluate(&model, &validation)?;
    println!(
        "validation loss: {:.6}; accuracy: {:.3}",
        result.loss, result.accuracy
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
cargo run --quiet --example nn_training
```

::: code-group

```text [Output of: cargo run --quiet --example nn_training]
before: 0.693147
epochs: 40; updates per epoch: 2
validation loss: 0.141838; accuracy: 1.000
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/data.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/edge_cases.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `tests/loss.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/optimizer.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/training.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Change batch size from three to four. Predict the number of updates, then compare validation loss after 40 epochs. This changes the number of updates as well as the noise, so do not attribute the difference solely to stochasticity.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

Keep labels attached to rows when shuffling. Fit the scaler on training data only. If early stopping restores parameters and you continue fitting, construct a new optimizer; its moments have not been restored.

Set `batch_size: 0` in `examples/nn_training.rs` and run `cargo run --quiet --example nn_training`. The training loop rejects the setting before creating batches:

> `Error: Zero { what: "examples in a batch" }`

Restore the size of three so that each batch can advance the loop.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [XOR Experiment](/course/part-4/implementation/07-xor-experiment).

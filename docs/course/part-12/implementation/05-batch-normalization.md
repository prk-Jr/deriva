---
track: implementation
lesson: Part XII · Implementation lesson 5
status: available
prerequisites:
  - text: Batch Normalization
    link: /course/part-12/theory/05-batch-normalization
  - text: Training Modes and Dropout
    link: /course/part-12/implementation/04-training-modes-and-dropout
  - text: The Transformer Block
    link: /course/part-10/implementation/03-transformer-block
companions:
  - text: Batch Normalization
    link: /course/part-12/theory/05-batch-normalization
---

# Batch Normalization in Code

<LessonMeta />

Add batch normalization:

- **In training,** each channel is normalized with the mean and variance of the current batch, and running averages of those statistics are updated.
- **In evaluation,** the running averages are used and nothing changes.
- **For images,** one channel covers every pixel of every image in the batch, using Part IX's channels-first rows.

The square root is lesson 1's `Var::sqrt`. Continue in the workspace of [Training Modes and Dropout](/course/part-12/implementation/04-training-modes-and-dropout).

## Learning objective {#l5-objective}

Build `BatchNorm` and `RunningStats`. Show by tests that:

- training-mode gradients flow through the batch statistics, and match finite differences;
- evaluation-mode outputs do not depend on the rest of the batch, while training-mode outputs do;
- the running statistics move by the momentum, with an unbiased variance;
- a training batch with one value per channel is an error.

## Before you start {#l5-before}

| Theory | Used for |
| --- | --- |
| [Columns, not rows](/course/part-12/theory/05-batch-normalization#t5-axes) | `sum_axis(0, …)` where layer norm used axis 1. |
| [The formula](/course/part-12/theory/05-batch-normalization#t5-formula) | `normalize_batch`. |
| [Gradients through batch statistics](/course/part-12/theory/05-batch-normalization#t5-gradient) | Why the finite-difference test is non-trivial. |
| [Running statistics](/course/part-12/theory/05-batch-normalization#t5-running) | The momentum, the $N/(N-1)$ factor and the one-row error. |
| [Channels in a CNN](/course/part-12/theory/05-batch-normalization#t5-channels) | `BatchNorm::channels` and the two reshapes. |
| [State that is not a parameter](/course/part-12/theory/05-batch-normalization#t5-state) | `RunningStats` outside `parameters()`. |

## What you will build {#l5-build}

```text
crates/deriva-train/
  src/batch_norm.rs           BatchNormSettings, RunningStats, BatchNorm
  src/lib.rs                  (replaced, final)
  tests/batch_norm.rs
  examples/train_batch_norm.rs
```

**Overview only:**

```rust
pub struct BatchNormSettings { pub epsilon: f64, pub momentum: f64 }   // 1e-5 and 0.1
impl RunningStats {
    pub fn mean(&self) -> Tensor;
    pub fn variance(&self) -> Tensor;
    pub fn snapshot(&self) -> (Tensor, Tensor);
    pub fn restore(&self, snapshot: (Tensor, Tensor)) -> Result<(), NnError>;
}
impl BatchNorm {
    pub fn new(features: usize, mode: &Mode, settings: BatchNormSettings) -> Result<Self, NnError>;
    pub fn channels(channels: usize, positions: usize, mode: &Mode, settings: BatchNormSettings)
        -> Result<Self, NnError>;
    pub fn stats(&self) -> RunningStats;
}
impl Layer for BatchNorm { /* parameters: gain and shift */ }
```

## Step 1 — src/batch_norm.rs, first version {#l5-first}

Training mode only: normalize each column of a `[rows, features]` batch over its rows, then apply a gain and a shift. This is Part X's `LayerNorm` turned through 90 degrees. The means are over axis 0 instead of axis 1, and $1/\sqrt{\cdot}$ uses the new `sqrt` instead of `exp(-½ ln(·))`. Save it as `crates/deriva-train/src/batch_norm.rs`. Step 4 replaces it.

::: code-group

```rust [crates/deriva-train/src/batch_norm.rs (milestone 1)]
//! Batch normalization: each column rescaled with the statistics of its batch.
//! First version: training mode only, no running statistics.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

/// Normalizes each column of a `[rows, features]` batch to mean 0 and
/// variance 1 over the rows, then multiplies by a learned gain and adds a
/// learned shift (both `[features]`).
pub struct BatchNorm {
    gain: Var,
    shift: Var,
    epsilon: f64,
}

impl BatchNorm {
    /// Gain 1 and shift 0 for `features` columns.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no features, and [`NnError::InvalidSetting`]
    /// unless epsilon is positive and finite.
    pub fn new(features: usize, epsilon: f64) -> Result<Self, NnError> {
        if features == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        if !(epsilon.is_finite() && epsilon > 0.0) {
            let name = "epsilon";
            return Err(NnError::InvalidSetting {
                name,
                value: epsilon,
            });
        }
        Ok(Self {
            gain: Var::new(Tensor::ones(&[features])?),
            shift: Var::new(Tensor::zeros(&[features])?),
            epsilon,
        })
    }
}

impl Layer for BatchNorm {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let features = self.gain.shape()[0];
        let shape = input.shape();
        if shape.len() != 2 || shape[1] != features {
            return Err(NnError::Shape {
                op: "batch norm input",
                expected: vec![shape.first().copied().unwrap_or(0), features],
                actual: shape,
            });
        }
        let n = shape[0];
        if n < 2 {
            return Err(NnError::NotEnoughExamples {
                requested: 2,
                available: n,
            });
        }
        let mean = input.sum_axis(0, true)?.mul_scalar(1.0 / n as f64);
        let centered = input.try_sub(&mean)?;
        let variance = centered
            .try_mul(&centered)?
            .sum_axis(0, true)?
            .mul_scalar(1.0 / n as f64);
        let normalized = centered.try_div(&variance.add_scalar(self.epsilon).sqrt())?;
        Ok(normalized.try_mul(&self.gain)?.try_add(&self.shift)?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gain.clone(), self.shift.clone()]
    }

    fn describe(&self) -> String {
        format!("BatchNorm {}", self.gain.shape()[0])
    }
}
```

:::

## Step 2 — src/lib.rs, milestone version {#l5-lib-m1}

::: code-group

```rust [crates/deriva-train/src/lib.rs (milestone 1)]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod batch_norm;
pub mod clip;
pub mod dropout;
pub mod fit;
pub mod loss;
pub mod mode;
pub mod schedule;
pub mod scheduled;

pub use batch_norm::BatchNorm;
pub use clip::{clip_gradient_norm, gradient_norm};
pub use dropout::Dropout;
pub use fit::{RunSettings, fit_with_mode};
pub use loss::cross_entropy;
pub use mode::{Mode, Phase};
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};
```

:::

## Step 3 — A first example {#l5-example-m1}

The batch $\begin{bmatrix}1&10\\2&20\\3&30\\4&40\end{bmatrix}$. Column 2 is ten times column 1, so both normalize to the same numbers. The second line checks a property of the gradient: shifting a whole column by a constant changes nothing after normalization, so the gradient of each column adds up to 0.

::: code-group

```rust [crates/deriva-train/examples/train_batch_norm.rs (milestone 1)]
//! Batch normalization of a hand-checkable batch, training mode only.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::BatchNorm;

fn main() -> Result<(), NnError> {
    let batch = Var::new(Tensor::from_vec(
        vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        &[4, 2],
    )?);
    let norm = BatchNorm::new(2, 1e-5)?;
    let y = norm.forward(&batch)?;
    for row in y.value().to_vec().chunks(2) {
        println!("[{:.4}, {:.4}]", row[0], row[1]);
    }
    // Each column's gradients add up to 0: adding a constant to a column
    // does not change its normalized values.
    let weights = Var::constant(Tensor::from_vec((1..=8).map(f64::from).collect(), &[4, 2])?);
    y.try_mul(&weights)?.sum().backward()?;
    let grad = batch.grad().unwrap();
    let sums = grad.sum_axis(0, false)?;
    let zero = sums.iter().all(|s| s.abs() < 1e-12);
    println!("each column of the input gradient adds up to 0 (within 1e-12): {zero}");
    Ok(())
}
```

:::

### Milestone 1: one batch, normalized {#l5-milestone}

```bash
cargo run --quiet --example train_batch_norm
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example train_batch_norm]
[-1.3416, -1.3416]
[-0.4472, -0.4472]
[0.4472, 0.4472]
[1.3416, 1.3416]
each column of the input gradient adds up to 0 (within 1e-12): true
```

:::

By hand, for column 1:

- the mean is 2.5;
- the deviations are $\pm1.5$ and $\pm0.5$;
- the variance is $(2.25+0.25+0.25+2.25)/4 = 1.25$;
- so the outputs are $\pm 1.5/\sqrt{1.25+10^{-5}} \approx \pm1.3416$ and $\pm0.4472$.

These are the same numbers Part X's layer norm gave for the *row* $[1, 2, 3, 4]$.

## Step 4 — src/batch_norm.rs, complete {#l5-complete}

The complete layer adds three things.

1. **Running statistics** in a shared `RunningStats` handle. In each training-mode pass, inside `normalize_batch`, once the batch's normalized values have been computed (and before the gain, shift and reshape back):
   - mean ← $(1-m)\cdot$mean $+\ m\cdot\mu_B$;
   - variance ← $(1-m)\cdot$variance $+\ m\cdot\sigma^2_B\cdot N/(N-1)$.
2. **The evaluation path**, which normalizes with the running statistics as constants.
3. **The channel layout.** An input of `[rows, C·P]`, with each channel's $P$ values side by side, is reshaped to `[rows·P, C]`, normalized column by column and reshaped back.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Rc<RefCell<(Tensor, Tensor)>>` inside `RunningStats` | `forward(&self)` must update the statistics, and a caller may hold a handle to them (for example to snapshot them). Shared ownership plus run-time borrow checking. | [Rust: statistics behind `&self`](/course/part-12/theory/05-batch-normalization#t5-rust) |
| `mean.value()` and `variance.value()` in the update | The update uses the numbers, not the graph. Keeping graph nodes in the statistics would make every later batch's graph grow. | [Running statistics](/course/part-12/theory/05-batch-normalization#t5-running) |
| `n as f64 / (n - 1) as f64` | **Bessel's correction**: the batch's variance (divided by $N$) is a biased estimate of the population's. The running estimate uses $N-1$. | [Running statistics](/course/part-12/theory/05-batch-normalization#t5-running) |
| `element_count(&[channels, positions])` in the constructor | Checks that the input width fits in `usize` once, so `forward` cannot overflow multiplying them. A test asks for `usize::MAX / 2 + 2` positions and gets an error. | [Tensor shapes](/course/part-3/theory/02-tensor-shapes-and-dimensions) |
| `NnError::NotEnoughExamples` for $N < 2$ | One value per channel has no variance and $N-1 = 0$. A batch of one *image* is fine when it has several pixels. | [Running statistics](/course/part-12/theory/05-batch-normalization#t5-running) |
| `reshape([rows, c, p])`, `transpose(1, 2)`, `reshape([rows·p, c])` | Puts every value of one channel in one column. `Tensor::reshape` copies a non-contiguous view, and the backward rules of `Reshape` and `Transpose` undo each step. | [Channels in a CNN](/course/part-12/theory/05-batch-normalization#t5-channels) |
| `Var::constant` for the running statistics | In evaluation they are data. No gradient flows into them. | [State that is not a parameter](/course/part-12/theory/05-batch-normalization#t5-state) |
| Renamed helpers `channels_as_columns` and `columns_as_channels` | Clippy's `wrong_self_convention` rejects a method named `from_*` that takes `&self`. | — |

**Alternatives not chosen.**

- *Statistics as `Var` parameters.* `parameters()` would hand them to the optimizer, whose `step` would then fail with `MissingGradient` because nothing differentiates them.
- *Updating the statistics before computing the normalized values.* An error while computing them would then leave changed statistics behind. The update comes after them. The gain, shift and reshape that follow cannot fail once `forward` has checked the input's shape.
- *A separate layer type for images.* One code path with `positions = 1` for features keeps the tests in one place.

::: code-group

```rust [crates/deriva-train/src/batch_norm.rs]
//! Batch normalization: each channel rescaled with the statistics of its batch.

use std::cell::RefCell;
use std::rc::Rc;

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

use crate::mode::{Mode, Phase};

/// Settings of [`BatchNorm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchNormSettings {
    /// Added to the variance before the square root; positive.
    pub epsilon: f64,
    /// The weight of each new batch in the running statistics, above 0 and
    /// at most 1. Optimizer momentum is the weight of the *old* value.
    pub momentum: f64,
}

impl Default for BatchNormSettings {
    fn default() -> Self {
        Self {
            epsilon: 1e-5,
            momentum: 0.1,
        }
    }
}

/// The running mean and variance of a [`BatchNorm`] layer, one per channel.
///
/// They are state, not parameters: training never adjusts them, they are
/// not in [`Layer::parameters`], and an optimizer never sees them. Cloning
/// gives another handle to the same numbers.
#[derive(Debug, Clone)]
pub struct RunningStats {
    values: Rc<RefCell<(Tensor, Tensor)>>,
}

impl RunningStats {
    /// The running mean, `[channels]`.
    pub fn mean(&self) -> Tensor {
        self.values.borrow().0.clone()
    }

    /// The running variance, `[channels]`.
    pub fn variance(&self) -> Tensor {
        self.values.borrow().1.clone()
    }

    /// A copy of both, to restore later. Cheap: tensors share storage.
    pub fn snapshot(&self) -> (Tensor, Tensor) {
        self.values.borrow().clone()
    }

    /// Puts back a snapshot.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] unless both tensors have the current shapes.
    pub fn restore(&self, snapshot: (Tensor, Tensor)) -> Result<(), NnError> {
        let shape = self.mean().shape().to_vec();
        for t in [&snapshot.0, &snapshot.1] {
            if t.shape() != shape {
                return Err(NnError::Shape {
                    op: "running statistics",
                    expected: shape,
                    actual: t.shape().to_vec(),
                });
            }
        }
        self.values.replace(snapshot);
        Ok(())
    }
}

/// Normalizes each channel to mean 0 and variance 1, then multiplies by a
/// learned gain and adds a learned shift (both `[channels]`).
///
/// Inputs are rank-2 batches with `channels * positions` columns, channel by
/// channel (Part IX's channels-first image rows); `positions` is 1 for a
/// layer of features. In [`Phase::Train`] the statistics are those of the
/// batch, over all its rows and positions, and the running statistics are
/// updated. In [`Phase::Eval`] the running statistics are used.
pub struct BatchNorm {
    gain: Var,
    shift: Var,
    stats: RunningStats,
    channels: usize,
    positions: usize,
    settings: BatchNormSettings,
    mode: Mode,
}

impl BatchNorm {
    /// Batch normalization of `features` columns.
    ///
    /// # Errors
    ///
    /// As [`BatchNorm::channels`].
    pub fn new(features: usize, mode: &Mode, settings: BatchNormSettings) -> Result<Self, NnError> {
        Self::channels(features, 1, mode, settings)
    }

    /// Batch normalization of `channels` channels of `positions` values each.
    /// Gain 1, shift 0, running mean 0 and running variance 1.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels or positions,
    /// [`deriva_tensor::TensorError::SizeOverflow`] (inside [`NnError::Tensor`])
    /// if `channels * positions` is too large, and
    /// [`NnError::InvalidSetting`] unless epsilon is positive and finite and
    /// momentum is above 0 and at most 1.
    pub fn channels(
        channels: usize,
        positions: usize,
        mode: &Mode,
        settings: BatchNormSettings,
    ) -> Result<Self, NnError> {
        for (what, count) in [("channels", channels), ("positions", positions)] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        // The input width, checked now so that `forward` cannot overflow.
        deriva_tensor::shape::element_count(&[channels, positions])?;
        let BatchNormSettings { epsilon, momentum } = settings;
        if !(epsilon.is_finite() && epsilon > 0.0) {
            let name = "epsilon";
            return Err(NnError::InvalidSetting {
                name,
                value: epsilon,
            });
        }
        if !(momentum > 0.0 && momentum <= 1.0) {
            let name = "batch-norm momentum";
            return Err(NnError::InvalidSetting {
                name,
                value: momentum,
            });
        }
        let stats = (Tensor::zeros(&[channels])?, Tensor::ones(&[channels])?);
        Ok(Self {
            gain: Var::new(Tensor::ones(&[channels])?),
            shift: Var::new(Tensor::zeros(&[channels])?),
            stats: RunningStats {
                values: Rc::new(RefCell::new(stats)),
            },
            channels,
            positions,
            settings,
            mode: mode.clone(),
        })
    }

    /// A handle to the running statistics.
    pub fn stats(&self) -> RunningStats {
        self.stats.clone()
    }

    /// The learned gain, `[channels]`.
    pub fn gain(&self) -> &Var {
        &self.gain
    }

    /// The learned shift, `[channels]`.
    pub fn shift(&self) -> &Var {
        &self.shift
    }

    /// `[rows, C * P]` to `[rows * P, C]`: one column per channel.
    fn channels_as_columns(&self, input: &Var, rows: usize) -> Result<Var, NnError> {
        let (c, p) = (self.channels, self.positions);
        if p == 1 {
            return Ok(input.clone());
        }
        let by_channel = input.reshape(&[rows, c, p])?.transpose(1, 2)?;
        Ok(by_channel.reshape(&[rows * p, c])?)
    }

    /// The reverse of [`BatchNorm::channels_as_columns`].
    fn columns_as_channels(&self, columns: &Var, rows: usize) -> Result<Var, NnError> {
        let (c, p) = (self.channels, self.positions);
        if p == 1 {
            return Ok(columns.clone());
        }
        let by_position = columns.reshape(&[rows, p, c])?.transpose(1, 2)?;
        Ok(by_position.reshape(&[rows, c * p])?)
    }

    /// Normalizes with the batch's statistics, then updates the running ones.
    fn normalize_batch(&self, x: &Var) -> Result<Var, NnError> {
        let n = x.shape()[0];
        if n < 2 {
            // One value per channel has no variance.
            return Err(NnError::NotEnoughExamples {
                requested: 2,
                available: n,
            });
        }
        let mean = x.sum_axis(0, true)?.mul_scalar(1.0 / n as f64);
        let centered = x.try_sub(&mean)?;
        let variance = centered
            .try_mul(&centered)?
            .sum_axis(0, true)?
            .mul_scalar(1.0 / n as f64);
        let normalized = centered.try_div(&variance.add_scalar(self.settings.epsilon).sqrt())?;

        let m = self.settings.momentum;
        let shape = [self.channels];
        let (old_mean, old_variance) = self.stats.snapshot();
        let batch_mean = mean.value().reshape(&shape)?;
        // n / (n - 1) turns the batch's variance into an unbiased estimate.
        let batch_variance = variance
            .value()
            .reshape(&shape)?
            .mul_scalar(n as f64 / (n - 1) as f64);
        self.stats.values.replace((
            old_mean
                .mul_scalar(1.0 - m)
                .try_add(&batch_mean.mul_scalar(m))?,
            old_variance
                .mul_scalar(1.0 - m)
                .try_add(&batch_variance.mul_scalar(m))?,
        ));
        Ok(normalized)
    }

    /// Normalizes with the running statistics, as constants.
    fn normalize_running(&self, x: &Var) -> Result<Var, NnError> {
        let shape = [1, self.channels];
        let (mean, variance) = self.stats.snapshot();
        let mean = Var::constant(mean.reshape(&shape)?);
        let std = variance.add_scalar(self.settings.epsilon).sqrt();
        Ok(x.try_sub(&mean)?
            .try_div(&Var::constant(std.reshape(&shape)?))?)
    }
}

impl Layer for BatchNorm {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let width = self.channels * self.positions;
        let shape = input.shape();
        if shape.len() != 2 || shape[1] != width {
            return Err(NnError::Shape {
                op: "batch norm input",
                expected: vec![shape.first().copied().unwrap_or(0), width],
                actual: shape,
            });
        }
        let columns = self.channels_as_columns(input, shape[0])?;
        let normalized = match self.mode.phase() {
            Phase::Train => self.normalize_batch(&columns)?,
            Phase::Eval => self.normalize_running(&columns)?,
        };
        let scaled = normalized.try_mul(&self.gain)?.try_add(&self.shift)?;
        self.columns_as_channels(&scaled, shape[0])
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gain.clone(), self.shift.clone()]
    }

    fn describe(&self) -> String {
        if self.positions == 1 {
            format!("BatchNorm {}", self.channels)
        } else {
            format!("BatchNorm {} channels x {}", self.channels, self.positions)
        }
    }
}
```

:::

## Step 5 — src/lib.rs, complete {#l5-lib}

The crate root in its final form.

::: code-group

```rust [crates/deriva-train/src/lib.rs]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod batch_norm;
pub mod clip;
pub mod dropout;
pub mod fit;
pub mod loss;
pub mod mode;
pub mod schedule;
pub mod scheduled;

pub use batch_norm::{BatchNorm, BatchNormSettings, RunningStats};
pub use clip::{clip_gradient_norm, gradient_norm};
pub use dropout::Dropout;
pub use fit::{RunSettings, fit_with_mode};
pub use loss::cross_entropy;
pub use mode::{Mode, Phase};
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};
```

:::

## Step 6 — tests/batch_norm.rs {#l5-tests}

The tests check the following:

- **The hand example**, in training and in evaluation.
- **The running statistics** after one update, written out as numbers.
- **Batch dependence** in training mode, and the lack of it in evaluation mode.
- **Finite differences** through the batch statistics, and a column-sum check.
- **The channel layout**, against a loop that normalizes each channel separately.
- **The one-row error**, and the one-image case that is allowed.
- **NaN.** One NaN spoils its whole column in every row, and the running mean.
- **Part X's construction.** The `exp`/`ln` form of $1/\sqrt{\cdot}$ agrees within $10^{-14}$.

::: code-group

```rust [crates/deriva-train/tests/batch_norm.rs]
//! Batch normalization: batch statistics, running statistics and channels.

use deriva_core::central_difference;
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{BatchNorm, BatchNormSettings, Mode, Phase};

fn matrix(values: &[f64], rows: usize) -> Tensor {
    Tensor::from_vec(values.to_vec(), &[rows, values.len() / rows]).unwrap()
}

fn training() -> Mode {
    let mode = Mode::new();
    mode.set(Phase::Train);
    mode
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{x} vs {y}");
    }
}

const BATCH: [f64; 8] = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];

#[test]
fn training_normalizes_each_column_with_the_batch_statistics() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let y = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    // Column 1: mean 2.5, variance 1.25; column 2 is ten times column 1.
    let first = 1.5 / (1.25_f64 + 1e-5).sqrt();
    let second = 15.0 / (125.0_f64 + 1e-5).sqrt();
    close(
        &y,
        &[
            -first,
            -second,
            -first / 3.0,
            -second / 3.0,
            first / 3.0,
            second / 3.0,
            first,
            second,
        ],
        1e-15,
    );
}

#[test]
fn running_statistics_move_by_the_momentum_with_an_unbiased_variance() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    norm.forward(&Var::new(matrix(&BATCH, 4))).unwrap();
    let stats = norm.stats();
    // 0.9 * 0 + 0.1 * mean; 0.9 * 1 + 0.1 * variance * 4 / 3.
    close(&stats.mean().to_vec(), &[0.25, 2.5], 1e-15);
    close(
        &stats.variance().to_vec(),
        &[0.9 + 0.1 * 1.25 * 4.0 / 3.0, 0.9 + 0.1 * 125.0 * 4.0 / 3.0],
        1e-13,
    );
}

#[test]
fn evaluation_uses_only_the_running_statistics_and_changes_nothing() {
    let mode = Mode::new();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default()).unwrap();
    let before = norm.stats().snapshot();
    let whole = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    let alone = norm
        .forward(&Var::new(matrix(&BATCH[..2], 1)))
        .unwrap()
        .value()
        .to_vec();
    // Mean 0, variance 1: the output is the input over sqrt(1 + eps).
    let scale = (1.0_f64 + 1e-5).sqrt();
    close(&whole[..2], &[1.0 / scale, 10.0 / scale], 1e-15);
    assert_eq!(
        whole[..2],
        alone[..],
        "independent of the rest of the batch"
    );
    assert_eq!(norm.stats().snapshot(), before);
}

#[test]
fn training_outputs_depend_on_the_other_examples() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let whole = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    let half = norm
        .forward(&Var::new(matrix(&BATCH[..4], 2)))
        .unwrap()
        .value()
        .to_vec();
    assert_ne!(whole[..2], half[..2]);
}

#[test]
fn gradients_through_the_batch_statistics_match_finite_differences() {
    let x = matrix(
        &[
            0.3, -1.2, 2.0, 0.7, -0.4, 1.1, 1.6, 0.2, -0.9, 0.5, 0.8, -1.5,
        ],
        4,
    );
    let weights = matrix(
        &[
            1.0, -2.0, 0.5, 3.0, 1.5, -1.0, 2.0, 0.25, -0.5, 1.0, -3.0, 0.75,
        ],
        4,
    );
    let mode = training();
    let norm = BatchNorm::new(3, &mode, BatchNormSettings::default()).unwrap();
    // The training-mode output never reads the running statistics, so the
    // updates made by every call below do not disturb the check.
    let loss = |t: &Tensor| {
        let y = norm.forward(&Var::new(t.clone())).unwrap();
        y.try_mul(&Var::constant(weights.clone()))
            .unwrap()
            .sum()
            .value()
            .item()
            .unwrap()
    };
    let v = Var::new(x.clone());
    let y = norm.forward(&v).unwrap();
    y.try_mul(&Var::constant(weights.clone()))
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    let values = x.to_vec();
    for (i, &computed) in v.grad().unwrap().to_vec().iter().enumerate() {
        let at = |s: f64| {
            let mut changed = values.clone();
            changed[i] = s;
            loss(&matrix(&changed, 4))
        };
        let estimate = central_difference(at, values[i], 1e-5).unwrap();
        assert!(
            (computed - estimate).abs() < 1e-7,
            "{i}: {computed} vs {estimate}"
        );
    }
    // Each column's gradients sum to 0: shifting a column changes nothing.
    let g = v.grad().unwrap();
    for sum in g.sum_axis(0, false).unwrap().iter() {
        assert!(sum.abs() < 1e-12);
    }
    assert!(norm.gain().grad().is_some() && norm.shift().grad().is_some());
}

#[test]
fn the_channel_layout_equals_normalizing_each_channel_separately() {
    // 2 images, 2 channels of 3 positions each, channels first.
    let rows = [
        1.0, 2.0, 3.0, 10.0, 0.0, -10.0, 4.0, 5.0, 9.0, 20.0, 30.0, 5.0,
    ];
    let norm = BatchNorm::channels(2, 3, &training(), BatchNormSettings::default()).unwrap();
    let y = norm
        .forward(&Var::new(matrix(&rows, 2)))
        .unwrap()
        .value()
        .to_vec();
    for channel in 0..2 {
        let mut values = Vec::new();
        for image in 0..2 {
            values.extend_from_slice(&rows[image * 6 + channel * 3..image * 6 + channel * 3 + 3]);
        }
        let mean = values.iter().sum::<f64>() / 6.0;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 6.0;
        for image in 0..2 {
            for p in 0..3 {
                let at = image * 6 + channel * 3 + p;
                let expected = (rows[at] - mean) / (variance + 1e-5).sqrt();
                assert!(
                    (y[at] - expected).abs() < 1e-14,
                    "image {image}, channel {channel}"
                );
            }
        }
    }
    assert_eq!(norm.describe(), "BatchNorm 2 channels x 3");
}

#[test]
fn one_value_per_channel_in_training_is_an_error() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    assert_eq!(
        norm.forward(&Var::new(matrix(&[1.0, 2.0], 1))).err(),
        Some(NnError::NotEnoughExamples {
            requested: 2,
            available: 1
        })
    );
    let image = BatchNorm::channels(1, 4, &training(), BatchNormSettings::default()).unwrap();
    assert!(
        image
            .forward(&Var::new(matrix(&[1.0, 2.0, 3.0, 4.0], 1)))
            .is_ok()
    );
}

#[test]
fn one_nan_spoils_its_channel_for_every_example_and_the_running_mean() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let mut values = BATCH;
    values[2] = f64::NAN;
    let y = norm
        .forward(&Var::new(matrix(&values, 4)))
        .unwrap()
        .value()
        .to_vec();
    assert!(
        y.iter().step_by(2).all(|v| v.is_nan()),
        "column 1 in every row"
    );
    assert!(y.iter().skip(1).step_by(2).all(|v| v.is_finite()));
    assert!(norm.stats().mean().to_vec()[0].is_nan());
}

#[test]
fn the_sqrt_path_agrees_with_part_x_exp_ln_construction() {
    let x = matrix(&[0.3, -1.2, 2.0, 0.7, -0.4, 1.1], 3);
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let y = norm.forward(&Var::new(x.clone())).unwrap().value().to_vec();
    let v = Var::constant(x);
    let mean = v.sum_axis(0, true).unwrap().mul_scalar(1.0 / 3.0);
    let centered = v.try_sub(&mean).unwrap();
    let variance = centered
        .try_mul(&centered)
        .unwrap()
        .sum_axis(0, true)
        .unwrap()
        .mul_scalar(1.0 / 3.0);
    let inverse = variance.add_scalar(1e-5).ln().mul_scalar(-0.5).exp();
    let other = centered.try_mul(&inverse).unwrap().value().to_vec();
    close(&y, &other, 1e-14);
}

#[test]
fn invalid_settings_shapes_and_snapshots_are_rejected() {
    let mode = Mode::new();
    let s = BatchNormSettings::default();
    assert!(matches!(
        BatchNorm::new(0, &mode, s),
        Err(NnError::Zero { .. })
    ));
    assert!(matches!(
        BatchNorm::channels(1, 0, &mode, s),
        Err(NnError::Zero { .. })
    ));
    // channels * positions overflows: an error now, not a panic in forward.
    assert!(matches!(
        BatchNorm::channels(2, usize::MAX / 2 + 2, &mode, s),
        Err(NnError::Tensor(
            deriva_tensor::TensorError::SizeOverflow { .. }
        ))
    ));
    for (epsilon, momentum) in [(0.0, 0.1), (f64::NAN, 0.1), (1e-5, 0.0), (1e-5, 1.5)] {
        let bad = BatchNormSettings { epsilon, momentum };
        assert!(matches!(
            BatchNorm::new(2, &mode, bad),
            Err(NnError::InvalidSetting { .. })
        ));
    }
    let norm = BatchNorm::new(2, &mode, s).unwrap();
    assert!(matches!(
        norm.forward(&Var::new(Tensor::zeros(&[2, 3]).unwrap())),
        Err(NnError::Shape {
            op: "batch norm input",
            ..
        })
    ));
    let wrong = (Tensor::zeros(&[3]).unwrap(), Tensor::ones(&[3]).unwrap());
    assert!(matches!(
        norm.stats().restore(wrong),
        Err(NnError::Shape { .. })
    ));
    assert_eq!(norm.parameters().len(), 2);
    assert_eq!(norm.parameter_count(), 4);
}

#[test]
fn a_snapshot_restores_the_running_statistics() {
    let mode = training();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default()).unwrap();
    let saved = norm.stats().snapshot();
    norm.forward(&Var::new(matrix(&BATCH, 4))).unwrap();
    assert_ne!(norm.stats().snapshot(), saved);
    norm.stats().restore(saved.clone()).unwrap();
    assert_eq!(norm.stats().snapshot(), saved);
}
```

:::

```bash
cargo test -p deriva-train --test batch_norm
```

The command reports `test result: ok. 11 passed`.

## Step 7 — The complete example {#l5-example}

Three training passes over the same batch, then evaluation, then the same first row alone, in both modes. Then one channel of two 2×2 images.

::: code-group

```rust [crates/deriva-train/examples/train_batch_norm.rs]
//! Batch normalization by hand-checkable numbers: training mode, running
//! statistics, evaluation mode and a channel of an image.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{BatchNorm, BatchNormSettings, Mode};

fn rows(t: &Tensor) -> String {
    let cells: Vec<String> = t
        .to_vec()
        .chunks(t.shape()[1])
        .map(|row| {
            let numbers: Vec<String> = row.iter().map(|x| format!("{x:.4}")).collect();
            format!("[{}]", numbers.join(", "))
        })
        .collect();
    cells.join(" ")
}

fn vector(t: &Tensor) -> String {
    let numbers: Vec<String> = t.iter().map(|x| format!("{x:.4}")).collect();
    format!("[{}]", numbers.join(", "))
}

fn main() -> Result<(), NnError> {
    let batch = Var::constant(Tensor::from_vec(
        vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        &[4, 2],
    )?);
    let mode = Mode::new();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default())?;
    let stats = norm.stats();
    println!(
        "start: running mean {}, variance {}",
        vector(&stats.mean()),
        vector(&stats.variance())
    );
    for update in 1..=3 {
        let y = mode.training(|| norm.forward(&batch))?;
        if update == 1 {
            println!("training output: {}", rows(&y.value()));
        }
        println!(
            "after update {update}: running mean {}, variance {}",
            vector(&stats.mean()),
            vector(&stats.variance())
        );
    }
    println!(
        "evaluation output: {}",
        rows(&norm.forward(&batch)?.value())
    );
    let first = batch.value().narrow(0, 0, 1)?;
    let alone = norm.forward(&Var::constant(first))?;
    println!("first row alone:   {}", rows(&alone.value()));
    let one_row = mode.training(|| norm.forward(&Var::constant(batch.value().narrow(0, 0, 1)?)));
    println!("first row alone in training: {}", one_row.err().unwrap());

    // Two images of one channel with 2 x 2 pixels: one mean over all 8 pixels.
    let images = Var::constant(Tensor::from_vec(
        vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0],
        &[2, 4],
    )?);
    let channel = BatchNorm::channels(1, 4, &mode, BatchNormSettings::default())?;
    let y = mode.training(|| channel.forward(&images))?;
    println!("one channel, 2 images of 4 pixels: {}", rows(&y.value()));
    Ok(())
}
```

:::

```bash
cargo run --quiet --example train_batch_norm
```

::: code-group

```text [Output of: cargo run --quiet --example train_batch_norm]
start: running mean [0.0000, 0.0000], variance [1.0000, 1.0000]
training output: [-1.3416, -1.3416] [-0.4472, -0.4472] [0.4472, 0.4472] [1.3416, 1.3416]
after update 1: running mean [0.2500, 2.5000], variance [1.0667, 17.5667]
after update 2: running mean [0.4750, 4.7500], variance [1.1267, 32.4767]
after update 3: running mean [0.6775, 6.7750], variance [1.1807, 45.8957]
evaluation output: [0.2968, 0.4760] [1.2171, 1.9521] [2.1374, 3.4282] [3.0577, 4.9043]
first row alone:   [0.2968, 0.4760]
first row alone in training: 2 examples requested, 1 available
one channel, 2 images of 4 pixels: [-1.5275, -0.6547, 0.2182, 1.0911] [-1.0911, -0.2182, 0.6547, 1.5275]
```

:::

Check the first update by hand. The mean of column 1 goes from 0 to $0.9\cdot0 + 0.1\cdot2.5 = 0.25$. Its variance goes from 1 to $0.9\cdot1 + 0.1\cdot1.25\cdot\frac43 = 1.0667$.

After three updates the statistics are still far from the batch's (2.5 and 1.6667). With momentum 0.1 they approach geometrically, about 10% of the remaining distance per batch. So the evaluation output after three updates is nothing like the training output. A network must see many batches before its evaluation mode is useful, and lesson 6 measures that.

The first row alone gives the same evaluation output as in the full batch. In training it is an error.

In the image line, all 8 pixels of the channel share one mean (3.5) and one variance (5.25). The two images are interleaved: $0, 2, 4, 6$ and $1, 3, 5, 7$.

## Experiments {#l5-experiments}

- **Momentum 1.** Set `momentum: 1.0`. The running statistics then equal the last batch's statistics (with Bessel's correction). Predict the evaluation output after one update.
- **A biased running variance.** Remove the $N/(N-1)$ factor. Which test fails, and by how much?
- **Layer norm in the same place.** Part X's `LayerNorm::new(2, 1e-5)` on the same batch normalizes rows. Predict its output for the row $[1, 10]$.

## Common mistakes and debugging {#l5-mistakes}

**Normalizing over axis 1.** That is layer norm, not batch norm. The mean is then `[rows, 1]`, and the running-statistics update cannot reshape it to `[channels]`. Nine of the 11 tests fail, most with `ReshapeMismatch`.

**Putting the statistics in `parameters()`.** The first optimizer step returns `MissingGradient`, because nothing differentiates them.

**Transposing the wrong axes in the channel layout.** `transpose(0, 1)` mixes images and channels. `the_channel_layout_equals_normalizing_each_channel_separately` fails, naming the image and channel.

## Completion criteria {#l5-completion}

- [ ] `cargo test -p deriva-train` passes, including all 11 batch-norm tests.
- [ ] My `train_batch_norm` output matches the one above.
- [ ] I can compute one running-statistic update by hand.
- [ ] I can explain why evaluation mode needs no other examples and training mode does.

## Next {#l5-next}

[Measuring the Techniques](/course/part-12/implementation/06-measuring-the-techniques) puts dropout, batch normalization, schedules and clipping to the test on the course's datasets.

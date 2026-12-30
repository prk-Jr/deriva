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

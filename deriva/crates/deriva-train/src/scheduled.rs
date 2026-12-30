//! An optimizer that follows a learning-rate schedule and can clip gradients.

use deriva_nn::{Adam, NnError, Optimizer, Sgd};
use deriva_tensor::{Tensor, Var};

use crate::clip::{clip_gradient_norm, gradients};
use crate::schedule::LrSchedule;

/// An optimizer whose step is its learning rate times an update that does
/// not depend on the rate, with internal state (velocity, moment averages)
/// that does not depend on it either. For such an optimizer, scaling the
/// step by `f` is the same as using the rate `f` times the base rate.
///
/// Implement it only after checking that contract against the optimizer's
/// update formula.
pub trait RescalableRate: Optimizer {}

/// Part IV's SGD: `v = momentum v + g + decay p`, then `p -= rate v`.
impl RescalableRate for Sgd {}

/// Part IV's Adam: the moments ignore the rate; `p -= rate m / (sqrt(s) + eps)`.
impl RescalableRate for Adam {}

/// Wraps an optimizer built with the *base* learning rate. Each step:
/// clips the gradients if asked, lets the inner optimizer step, then moves
/// every parameter to `before + factor * (after - before)`, where `factor`
/// comes from the schedule. With a factor of exactly 1 the inner step is
/// left as it is, bit for bit.
///
/// Like Part IV's optimizers, it expects each parameter once: a `Var` listed
/// twice would be moved twice, so its step would be scaled by `factor²`.
pub struct Scheduled<O: RescalableRate> {
    inner: O,
    schedule: LrSchedule,
    max_norm: Option<f64>,
    steps: usize,
    last_factor: Option<f64>,
    last_norm: Option<f64>,
}

impl<O: RescalableRate> Scheduled<O> {
    /// Follows `schedule`, counting steps from 0. No clipping.
    pub fn new(inner: O, schedule: LrSchedule) -> Self {
        Self {
            inner,
            schedule,
            max_norm: None,
            steps: 0,
            last_factor: None,
            last_norm: None,
        }
    }

    /// Also clips the joint gradient norm to `max_norm` before each step.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless `max_norm` is positive and finite.
    pub fn with_clipping(mut self, max_norm: f64) -> Result<Self, NnError> {
        if !(max_norm.is_finite() && max_norm > 0.0) {
            let name = "the maximum gradient norm";
            return Err(NnError::InvalidSetting {
                name,
                value: max_norm,
            });
        }
        self.max_norm = Some(max_norm);
        Ok(self)
    }

    /// The wrapped optimizer.
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// How many steps have been taken.
    pub fn steps_taken(&self) -> usize {
        self.steps
    }

    /// The schedule's factor at the last step, or `None` before the first.
    pub fn last_factor(&self) -> Option<f64> {
        self.last_factor
    }

    /// The gradient norm before clipping at the last step, or `None` before
    /// the first step or without clipping.
    pub fn last_gradient_norm(&self) -> Option<f64> {
        self.last_norm
    }
}

impl<O: RescalableRate> Optimizer for Scheduled<O> {
    fn parameters(&self) -> &[Var] {
        self.inner.parameters()
    }

    fn step(&mut self) -> Result<(), NnError> {
        let parameters = self.inner.parameters().to_vec();
        gradients(&parameters)?; // report a missing gradient before any change
        if let Some(max_norm) = self.max_norm {
            self.last_norm = Some(clip_gradient_norm(&parameters, max_norm)?);
        }
        let factor = self.schedule.factor(self.steps);
        let before: Vec<Tensor> = parameters.iter().map(Var::value).collect();
        self.inner.step()?;
        if factor != 1.0 {
            for (p, old) in parameters.iter().zip(&before) {
                let change = p.value().try_sub(old)?;
                p.set_value(old.try_add(&change.mul_scalar(factor))?)?;
            }
        }
        self.steps += 1;
        self.last_factor = Some(factor);
        Ok(())
    }
}

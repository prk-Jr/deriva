//! Stochastic gradient descent, with momentum and weight decay.

use deriva_tensor::{Tensor, Var};

use crate::optimizer::{gradients, require, zeros_like};
use crate::{NnError, Optimizer};

/// Settings of [`Sgd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdSettings {
    /// How far to step along the direction of descent.
    pub learning_rate: f64,
    /// The fraction of the previous step direction that is kept; 0 for none.
    pub momentum: f64,
    /// Pulls weights toward zero; 0 for none. Biases are left alone.
    pub weight_decay: f64,
}

impl Default for SgdSettings {
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }
}

/// Stochastic gradient descent.
///
/// For each parameter `p` with gradient `g` and velocity `v` (starting at 0):
/// `v = momentum * v + g + weight_decay * p`, then `p = p - learning_rate * v`.
pub struct Sgd {
    parameters: Vec<Var>,
    settings: SgdSettings,
    velocity: Vec<Tensor>,
}

impl Sgd {
    /// An optimizer for these parameters.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless the learning rate is positive, the
    /// momentum at least 0 and below 1, and the weight decay at least 0.
    pub fn new(parameters: Vec<Var>, settings: SgdSettings) -> Result<Self, NnError> {
        let rate = settings.learning_rate;
        require("the learning rate", rate, rate > 0.0)?;
        let momentum = settings.momentum;
        require("momentum", momentum, (0.0..1.0).contains(&momentum))?;
        let decay = settings.weight_decay;
        require("weight decay", decay, decay >= 0.0)?;
        Ok(Self {
            velocity: zeros_like(&parameters)?,
            parameters,
            settings,
        })
    }
}

impl Optimizer for Sgd {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let SgdSettings {
            learning_rate,
            momentum,
            weight_decay,
        } = self.settings;
        let grads = gradients(&self.parameters)?;
        for ((p, g), v) in self.parameters.iter().zip(grads).zip(&mut self.velocity) {
            let value = p.value();
            // Weights are matrices; biases are vectors.
            let decay = if value.rank() >= 2 { weight_decay } else { 0.0 };
            let direction = g.try_add(&value.mul_scalar(decay))?;
            *v = v.mul_scalar(momentum).try_add(&direction)?;
            p.set_value(value.try_sub(&v.mul_scalar(learning_rate))?)?;
        }
        Ok(())
    }
}

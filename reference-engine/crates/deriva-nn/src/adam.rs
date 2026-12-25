//! The Adam optimizer.

use deriva_tensor::{Tensor, Var};

use crate::optimizer::{gradients, require, zeros_like};
use crate::{NnError, Optimizer};

/// Settings of [`Adam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamSettings {
    /// Roughly the size of one step, for each number.
    pub learning_rate: f64,
    /// How slowly the average gradient forgets.
    pub beta1: f64,
    /// How slowly the average squared gradient forgets.
    pub beta2: f64,
    /// Keeps the division finite when gradients are zero.
    pub epsilon: f64,
}

impl Default for AdamSettings {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }
    }
}

/// Adam: momentum, with a step size adapted to each number separately.
pub struct Adam {
    parameters: Vec<Var>,
    settings: AdamSettings,
    mean: Vec<Tensor>,
    square: Vec<Tensor>,
    /// `beta1` and `beta2` to the power of the number of steps taken.
    powers: (f64, f64),
}

impl Adam {
    /// An optimizer for these parameters.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless the learning rate and epsilon are
    /// positive and both betas at least 0 and below 1.
    pub fn new(parameters: Vec<Var>, settings: AdamSettings) -> Result<Self, NnError> {
        let rate = settings.learning_rate;
        require("the learning rate", rate, rate > 0.0)?;
        for (name, beta) in [("beta1", settings.beta1), ("beta2", settings.beta2)] {
            require(name, beta, (0.0..1.0).contains(&beta))?;
        }
        require("epsilon", settings.epsilon, settings.epsilon > 0.0)?;
        Ok(Self {
            mean: zeros_like(&parameters)?,
            square: zeros_like(&parameters)?,
            parameters,
            settings,
            powers: (1.0, 1.0),
        })
    }
}

/// `beta * old + (1 - beta) * new`, element by element.
fn blend(old: &Tensor, new: &Tensor, beta: f64) -> Result<Tensor, NnError> {
    Ok(old.mul_scalar(beta).try_add(&new.mul_scalar(1.0 - beta))?)
}

impl Optimizer for Adam {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let AdamSettings {
            learning_rate,
            beta1,
            beta2,
            epsilon,
        } = self.settings;
        let grads = gradients(&self.parameters)?;
        self.powers = (self.powers.0 * beta1, self.powers.1 * beta2);
        let (mean_scale, square_scale) = (1.0 - self.powers.0, 1.0 - self.powers.1);
        let averages = self.mean.iter_mut().zip(&mut self.square);
        for ((p, g), (mean, square)) in self.parameters.iter().zip(grads).zip(averages) {
            *mean = blend(mean, &g, beta1)?;
            *square = blend(square, &g.try_mul(&g)?, beta2)?;
            let change = mean.zip_with(square, "adam", |m, s| {
                learning_rate * (m / mean_scale) / ((s / square_scale).sqrt() + epsilon)
            })?;
            p.set_value(p.value().try_sub(&change)?)?;
        }
        Ok(())
    }
}

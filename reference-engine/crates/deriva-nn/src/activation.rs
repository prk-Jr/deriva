//! Element-wise functions that make networks more than one straight line.

use deriva_tensor::Var;

use crate::{Layer, NnError};

/// A function applied to every element of a batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `z` itself: no activation.
    Identity,
    /// `max(0, z)`.
    Relu,
    /// `z` if positive, otherwise `slope * z`.
    LeakyRelu(f64),
    /// The hyperbolic tangent, from -1 to 1.
    Tanh,
    /// `1 / (1 + e^-z)`, from 0 to 1.
    Sigmoid,
}

impl Activation {
    /// Applies the function to every element.
    ///
    /// # Errors
    ///
    /// If a leaky slope is negative or nonfinite, or a tensor operation fails.
    pub fn apply(self, z: &Var) -> Result<Var, NnError> {
        Ok(match self {
            Self::Identity => z.clone(),
            Self::Relu => z.relu(),
            Self::LeakyRelu(slope) => {
                if !(slope.is_finite() && slope >= 0.0) {
                    return Err(NnError::InvalidSetting {
                        name: "leaky slope",
                        value: slope,
                    });
                }
                let negative_part = z.negate().relu(); // max(0, -z)
                z.relu().try_sub(&negative_part.mul_scalar(slope))?
            }
            Self::Tanh => z.tanh(),
            // The tanh path avoids a zero-times-infinity gradient when exp(-z) overflows.
            // In the negative tail, rounding tanh to -1 also rounds the probability to zero.
            Self::Sigmoid => z.mul_scalar(0.5).tanh().mul_scalar(0.5).add_scalar(0.5),
        })
    }
}

impl Layer for Activation {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.apply(input)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        format!("{self:?}")
    }
}

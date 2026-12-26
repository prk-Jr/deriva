//! Layer normalization: every row rescaled to mean 0 and variance 1.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

/// Normalizes each row of a `[rows, dim]` input over its `dim` columns, then
/// multiplies by a learned gain and adds a learned shift (both `[dim]`).
pub struct LayerNorm {
    gain: Var,
    shift: Var,
    epsilon: f64,
}

impl LayerNorm {
    /// Gain 1, shift 0 and the given epsilon, added to the variance.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] if `dim` is 0; [`NnError::InvalidSetting`] unless
    /// epsilon is positive and finite.
    pub fn new(dim: usize, epsilon: f64) -> Result<Self, NnError> {
        if dim == 0 {
            return Err(NnError::Zero { what: "columns" });
        }
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(NnError::InvalidSetting {
                name: "epsilon",
                value: epsilon,
            });
        }
        Ok(Self {
            gain: Var::new(Tensor::ones(&[dim])?),
            shift: Var::new(Tensor::zeros(&[dim])?),
            epsilon,
        })
    }
}

impl Layer for LayerNorm {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let dim = self.gain.shape()[0];
        let shape = input.shape();
        if shape.len() != 2 || shape[1] != dim {
            return Err(NnError::Shape {
                op: "layer norm input",
                expected: vec![shape.first().copied().unwrap_or(0), dim],
                actual: shape,
            });
        }
        let n = 1.0 / dim as f64;
        let mean = input.sum_axis(1, true)?.mul_scalar(n);
        let centered = input.try_sub(&mean)?;
        let variance = centered
            .try_mul(&centered)?
            .sum_axis(1, true)?
            .mul_scalar(n);
        // 1 / sqrt(v + eps) = exp(-0.5 * ln(v + eps)), from existing operations.
        let inverse_std = variance
            .add_scalar(self.epsilon)
            .ln()
            .mul_scalar(-0.5)
            .exp();
        let normalized = centered.try_mul(&inverse_std)?;
        Ok(normalized.try_mul(&self.gain)?.try_add(&self.shift)?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gain.clone(), self.shift.clone()]
    }

    fn describe(&self) -> String {
        format!("LayerNorm {}", self.gain.shape()[0])
    }
}

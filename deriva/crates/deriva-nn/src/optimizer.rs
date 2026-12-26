//! What every optimizer can do.

use deriva_tensor::{Tensor, Var};

use crate::NnError;

/// Adjusts parameters using the gradients the backward pass left on them.
pub trait Optimizer {
    /// The parameters being adjusted.
    fn parameters(&self) -> &[Var];

    /// Updates every parameter once. Does not clear gradients.
    ///
    /// # Errors
    ///
    /// [`NnError::MissingGradient`] if any parameter has no gradient; then
    /// nothing is updated.
    fn step(&mut self) -> Result<(), NnError>;

    /// Clears every parameter's gradient.
    fn zero_grad(&self) {
        for parameter in self.parameters() {
            parameter.zero_grad();
        }
    }
}

/// The gradients of all parameters, or an error if one is missing.
pub(crate) fn gradients(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .enumerate()
        .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
        .collect()
}

/// One zero tensor per parameter, in the parameter's shape.
pub(crate) fn zeros_like(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .map(|p| {
            if !p.is_leaf() {
                return Err(NnError::Tensor(deriva_tensor::TensorError::NotALeaf));
            }
            Ok(Tensor::zeros(&p.shape())?)
        })
        .collect()
}

/// Reports a setting that is not finite or outside its range.
pub(crate) fn require(name: &'static str, value: f64, in_range: bool) -> Result<(), NnError> {
    if value.is_finite() && in_range {
        Ok(())
    } else {
        Err(NnError::InvalidSetting { name, value })
    }
}

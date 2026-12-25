//! What every part of a network can do.

use deriva_tensor::Var;

use crate::NnError;

/// A step of a network: it turns a batch into another batch.
pub trait Layer {
    /// Computes the output for a batch of inputs, one example per row.
    ///
    /// # Errors
    ///
    /// If the input has a shape the layer cannot use.
    fn forward(&self, input: &Var) -> Result<Var, NnError>;

    /// Handles to the values training adjusts. Empty for most activations.
    fn parameters(&self) -> Vec<Var>;

    /// A short description for people.
    fn describe(&self) -> String;

    /// The total number of adjustable numbers.
    fn parameter_count(&self) -> usize {
        self.parameters().iter().map(|p| p.value().len()).sum()
    }
}

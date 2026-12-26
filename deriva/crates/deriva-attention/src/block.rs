//! One transformer block: attention and an MLP, each behind a layer norm and
//! inside a residual connection.

use deriva_nn::{Init, Layer, Linear, NnError, Random};
use deriva_tensor::Var;

use crate::{LayerNorm, MultiHeadAttention};

/// `h = x + attention(norm1(x))`, then `y = h + mlp(norm2(h))`, where the MLP
/// is `Linear(dim, hidden)`, relu, `Linear(hidden, dim)`, applied to every
/// position separately. This is the "pre-norm" arrangement.
pub struct TransformerBlock {
    norm1: LayerNorm,
    attention: MultiHeadAttention,
    norm2: LayerNorm,
    expand: Linear,
    contract: Linear,
}

impl TransformerBlock {
    /// A causal block of width `dim` with `heads` heads and `hidden` MLP units.
    ///
    /// # Errors
    ///
    /// As [`MultiHeadAttention::new`] and [`Linear::new`].
    pub fn new(
        dim: usize,
        heads: usize,
        hidden: usize,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        Ok(Self {
            norm1: LayerNorm::new(dim, 1e-5)?,
            attention: MultiHeadAttention::new(dim, heads, true, random)?,
            norm2: LayerNorm::new(dim, 1e-5)?,
            expand: Linear::new(dim, hidden, Init::He, random)?,
            contract: Linear::new(hidden, dim, Init::Xavier, random)?,
        })
    }

    /// The attention layer, for inspecting its weights.
    pub fn attention(&self) -> &MultiHeadAttention {
        &self.attention
    }

    /// The input of the attention layer: `norm1(x)`.
    ///
    /// # Errors
    ///
    /// As [`LayerNorm`]'s `forward`.
    pub fn attention_input(&self, input: &Var) -> Result<Var, NnError> {
        self.norm1.forward(input)
    }
}

impl Layer for TransformerBlock {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let mixed = self.attention.forward(&self.norm1.forward(input)?)?;
        let h = input.try_add(&mixed)?;
        let hidden = self.expand.forward(&self.norm2.forward(&h)?)?.relu();
        Ok(h.try_add(&self.contract.forward(&hidden)?)?)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut all = self.norm1.parameters();
        all.extend(self.attention.parameters());
        all.extend(self.norm2.parameters());
        all.extend(self.expand.parameters());
        all.extend(self.contract.parameters());
        all
    }

    fn describe(&self) -> String {
        format!(
            "Block: {}, MLP {} -> {} -> {}",
            self.attention.describe(),
            self.expand.weight().shape()[0],
            self.expand.weight().shape()[1],
            self.contract.weight().shape()[1]
        )
    }
}

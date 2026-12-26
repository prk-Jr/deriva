//! Scaled dot-product attention, with one or several heads.

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

use crate::softmax::{causal_mask, masked_softmax};

/// One attention head: three projections of the input, to queries, keys and
/// values, each of shape `[dim, head_dim]`.
pub struct Head {
    query: Var,
    key: Var,
    value: Var,
    causal: bool,
}

impl Head {
    /// A head with the given projections. `causal` stops every position from
    /// looking at later positions.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] unless all three are matrices of the same shape.
    pub fn from_tensors(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        causal: bool,
    ) -> Result<Self, NnError> {
        let shape = query.shape().to_vec();
        for other in [&key, &value] {
            if shape.len() != 2 || other.shape() != shape.as_slice() {
                return Err(NnError::Shape {
                    op: "attention projection",
                    expected: shape,
                    actual: other.shape().to_vec(),
                });
            }
        }
        Ok(Self {
            query: Var::new(query),
            key: Var::new(key),
            value: Var::new(value),
            causal,
        })
    }

    /// A head with Xavier-initialized projections.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(
        dim: usize,
        head_dim: usize,
        causal: bool,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        let mut sample = || Init::Xavier.sample(dim, head_dim, random);
        Self::from_tensors(sample()?, sample()?, sample()?, causal)
    }

    /// The attention weights for an input of shape `[len, dim]`: row `i`
    /// says how much position `i` takes from each position. Shape
    /// `[len, len]`; every row sums to 1.
    ///
    /// # Errors
    ///
    /// If the input's width differs from the projections' input size.
    pub fn weights(&self, input: &Var) -> Result<Var, NnError> {
        let queries = input.matmul(&self.query)?;
        let keys = input.matmul(&self.key)?;
        let head_dim = self.query.shape()[1] as f64;
        let scores = queries
            .matmul(&keys.transpose(0, 1)?)?
            .mul_scalar(1.0 / head_dim.sqrt());
        let len = input.shape()[0];
        let mask = if self.causal {
            causal_mask(len)?
        } else {
            Tensor::ones(&[len, len])?
        };
        masked_softmax(&scores, &mask)
    }

    /// The head's output, shape `[len, head_dim]`: for each position, the
    /// weighted average of all value vectors it may look at.
    ///
    /// # Errors
    ///
    /// As [`Head::weights`].
    pub fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let values = input.matmul(&self.value)?;
        Ok(self.weights(input)?.matmul(&values)?)
    }

    /// Handles to the three projections.
    pub fn parameters(&self) -> Vec<Var> {
        vec![self.query.clone(), self.key.clone(), self.value.clone()]
    }
}

/// Several heads side by side. Each head's output is projected back to
/// `dim` by its own `[head_dim, dim]` matrix and the results are added,
/// which equals concatenating the heads and applying one `[dim, dim]`
/// projection.
pub struct MultiHeadAttention {
    heads: Vec<Head>,
    outputs: Vec<Var>,
}

impl MultiHeadAttention {
    /// `heads` heads of width `dim / heads` each.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no heads; [`NnError::InvalidSetting`] if `heads`
    /// does not divide `dim`.
    pub fn new(
        dim: usize,
        heads: usize,
        causal: bool,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if heads == 0 {
            return Err(NnError::Zero { what: "heads" });
        }
        if dim % heads != 0 {
            return Err(NnError::InvalidSetting {
                name: "the number of heads (it must divide the width)",
                value: heads as f64,
            });
        }
        let head_dim = dim / heads;
        let mut all = Vec::with_capacity(heads);
        let mut outputs = Vec::with_capacity(heads);
        for _ in 0..heads {
            all.push(Head::new(dim, head_dim, causal, random)?);
            outputs.push(Var::new(Init::Xavier.sample(head_dim, dim, random)?));
        }
        Ok(Self {
            heads: all,
            outputs,
        })
    }

    /// Attention from given heads and their `[head_dim, dim]` output
    /// projections, one per head.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no heads; [`NnError::LabelCount`] unless there is
    /// one projection per head.
    pub fn from_parts(heads: Vec<Head>, outputs: Vec<Tensor>) -> Result<Self, NnError> {
        if heads.is_empty() {
            return Err(NnError::Zero { what: "heads" });
        }
        if outputs.len() != heads.len() {
            return Err(NnError::LabelCount {
                examples: heads.len(),
                labels: outputs.len(),
            });
        }
        let outputs = outputs.into_iter().map(Var::new).collect();
        Ok(Self { heads, outputs })
    }

    /// The heads, for inspection.
    pub fn heads(&self) -> &[Head] {
        &self.heads
    }
}

impl Layer for MultiHeadAttention {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let mut total: Option<Var> = None;
        for (head, output) in self.heads.iter().zip(&self.outputs) {
            let part = head.forward(input)?.matmul(output)?;
            total = Some(match total {
                Some(sum) => sum.try_add(&part)?,
                None => part,
            });
        }
        total.ok_or(NnError::Zero { what: "heads" })
    }

    fn parameters(&self) -> Vec<Var> {
        let mut all = Vec::new();
        for (head, output) in self.heads.iter().zip(&self.outputs) {
            all.extend(head.parameters());
            all.push(output.clone());
        }
        all
    }

    fn describe(&self) -> String {
        let dim = self.outputs[0].shape()[1];
        format!("Attention {dim} wide, {} heads", self.heads.len())
    }
}

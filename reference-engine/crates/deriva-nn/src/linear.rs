//! The linear layer: weighted sums plus biases.

use deriva_tensor::{Tensor, TensorError, Var};

use crate::{Init, Layer, NnError, Random};

/// Computes `X W + b`: every output is a weighted sum of all inputs plus a
/// bias. `W` has shape `[inputs, outputs]` and `b` has shape `[outputs]`.
pub struct Linear {
    weight: Var,
    bias: Var,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    /// A layer with random weights and zero biases.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(
        inputs: usize,
        outputs: usize,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        let weight = init.sample(inputs, outputs, random)?;
        Self::from_tensors(weight, Tensor::zeros(&[outputs])?)
    }

    /// A layer with the given weights and biases.
    ///
    /// # Errors
    ///
    /// If the weight is not a matrix, or the bias does not have one number
    /// per output.
    pub fn from_tensors(weight: Tensor, bias: Tensor) -> Result<Self, NnError> {
        let &[inputs, outputs] = weight.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: weight.rank(),
            }));
        };
        for (what, count) in [("inputs", inputs), ("outputs", outputs)] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        if bias.shape() != [outputs] {
            return Err(NnError::Shape {
                op: "linear bias",
                expected: vec![outputs],
                actual: bias.shape().to_vec(),
            });
        }
        Ok(Self {
            weight: Var::new(weight),
            bias: Var::new(bias),
            inputs,
            outputs,
        })
    }

    /// A handle to the weights.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// A handle to the biases.
    pub fn bias(&self) -> &Var {
        &self.bias
    }
}

impl Layer for Linear {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        Ok(input.matmul(&self.weight)?.try_add(&self.bias)?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn describe(&self) -> String {
        format!("Linear {} -> {}", self.inputs, self.outputs)
    }
}

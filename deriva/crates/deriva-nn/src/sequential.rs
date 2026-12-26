//! Layers applied one after another.

use deriva_tensor::Var;

use crate::{Activation, Init, Layer, Linear, NnError, Random};

/// A network whose layers feed each other in order.
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    /// A network of the given layers.
    pub fn new(layers: Vec<Box<dyn Layer>>) -> Self {
        Self { layers }
    }

    /// A multilayer perceptron. `sizes` lists the inputs, then the outputs of
    /// every linear layer. The activation follows every layer but the last.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] if there are no layers or a size is 0, and errors
    /// from [`Init::sample`].
    pub fn mlp(
        sizes: &[usize],
        activation: Activation,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if sizes.len() < 2 {
            return Err(NnError::Zero { what: "layers" });
        }
        let mut layers: Vec<Box<dyn Layer>> = Vec::new();
        for pair in sizes.windows(2) {
            if !layers.is_empty() {
                layers.push(Box::new(activation));
            }
            layers.push(Box::new(Linear::new(pair[0], pair[1], init, random)?));
        }
        Ok(Self::new(layers))
    }

    /// The output of every layer, in order.
    ///
    /// # Errors
    ///
    /// The first error a layer reports.
    pub fn forward_all(&self, input: &Var) -> Result<Vec<Var>, NnError> {
        let mut outputs = Vec::new();
        let mut signal = input.clone();
        for layer in &self.layers {
            signal = layer.forward(&signal)?;
            outputs.push(signal.clone());
        }
        Ok(outputs)
    }
}

impl Layer for Sequential {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.layers
            .iter()
            .try_fold(input.clone(), |signal, layer| layer.forward(&signal))
    }

    fn parameters(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn describe(&self) -> String {
        let parts: Vec<String> = self.layers.iter().map(|l| l.describe()).collect();
        parts.join(", ")
    }
}

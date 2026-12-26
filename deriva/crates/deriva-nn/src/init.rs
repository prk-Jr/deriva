//! Initial values for weights.

use deriva_tensor::Tensor;

use crate::{NnError, Random};

/// How the weights of a layer are chosen before training.
///
/// Every random choice draws from a normal distribution with mean 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    /// All zeros.
    Zeros,
    /// A fixed standard deviation.
    Normal(f64),
    /// Variance `2 / (inputs + outputs)`, derived for tanh-like activations.
    Xavier,
    /// Variance `2 / inputs`, derived for relu.
    He,
}

impl Init {
    /// The standard deviation for a layer of this size.
    pub fn std(self, inputs: usize, outputs: usize) -> f64 {
        match self {
            Self::Zeros => 0.0,
            Self::Normal(std) => std,
            Self::Xavier => (2.0 / (inputs as f64 + outputs as f64)).sqrt(),
            Self::He => (2.0 / inputs as f64).sqrt(),
        }
    }

    /// A weight matrix of shape `[inputs, outputs]`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for an empty layer, [`NnError::InvalidSetting`] if
    /// the standard deviation is negative or not finite.
    pub fn sample(
        self,
        inputs: usize,
        outputs: usize,
        random: &mut Random,
    ) -> Result<Tensor, NnError> {
        for (what, count) in [("inputs", inputs), ("outputs", outputs)] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        let count = deriva_tensor::shape::element_count(&[inputs, outputs])?;
        let std = self.std(inputs, outputs);
        if !(std.is_finite() && std >= 0.0) {
            let name = "the standard deviation";
            return Err(NnError::InvalidSetting { name, value: std });
        }
        let values = (0..count).map(|_| std * random.normal());
        Ok(Tensor::from_vec(values.collect(), &[inputs, outputs])?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_deviations_follow_the_formulas() {
        assert_eq!(Init::Zeros.std(8, 2), 0.0);
        assert_eq!(Init::Normal(0.3).std(8, 2), 0.3);
        assert_eq!(Init::He.std(8, 2), 0.5); // sqrt(2 / 8)
        assert_eq!(Init::Xavier.std(6, 2), 0.5); // sqrt(2 / (6 + 2))
    }

    #[test]
    fn samples_have_the_promised_shape_and_spread() {
        let w = Init::He.sample(50, 200, &mut Random::new(5)).unwrap();
        assert_eq!(w.shape(), [50, 200]);
        let variance = w.map(|x| x * x).mean().unwrap();
        assert!((variance - 0.04).abs() < 0.002, "variance {variance}");
    }

    #[test]
    fn bad_sizes_and_spreads_are_reported() {
        let mut random = Random::new(1);
        let no_inputs = Init::He.sample(0, 2, &mut random);
        assert_eq!(no_inputs, Err(NnError::Zero { what: "inputs" }));
        let no_outputs = Init::He.sample(2, 0, &mut random);
        assert_eq!(no_outputs, Err(NnError::Zero { what: "outputs" }));
        for std in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(Init::Normal(std).sample(2, 2, &mut random).is_err());
        }
    }
}

//! Inverted dropout: random zeros in training, the identity in evaluation.

use std::cell::RefCell;

use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

use crate::mode::{Mode, Phase};

/// In [`Phase::Train`], sets each element to 0 with probability `rate` and
/// multiplies the others by `1 / (1 - rate)`, so every element keeps its
/// expected value. In [`Phase::Eval`], returns its input unchanged.
pub struct Dropout {
    rate: f64,
    mode: Mode,
    random: RefCell<Random>,
}

impl Dropout {
    /// Dropout following `mode`, with its own random numbers from `seed`, so
    /// adding it changes neither the initialization nor the batch order.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless `rate` is at least 0 and below 1.
    pub fn new(rate: f64, mode: &Mode, seed: u64) -> Result<Self, NnError> {
        if !(0.0..1.0).contains(&rate) {
            let name = "the dropout rate";
            return Err(NnError::InvalidSetting { name, value: rate });
        }
        Ok(Self {
            rate,
            mode: mode.clone(),
            random: RefCell::new(Random::new(seed)),
        })
    }

    /// The probability of dropping an element.
    pub fn rate(&self) -> f64 {
        self.rate
    }
}

impl Layer for Dropout {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        if self.rate == 0.0 || self.mode.phase() == Phase::Eval {
            return Ok(input.clone());
        }
        let keep = 1.0 - self.rate;
        let scale = 1.0 / keep;
        let mut random = self.random.borrow_mut();
        let mask: Vec<f64> = (0..input.value().len())
            .map(|_| if random.uniform() < keep { scale } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask, &input.shape())?;
        Ok(input.try_mul(&Var::constant(mask))?)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        format!("Dropout {}", self.rate)
    }
}

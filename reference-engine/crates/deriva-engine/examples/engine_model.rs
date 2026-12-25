//! Saves and reloads a model, then runs its forward method.

use std::error::Error;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = Random::new(7);
    let model = Model::new(&[2, 3, 2], HiddenActivation::Tanh, Init::Xavier, &mut rng)?;
    let bytes = model.to_bytes()?;
    let restored = Model::from_bytes(&bytes)?;
    let input = Var::constant(Tensor::from_vec(vec![0.25, -0.5], &[1, 2])?);
    let original_logits = model.forward(&input)?.value();
    let restored_logits = restored.forward(&input)?.value();
    println!("archive bytes: {}", bytes.len());
    println!("loaded model: {}", restored.describe());
    println!("logit shape: {:?}", restored_logits.shape());
    println!("same logits: {}", original_logits == restored_logits);
    Ok(())
}

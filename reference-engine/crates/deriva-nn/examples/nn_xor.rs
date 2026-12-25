//! XOR separates nonlinear capacity from optimization.
use std::error::Error;

use deriva_nn::metrics::predictions;
use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Sequential,
    evaluate, fit,
};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), Box<dyn Error>> {
    let variant = std::env::args().nth(1).unwrap_or_else(|| "tanh".into());
    let (activation, init) = match variant.as_str() {
        "tanh" => (Activation::Tanh, Init::Xavier),
        "identity" => (Activation::Identity, Init::Xavier),
        "zeros" => (Activation::Tanh, Init::Zeros),
        other => {
            return Err(
                format!("unknown XOR mode '{other}' (use tanh, identity, or zeros)").into(),
            );
        }
    };
    let data = Dataset::new(
        Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])?,
        vec![0, 1, 1, 0],
        2,
    )?;
    let mut random = Random::new(7);
    let model = Sequential::mlp(&[2, 8, 2], activation, init, &mut random)?;
    let mut optimizer = Adam::new(
        model.parameters(),
        AdamSettings {
            learning_rate: 0.03,
            ..AdamSettings::default()
        },
    )?;
    println!(
        "variant: {variant}; before loss: {:.6}",
        evaluate(&model, &data)?.loss
    );
    let settings = FitSettings {
        epochs: 250,
        batch_size: 4,
        patience: None,
    };
    fit(&model, &mut optimizer, &data, &data, settings, &mut random)?;
    let result = evaluate(&model, &data)?;
    let logits = model.forward(&Var::constant(data.features().clone()))?;
    println!(
        "after loss: {:.6}; accuracy: {:.3}",
        result.loss, result.accuracy
    );
    println!("predictions: {:?}", predictions(&logits.value())?);
    Ok(())
}

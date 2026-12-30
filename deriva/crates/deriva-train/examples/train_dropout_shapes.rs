//! Experiment E1: does dropout reduce the overfitting of Part IX's MLP?
//! Same data, model, optimizer and seeds as Part IX lesson 5, with dropout
//! after the hidden layer and a validation set for choosing the rate.

use std::env;
use std::error::Error;

use deriva_nn::{
    Activation, Adam, AdamSettings, Init, Layer, Linear, Random, Sequential, evaluate, train_epoch,
};
use deriva_train::{Dropout, Mode};
use deriva_vision::shapes::{SIDE, shape_images};

const NOISE: f64 = 0.25;
const MODEL_SEED: u64 = 7;
const DROPOUT_SEED: u64 = 11;
const EPOCHS: usize = 30;
const BATCH: usize = 20;
const RATES: [f64; 4] = [0.0, 0.1, 0.3, 0.5];

/// Part IX's MLP, 64-19-4, with dropout after the hidden activation.
/// `Linear::new` is called in the same order as `Sequential::mlp`, and the
/// dropout layer has its own generator, so the weights equal Part IX's.
fn mlp(rate: f64, mode: &Mode, random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Linear::new(SIDE * SIDE, 19, Init::He, random)?),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(rate, mode, DROPOUT_SEED)?),
        Box::new(Linear::new(19, 4, Init::He, random)?),
    ]))
}

fn main() -> Result<(), Box<dyn Error>> {
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => MODEL_SEED,
    };
    let train = shape_images(150, 0..=2, NOISE, &mut Random::new(1))?;
    let seen = shape_images(50, 0..=2, NOISE, &mut Random::new(2))?;
    let unseen = shape_images(50, 3..=5, NOISE, &mut Random::new(3))?;
    let validation = shape_images(50, 0..=2, NOISE, &mut Random::new(4))?;
    println!(
        "model seed {seed}; Adam 0.01, batch {BATCH}, {EPOCHS} epochs; validation: data seed 4"
    );
    println!("rate | train loss | validation loss, acc | seen loss, acc | unseen loss, acc");
    for rate in RATES {
        let mode = Mode::new();
        let mut random = Random::new(seed);
        let model = mlp(rate, &mode, &mut random)?;
        let settings = AdamSettings {
            learning_rate: 0.01,
            ..AdamSettings::default()
        };
        let mut adam = Adam::new(model.parameters(), settings)?;
        let mut loss = f64::NAN;
        for _ in 0..EPOCHS {
            loss = mode.training(|| train_epoch(&model, &mut adam, &train, BATCH, &mut random))?;
        }
        let [v, s, u] = [&validation, &seen, &unseen].map(|set| evaluate(&model, set));
        let (v, s, u) = (v?, s?, u?);
        println!(
            "{rate:.1}  | {loss:.4}     | {:.4}, {:.3}        | {:.4}, {:.3}  | {:.4}, {:.3}",
            v.loss, v.accuracy, s.loss, s.accuracy, u.loss, u.accuracy
        );
        if rate == 0.5 {
            // Forgetting evaluation mode: every evaluation draws new masks.
            let again = mode.training(|| -> Result<[f64; 2], Box<dyn Error>> {
                Ok([
                    evaluate(&model, &seen)?.accuracy,
                    evaluate(&model, &seen)?.accuracy,
                ])
            })?;
            println!(
                "rate 0.5 evaluated in training mode, twice: seen accuracy {:.3}, then {:.3}",
                again[0], again[1]
            );
        }
    }
    Ok(())
}

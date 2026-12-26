//! An MLP and two small CNNs trained on shapes at the left of the image,
//! then tested on new images with shapes at the left and at the right.

use std::env;
use std::error::Error;

use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, Init, Layer, Linear, Random, Sequential, evaluate,
    train_epoch,
};
use deriva_vision::shapes::{SIDE, shape_images};
use deriva_vision::{AvgPool2d, Conv2d, Window};

const NOISE: f64 = 0.25;
const SEEN: std::ops::RangeInclusive<usize> = 0..=2;
const UNSEEN: std::ops::RangeInclusive<usize> = 3..=5;
const MODEL_SEED: u64 = 7;
const EPOCHS: usize = 30;
const BATCH: usize = 20;
const LEARNING_RATE: f64 = 0.01;

/// Pixels, then 19 hidden units: about the same parameter count as `cnn`.
fn mlp(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    let sizes = [SIDE * SIDE, 19, 4];
    Ok(Sequential::mlp(&sizes, Activation::Relu, Init::He, random)?)
}

/// Two convolutions, then the mean of each feature map over all positions.
fn cnn(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Conv2d::new(
            Window::new(8, 8, 3, 1, 1)?,
            1,
            8,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 8)?),
        Box::new(Conv2d::new(
            Window::new(4, 4, 3, 1, 1)?,
            8,
            16,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::global(4, 4, 16)?),
        Box::new(Linear::new(16, 4, Init::He, random)?),
    ]))
}

/// One convolution, then a linear layer on the flattened feature maps.
fn flat(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Conv2d::new(
            Window::new(8, 8, 3, 1, 1)?,
            1,
            8,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 8)?),
        Box::new(Linear::new(8 * 4 * 4, 4, Init::He, random)?),
    ]))
}

type Build = fn(&mut Random) -> Result<Sequential, Box<dyn Error>>;

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the model seed, for experiments.
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => MODEL_SEED,
    };
    let train = shape_images(150, SEEN, NOISE, &mut Random::new(1))?;
    let seen = shape_images(50, SEEN, NOISE, &mut Random::new(2))?;
    let unseen = shape_images(50, UNSEEN, NOISE, &mut Random::new(3))?;
    println!(
        "images: train {}, seen-position test {}, unseen-position test {}",
        train.examples(),
        seen.examples(),
        unseen.examples()
    );
    println!("model seed {seed}; Adam {LEARNING_RATE}, batch {BATCH}, {EPOCHS} epochs");
    let arms: [(&str, Build); 3] = [("mlp", mlp), ("cnn", cnn), ("flat", flat)];
    for (name, build) in arms {
        run(name, build, seed, [&train, &seen, &unseen])?;
    }
    Ok(())
}

fn run(name: &str, build: Build, seed: u64, sets: [&Dataset; 3]) -> Result<(), Box<dyn Error>> {
    let [train, seen, unseen] = sets;
    let mut random = Random::new(seed);
    let model = build(&mut random)?;
    let settings = AdamSettings {
        learning_rate: LEARNING_RATE,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let mut loss = f64::NAN;
    for _ in 0..EPOCHS {
        loss = train_epoch(&model, &mut optimizer, train, BATCH, &mut random)?;
    }
    let (a, b) = (evaluate(&model, seen)?, evaluate(&model, unseen)?);
    println!(
        "{name}: {} parameters; {}",
        model.parameter_count(),
        model.describe()
    );
    println!(
        "  last epoch train loss {loss:.4}; seen: loss {:.4}, accuracy {:.3}; unseen: loss {:.4}, accuracy {:.3}",
        a.loss, a.accuracy, b.loss, b.accuracy
    );
    Ok(())
}

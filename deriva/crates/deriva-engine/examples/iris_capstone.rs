//! Trains, saves and reloads an Iris classifier with the learner's engine.

#[path = "support/iris.rs"]
mod iris;

use std::error::Error;
use std::{env, fs, process};

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::metrics::{confusion_matrix, predictions};
use deriva_nn::{
    Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Standardizer, evaluate,
};
use deriva_tensor::{Tensor, Var};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const VALIDATION_ROWS: usize = 30;
const SPLIT_SEED: u64 = 1936;
const MODEL_SEED: u64 = 7;
const WIDTHS: [usize; 3] = [iris::FEATURES, 8, 3];
const SETTINGS: FitSettings = FitSettings {
    epochs: 60,
    batch_size: 16,
    patience: None,
};

/// The model's raw class scores for every row.
fn logits(model: &Model, data: &Dataset) -> Result<Tensor, Box<dyn Error>> {
    Ok(model
        .forward(&Var::constant(data.features().clone()))?
        .value())
}

fn report(name: &str, model: &Model, data: &Dataset) -> Result<Vec<usize>, Box<dyn Error>> {
    let result = evaluate(model, data)?;
    let predicted = predictions(&logits(model, data)?)?;
    let correct = predicted
        .iter()
        .zip(data.labels())
        .filter(|(p, l)| p == l)
        .count();
    println!(
        "{name}: loss {:.4}, accuracy {:.3} ({correct}/{})",
        result.loss,
        result.accuracy,
        data.examples()
    );
    Ok(predicted)
}

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the split seed, for experiments.
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => SPLIT_SEED,
    };
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    println!(
        "data: {} rows, {} features, rows per class {:?}",
        data.examples(),
        data.width(),
        iris::class_counts(&data)
    );

    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, seed)?;
    println!(
        "split (seed {seed}): train {} {:?}, validation {} {:?}",
        train_raw.examples(),
        iris::class_counts(&train_raw),
        validation_raw.examples(),
        iris::class_counts(&validation_raw)
    );

    // Statistics from the training rows only, applied to both sets.
    let scaler = Standardizer::fit(&train_raw)?;
    let train = scaler.apply(&train_raw)?;
    let validation = scaler.apply(&validation_raw)?;

    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let history = fit_with_backend(
        CpuBackend::PartV(Method::Packed),
        &model,
        &mut optimizer,
        &train,
        &validation,
        SETTINGS,
        &mut random,
    )?;
    println!("model: {WIDTHS:?} tanh, Adam 0.01, batch 16, Part V packed matmul");
    for record in history.iter().filter(|r| r.epoch == 1 || r.epoch % 15 == 0) {
        println!(
            "epoch {:>2}: train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
            record.epoch, record.train_loss, record.validation.loss, record.validation.accuracy
        );
    }

    report("train", &model, &train)?;
    let predicted = report("validation", &model, &validation)?;
    println!(
        "validation confusion (rows = true class): {:?}",
        confusion_matrix(&predicted, validation.labels(), validation.classes())?
    );

    // Save, reload in a fresh value, and compare on the validation rows.
    let path = env::temp_dir().join(format!("deriva-iris-{}.model", process::id()));
    let size = iris::save(&model, &path)?;
    let loaded = iris::load(&path);
    fs::remove_file(&path)?;
    let loaded = loaded?;
    let (before, after) = (logits(&model, &validation)?, logits(&loaded, &validation)?);
    let same_bits = before.shape() == after.shape()
        && before
            .iter()
            .zip(after.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    println!("saved {size} bytes; reloaded: {}", loaded.describe());
    println!(
        "reloaded logits bit-identical: {same_bits}; same predictions: {}",
        predictions(&after)? == predicted
    );
    Ok(())
}

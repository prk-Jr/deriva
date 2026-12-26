//! Quantizes the Iris capstone's trained model to int8 and compares the
//! quantized variants with the f64 model on the held-out rows.

// This example uses the capstone's parser and split but not its save and load
// functions; the module is shared unchanged, so allow those to go unused here.
#[allow(dead_code)]
#[path = "support/iris.rs"]
mod iris;
#[path = "support/quantize.rs"]
mod quantize;

use std::error::Error;
use std::fs;

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::metrics::predictions;
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Standardizer};
use deriva_nn::{cross_entropy, evaluate};
use deriva_tensor::{Tensor, Var};
use quantize::{Activations, Granularity, QuantMlp};

// The capstone's settings, repeated so that this trains the same model.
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

/// Loss, correct count and predictions of some logits.
fn score(logits: &Tensor, data: &Dataset) -> Result<(f64, usize, Vec<usize>), Box<dyn Error>> {
    let loss = cross_entropy(&Var::constant(logits.clone()), data.labels())?
        .value()
        .item()
        .ok_or("the loss is not a scalar")?;
    let predicted = predictions(logits)?;
    let correct = predicted
        .iter()
        .zip(data.labels())
        .filter(|(p, l)| p == l)
        .count();
    Ok((loss, correct, predicted))
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, SPLIT_SEED)?;
    let scaler = Standardizer::fit(&train_raw)?;
    let (train, validation) = (scaler.apply(&train_raw)?, scaler.apply(&validation_raw)?);
    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let backend = CpuBackend::PartV(Method::Packed);
    fit_with_backend(
        backend,
        &model,
        &mut optimizer,
        &train,
        &validation,
        SETTINGS,
        &mut random,
    )?;
    let check = evaluate(&model, &validation)?;
    println!(
        "f64 model (capstone recipe): validation loss {:.4}, accuracy {:.3}",
        check.loss, check.accuracy
    );

    let parameters: Vec<Tensor> = model.parameters().iter().map(Var::value).collect();
    let reference = |rows: &Dataset| -> Result<Tensor, Box<dyn Error>> {
        Ok(model
            .forward(&Var::constant(rows.features().clone()))?
            .value())
    };
    let (f64_validation, f64_train) = (reference(&validation)?, reference(&train)?);
    let (_, _, f64_predicted) = score(&f64_validation, &validation)?;

    // Calibrate the input grid on the 120 training rows only.
    let input_scale = quantize::symmetric_scale(&train.features().to_vec())?;
    println!(
        "input scale from training rows: {input_scale:.5} (max |x| = {:.4})",
        input_scale * 127.0
    );

    let per_tensor = QuantMlp::new(&parameters, Granularity::PerTensor)?;
    let per_column = QuantMlp::new(&parameters, Granularity::PerColumn)?;
    for (name, mlp) in [("per tensor", &per_tensor), ("per column", &per_column)] {
        for (layer, original) in mlp.layers().iter().zip(parameters.iter().step_by(2)) {
            let error = original
                .iter()
                .zip(layer.dequantized())
                .map(|(w, r)| (w - r).abs())
                .fold(0.0, f64::max);
            let half_step = layer.scales().iter().fold(0.0, |m: f64, s| m.max(*s)) / 2.0;
            println!(
                "{name}: weight {:?} max |w - s q| {error:.5}, largest s/2 {half_step:.5}",
                original.shape()
            );
        }
    }

    println!(
        "variant                               bytes  max|dlogit|  val loss  val  train  same"
    );
    let f64_bytes = 8 * parameters.iter().map(Tensor::len).sum::<usize>();
    let (loss, correct, _) = score(&f64_validation, &validation)?;
    let (_, train_correct, _) = score(&f64_train, &train)?;
    println!(
        "{:<36} {f64_bytes:>6}  {:>11.4}  {loss:>8.4}  {correct:>3}  {train_correct:>5}  {:>4}",
        "f64 (engine forward)", 0.0, VALIDATION_ROWS
    );
    let variants = [
        (
            "int8 weights per tensor, f64 maths",
            &per_tensor,
            Activations::F64,
        ),
        (
            "int8 weights per column, f64 maths",
            &per_column,
            Activations::F64,
        ),
        (
            "int8 weights per column + int8 acts",
            &per_column,
            Activations::Int8 { input_scale },
        ),
    ];
    for (name, mlp, activations) in variants {
        let out = mlp.logits(validation.features(), activations)?;
        let train_out = mlp.logits(train.features(), activations)?;
        let (loss, correct, predicted) = score(&out.logits, &validation)?;
        let (_, train_correct, _) = score(&train_out.logits, &train)?;
        let same = predicted
            .iter()
            .zip(&f64_predicted)
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "{name:<36} {:>6}  {:>11.4}  {loss:>8.4}  {correct:>3}  {train_correct:>5}  {same:>4}",
            mlp.bytes(),
            quantize::max_abs_diff(&out.logits, &f64_validation)
        );
        if let Activations::Int8 { .. } = activations {
            println!(
                "  saturated input codes: {} of {} validation, {} of {} training",
                out.saturated,
                validation.features().len(),
                train_out.saturated,
                train.features().len()
            );
            let bound = WIDTHS[..2].iter().max().expect("two widths") * 127 * 127;
            println!(
                "  largest |i32 sum|: {} (bound {bound}; i16 holds up to {})",
                out.largest_sum.max(train_out.largest_sum),
                i16::MAX
            );
        }
    }
    Ok(())
}

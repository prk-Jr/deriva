//! Experiment E2: no normalization, batch normalization and layer
//! normalization in a deep MLP on spirals, at four learning rates; then how
//! a batch-normalized network's predictions depend on the batch.

use std::error::Error;

use deriva_attention::LayerNorm;
use deriva_nn::metrics::{accuracy, predictions};
use deriva_nn::{
    Activation, Dataset, Init, Layer, Linear, NnError, Random, Sequential, Sgd, SgdSettings,
    evaluate, train_epoch,
};
use deriva_tensor::Var;
use deriva_train::{BatchNorm, BatchNormSettings, Mode, RunningStats};

const WIDTH: usize = 32;
const HIDDEN_LAYERS: usize = 6;
const EPOCHS: usize = 40;
const BATCH: usize = 30;
const RATES: [f64; 4] = [0.01, 0.03, 0.1, 0.3];

#[derive(Clone, Copy, PartialEq)]
enum Norm {
    None,
    Batch,
    Layer,
}

/// 2 -> 32 x 6 -> 3 with relu; the normalization follows each hidden linear
/// layer. Returns the batch-norm statistics handles too.
fn network(
    norm: Norm,
    mode: &Mode,
    random: &mut Random,
) -> Result<(Sequential, Vec<RunningStats>), NnError> {
    let mut layers: Vec<Box<dyn Layer>> = Vec::new();
    let mut stats = Vec::new();
    let mut inputs = 2;
    for _ in 0..HIDDEN_LAYERS {
        layers.push(Box::new(Linear::new(inputs, WIDTH, Init::He, random)?));
        match norm {
            Norm::None => {}
            Norm::Batch => {
                let layer = BatchNorm::new(WIDTH, mode, BatchNormSettings::default())?;
                stats.push(layer.stats());
                layers.push(Box::new(layer));
            }
            Norm::Layer => layers.push(Box::new(LayerNorm::new(WIDTH, 1e-5)?)),
        }
        layers.push(Box::new(Activation::Relu));
        inputs = WIDTH;
    }
    layers.push(Box::new(Linear::new(WIDTH, 3, Init::He, random)?));
    Ok((Sequential::new(layers), stats))
}

/// Trains; returns the validation evaluation, or the epoch where the loss
/// stopped being finite.
fn train(
    model: &Sequential,
    mode: &Mode,
    rate: f64,
    sets: [&Dataset; 2],
    random: &mut Random,
) -> Result<Result<(f64, f64), usize>, NnError> {
    let settings = SgdSettings {
        learning_rate: rate,
        momentum: 0.9,
        weight_decay: 0.0,
    };
    let mut sgd = Sgd::new(model.parameters(), settings)?;
    for epoch in 1..=EPOCHS {
        match mode.training(|| train_epoch(model, &mut sgd, sets[0], BATCH, random)) {
            Ok(_) => {}
            Err(NnError::NotFinite { .. }) => return Ok(Err(epoch)),
            Err(other) => return Err(other),
        }
    }
    match mode.evaluating(|| evaluate(model, sets[1])) {
        Ok(e) => Ok(Ok((e.loss, e.accuracy))),
        Err(NnError::NotFinite { .. }) => Ok(Err(EPOCHS)),
        Err(other) => Err(other),
    }
}

/// Accuracy over `data` in batches of `size`, in training or evaluation mode.
/// The running statistics are restored after every training-mode batch.
fn batched_accuracy(
    model: &Sequential,
    mode: &Mode,
    stats: &[RunningStats],
    data: &Dataset,
    size: usize,
    training: bool,
) -> Result<f64, NnError> {
    let mut predicted = Vec::new();
    let rows: Vec<usize> = (0..data.examples()).collect();
    for chunk in rows.chunks(size) {
        let batch = Var::constant(data.subset(chunk)?.features().clone());
        let logits = if training {
            let saved: Vec<_> = stats.iter().map(RunningStats::snapshot).collect();
            let logits = mode.training(|| model.forward(&batch))?;
            for (s, snapshot) in stats.iter().zip(saved) {
                s.restore(snapshot)?;
            }
            logits
        } else {
            mode.evaluating(|| model.forward(&batch))?
        };
        predicted.extend(predictions(&logits.value())?);
    }
    accuracy(&predicted, data.labels())
}

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the model seed, for experiments.
    let seed: u64 = match std::env::args().nth(1) {
        Some(text) => text.parse()?,
        None => 7,
    };
    let train_set = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(1))?;
    let validation = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(2))?;
    println!(
        "spirals: train {}, validation {}; MLP 2-{WIDTH}x{HIDDEN_LAYERS}-3, relu, He",
        train_set.examples(),
        validation.examples()
    );
    println!(
        "SGD momentum 0.9, batch {BATCH}, {EPOCHS} epochs, model seed {seed}; validation loss / accuracy"
    );
    print!("{:<8}", "rate");
    for name in ["none", "batch norm", "layer norm"] {
        print!("{name:>18}");
    }
    println!();
    let mut kept = None;
    for rate in RATES {
        print!("{rate:<8}");
        for norm in [Norm::None, Norm::Batch, Norm::Layer] {
            let mode = Mode::new();
            let mut random = Random::new(seed);
            let (model, stats) = network(norm, &mode, &mut random)?;
            match train(&model, &mode, rate, [&train_set, &validation], &mut random)? {
                Ok((loss, acc)) => print!("{:>18}", format!("{loss:.4} / {acc:.3}")),
                Err(epoch) => print!("{:>18}", format!("not finite ({epoch})")),
            }
            if norm == Norm::Batch && rate == 0.1 {
                kept = Some((model, mode, stats));
            }
        }
        println!();
    }

    // The batch-normalized network trained at rate 0.1, in a fixed shuffled
    // order: spirals lists the points class by class.
    let (model, mode, stats) = kept.expect("rate 0.1 is in the list");
    let mut order: Vec<usize> = (0..validation.examples()).collect();
    Random::new(5).shuffle(&mut order);
    let shuffled = validation.subset(&order)?;
    println!("batch norm, rate 0.1: validation accuracy by batch size");
    for size in [2, 8, 32, 300] {
        let eval = batched_accuracy(&model, &mode, &stats, &shuffled, size, false)?;
        let train = batched_accuracy(&model, &mode, &stats, &shuffled, size, true)?;
        println!("  batch {size:>3}: evaluation mode {eval:.3}, training mode {train:.3}");
    }
    Ok(())
}

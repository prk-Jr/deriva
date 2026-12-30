//! Experiment E4: clipping the gradient norm of SGD in E2's deep MLP
//! without normalization, at two high learning rates.

use std::error::Error;

use deriva_nn::metrics::predictions;
use deriva_nn::{
    Activation, Init, Layer, Linear, NnError, Optimizer, Random, Sequential, Sgd, SgdSettings,
    cross_entropy, evaluate,
};
use deriva_tensor::Var;
use deriva_train::{LrSchedule, Scheduled, gradient_norm};

const EPOCHS: usize = 40;
const BATCH: usize = 30;
const MAX_NORM: f64 = 1.0;

fn network(random: &mut Random) -> Result<Sequential, NnError> {
    let mut layers: Vec<Box<dyn Layer>> = Vec::new();
    let mut inputs = 2;
    for _ in 0..6 {
        layers.push(Box::new(Linear::new(inputs, 32, Init::He, random)?));
        layers.push(Box::new(Activation::Relu));
        inputs = 32;
    }
    layers.push(Box::new(Linear::new(32, 3, Init::He, random)?));
    Ok(Sequential::new(layers))
}

/// What one run measured.
struct Run {
    norms: Vec<f64>,
    clipped: usize,
    updates: usize,
    stopped: Option<usize>,
}

/// Trains with an explicit batch loop so that every update's gradient norm
/// is seen before the step, and a loss that stops being finite is recorded
/// with its update number instead of ending the program.
fn train(
    model: &Sequential,
    rate: f64,
    clip: bool,
    data: &deriva_nn::Dataset,
    random: &mut Random,
) -> Result<Run, NnError> {
    let settings = SgdSettings {
        learning_rate: rate,
        momentum: 0.9,
        weight_decay: 0.0,
    };
    let inner = Sgd::new(model.parameters(), settings)?;
    let mut optimizer = Scheduled::new(inner, LrSchedule::constant());
    if clip {
        optimizer = optimizer.with_clipping(MAX_NORM)?;
    }
    let mut run = Run {
        norms: Vec::new(),
        clipped: 0,
        updates: 0,
        stopped: None,
    };
    for _ in 0..EPOCHS {
        // The same batches as Part IV's train_epoch, which E2 uses.
        let mut order: Vec<usize> = (0..data.examples()).collect();
        random.shuffle(&mut order);
        for rows in order.chunks(BATCH) {
            let batch = data.subset(rows)?;
            let logits = model.forward(&Var::constant(batch.features().clone()))?;
            run.updates += 1;
            let loss = match cross_entropy(&logits, batch.labels()) {
                Ok(loss) if loss.value().item().is_some_and(f64::is_finite) => loss,
                Ok(_) | Err(NnError::NotFinite { .. }) => {
                    run.stopped = Some(run.updates);
                    return Ok(run);
                }
                Err(other) => return Err(other),
            };
            optimizer.zero_grad();
            loss.backward()?;
            // Reading the norm changes nothing; the clipped arm clips in step.
            let norm = match gradient_norm(optimizer.parameters()) {
                Ok(norm) => norm,
                Err(NnError::NotFinite { .. }) => {
                    run.stopped = Some(run.updates);
                    return Ok(run);
                }
                Err(other) => return Err(other),
            };
            if run.norms.len() < 100 {
                run.norms.push(norm);
            }
            if norm > MAX_NORM {
                run.clipped += 1;
            }
            optimizer.step()?;
        }
    }
    Ok(run)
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
        "E2's MLP without normalization; SGD momentum 0.9, batch {BATCH}, {EPOCHS} epochs, model seed {seed}; clip at {MAX_NORM}"
    );
    for rate in [0.3, 1.0] {
        for clip in [false, true] {
            let mut random = Random::new(seed);
            let model = network(&mut random)?;
            let run = train(&model, rate, clip, &train_set, &mut random)?;
            let mut first = run.norms.clone();
            first.sort_by(f64::total_cmp);
            let median = first[first.len() / 2];
            let largest = first.last().copied().unwrap_or(f64::NAN);
            let result = match run.stopped {
                Some(update) => format!("loss not finite at update {update}"),
                None => {
                    let e = evaluate(&model, &validation)?;
                    let features = Var::constant(validation.features().clone());
                    let mut classes = predictions(&model.forward(&features)?.value())?;
                    classes.sort_unstable();
                    classes.dedup();
                    format!(
                        "validation loss {:.4}, accuracy {:.3}, classes predicted {}",
                        e.loss,
                        e.accuracy,
                        classes.len()
                    )
                }
            };
            println!(
                "rate {rate}, {}: first 100 norms median {median:.3}, max {largest:.3e}; above {MAX_NORM} in {} of {} updates; {result}",
                if clip { "clipped" } else { "unclipped" },
                run.clipped,
                run.updates
            );
        }
    }
    Ok(())
}

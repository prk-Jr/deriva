//! Trains the Iris model under simulated reduced-precision policies and
//! compares each run with f64 training from the same start.

// This example uses the capstone's parser and split but not its save and load
// functions; the module is shared unchanged, so allow those to go unused here.
#[allow(dead_code)]
#[path = "support/iris.rs"]
mod iris;
#[path = "support/precision.rs"]
mod precision;

use std::error::Error;
use std::fs;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Dataset, FitSettings, Init, Layer, Random, Standardizer, fit};
use precision::{BF16, BF16_TRUNCATED, F16, F32, Format, Policy, SimulatedSgd};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const VALIDATION_ROWS: usize = 30;
const SPLIT_SEED: u64 = 1936;
const MODEL_SEED: u64 = 7;
const WIDTHS: [usize; 3] = [iris::FEATURES, 8, 3];
const LEARNING_RATE: f64 = 0.1;
const SETTINGS: FitSettings = FitSettings {
    epochs: 60,
    batch_size: 16,
    patience: None,
};

/// A loss 2^16 times smaller, with a learning rate 2^16 times larger: the same
/// updates in exact arithmetic, but gradients 2^16 times smaller.
const SMALL_LOSS: f64 = 1.0 / 65536.0;

const fn policy(
    parameters: Option<Format>,
    gradients: Option<Format>,
    loss_scale: f64,
    master: bool,
) -> Policy {
    Policy {
        parameters,
        gradients,
        loss_scale,
        master,
    }
}

const POLICIES: [(&str, Policy); 8] = [
    ("f64", Policy::F64),
    ("f32 parameters", policy(Some(F32), None, 1.0, false)),
    ("bf16 parameters", policy(Some(BF16), None, 1.0, false)),
    (
        "bf16 parameters, truncated",
        policy(Some(BF16_TRUNCATED), None, 1.0, false),
    ),
    (
        "bf16 parameters + f64 master",
        policy(Some(BF16), None, 1.0, true),
    ),
    ("f16 gradients", policy(None, Some(F16), 1.0, false)),
    (
        "f16 gradients, loss x 2^-16",
        policy(None, Some(F16), SMALL_LOSS, false),
    ),
    (
        "  + loss scaling x 2^10",
        policy(None, Some(F16), SMALL_LOSS * 1024.0, false),
    ),
];

/// The result of one training run.
struct Run {
    /// Loss, accuracy and counters, formatted as one table row.
    line: String,
    /// Every final parameter value, in order.
    parameters: Vec<f64>,
    /// The smallest non-zero |gradient| the optimizer saw.
    smallest: f64,
}

/// One training run from the same initial weights and batch order.
fn run(policy: Policy, train: &Dataset, validation: &Dataset) -> Result<Run, Box<dyn Error>> {
    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let mut optimizer = SimulatedSgd::new(model.parameters(), LEARNING_RATE, policy)?;
    let history = fit(
        &model,
        &mut optimizer,
        train,
        validation,
        SETTINGS,
        &mut random,
    )?;
    let last = history.last().ok_or("no epochs")?;
    let stats = optimizer.stats();
    let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
    let line = format!(
        "{:>10.4} {:>9.4} {:>5.0}/{VALIDATION_ROWS} {:>9.1}% {:>8.2}%",
        last.train_loss,
        last.validation.loss,
        last.validation.accuracy * VALIDATION_ROWS as f64,
        percent(stats.unchanged, stats.updates),
        percent(stats.flushed, stats.gradients),
    );
    let parameters = model
        .parameters()
        .iter()
        .flat_map(|p| p.value().to_vec())
        .collect();
    Ok(Run {
        line,
        parameters,
        smallest: stats.smallest,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, SPLIT_SEED)?;
    let scaler = Standardizer::fit(&train_raw)?;
    let (train, validation) = (scaler.apply(&train_raw)?, scaler.apply(&validation_raw)?);
    println!(
        "Iris, widths {WIDTHS:?} tanh, SGD {LEARNING_RATE}, batch {}, {} epochs; f64 arithmetic throughout",
        SETTINGS.batch_size, SETTINGS.epochs
    );
    println!(
        "{:<30} {:>10} {:>9} {:>8} {:>10} {:>9} {:>11} {:>7}",
        "policy", "train loss", "val loss", "val", "unchanged", "flushed", "max|p-p64|", "sum|p|"
    );
    let reference = run(Policy::F64, &train, &validation)?;
    for (name, policy) in POLICIES {
        let result = run(policy, &train, &validation)?;
        let distance = result
            .parameters
            .iter()
            .zip(&reference.parameters)
            .map(|(p, r)| (p - r).abs())
            .fold(0.0, f64::max);
        let size: f64 = result.parameters.iter().map(|p| p.abs()).sum();
        println!("{name:<30} {} {distance:>11.1e} {size:>7.2}", result.line);
    }
    println!(
        "smallest non-zero |gradient| in the f64 run: {:.1e}",
        reference.smallest
    );
    Ok(())
}

//! The training loop and honest evaluation.

use deriva_tensor::{Tensor, Var};

use crate::loss::cross_entropy;
use crate::metrics::{accuracy, predictions};
use crate::{Dataset, Layer, NnError, Optimizer, Random};

/// How a model does on one dataset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation {
    /// The mean cross-entropy.
    pub loss: f64,
    /// The fraction classified correctly.
    pub accuracy: f64,
}

/// Measures a model. Changes nothing.
///
/// # Errors
///
/// If the model cannot use the data, or produces NaN.
pub fn evaluate(model: &dyn Layer, data: &Dataset) -> Result<Evaluation, NnError> {
    let logits = model.forward(&Var::constant(data.features().clone()))?;
    let loss = cross_entropy(&logits, data.labels())?;
    let predicted = predictions(&logits.value())?;
    Ok(Evaluation {
        loss: finite_loss(&loss)?,
        accuracy: accuracy(&predicted, data.labels())?,
    })
}

/// Updates the model once per batch, going through all examples once in a
/// random order. Returns the mean training loss, each batch measured just
/// before its update.
///
/// # Errors
///
/// [`NnError::NotFinite`] if the loss stops being a finite number; that batch
/// makes no update. [`NnError::Zero`] for a batch size of 0.
pub fn train_epoch(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    data: &Dataset,
    batch_size: usize,
    random: &mut Random,
) -> Result<f64, NnError> {
    if batch_size == 0 {
        let what = "examples in a batch";
        return Err(NnError::Zero { what });
    }
    let mut order: Vec<usize> = (0..data.examples()).collect();
    random.shuffle(&mut order);
    let mut total = 0.0;
    for rows in order.chunks(batch_size) {
        let batch = data.subset(rows)?;
        let logits = model.forward(&Var::constant(batch.features().clone()))?;
        let loss = cross_entropy(&logits, batch.labels())?;
        // The last batch can be smaller, so weight each by its examples.
        total += finite_loss(&loss)? * rows.len() as f64;
        optimizer.zero_grad();
        loss.backward()?;
        optimizer.step()?;
    }
    Ok(total / data.examples() as f64)
}

/// How long to train.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitSettings {
    /// The most passes over the training set.
    pub epochs: usize,
    /// Examples per update.
    pub batch_size: usize,
    /// With `Some(n)`: stop after `n` epochs without a lower validation loss,
    /// and restore the best parameters. With `None`: run every epoch and keep
    /// the last parameters.
    pub patience: Option<usize>,
}

/// One epoch of a training run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpochRecord {
    /// Counted from 1.
    pub epoch: usize,
    /// Mean loss of the epoch's batches, while the model was changing.
    pub train_loss: f64,
    /// The model on the validation set, after the epoch.
    pub validation: Evaluation,
}

/// Trains, measuring the validation set after every epoch. Returns the
/// records of all epochs run.
///
/// # Errors
///
/// As [`train_epoch`] and [`evaluate`]; [`NnError::Zero`] for a patience of 0.
pub fn fit(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    train: &Dataset,
    validation: &Dataset,
    settings: FitSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    if settings.patience == Some(0) {
        return Err(NnError::Zero { what: "patience" });
    }
    let parameters = model.parameters();
    let mut records = Vec::new();
    let mut best = Best::new(&parameters);
    for epoch in 1..=settings.epochs {
        let train_loss = train_epoch(model, optimizer, train, settings.batch_size, random)?;
        let validation = evaluate(model, validation)?;
        records.push(EpochRecord {
            epoch,
            train_loss,
            validation,
        });
        if validation.loss < best.loss {
            best = Best {
                loss: validation.loss,
                epoch,
                values: snapshot(&parameters),
            };
        }
        if settings.patience.is_some_and(|n| epoch - best.epoch >= n) {
            break;
        }
    }
    if settings.patience.is_some() {
        for (parameter, value) in parameters.iter().zip(best.values) {
            parameter.set_value(value)?;
        }
    }
    Ok(records)
}

/// The epoch with the lowest validation loss so far.
struct Best {
    loss: f64,
    epoch: usize,
    values: Vec<Tensor>,
}

impl Best {
    fn new(parameters: &[Var]) -> Self {
        Self {
            loss: f64::INFINITY,
            epoch: 0,
            values: snapshot(parameters),
        }
    }
}

/// Cheap: tensors are immutable and share their storage.
fn snapshot(parameters: &[Var]) -> Vec<Tensor> {
    parameters.iter().map(Var::value).collect()
}

/// The loss as a plain number, or an error if training has blown up.
fn finite_loss(loss: &Var) -> Result<f64, NnError> {
    match loss.value().item() {
        Some(value) if value.is_finite() => Ok(value),
        _ => Err(NnError::NotFinite { what: "the loss" }),
    }
}

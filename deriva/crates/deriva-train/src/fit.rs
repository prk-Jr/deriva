//! A training run that switches its network between training and evaluation.

use deriva_nn::{Dataset, EpochRecord, Layer, NnError, Optimizer, Random, evaluate, train_epoch};

use crate::mode::Mode;

/// How long to train.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSettings {
    /// Passes over the training set.
    pub epochs: usize,
    /// Examples per update.
    pub batch_size: usize,
}

/// Trains for a fixed number of epochs. Each epoch runs Part IV's
/// [`train_epoch`] in training mode, then [`evaluate`] on the validation set
/// in evaluation mode. The mode is back in its previous phase afterwards,
/// also after an error. There is no early stopping.
///
/// # Errors
///
/// As [`train_epoch`] and [`evaluate`]; the records of earlier epochs are
/// then lost, so a run that must report where it failed writes its own loop.
pub fn fit_with_mode(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    mode: &Mode,
    train: &Dataset,
    validation: &Dataset,
    settings: RunSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    let mut records = Vec::new(); // not with_capacity: epochs may be huge
    for epoch in 1..=settings.epochs {
        let train_loss =
            mode.training(|| train_epoch(model, optimizer, train, settings.batch_size, random))?;
        let validation = mode.evaluating(|| evaluate(model, validation))?;
        records.push(EpochRecord {
            epoch,
            train_loss,
            validation,
        });
    }
    Ok(records)
}

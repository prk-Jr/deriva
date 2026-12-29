//! `train-tabular` and `predict-tabular`: an MLP on rows of numbers.

use std::io::Write;
use std::path::Path;

use deriva::cpu::matmul::Method;
use deriva::engine::model::{HiddenActivation, Model};
use deriva::engine::{CpuBackend, training::fit_with_backend};
use deriva::nn::FitSettings;
use deriva::nn::metrics::predictions;
use deriva::prelude::*;

use crate::count_correct;
use crate::files::{archive, check_out, data, load, read_text, write};
use crate::{CliError, TabularSettings};

/// Trains on `data` and reports each step on `out`. One row in five, at
/// least one, is held out for validation; the scaler sees only the rest.
///
/// # Errors
///
/// [`CliError::Unusable`] for fewer than 5 rows, and errors of training.
pub fn train(
    data: &Dataset,
    classes: Vec<String>,
    settings: &TabularSettings,
    out: &mut dyn Write,
) -> Result<TabularModel, CliError> {
    let (rows, validation) = (data.examples(), data.examples() / 5);
    if validation == 0 {
        return Err(CliError::Unusable(format!(
            "{rows} rows; training needs at least 5, because one row in five is held out for validation"
        )));
    }
    let mut parts = data.split(
        &[rows - validation, validation],
        &mut Random::new(settings.split_seed),
    )?;
    let (validation, train) = (
        parts.pop().expect("two parts"),
        parts.pop().expect("two parts"),
    );
    writeln!(
        out,
        "split (seed {}): train {}, validation {}",
        settings.split_seed,
        train.examples(),
        validation.examples()
    )?;
    let scaler = Scaler::fit(&train)?;
    let (train, validation) = (scaler.apply(&train)?, scaler.apply(&validation)?);

    let mut random = Random::new(settings.seed);
    let widths = [data.width(), settings.hidden, classes.len()];
    let mlp = Model::new(&widths, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(mlp.parameters(), adam_settings)?;
    writeln!(
        out,
        "model: {widths:?} tanh, Adam {}, batch {}, {} epochs, seed {}",
        settings.learning_rate, settings.batch, settings.epochs, settings.seed
    )?;
    let fit = FitSettings {
        epochs: settings.epochs,
        batch_size: settings.batch,
        patience: None,
    };
    let backend = CpuBackend::PartV(Method::Packed);
    let history = fit_with_backend(
        backend,
        &mlp,
        &mut adam,
        &train,
        &validation,
        fit,
        &mut random,
    )?;
    for record in &history {
        if record.epoch == 1 || record.epoch % 15 == 0 || record.epoch == settings.epochs {
            writeln!(
                out,
                "epoch {:>2}: train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
                record.epoch, record.train_loss, record.validation.loss, record.validation.accuracy
            )?;
        }
    }
    let result = evaluate(&mlp, &validation)?;
    let logits = mlp.forward(&Var::constant(validation.features().clone()))?;
    let predicted = predictions(&logits.value())?;
    let correct = count_correct(&predicted, validation.labels());
    writeln!(
        out,
        "validation: loss {:.4}, accuracy {:.3} ({correct}/{})",
        result.loss,
        result.accuracy,
        validation.examples()
    )?;
    TabularModel::new(classes, scaler, mlp).map_err(CliError::Model)
}

/// `deriva train-tabular DATA --out MODEL`.
pub fn train_command(
    data_path: &Path,
    model_path: &Path,
    header: bool,
    settings: &TabularSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let table =
        parse_table(&read_text(data_path)?, header, Columns::Labeled).map_err(data(data_path))?;
    let classes = table.classes();
    let dataset = table.to_dataset(&classes).map_err(data(data_path))?;
    writeln!(
        out,
        "data: {} rows, {} features, classes {classes:?}",
        dataset.examples(),
        dataset.width()
    )?;
    let model = train(&dataset, classes, settings, out)?;
    let bytes = model.to_bytes().map_err(archive(model_path))?;
    write(model_path, &bytes)?;
    writeln!(
        out,
        "saved {} ({} bytes)",
        model_path.display(),
        bytes.len()
    )?;
    Ok(())
}

/// `deriva predict-tabular MODEL DATA`: one class name per row on `out`;
/// with labels, the accuracy on `err`.
pub fn predict_command(
    model_path: &Path,
    data_path: &Path,
    header: bool,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, TabularModel::from_bytes)?;
    let columns = Columns::Features(model.scaler().width());
    let table = parse_table(&read_text(data_path)?, header, columns).map_err(data(data_path))?;
    // Labels are checked first, so a bad file prints no predictions.
    let truth = match table.labels() {
        Some(_) => Some(table.to_dataset(model.classes()).map_err(data(data_path))?),
        None => None,
    };
    let predicted = model.predict(&table.features())?;
    for &label in &predicted {
        writeln!(out, "{}", model.classes()[label])?;
    }
    let rows = table.rows();
    let Some(truth) = truth else {
        writeln!(
            err,
            "{}: {rows} rows, no labels to compare with",
            data_path.display()
        )?;
        return Ok(());
    };
    let correct = count_correct(&predicted, truth.labels());
    writeln!(
        err,
        "{}: {rows} rows, accuracy {:.3} ({correct}/{rows})",
        data_path.display(),
        correct as f64 / rows as f64
    )?;
    Ok(())
}

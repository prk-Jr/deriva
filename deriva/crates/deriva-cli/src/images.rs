//! `make-shapes`, `train-images` and `predict-images`: a CNN on images.

use std::io::Write;
use std::path::Path;

use deriva::nn::metrics::confusion_matrix;
use deriva::prelude::*;
use deriva::vision::shapes::{SIDE, shape_images};

use crate::files::{archive, check_out, data, load, read_text, write};
use crate::{CliError, ImageSettings, count_correct};

/// The Part IX shapes, in label order.
pub const SHAPES: [&str; 4] = ["plus", "cross", "ell", "tee"];

/// The noise of the Part IX images.
pub const NOISE: f64 = 0.25;

/// `deriva make-shapes --out FILE`: seeded synthetic images, exactly as
/// Part IX draws them.
pub fn make_shapes_command(
    path: &Path,
    per_class: usize,
    seed: u64,
    (first, last): (usize, usize),
    out: &mut dyn Write,
) -> Result<(), CliError> {
    // The only setting `shape_images` can refuse here is the range.
    let name_the_option = |error: NnError| match error {
        NnError::InvalidSetting { .. } => {
            CliError::Unusable(format!("--columns {first}-{last}: {error}"))
        }
        other => CliError::Network(other),
    };
    let mut random = Random::new(seed);
    let images =
        shape_images(per_class, first..=last, NOISE, &mut random).map_err(name_the_option)?;
    let classes = SHAPES.map(String::from).to_vec();
    let set = ImageSet::new(SIDE, SIDE, classes, images).expect("shape images fit the format");
    write(path, set.to_text().as_bytes())?;
    writeln!(
        out,
        "wrote {} images of {SIDE}×{SIDE} to {} ({per_class} per shape, left columns {first}-{last}, noise {NOISE}, seed {seed})",
        set.data().examples(),
        path.display()
    )?;
    Ok(())
}

/// Trains the Part IX CNN on every image of `set`.
///
/// # Errors
///
/// If the architecture does not fit the images (it needs square images of
/// at least 2×2), and errors of training.
pub fn train(
    set: &ImageSet,
    settings: &ImageSettings,
    out: &mut dyn Write,
) -> Result<ImageModel, CliError> {
    let mut random = Random::new(settings.seed);
    let spec = CnnSpec::part_nine(set.height(), set.width(), set.classes().len());
    let model =
        ImageModel::new(spec, set.classes().to_vec(), &mut random).map_err(CliError::Model)?;
    writeln!(
        out,
        "model: Part IX CNN, {} parameters; Adam {}, batch {}, {} epochs, seed {}",
        model.parameter_count(),
        settings.learning_rate,
        settings.batch,
        settings.epochs,
        settings.seed
    )?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), adam_settings)?;
    for epoch in 1..=settings.epochs {
        let loss = train_epoch(&model, &mut adam, set.data(), settings.batch, &mut random)?;
        if epoch == 1 || epoch % 10 == 0 || epoch == settings.epochs {
            writeln!(out, "epoch {epoch:>2}: train loss {loss:.4}")?;
        }
    }
    let result = evaluate(&model, set.data())?;
    writeln!(
        out,
        "train: loss {:.4}, accuracy {:.3}",
        result.loss, result.accuracy
    )?;
    Ok(model)
}

/// `deriva train-images DATA --out MODEL`.
pub fn train_command(
    data_path: &Path,
    model_path: &Path,
    settings: &ImageSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let set = read_images(&read_text(data_path)?).map_err(data(data_path))?;
    writeln!(
        out,
        "data: {} images of {}×{}, classes {:?}",
        set.data().examples(),
        set.height(),
        set.width(),
        set.classes()
    )?;
    let model = train(&set, settings, out)?;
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

/// The file's labels renumbered in the model's class order, by name.
fn relabel(
    file: &ImageFile,
    labels: &[usize],
    classes: &[String],
    path: &Path,
) -> Result<Dataset, CliError> {
    let order = file
        .classes()
        .iter()
        .map(|name| {
            classes
                .iter()
                .position(|class| class == name)
                .ok_or_else(|| {
                    CliError::Unusable(format!(
                        "{}: class {name:?} is not one of the model's classes {classes:?}",
                        path.display()
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labels = labels.iter().map(|&label| order[label]).collect();
    Ok(Dataset::new(file.images().clone(), labels, classes.len())?)
}

/// `deriva predict-images MODEL DATA`: one class name per image on `out`;
/// for a file with labels, the accuracy, loss and confusion matrix on `err`.
pub fn predict_command(
    model_path: &Path,
    data_path: &Path,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, ImageModel::from_bytes)?;
    let file = read_image_file(&read_text(data_path)?).map_err(data(data_path))?;
    let (height, width) = (model.spec().height, model.spec().width);
    if (file.height(), file.width()) != (height, width) {
        return Err(CliError::Unusable(format!(
            "{}: images of {}×{}, but the model reads {height}×{width}",
            data_path.display(),
            file.height(),
            file.width()
        )));
    }
    // Labels are checked first, so a bad file prints no predictions.
    let truth = match file.labels() {
        Some(labels) => Some(relabel(&file, labels, model.classes(), data_path)?),
        None => None,
    };
    let predicted = model.predict(file.images())?;
    for &label in &predicted {
        writeln!(out, "{}", model.classes()[label])?;
    }
    let rows = predicted.len();
    let Some(truth) = truth else {
        writeln!(
            err,
            "{}: {rows} images, no labels to compare with",
            data_path.display()
        )?;
        return Ok(());
    };
    let correct = count_correct(&predicted, truth.labels());
    let result = evaluate(&model, &truth)?;
    writeln!(
        err,
        "{}: {rows} images, accuracy {:.3} ({correct}/{rows}), loss {:.4}",
        data_path.display(),
        result.accuracy,
        result.loss
    )?;
    let confusion = confusion_matrix(&predicted, truth.labels(), truth.classes())?;
    writeln!(
        err,
        "confusion (rows = true class {:?}): {confusion:?}",
        model.classes()
    )?;
    Ok(())
}

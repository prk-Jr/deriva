//! The `deriva` command-line program, as a library so that it can be
//! tested without starting a process. `src/main.rs` only collects the
//! arguments, calls [`run`] and turns the result into an exit code.

pub mod args;
pub mod error;
pub mod files;
pub mod images;
pub mod tabular;
pub mod text;

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::Path;

use deriva::prelude::*;

pub use args::{Command, ImageSettings, Sampling, TabularSettings, TextSettings, parse};
pub use error::CliError;

/// The text `deriva --help` prints.
pub const HELP: &str = "\
deriva: train, save and use Deriva models

Usage: deriva <COMMAND> [ARGUMENTS] [OPTIONS]

Commands:
  train-tabular DATA --out MODEL     train an MLP on a CSV file (numbers, then a label)
      [--header] [--epochs N] [--seed S] [--split-seed S]
  predict-tabular MODEL DATA         print the class of every row
      [--header]
  make-shapes --out FILE             write synthetic 8×8 shape images
      [--per-class N] [--seed S] [--columns FIRST-LAST]
  train-images DATA --out MODEL      train a CNN on an image file
      [--epochs N] [--seed S]
  predict-images MODEL DATA          print the class of every image
  train-text CORPUS --out MODEL      train a character transformer on a text
      [--steps N] [--seed S]
  generate MODEL --prompt TEXT       continue a prompt
      [--length N] [--seed S] [--temperature T | --greedy]
  inspect MODEL                      describe a model file
  help                               print this text

Results go to standard output, problems to standard error.
Exit status: 0 on success, 1 if a command fails, 2 for a usage error.
";

/// The report of a command whose result is a file, written while the work
/// goes on, best effort. If a write fails (for example because the reader
/// of a pipe has gone away), the rest of the report is dropped and the work
/// continues, so the model is still saved. Commands whose standard output
/// *is* the result (predictions, generated text) stop instead.
pub struct Report<'a> {
    out: &'a mut dyn Write,
    open: bool,
}

impl<'a> Report<'a> {
    /// A report written to `out`.
    pub fn new(out: &'a mut dyn Write) -> Self {
        Self { out, open: true }
    }

    /// Whether every write so far has succeeded.
    pub fn is_open(&self) -> bool {
        self.open
    }
}

impl Write for Report<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.open && self.out.write_all(buf).is_err() {
            self.open = false;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.open && self.out.flush().is_err() {
            self.open = false;
        }
        Ok(())
    }
}

/// The number of predictions equal to their labels.
pub fn count_correct(predicted: &[usize], labels: &[usize]) -> usize {
    predicted.iter().zip(labels).filter(|(p, l)| p == l).count()
}

/// Parses the words after the program name and runs the command. Results
/// go to `out`; summaries meant for people, not for other programs, go to
/// `err`.
///
/// # Errors
///
/// Any [`CliError`]; its [`CliError::exit_code`] says how the process
/// should end.
pub fn run(words: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), CliError> {
    match parse(words)? {
        Command::Help => out.write_all(HELP.as_bytes())?,
        Command::Version => writeln!(out, "deriva {}", env!("CARGO_PKG_VERSION"))?,
        Command::Inspect { model } => inspect(&model, out)?,
        Command::TrainTabular {
            data,
            out: path,
            header,
            settings,
        } => tabular::train_command(&data, &path, header, &settings, &mut Report::new(out))?,
        Command::PredictTabular {
            model,
            data,
            header,
        } => tabular::predict_command(&model, &data, header, out, err)?,
        Command::MakeShapes {
            out: path,
            per_class,
            seed,
            columns,
        } => {
            let report = &mut Report::new(out);
            images::make_shapes_command(&path, per_class, seed, columns, report)?
        }
        Command::TrainImages {
            data,
            out: path,
            settings,
        } => images::train_command(&data, &path, &settings, &mut Report::new(out))?,
        Command::PredictImages { model, data } => images::predict_command(&model, &data, out, err)?,
        Command::TrainText {
            corpus,
            out: path,
            settings,
        } => text::train_command(&corpus, &path, &settings, &mut Report::new(out))?,
        Command::Generate {
            model,
            prompt,
            length,
            sampling,
        } => text::generate_command(&model, &prompt, length, sampling, out)?,
    }
    Ok(())
}

/// `deriva inspect MODEL`: what a model file holds.
fn inspect(path: &Path, out: &mut dyn Write) -> Result<(), CliError> {
    let bytes = files::read(path)?;
    let kind = kind_of(&bytes).map_err(files::archive(path))?;
    writeln!(
        out,
        "{}: {}, format version {}, {} bytes",
        path.display(),
        kind.described(),
        deriva::io::archive::VERSION,
        bytes.len()
    )?;
    match kind {
        Kind::Tabular => {
            let model = TabularModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            writeln!(out, "features: {} (standardized)", model.scaler().width())?;
            let network = model.model();
            let count = network.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", network.describe())?;
        }
        Kind::Image => {
            let model = ImageModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            let spec = model.spec();
            writeln!(out, "images: {}×{}", spec.height, spec.width)?;
            let count = model.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", model.describe())?;
        }
        Kind::Text => {
            let model = TextModel::from_bytes(&bytes).map_err(files::archive(path))?;
            let c = model.model().config();
            let count: usize = model
                .model()
                .parameters()
                .iter()
                .map(|p| p.value().len())
                .sum();
            writeln!(out, "vocabulary: {} characters", model.vocabulary().len())?;
            writeln!(out, "context: {} characters", model.context())?;
            writeln!(
                out,
                "network: {} block(s), width {}, {} heads, MLP {} ({count} parameters)",
                c.layers, c.dim, c.heads, c.hidden
            )?;
        }
    }
    Ok(())
}

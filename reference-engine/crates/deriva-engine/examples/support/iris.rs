//! Reads the Iris measurements, splits them and keeps a model on disk.
//!
//! The data file is R. A. Fisher's Iris dataset as distributed by the UCI
//! Machine Learning Repository (<https://doi.org/10.24432/C56C76>), licensed
//! under Creative Commons Attribution 4.0 International (CC BY 4.0,
//! <https://creativecommons.org/licenses/by/4.0/>).
//!
//! Shared by the `iris_capstone` example and `tests/iris.rs`.

use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use deriva_engine::model::{Model, ModelError};
use deriva_nn::{Dataset, NnError, Random};
use deriva_tensor::Tensor;

/// The class names in the order of their labels 0, 1 and 2.
pub const SPECIES: [&str; 3] = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"];

/// Measurements per flower: sepal length, sepal width, petal length and
/// petal width, all in centimetres.
pub const FEATURES: usize = 4;

/// A line of the file that is not a valid row. Lines count from 1.
#[derive(Debug, PartialEq)]
pub enum DataError {
    /// The text holds no rows at all.
    Empty,
    /// An empty line before the last row.
    BlankLine {
        /// The empty line.
        line: usize,
    },
    /// A row without exactly four measurements and a species.
    Fields {
        /// The row.
        line: usize,
        /// How many comma-separated fields it has.
        found: usize,
    },
    /// A measurement that is not a number.
    Number {
        /// The row.
        line: usize,
        /// The field, counted from 1.
        field: usize,
        /// The text that failed to parse.
        text: String,
    },
    /// A measurement that parses but is NaN or infinite.
    NotFinite {
        /// The row.
        line: usize,
        /// The field, counted from 1.
        field: usize,
    },
    /// A species name outside [`SPECIES`].
    Species {
        /// The row.
        line: usize,
        /// The name found.
        name: String,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("no rows"),
            Self::BlankLine { line } => write!(f, "line {line}: blank line between rows"),
            Self::Fields { line, found } => {
                write!(f, "line {line}: expected 5 fields, found {found}")
            }
            Self::Number { line, field, text } => {
                write!(f, "line {line}, field {field}: {text:?} is not a number")
            }
            Self::NotFinite { line, field } => {
                write!(f, "line {line}, field {field}: not a finite number")
            }
            Self::Species { line, name } => write!(f, "line {line}: unknown species {name:?}"),
        }
    }
}

impl Error for DataError {}

/// Parses `sepal length,sepal width,petal length,petal width,species` rows.
///
/// Empty lines after the last row are ignored; every other line must be a
/// complete row. Nothing is skipped silently.
///
/// # Errors
///
/// The first invalid line, or [`DataError::Empty`] if there are no rows.
pub fn parse(text: &str) -> Result<Dataset, DataError> {
    let lines: Vec<&str> = text.lines().collect();
    let rows = lines
        .iter()
        .rposition(|line| !line.is_empty())
        .map_or(0, |last| last + 1);
    if rows == 0 {
        return Err(DataError::Empty);
    }
    let mut values = Vec::with_capacity(rows * FEATURES);
    let mut labels = Vec::with_capacity(rows);
    for (index, row) in lines[..rows].iter().enumerate() {
        let line = index + 1;
        if row.is_empty() {
            return Err(DataError::BlankLine { line });
        }
        let fields: Vec<&str> = row.split(',').collect();
        if fields.len() != FEATURES + 1 {
            let found = fields.len();
            return Err(DataError::Fields { line, found });
        }
        let (species, measurements) = fields.split_last().expect("five fields");
        for (column, text) in measurements.iter().enumerate() {
            let field = column + 1;
            let value: f64 = text.parse().map_err(|_| DataError::Number {
                line,
                field,
                text: (*text).to_string(),
            })?;
            if !value.is_finite() {
                return Err(DataError::NotFinite { line, field });
            }
            values.push(value);
        }
        let label = SPECIES
            .iter()
            .position(|name| name == species)
            .ok_or_else(|| DataError::Species {
                line,
                name: (*species).to_string(),
            })?;
        labels.push(label);
    }
    let features = Tensor::from_vec(values, &[rows, FEATURES]).expect("rows × 4 values");
    Ok(Dataset::new(features, labels, SPECIES.len()).expect("checked rows, labels and values"))
}

/// How many examples belong to each class.
pub fn class_counts(data: &Dataset) -> Vec<usize> {
    let mut counts = vec![0; data.classes()];
    for &label in data.labels() {
        counts[label] += 1;
    }
    counts
}

/// Shuffles the rows with a seeded generator and returns `(train, validation)`
/// with `validation` rows in the second part.
///
/// # Errors
///
/// If `validation` is 0 or leaves no training rows.
pub fn split(data: &Dataset, validation: usize, seed: u64) -> Result<(Dataset, Dataset), NnError> {
    let available = data.examples();
    let train = available
        .checked_sub(validation)
        .ok_or(NnError::NotEnoughExamples {
            requested: validation,
            available,
        })?;
    let mut parts = data.split(&[train, validation], &mut Random::new(seed))?;
    let validation = parts.pop().expect("two sizes give two parts");
    let train = parts.pop().expect("two sizes give two parts");
    Ok((train, validation))
}

/// Writing or reading a saved model failed.
#[derive(Debug)]
pub enum StoreError {
    /// The file could not be written or read.
    Io(io::Error),
    /// The model could not be encoded, or the bytes are not a valid archive.
    Model(ModelError),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "model file: {error}"),
            Self::Model(error) => write!(f, "model archive: {error}"),
        }
    }
}

impl Error for StoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Model(error) => Some(error),
        }
    }
}

/// Writes the Part VII archive of `model` to `path`. Returns its size in bytes.
///
/// # Errors
///
/// If a parameter is not finite or the file cannot be written.
pub fn save(model: &Model, path: &Path) -> Result<usize, StoreError> {
    let bytes = model.to_bytes().map_err(StoreError::Model)?;
    fs::write(path, &bytes).map_err(StoreError::Io)?;
    Ok(bytes.len())
}

/// Reads and validates a Part VII archive from `path`.
///
/// # Errors
///
/// If the file cannot be read or is not a valid archive.
pub fn load(path: &Path) -> Result<Model, StoreError> {
    let bytes = fs::read(path).map_err(StoreError::Io)?;
    Model::from_bytes(&bytes).map_err(StoreError::Model)
}

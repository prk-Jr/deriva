//! The errors the neural-network crate can report.

use std::fmt;

use deriva_tensor::TensorError;

/// Why a neural-network operation could not be carried out.
#[derive(Debug, Clone, PartialEq)]
pub enum NnError {
    /// A tensor operation failed.
    Tensor(TensorError),
    /// A count that must be at least 1 was 0.
    Zero {
        /// What was counted.
        what: &'static str,
    },
    /// A setting is outside its allowed range.
    InvalidSetting {
        /// The setting's name.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// Data does not have the shape an operation needs.
    Shape {
        /// The operation's name.
        op: &'static str,
        /// The shape needed.
        expected: Vec<usize>,
        /// The shape given.
        actual: Vec<usize>,
    },
    /// The number of labels differs from the number of examples.
    LabelCount {
        /// Number of examples.
        examples: usize,
        /// Number of labels.
        labels: usize,
    },
    /// A label names a class that does not exist.
    LabelOutOfRange {
        /// The rejected label.
        label: usize,
        /// The number of classes.
        classes: usize,
    },
    /// More examples were requested than exist.
    NotEnoughExamples {
        /// Examples requested.
        requested: usize,
        /// Examples available.
        available: usize,
    },
    /// A number that must be finite was infinite or NaN.
    NotFinite {
        /// What the number was.
        what: &'static str,
    },
    /// The optimizer was asked to update a parameter that has no gradient.
    MissingGradient {
        /// The parameter's position in the optimizer's list.
        parameter: usize,
    },
}

impl fmt::Display for NnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Zero { what } => write!(f, "the number of {what} must be at least 1"),
            Self::InvalidSetting { name, value } => write!(f, "{name} cannot be {value}"),
            Self::Shape {
                op,
                expected,
                actual,
            } => write!(f, "{op}: expected shape {expected:?}, got {actual:?}"),
            Self::LabelCount { examples, labels } => {
                write!(f, "{examples} examples but {labels} labels")
            }
            Self::LabelOutOfRange { label, classes } => {
                write!(f, "label {label} does not exist among {classes} classes")
            }
            Self::NotEnoughExamples {
                requested,
                available,
            } => write!(f, "{requested} examples requested, {available} available"),
            Self::NotFinite { what } => write!(f, "{what} is not a finite number"),
            Self::MissingGradient { parameter } => {
                write!(f, "parameter {parameter} has no gradient")
            }
        }
    }
}

impl std::error::Error for NnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for NnError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

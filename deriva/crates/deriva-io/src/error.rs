//! What can be wrong with a data file. Every error that belongs to one line
//! names it, counting from 1 as editors do.

use std::fmt;

/// Why a data file was rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum DataError {
    /// The text holds no rows at all.
    Empty,
    /// An empty line before the last row.
    BlankLine {
        /// The empty line.
        line: usize,
    },
    /// A row with the wrong number of comma-separated fields.
    Fields {
        /// The row.
        line: usize,
        /// How many fields the row should have.
        expected: usize,
        /// How many it has.
        found: usize,
    },
    /// A field that should be a number but is not.
    Number {
        /// The row.
        line: usize,
        /// The field, counted from 1.
        field: usize,
        /// The text that failed to parse.
        text: String,
    },
    /// A number that parses but is NaN or infinite.
    NotFinite {
        /// The row.
        line: usize,
        /// The field, counted from 1.
        field: usize,
    },
    /// A field containing a double quote: quoting is not supported.
    Quoted {
        /// The row.
        line: usize,
        /// The field, counted from 1.
        field: usize,
    },
    /// A label that is empty.
    EmptyLabel {
        /// The row.
        line: usize,
    },
    /// A label outside the known classes.
    UnknownLabel {
        /// The row.
        line: usize,
        /// The label found.
        label: String,
    },
    /// Rows without labels where labels are needed.
    MissingLabels,
    /// A header line that does not say what it should.
    Header {
        /// The header line.
        line: usize,
        /// What the line should look like.
        expected: &'static str,
        /// What it holds.
        found: String,
    },
    /// A file written in a version of the format this reader does not know.
    UnsupportedVersion {
        /// The version found.
        found: String,
    },
    /// A size or count beyond what this reader accepts.
    TooLarge {
        /// What was counted.
        what: &'static str,
        /// The value found.
        value: usize,
        /// The largest value accepted.
        limit: usize,
    },
    /// Bytes that are not valid UTF-8 text.
    NotText {
        /// The line where the first invalid byte is.
        line: usize,
    },
    /// A count that must be at least 1 was 0.
    Zero {
        /// What was counted.
        what: &'static str,
    },
    /// Two sizes that must agree do not.
    Mismatch {
        /// What was compared.
        what: &'static str,
        /// The size needed.
        expected: usize,
        /// The size found.
        found: usize,
    },
    /// A class name that cannot be written in the file.
    ClassName {
        /// The name.
        name: String,
    },
    /// A text too short for the task.
    TooShort {
        /// Characters found.
        characters: usize,
        /// Characters needed.
        needed: usize,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("no rows"),
            Self::BlankLine { line } => write!(f, "line {line}: blank line between rows"),
            Self::Fields {
                line,
                expected,
                found,
            } => write!(f, "line {line}: expected {expected} fields, found {found}"),
            Self::Number { line, field, text } => {
                write!(f, "line {line}, field {field}: {text:?} is not a number")
            }
            Self::NotFinite { line, field } => {
                write!(f, "line {line}, field {field}: not a finite number")
            }
            Self::Quoted { line, field } => {
                write!(
                    f,
                    "line {line}, field {field}: quoted fields are not supported"
                )
            }
            Self::EmptyLabel { line } => write!(f, "line {line}: empty label"),
            Self::UnknownLabel { line, label } => write!(f, "line {line}: unknown label {label:?}"),
            Self::MissingLabels => f.write_str("the rows have no labels"),
            Self::Header {
                line,
                expected,
                found,
            } => write!(f, "line {line}: expected {expected:?}, found {found:?}"),
            Self::UnsupportedVersion { found } => {
                write!(f, "unsupported format version {found:?}")
            }
            Self::TooLarge { what, value, limit } => {
                write!(f, "{what} is {value}, more than the limit of {limit}")
            }
            Self::Zero { what } => write!(f, "the number of {what} must be at least 1"),
            Self::Mismatch {
                what,
                expected,
                found,
            } => write!(f, "{what}: expected {expected}, found {found}"),
            Self::ClassName { name } => write!(
                f,
                "class name {name:?} must be non-empty and distinct, without spaces, commas or quotes"
            ),
            Self::NotText { line } => write!(f, "line {line}: not valid UTF-8 text"),
            Self::TooShort { characters, needed } => {
                write!(f, "{characters} characters, at least {needed} needed")
            }
        }
    }
}

impl std::error::Error for DataError {}

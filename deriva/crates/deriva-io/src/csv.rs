//! Comma-separated rows: numbers, then an optional class label.
//!
//! The reader is strict. Every row must have the same fields, every number
//! must be finite, and nothing is skipped silently: the first problem is
//! reported with its line, counting from 1. Quoted fields are refused rather
//! than half-supported.

use deriva_nn::Dataset;
use deriva_tensor::Tensor;

use crate::DataError;

/// The most numbers per row this reader accepts.
pub const MAX_FEATURES: usize = 4096;

/// Which rows a reader expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Columns {
    /// Numbers, then a label. The first row decides how many numbers.
    Labeled,
    /// Exactly this many numbers, optionally followed by a label. The first
    /// row decides whether labels are present, and every row must agree.
    Features(usize),
}

/// Rows of numbers read from a file, with a label per row if it has them.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    width: usize,
    values: Vec<f64>,
    labels: Option<Vec<String>>,
    lines: Vec<usize>,
}

impl Table {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.lines.len()
    }

    /// The numbers per row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The line of the file each row came from.
    pub fn lines(&self) -> &[usize] {
        &self.lines
    }

    /// The label of each row, if the file has labels.
    pub fn labels(&self) -> Option<&[String]> {
        self.labels.as_deref()
    }

    /// The numbers as a `[rows, width]` matrix.
    pub fn features(&self) -> Tensor {
        Tensor::from_vec(self.values.clone(), &[self.rows(), self.width])
            .expect("the reader stores rows × width numbers")
    }

    /// The distinct labels in sorted order, so that shuffling the rows of
    /// a file never changes which number a class gets. Empty without labels.
    pub fn classes(&self) -> Vec<String> {
        let mut classes = self.labels.clone().unwrap_or_default();
        classes.sort_unstable();
        classes.dedup();
        classes
    }

    /// The rows as a dataset whose label `i` is `classes[i]`.
    ///
    /// # Errors
    ///
    /// [`DataError::MissingLabels`] if the file has no labels, and
    /// [`DataError::UnknownLabel`] for the first label not in `classes`.
    pub fn to_dataset(&self, classes: &[String]) -> Result<Dataset, DataError> {
        let labels = self.labels.as_ref().ok_or(DataError::MissingLabels)?;
        let ids = labels
            .iter()
            .zip(&self.lines)
            .map(|(label, &line)| {
                classes
                    .iter()
                    .position(|class| class == label)
                    .ok_or_else(|| DataError::UnknownLabel {
                        line,
                        label: label.clone(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Dataset::new(self.features(), ids, classes.len())
            .expect("checked rows, labels and finite values"))
    }
}

/// Reads comma-separated rows. With `header`, the first line holds column
/// names: it is skipped, but must have as many fields as the rows. Empty
/// lines after the last row are ignored.
///
/// # Errors
///
/// The first invalid line, [`DataError::Empty`] if there are no rows, and
/// [`DataError::TooLarge`] for more than [`MAX_FEATURES`] numbers per row.
pub fn parse_table(text: &str, header: bool, columns: Columns) -> Result<Table, DataError> {
    let lines: Vec<&str> = text.lines().collect();
    let end = lines
        .iter()
        .rposition(|line| !line.is_empty())
        .map_or(0, |last| last + 1);
    let first = usize::from(header);
    if end <= first {
        return Err(DataError::Empty);
    }
    let found = field_count(lines[first]);
    let line = first + 1;
    let (width, labeled) = match columns {
        Columns::Labeled if found >= 2 => (found - 1, true),
        Columns::Labeled => return Err(fields(line, 2, found)),
        Columns::Features(width) if found == width => (width, false),
        Columns::Features(width) if width > 0 && found - 1 == width => (width, true),
        Columns::Features(width) => return Err(fields(line, width.saturating_add(1), found)),
    };
    if width > MAX_FEATURES {
        let (what, limit) = ("numbers per row", MAX_FEATURES);
        return Err(DataError::TooLarge {
            what,
            value: width,
            limit,
        });
    }
    if header && field_count(lines[0]) != found {
        return Err(fields(1, found, field_count(lines[0])));
    }
    let mut reader = RowReader::new(width, labeled);
    for (index, row) in lines[first..end].iter().enumerate() {
        reader.push(row, first + index + 1)?;
    }
    Ok(reader.finish())
}

fn field_count(row: &str) -> usize {
    row.split(',').count()
}

fn fields(line: usize, expected: usize, found: usize) -> DataError {
    DataError::Fields {
        line,
        expected,
        found,
    }
}

/// Collects rows of a known shape; shared with the image format.
pub(crate) struct RowReader {
    width: usize,
    labeled: bool,
    values: Vec<f64>,
    labels: Vec<String>,
    lines: Vec<usize>,
}

impl RowReader {
    pub(crate) fn new(width: usize, labeled: bool) -> Self {
        Self {
            width,
            labeled,
            values: Vec::new(),
            labels: Vec::new(),
            lines: Vec::new(),
        }
    }

    /// Parses one row that came from `line`.
    pub(crate) fn push(&mut self, row: &str, line: usize) -> Result<(), DataError> {
        if row.is_empty() {
            return Err(DataError::BlankLine { line });
        }
        let parts: Vec<&str> = row.split(',').collect();
        let expected = self.width + usize::from(self.labeled);
        if parts.len() != expected {
            return Err(fields(line, expected, parts.len()));
        }
        if let Some(column) = parts.iter().position(|text| text.contains('"')) {
            let field = column + 1;
            return Err(DataError::Quoted { line, field });
        }
        let (numbers, label) = if self.labeled {
            let (label, numbers) = parts.split_last().expect("at least two fields");
            (numbers, Some(*label))
        } else {
            (&parts[..], None)
        };
        for (column, text) in numbers.iter().enumerate() {
            let field = column + 1;
            let value: f64 = text.parse().map_err(|_| DataError::Number {
                line,
                field,
                text: (*text).to_string(),
            })?;
            if !value.is_finite() {
                return Err(DataError::NotFinite { line, field });
            }
            self.values.push(value);
        }
        if let Some(label) = label {
            if label.is_empty() {
                return Err(DataError::EmptyLabel { line });
            }
            self.labels.push(label.to_string());
        }
        self.lines.push(line);
        Ok(())
    }

    pub(crate) fn finish(self) -> Table {
        Table {
            width: self.width,
            values: self.values,
            labels: self.labeled.then_some(self.labels),
            lines: self.lines,
        }
    }
}

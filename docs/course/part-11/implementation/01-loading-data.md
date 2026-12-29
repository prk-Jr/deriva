---
track: implementation
lesson: Part XI · Implementation lesson 1
status: available
prerequisites:
  - text: Loading and Validating Data
    link: /course/part-11/theory/04-loading-and-validating-data
  - text: File Formats and Versioning
    link: /course/part-11/theory/03-file-formats-and-versioning
companions:
  - text: Loading and Validating Data
    link: /course/part-11/theory/04-loading-and-validating-data
  - text: Saving and Loading Models
    link: /course/part-11/implementation/02-saving-and-loading-models
---

# Loading Data

<LessonMeta />

Create `deriva-io`, the crate that turns files into the datasets and texts the engine trains on. It reads three inputs: comma-separated tables of numbers with a label, like the Iris file; a small versioned text format for labelled images, like Part IX's shapes; and plain text corpora, like Part X's Declaration excerpt. Every reader is strict and reports the first problem with its line. The next lesson adds model files to the same crate. Continue in your workspace from [A Character Language Model](/course/part-10/implementation/05-character-language-model), the end of Part X.

## Learning objective {#l1-objective}

Read any well-formed table, image file or text into Part IV datasets and Part X token ids, reject every malformed one with a message that names its line and field, and show that image files round-trip bit for bit.

## Before you start {#l1-before}

| Theory | Used for |
| --- | --- |
| [Comma-separated values](../theory/04-loading-and-validating-data#csv) | What `parse_table` accepts and refuses. |
| [Strict validation](../theory/04-loading-and-validating-data#strict) and [fail fast](../theory/04-loading-and-validating-data#fail-fast) | `DataError` and its line and field numbers. |
| [From class names to labels](../theory/04-loading-and-validating-data#labels) | Sorted classes for tables, the explicit list in image files. |
| [Rows with and without labels](../theory/04-loading-and-validating-data#with-or-without) | `Columns::Features`. |
| [Text or binary](../theory/03-file-formats-and-versioning#text-or-binary) | Why images are text, and how pixels are printed. |
| [Text corpora and limits](../theory/04-loading-and-validating-data#corpus) | `Corpus` and the limits of every reader. |
| [Iris Capstone](/course/part-8/implementation-experiments/iris-capstone) | The capstone's parser, which this lesson generalizes. |

Tools: as before, no new third-party crate. The outputs were recorded with Rust 1.99.1 on an Apple M3 running macOS; every output in this lesson is the same on every platform.

## What you will build {#l1-build}

```text
crates/deriva-io/
  Cargo.toml
  src/error.rs        DataError: what can be wrong, and where
  src/csv.rs          parse_table, Table, Columns
  src/lib.rs          (first a milestone version, then this lesson's version)
  src/images.rs       ImageFile, ImageSet, read_image_file, read_images: the deriva-images format
  src/corpus.rs       Corpus: a normalized text and its vocabulary
  tests/csv.rs
  tests/images.rs
  tests/corpus.rs
  examples/io_data.rs
```

**Overview only:**

```rust
pub enum Columns { Labeled, Features(usize) }
pub fn parse_table(text: &str, header: bool, columns: Columns) -> Result<Table, DataError>;
impl Table {
    pub fn features(&self) -> Tensor;
    pub fn labels(&self) -> Option<&[String]>;
    pub fn classes(&self) -> Vec<String>;
    pub fn to_dataset(&self, classes: &[String]) -> Result<Dataset, DataError>;
}
impl ImageSet { pub fn new(height: usize, width: usize, classes: Vec<String>, data: Dataset) -> Result<Self, DataError>; pub fn to_text(&self) -> String; }
pub fn read_image_file(text: &str) -> Result<ImageFile, DataError>;   // labels optional
pub fn read_images(text: &str) -> Result<ImageSet, DataError>;        // labels required
impl Corpus { pub fn from_bytes(bytes: &[u8], needed: usize) -> Result<Self, DataError>; pub fn ids(&self) -> &[usize]; }
```

### Why not the `csv` crate? {#l1-why-not-csv}

The [`csv`](https://docs.rs/csv/latest/csv/) crate is the standard Rust CSV library. It handles quoting, other delimiters, streaming of files larger than memory, and conversion of rows into structs with Serde. Deriva's tables are small, unquoted numbers with a label, and the course needs line-exact errors in its own words. The reader below is about 230 lines including documentation, has no dependency, and every rule it enforces has a test. If you later need quoted fields or gigabyte files, switching to `csv` would change only `csv.rs`: the rest of the crate sees `Table`.

## Step 1 — Cargo.toml {#l1-cargo}

The package depends on Part IV (`Dataset`), Part III (`Tensor`) and Part X (`Vocabulary`). It inherits version, edition and lints from the workspace like every course crate, so the new folder is all it takes to add it ([Theory 1 §2](../theory/01-crates-workspaces-and-api-surfaces#workspace)). The next lesson replaces this file to add the engine and the vision crate.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Path dependencies `{ path = "../deriva-nn" }` | The course crates are in the same workspace, not on crates.io. | [The workspace](../theory/01-crates-workspaces-and-api-surfaces#workspace) |
| `version.workspace = true` and friends | One version for the whole product. | [Semantic versioning](../theory/01-crates-workspaces-and-api-surfaces#semver) |

::: code-group

```toml [crates/deriva-io/Cargo.toml]
[package]
name = "deriva-io"
description = "Data files and versioned model files for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

# Datasets come from Part IV and the vocabulary from Part X.
[dependencies]
deriva-attention = { path = "../deriva-attention" }
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }

[lints]
workspace = true
```

:::

## Step 2 — src/error.rs {#l1-error}

One enum lists everything that can be wrong with a data file. Variants that belong to a line carry it; the others (`Empty`, `MissingLabels`, `TooLarge`) describe the file as a whole. `Display` turns each into a sentence such as `line 2, field 4: "O.2" is not a number`, which the command-line program prints after the file name.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum` with named fields | Each problem carries exactly the facts that explain it. | [Handling failure: `Result`, `enum` and `?`](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `#[derive(Debug, Clone, PartialEq)]` | Tests compare whole errors with `assert_eq!`. | [Derive](/glossary/d-f#derive) |
| `impl fmt::Display` and `std::error::Error` | Messages for people, and `?` into `Box<dyn Error>`. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `{text:?}` in messages | Debug formatting quotes the text, so a stray space is visible: `" 3.5"`. | [Strict validation](../theory/04-loading-and-validating-data#strict) |

**Alternatives not chosen.**

- *One error type per reader.* Three enums would repeat `Fields`, `Number` and `NotFinite`, and the command-line program would need three conversions.
- *`String` errors.* Tests could only compare text, and code could not tell an unknown label from a bad number.
- *`#[non_exhaustive]`.* It would let a later version add variants without a breaking change ([Theory 1 §6](../theory/01-crates-workspaces-and-api-surfaces#semver)). The course's other error enums are exhaustive, and the checkpoint asks you to weigh the choice.

::: code-group

```rust [crates/deriva-io/src/error.rs]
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
```

:::

## Step 3 — src/csv.rs {#l1-csv}

`parse_table` generalizes the Iris capstone's parser to any number of columns and any labels. It works in three passes over the lines:

1. Find the last non-empty line, so that empty lines at the end are ignored, and skip the header if there is one.
2. Use the first row to decide the shape: with `Columns::Labeled`, all fields but the last are numbers; with `Columns::Features(w)`, a row of `w` fields has no label and a row of `w + 1` has one ([Theory 4 §4](../theory/04-loading-and-validating-data#with-or-without)). A header must have as many fields as that row.
3. Hand every row to `RowReader`, which checks the field count, refuses quotes, parses and checks each number, and keeps the label and the line number.

`Table::classes` returns the sorted distinct labels, and `to_dataset` maps labels to numbers through a list you give it: the table's own classes when training, the model's when predicting.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `str::lines` | Splits at `\n` and removes a `\r` before it, so Windows files work unchanged. | [Comma-separated values](../theory/04-loading-and-validating-data#csv) |
| `rposition` | The index of the last non-empty line, searching from the end. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `match` with guards (`Columns::Labeled if found >= 2`) | The shape rules read as a table of cases. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `str::parse::<f64>` then `is_finite` | Rust's parser accepts `NaN` and `inf`; the second check refuses them. | [Strict validation](../theory/04-loading-and-validating-data#strict) |
| `pub(crate) struct RowReader` | Shared with the image reader, but not part of the public API. | [The public API](../theory/01-crates-workspaces-and-api-surfaces#api-surface) |
| `Option<Vec<String>>` for labels | "No labels" differs from "zero labels"; `then_some` builds it. | [Rows with and without labels](../theory/04-loading-and-validating-data#with-or-without) |
| `sort_unstable` and `dedup` | Sorted distinct labels: numbering independent of row order. | [From class names to labels](../theory/04-loading-and-validating-data#labels) |
| `expect("…")` after checks | `Tensor::from_vec` and `Dataset::new` cannot fail once the reader has checked the counts and values; the message says why. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

**Alternatives not chosen.**

- *Trimming spaces around fields.* Convenient for numbers, but labels with stray spaces would silently become different classes ([Theory 4 §1](../theory/04-loading-and-validating-data#csv)).
- *Collecting every error.* Fail-fast messages with exact locations are shorter to implement and to read ([Theory 4 §2](../theory/04-loading-and-validating-data#fail-fast)).
- *Detecting a header automatically* (for example, "the first row has a field that is not a number"). A file whose first data row is damaged would then lose that row silently. `--header` says it explicitly.
- *Numbering classes by first appearance.* Shuffling the file would renumber them.

::: code-group

```rust [crates/deriva-io/src/csv.rs]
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
```

:::

## Step 4 — src/lib.rs, milestone 1 {#l1-milestone}

Save this first version as `crates/deriva-io/src/lib.rs`. It exposes only the error and the table reader, so you can build and test them before the image and text readers exist. Step 8 replaces it.

::: code-group

```rust [crates/deriva-io/src/lib.rs (milestone 1)]
//! Reading data files for the Deriva engine. This first version reads
//! comma-separated tables; images and text follow later in the lesson.
//!
//! ```
//! use deriva_io::{Columns, parse_table};
//! let table = parse_table("5.1,3.5,setosa\n6.2,2.9,versicolor\n", false, Columns::Labeled)?;
//! let classes = table.classes();
//! let data = table.to_dataset(&classes)?;
//! assert_eq!((data.examples(), data.width(), data.labels()), (2, 2, &[0, 1][..]));
//! # Ok::<(), deriva_io::DataError>(())
//! ```

pub mod csv;
pub mod error;

pub use csv::{Columns, Table, parse_table};
pub use error::DataError;
```

:::

## Step 5 — tests/csv.rs {#l1-csv-tests}

The tests cover each rule of the reader once: shapes and sorted classes, a header that must match, trailing lines and CRLF, rows with and without labels, every rejected row with its exact line and field, unknown labels, and the 4,096-number limit at and just above the boundary. `messages_read_like_sentences` fixes the text the command-line program will print.

::: code-group

```rust [crates/deriva-io/tests/csv.rs]
//! The comma-separated reader: shapes, labels and every rejection.

use deriva_io::{Columns, DataError, parse_table};

const FLOWERS: &str = "5.1,3.5,1.4,0.2,Iris-setosa
7.0,3.2,4.7,1.4,Iris-versicolor
6.3,3.3,6.0,2.5,Iris-virginica
4.9,3.0,1.4,0.2,Iris-setosa
";

fn error(text: &str, header: bool, columns: Columns) -> DataError {
    parse_table(text, header, columns).unwrap_err()
}

#[test]
fn labeled_rows_become_a_dataset_with_sorted_classes() {
    let table = parse_table(FLOWERS, false, Columns::Labeled).unwrap();
    assert_eq!((table.rows(), table.width()), (4, 4));
    assert_eq!(table.lines(), [1, 2, 3, 4]);
    let classes = table.classes();
    assert_eq!(
        classes,
        ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    );
    let data = table.to_dataset(&classes).unwrap();
    assert_eq!(data.labels(), [0, 1, 2, 0]);
    assert_eq!(data.classes(), 3);
    assert_eq!(data.features().shape(), [4, 4]);
    assert_eq!(data.features().to_vec()[4..8], [7.0, 3.2, 4.7, 1.4]);
}

#[test]
fn class_numbers_do_not_depend_on_row_order() {
    let reversed: String = FLOWERS.lines().rev().map(|l| format!("{l}\n")).collect();
    let a = parse_table(FLOWERS, false, Columns::Labeled).unwrap();
    let b = parse_table(&reversed, false, Columns::Labeled).unwrap();
    assert_eq!(a.classes(), b.classes());
}

#[test]
fn a_header_is_skipped_but_must_match_the_rows() {
    let text = format!("sl,sw,pl,pw,species\n{FLOWERS}");
    let table = parse_table(&text, true, Columns::Labeled).unwrap();
    assert_eq!((table.rows(), table.lines()[0]), (4, 2));
    let short = format!("sl,sw,species\n{FLOWERS}");
    let expected = DataError::Fields {
        line: 1,
        expected: 5,
        found: 3,
    };
    assert_eq!(error(&short, true, Columns::Labeled), expected);
    assert_eq!(error("a,b,c\n", true, Columns::Labeled), DataError::Empty);
}

#[test]
fn trailing_empty_lines_are_ignored_and_crlf_is_accepted() {
    let text = "1,2,a\r\n3,4,b\r\n\n\n";
    let table = parse_table(text, false, Columns::Labeled).unwrap();
    assert_eq!(table.rows(), 2);
    assert_eq!(table.labels().unwrap(), ["a", "b"]);
}

#[test]
fn known_widths_accept_rows_with_or_without_labels() {
    let unlabeled = parse_table("1,2\n3,4\n", false, Columns::Features(2)).unwrap();
    assert_eq!(unlabeled.labels(), None);
    assert_eq!(unlabeled.features().to_vec(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        unlabeled.to_dataset(&["a".to_string()]),
        Err(DataError::MissingLabels)
    );
    let labeled = parse_table("1,2,a\n3,4,b\n", false, Columns::Features(2)).unwrap();
    assert_eq!(labeled.labels().unwrap(), ["a", "b"]);
    let expected = DataError::Fields {
        line: 1,
        expected: 3,
        found: 4,
    };
    assert_eq!(error("1,2,3,a\n", false, Columns::Features(2)), expected);
    let mixed = DataError::Fields {
        line: 2,
        expected: 2,
        found: 3,
    };
    assert_eq!(error("1,2\n3,4,b\n", false, Columns::Features(2)), mixed);
    let zero = DataError::Fields {
        line: 1,
        expected: 1,
        found: 1,
    };
    assert_eq!(error("1\n", false, Columns::Features(0)), zero);
}

#[test]
fn every_problem_names_its_line_and_field() {
    let cases = [
        ("", DataError::Empty),
        ("\n\n", DataError::Empty),
        ("1,a\n\n2,b\n", DataError::BlankLine { line: 2 }),
        (
            "7\n",
            DataError::Fields {
                line: 1,
                expected: 2,
                found: 1,
            },
        ),
        (
            "1,2,a\n3,b\n",
            DataError::Fields {
                line: 2,
                expected: 3,
                found: 2,
            },
        ),
        (
            "1,2,a\n3,x4,b\n",
            DataError::Number {
                line: 2,
                field: 2,
                text: "x4".to_string(),
            },
        ),
        (
            "1, 2,a\n",
            DataError::Number {
                line: 1,
                field: 2,
                text: " 2".to_string(),
            },
        ),
        ("1,NaN,a\n", DataError::NotFinite { line: 1, field: 2 }),
        ("inf,2,a\n", DataError::NotFinite { line: 1, field: 1 }),
        ("1,2,\"a\"\n", DataError::Quoted { line: 1, field: 3 }),
        ("1,2,\n", DataError::EmptyLabel { line: 1 }),
    ];
    for (text, expected) in cases {
        assert_eq!(error(text, false, Columns::Labeled), expected, "{text:?}");
    }
}

#[test]
fn unknown_labels_and_huge_rows_are_refused() {
    let table = parse_table("1,a\n2,c\n", false, Columns::Labeled).unwrap();
    let known = ["a".to_string(), "b".to_string()];
    let expected = DataError::UnknownLabel {
        line: 2,
        label: "c".to_string(),
    };
    assert_eq!(table.to_dataset(&known), Err(expected));
    let wide = format!("{}a\n", "1,".repeat(4097));
    let expected = DataError::TooLarge {
        what: "numbers per row",
        value: 4097,
        limit: 4096,
    };
    assert_eq!(error(&wide, false, Columns::Labeled), expected);
    let widest = format!("{}a\n", "1,".repeat(4096));
    assert!(parse_table(&widest, false, Columns::Labeled).is_ok());
}

#[test]
fn messages_read_like_sentences() {
    let message = error("1,2,a\n3,x4,b\n", false, Columns::Labeled).to_string();
    assert_eq!(message, "line 2, field 2: \"x4\" is not a number");
    let message = error("1,2,a\n3,b\n", false, Columns::Labeled).to_string();
    assert_eq!(message, "line 2: expected 3 fields, found 2");
}
```

:::

### Milestone 1: run the table tests {#l1-m1-run}

Run the table tests. You should see 8 passing tests (their order may differ).

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-io --test csv]

running 8 tests
test a_header_is_skipped_but_must_match_the_rows ... ok
test every_problem_names_its_line_and_field ... ok
test class_numbers_do_not_depend_on_row_order ... ok
test trailing_empty_lines_are_ignored_and_crlf_is_accepted ... ok
test labeled_rows_become_a_dataset_with_sorted_classes ... ok
test messages_read_like_sentences ... ok
test known_widths_accept_rows_with_or_without_labels ... ok
test unknown_labels_and_huge_rows_are_refused ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

## Step 6 — src/images.rs {#l1-images}

Part IX draws its shapes in memory. To train a model on images from a file, the images need a format. This one is text, so you can look at it ([Theory 3 §2](../theory/03-file-formats-and-versioning#text-or-binary)):

```text
deriva-images 1
size 8 8
classes plus cross ell tee
0.12,-0.31,…,0.97,plus
```

Line 1 names the format and its version: a reader that finds `deriva-images 2` says `unsupported format version "2"` instead of misreading it ([Theory 3 §4](../theory/03-file-formats-and-versioning#compatibility)). Line 2 gives the size of every image, line 3 the classes in label order. The header lines are split into words at spaces, so `deriva-images  1` with two spaces is still version 1, while `deriva-images2` is not this format at all. Every later line is one image: its pixels row by row, then its class. A file meant only for prediction may leave out the class on *every* row; as with `Columns::Features` for tables ([Theory 4 §4](../theory/04-loading-and-validating-data#with-or-without)), the first image decides and every later one must agree. The rows go through the same `RowReader` as tables, so the same mistakes give the same messages, with real line numbers (the first image is line 4).

`read_image_file` returns an `ImageFile`: size, classes, pixels and, if present, labels. `read_images` is the training reader: it calls `read_image_file` and then `into_set`, which refuses a file without labels (`the rows have no labels`). `ImageSet::new` checks that the pieces fit: sides from 1 to 32, at most 256 classes with names the file can hold, and a dataset whose width is rows × columns. `to_text` writes each pixel with `value.to_string()`. The tests show that reading it back gives the same bits.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `split_whitespace` and slice patterns `[format, "1"]`, `["size", rows, columns]`, `["classes", ref names @ ..]` | Each header line is matched as a whole; the first pattern separates "not this format" from "this format, another version". | [Compatibility across versions](../theory/03-file-formats-and-versioning#compatibility), [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `Option<Vec<usize>>` for labels | A prediction file has none; `into_set` turns "none" into an error for training. | [Rows with and without labels](../theory/04-loading-and-validating-data#with-or-without) |
| `value.to_string()` | Rust's default float formatting, which the tests show round-trips, and which ignores locale. | [Text or binary](../theory/03-file-formats-and-versioning#text-or-binary) |
| `MAX_SIDE = 32` | A convolution over larger images would need huge constant matrices. | [Text corpora and limits](../theory/04-loading-and-validating-data#corpus) |
| `str::contains` with a closure | One test for whitespace, commas and quotes in class names. | [Closures](/glossary/a-c#closure) |

**Alternatives not chosen.**

- *Image files such as PNG.* Decoding PNG needs a third-party crate and gives integer pixels; Part IX's images are noisy real numbers.
- *Using the table format with a label column.* It would lose the size and the class order. Without the explicit list, sorted order would make `cross` class 0 and the Part IX results could not be reproduced.
- *A binary format.* Exact and smaller, but you could not open it to see what is wrong.

::: code-group

```rust [crates/deriva-io/src/images.rs]
//! A small text format for labelled greyscale images.
//!
//! ```text
//! deriva-images 1
//! size 8 8
//! classes plus cross ell tee
//! 0,0.25,…,-0.125,plus
//! ```
//!
//! Line 1 names the format and its version, line 2 the rows and columns of
//! every image, line 3 the classes in label order (words on these lines are
//! separated by spaces). Each later line is one image: `rows · columns`
//! pixels, row by row, then its class name. A file for prediction may leave
//! out the class names, on every row.

use deriva_nn::Dataset;
use deriva_tensor::Tensor;

use crate::DataError;
use crate::csv::RowReader;

/// The first word of every image file.
pub const FORMAT: &str = "deriva-images";

/// The only version this reader understands.
pub const VERSION: u32 = 1;

/// The largest number of rows or columns accepted. A convolution over an
/// image of side `s` builds a selection matrix with about `9 s⁴` entries, so
/// larger images would need far more memory than the course's layers use.
pub const MAX_SIDE: usize = 32;

/// The largest number of classes accepted.
pub const MAX_CLASSES: usize = 256;

/// Images of one size, one per row of a dataset, with named classes.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageSet {
    height: usize,
    width: usize,
    classes: Vec<String>,
    data: Dataset,
}

impl ImageSet {
    /// Checks that the pieces fit together.
    ///
    /// # Errors
    ///
    /// [`DataError::Zero`] or [`DataError::TooLarge`] for a side outside
    /// `1..=MAX_SIDE`, [`DataError::ClassName`] for a name the file cannot
    /// hold, and [`DataError::Mismatch`] if the dataset's width is not
    /// `height · width` or its class count differs from `classes`.
    pub fn new(
        height: usize,
        width: usize,
        classes: Vec<String>,
        data: Dataset,
    ) -> Result<Self, DataError> {
        check_side("image rows", height)?;
        check_side("image columns", width)?;
        check_classes(&classes)?;
        let pixels = height * width;
        if data.width() != pixels {
            return Err(mismatch("pixels per image", pixels, data.width()));
        }
        if data.classes() != classes.len() {
            return Err(mismatch("classes", classes.len(), data.classes()));
        }
        Ok(Self {
            height,
            width,
            classes,
            data,
        })
    }

    /// Rows of every image.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns of every image.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The images, one per row, and their labels.
    pub fn data(&self) -> &Dataset {
        &self.data
    }

    /// The file's text. Every pixel is written in Rust's shortest form that
    /// parses back to the same `f64`, so reading the text gives the same
    /// bits.
    pub fn to_text(&self) -> String {
        let mut text = format!(
            "{FORMAT} {VERSION}\nsize {} {}\nclasses {}\n",
            self.height,
            self.width,
            self.classes.join(" ")
        );
        let values = self.data.features().to_vec();
        let rows = values.chunks(self.height * self.width);
        for (pixels, &label) in rows.zip(self.data.labels()) {
            for value in pixels {
                text.push_str(&value.to_string());
                text.push(',');
            }
            text.push_str(&self.classes[label]);
            text.push('\n');
        }
        text
    }
}

/// What an image file holds: the size, the classes, the pixels and, if
/// every row has one, the labels. Files without labels are for prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageFile {
    height: usize,
    width: usize,
    classes: Vec<String>,
    images: Tensor,
    labels: Option<Vec<usize>>,
}

impl ImageFile {
    /// Rows of every image.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns of every image.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The pixels, one image per row.
    pub fn images(&self) -> &Tensor {
        &self.images
    }

    /// The label of every image, if the file has labels.
    pub fn labels(&self) -> Option<&[usize]> {
        self.labels.as_deref()
    }

    /// The images as a labelled set, for training.
    ///
    /// # Errors
    ///
    /// [`DataError::MissingLabels`] if the file has no labels.
    pub fn into_set(self) -> Result<ImageSet, DataError> {
        let labels = self.labels.ok_or(DataError::MissingLabels)?;
        let data = Dataset::new(self.images, labels, self.classes.len())
            .expect("the reader checked rows, labels and finite values");
        ImageSet::new(self.height, self.width, self.classes, data)
    }
}

/// Reads an image file whose rows all have a label or all have none; the
/// first image decides.
///
/// # Errors
///
/// [`DataError::Header`] or [`DataError::UnsupportedVersion`] for a bad
/// header, [`DataError::Empty`] if no image follows it, and the first
/// invalid row as for [`crate::parse_table`].
pub fn read_image_file(text: &str) -> Result<ImageFile, DataError> {
    let lines: Vec<&str> = text.lines().collect();
    let line = |index: usize| lines.get(index).copied().unwrap_or("");
    let words = |index: usize| line(index).split_whitespace().collect::<Vec<_>>();

    match words(0)[..] {
        [format, "1"] if format == FORMAT => {}
        [format, version] if format == FORMAT => {
            let found = version.to_string();
            return Err(DataError::UnsupportedVersion { found });
        }
        _ => return Err(header(1, "deriva-images 1", line(0))),
    }

    let expected_size = "size <rows> <columns>";
    let (height, width) = match words(1)[..] {
        ["size", rows, columns] => match (rows.parse(), columns.parse()) {
            (Ok(rows), Ok(columns)) => (rows, columns),
            _ => return Err(header(2, expected_size, line(1))),
        },
        _ => return Err(header(2, expected_size, line(1))),
    };
    check_side("image rows", height)?;
    check_side("image columns", width)?;

    let classes: Vec<String> = match words(2)[..] {
        ["classes", ref names @ ..] if !names.is_empty() => {
            names.iter().map(|name| name.to_string()).collect()
        }
        _ => return Err(header(3, "classes <name> <name> …", line(2))),
    };
    check_classes(&classes)?;

    let end = lines
        .iter()
        .rposition(|row| !row.is_empty())
        .map_or(0, |last| last + 1);
    if end <= 3 {
        return Err(DataError::Empty);
    }
    let pixels = height * width;
    let labeled = match lines[3].split(',').count() {
        found if found == pixels + 1 => true,
        found if found == pixels => false,
        found => {
            let (line, expected) = (4, pixels + 1);
            return Err(DataError::Fields {
                line,
                expected,
                found,
            });
        }
    };
    let mut reader = RowReader::new(pixels, labeled);
    for (index, row) in lines[3..end].iter().enumerate() {
        reader.push(row, index + 4)?;
    }
    let table = reader.finish();
    let labels = match labeled {
        true => Some(table.to_dataset(&classes)?.labels().to_vec()),
        false => None,
    };
    Ok(ImageFile {
        height,
        width,
        classes,
        images: table.features(),
        labels,
    })
}

/// Reads an image file in which every image has a label.
///
/// # Errors
///
/// As [`read_image_file`], and [`DataError::MissingLabels`] for a file
/// without labels.
pub fn read_images(text: &str) -> Result<ImageSet, DataError> {
    read_image_file(text)?.into_set()
}

fn check_side(what: &'static str, side: usize) -> Result<(), DataError> {
    if side == 0 {
        return Err(DataError::Zero { what });
    }
    if side > MAX_SIDE {
        let limit = MAX_SIDE;
        return Err(DataError::TooLarge {
            what,
            value: side,
            limit,
        });
    }
    Ok(())
}

fn check_classes(classes: &[String]) -> Result<(), DataError> {
    if classes.len() > MAX_CLASSES {
        return Err(DataError::TooLarge {
            what: "classes",
            value: classes.len(),
            limit: MAX_CLASSES,
        });
    }
    for (index, name) in classes.iter().enumerate() {
        let bad = |c: char| c.is_whitespace() || c == ',' || c == '"';
        if name.is_empty() || name.contains(bad) || classes[..index].contains(name) {
            return Err(DataError::ClassName { name: name.clone() });
        }
    }
    Ok(())
}

fn header(line: usize, expected: &'static str, found: &str) -> DataError {
    DataError::Header {
        line,
        expected,
        found: found.to_string(),
    }
}

fn mismatch(what: &'static str, expected: usize, found: usize) -> DataError {
    DataError::Mismatch {
        what,
        expected,
        found,
    }
}
```

:::

## Step 7 — src/corpus.rs {#l1-corpus}

A corpus is UTF-8 text, normalized so that the same text always gives the same tokens: `\r\n` becomes `\n` and trailing whitespace is removed ([Theory 4 §7](../theory/04-loading-and-validating-data#corpus)). For Part X's file this gives exactly the text that `attn_charlm` trains on, because that example also trims the end. Invalid UTF-8 is reported with the line of the first bad byte, found by counting `\n` bytes before it.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `std::str::from_utf8` and `Utf8Error::valid_up_to` | Checks the bytes and says where the first invalid one is. | [Text corpora and limits](../theory/04-loading-and-validating-data#corpus) |
| `str::replace` and `trim_end` | The two normalization steps. | [Text corpora and limits](../theory/04-loading-and-validating-data#corpus) |
| `Vocabulary::from_text` and `encode` (Part X) | The sorted characters and the token ids. | [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens) |
| `chars().count()` | Lengths in characters, not bytes, as the model sees them. | [Tokenization](/glossary/s-z#tokenization) |

**Alternative not chosen.** *Reading with `fs::read_to_string`.* It also checks UTF-8 but reports only "stream did not contain valid UTF-8", without a position. `Corpus::from_bytes` takes bytes, which also makes it easy to test without files.

::: code-group

```rust [crates/deriva-io/src/corpus.rs]
//! A text to train a character language model on.

use deriva_attention::Vocabulary;

use crate::DataError;

/// The largest number of distinct characters accepted. Every one becomes a
/// row of the embedding table and a column of the output layer.
pub const MAX_VOCABULARY: usize = 4096;

/// A text, its vocabulary and its token ids.
#[derive(Debug, Clone, PartialEq)]
pub struct Corpus {
    text: String,
    vocabulary: Vocabulary,
    ids: Vec<usize>,
}

impl Corpus {
    /// Reads UTF-8 bytes. Windows line endings (`\r\n`) become `\n`, and
    /// whitespace at the end is removed, so the same text gives the same
    /// tokens whatever editor saved it.
    ///
    /// # Errors
    ///
    /// [`DataError::NotText`] with the line of the first invalid byte,
    /// [`DataError::Empty`] for no characters, [`DataError::TooShort`] for
    /// fewer than `needed`, and [`DataError::TooLarge`] for more than
    /// [`MAX_VOCABULARY`] distinct characters.
    pub fn from_bytes(bytes: &[u8], needed: usize) -> Result<Self, DataError> {
        let text = std::str::from_utf8(bytes).map_err(|error| {
            let before = &bytes[..error.valid_up_to()];
            let line = 1 + before.iter().filter(|&&byte| byte == b'\n').count();
            DataError::NotText { line }
        })?;
        let text = text.replace("\r\n", "\n");
        let text = text.trim_end();
        let characters = text.chars().count();
        if characters == 0 {
            return Err(DataError::Empty);
        }
        if characters < needed {
            return Err(DataError::TooShort { characters, needed });
        }
        let vocabulary = Vocabulary::from_text(text);
        if vocabulary.len() > MAX_VOCABULARY {
            return Err(DataError::TooLarge {
                what: "distinct characters",
                value: vocabulary.len(),
                limit: MAX_VOCABULARY,
            });
        }
        let ids = vocabulary
            .encode(text)
            .expect("every character is in the text's own vocabulary");
        Ok(Self {
            text: text.to_string(),
            vocabulary,
            ids,
        })
    }

    /// The normalized text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Its distinct characters.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// The token id of every character.
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }
}
```

:::

## Step 8 — src/lib.rs {#l1-lib}

This lesson's version exposes all three readers. Replace the milestone file with it. The next lesson replaces it again to add model files.

::: code-group

```rust [crates/deriva-io/src/lib.rs]
//! Reading data files for the Deriva engine: comma-separated tables, a small
//! image format and text corpora. Every reader is strict and names the line
//! of the first problem. Model files follow in the next lesson.
//!
//! ```
//! use deriva_io::{Columns, parse_table};
//! let table = parse_table("5.1,3.5,setosa\n6.2,2.9,versicolor\n", false, Columns::Labeled)?;
//! let classes = table.classes();
//! let data = table.to_dataset(&classes)?;
//! assert_eq!((data.examples(), data.width(), data.labels()), (2, 2, &[0, 1][..]));
//! # Ok::<(), deriva_io::DataError>(())
//! ```

pub mod corpus;
pub mod csv;
pub mod error;
pub mod images;

pub use corpus::Corpus;
pub use csv::{Columns, Table, parse_table};
pub use error::DataError;
pub use images::{ImageSet, read_images};
```

:::

## Step 9 — tests/images.rs and tests/corpus.rs {#l1-tests}

The image tests check the header and the exact round trip, including thirds, `1e-300`, negative zero and 640 normal noise values. They also check every header rule, including `deriva-images2` (not this format) against `deriva-images 2` (this format, unknown version) and extra spaces, files without labels and files that mix rows with and without, and every size and name check of `ImageSet::new` at its boundary. The corpus tests check normalization, the length rule, the line of an invalid byte and the 4,096-character vocabulary limit.

::: code-group

```rust [crates/deriva-io/tests/images.rs]
//! The image format: exact round trips and strict headers.

use deriva_io::DataError;
use deriva_io::images::{ImageSet, MAX_SIDE, read_image_file, read_images};
use deriva_nn::{Dataset, Random};
use deriva_tensor::Tensor;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}

/// Two 2×3 images with awkward values: thirds, a tiny number, negative zero.
fn small() -> ImageSet {
    let pixels = vec![
        1.0 / 3.0,
        -0.0,
        1e-300,
        0.1,
        2.5,
        -7.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
    ];
    let data = Dataset::new(Tensor::from_vec(pixels, &[2, 6]).unwrap(), vec![1, 0], 2).unwrap();
    ImageSet::new(2, 3, names(&["dot", "bar"]), data).unwrap()
}

#[test]
fn the_text_starts_with_a_versioned_header() {
    let text = small().to_text();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[..3],
        ["deriva-images 1", "size 2 3", "classes dot bar"]
    );
    assert_eq!(lines[4], "0,1,0,1,0,1,dot");
    assert_eq!(lines.len(), 5);
}

#[test]
fn reading_the_text_gives_back_the_same_bits() {
    let original = small();
    let read = read_images(&original.to_text()).unwrap();
    assert_eq!((read.height(), read.width()), (2, 3));
    assert_eq!(read.classes(), original.classes());
    assert_eq!(read.data().labels(), original.data().labels());
    let bits =
        |set: &ImageSet| -> Vec<u64> { set.data().features().iter().map(f64::to_bits).collect() };
    assert_eq!(bits(&read), bits(&original));
}

#[test]
fn noisy_values_survive_a_round_trip() {
    let mut random = Random::new(5);
    let pixels: Vec<f64> = (0..64 * 10).map(|_| random.normal()).collect();
    let labels = (0..10).map(|i| i % 4).collect();
    let data = Dataset::new(Tensor::from_vec(pixels, &[10, 64]).unwrap(), labels, 4).unwrap();
    let set = ImageSet::new(8, 8, names(&["plus", "cross", "ell", "tee"]), data).unwrap();
    let read = read_images(&set.to_text()).unwrap();
    assert_eq!(read, set);
}

#[test]
fn headers_are_checked_line_by_line() {
    let body = "0,1,a\n";
    let header = |line, expected: &'static str, found: &str| DataError::Header {
        line,
        expected,
        found: found.to_string(),
    };
    let cases = [
        (
            format!("P2\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "P2"),
        ),
        (
            format!("deriva-images\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "deriva-images"),
        ),
        (
            format!("deriva-images2\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "deriva-images2"),
        ),
        (
            format!("deriva-images 2\nsize 1 2\nclasses a\n{body}"),
            DataError::UnsupportedVersion {
                found: "2".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1\nclasses a\n{body}"),
            header(2, "size <rows> <columns>", "size 1"),
        ),
        (
            format!("deriva-images 1\nsize 1 two\nclasses a\n{body}"),
            header(2, "size <rows> <columns>", "size 1 two"),
        ),
        (
            format!("deriva-images 1\nsize 1 2\nlabels a\n{body}"),
            header(3, "classes <name> <name> …", "labels a"),
        ),
        (
            "deriva-images 1\nsize 1 2\nclasses a\n\n".to_string(),
            DataError::Empty,
        ),
        (
            format!("deriva-images 1\nsize 0 2\nclasses a\n{body}"),
            DataError::Zero { what: "image rows" },
        ),
        (
            format!("deriva-images 1\nsize 1 33\nclasses a\n{body}"),
            DataError::TooLarge {
                what: "image columns",
                value: 33,
                limit: MAX_SIDE,
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a a\n{body}"),
            DataError::ClassName {
                name: "a".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a\n{body}0,1,b\n"),
            DataError::UnknownLabel {
                line: 5,
                label: "b".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a\n{body}0,a\n"),
            DataError::Fields {
                line: 5,
                expected: 3,
                found: 2,
            },
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(read_images(&text).unwrap_err(), expected, "{text:?}");
    }
}

#[test]
fn new_sets_refuse_pieces_that_do_not_fit() {
    let data = small().data().clone();
    let mismatch = |what, expected, found| DataError::Mismatch {
        what,
        expected,
        found,
    };
    let two = names(&["dot", "bar"]);
    assert_eq!(
        ImageSet::new(3, 3, two.clone(), data.clone()),
        Err(mismatch("pixels per image", 9, 6))
    );
    assert_eq!(
        ImageSet::new(2, 3, names(&["dot", "bar", "box"]), data.clone()),
        Err(mismatch("classes", 3, 2))
    );
    for bad in ["", "two words", "a,b", "\"q\""] {
        let classes = names(&["dot", bad]);
        let expected = DataError::ClassName {
            name: bad.to_string(),
        };
        assert_eq!(ImageSet::new(2, 3, classes, data.clone()), Err(expected));
    }
    let most: Vec<String> = (0..256).map(|i| format!("c{i}")).collect();
    let wide = Dataset::new(Tensor::zeros(&[1, MAX_SIDE]).unwrap(), vec![0], 256).unwrap();
    assert!(ImageSet::new(1, MAX_SIDE, most, wide).is_ok());
    let many: Vec<String> = (0..257).map(|i| format!("c{i}")).collect();
    let expected = DataError::TooLarge {
        what: "classes",
        value: 257,
        limit: 256,
    };
    assert_eq!(ImageSet::new(2, 3, many, data.clone()), Err(expected));
    let tall = ImageSet::new(1, 3, two.clone(), data.clone());
    assert_eq!(tall, Err(mismatch("pixels per image", 3, 6)));
    assert_eq!(
        ImageSet::new(2, 0, two, data),
        Err(DataError::Zero {
            what: "image columns"
        })
    );
}

#[test]
fn prediction_files_may_leave_out_every_label() {
    let text = "deriva-images 1\nsize 1 2\nclasses a b\n0,1\n0.5,-2\n";
    let file = read_image_file(text).unwrap();
    assert_eq!((file.height(), file.width()), (1, 2));
    assert_eq!(file.labels(), None);
    assert_eq!(file.images().to_vec(), [0.0, 1.0, 0.5, -2.0]);
    assert_eq!(read_images(text), Err(DataError::MissingLabels));
    let labelled = read_image_file("deriva-images 1\nsize 1 2\nclasses a b\n0,1,b\n").unwrap();
    assert_eq!(labelled.labels(), Some(&[1][..]));
    assert_eq!(labelled.into_set().unwrap().data().labels(), [1]);
}

#[test]
fn every_row_must_agree_with_the_first() {
    let mixed = "deriva-images 1\nsize 1 2\nclasses a\n0,1\n0,1,a\n";
    let expected = DataError::Fields {
        line: 5,
        expected: 2,
        found: 3,
    };
    assert_eq!(read_image_file(mixed).unwrap_err(), expected);
    let short = "deriva-images 1\nsize 1 2\nclasses a\n0\n";
    let expected = DataError::Fields {
        line: 4,
        expected: 3,
        found: 1,
    };
    assert_eq!(read_image_file(short).unwrap_err(), expected);
}

#[test]
fn header_words_may_be_separated_by_several_spaces() {
    let text = "deriva-images  1\nsize 1  2\nclasses  a   b\n0,1,b\n";
    let set = read_images(text).unwrap();
    assert_eq!(set.classes(), ["a", "b"]);
    let extra = "deriva-images 1 beta\nsize 1 2\nclasses a\n0,1,a\n";
    let expected = DataError::Header {
        line: 1,
        expected: "deriva-images 1",
        found: "deriva-images 1 beta".to_string(),
    };
    assert_eq!(read_images(extra).unwrap_err(), expected);
    let nameless = "deriva-images 1\nsize 1 2\nclasses\n0,1\n";
    assert!(matches!(
        read_images(nameless).unwrap_err(),
        DataError::Header { line: 3, .. }
    ));
}
```

:::

::: code-group

```rust [crates/deriva-io/tests/corpus.rs]
//! Reading a training text.

use deriva_io::DataError;
use deriva_io::corpus::{Corpus, MAX_VOCABULARY};

#[test]
fn the_text_is_normalized_and_encoded() {
    let corpus = Corpus::from_bytes(b"abca\r\nb  \n\n", 3).unwrap();
    assert_eq!(corpus.text(), "abca\nb");
    assert_eq!(corpus.vocabulary().len(), 4); // \n, a, b, c
    assert_eq!(corpus.ids(), [1, 2, 3, 1, 0, 2]);
    assert_eq!(corpus.vocabulary().decode(corpus.ids()), corpus.text());
}

#[test]
fn bad_texts_are_refused_with_a_reason() {
    assert_eq!(Corpus::from_bytes(b" \n\t\n", 1), Err(DataError::Empty));
    let short = DataError::TooShort {
        characters: 3,
        needed: 4,
    };
    assert_eq!(Corpus::from_bytes(b"abc", 4), Err(short));
    assert!(Corpus::from_bytes(b"abcd", 4).is_ok());
    let invalid = Corpus::from_bytes(b"ok\nstill ok\nbad \xff byte", 1);
    assert_eq!(invalid, Err(DataError::NotText { line: 3 }));
}

#[test]
fn huge_vocabularies_are_refused() {
    let text: String = (0..=MAX_VOCABULARY as u32)
        .map(|i| char::from_u32(0x4e00 + i).unwrap())
        .collect();
    let expected = DataError::TooLarge {
        what: "distinct characters",
        value: MAX_VOCABULARY + 1,
        limit: MAX_VOCABULARY,
    };
    assert_eq!(Corpus::from_bytes(text.as_bytes(), 1), Err(expected));
    let fits: String = text.chars().skip(1).collect();
    assert!(Corpus::from_bytes(fits.as_bytes(), 1).is_ok());
}
```

:::

Run the crate's tests:

```sh
cargo test -p deriva-io
```

All 19 integration tests and the doc test pass.

## Step 10 — examples/io_data.rs {#l1-example}

The example reads the Iris table and the Declaration text that earlier parts added, writes a two-image file to show the format, and shows how a damaged row is reported. The paths are built from `CARGO_MANIFEST_DIR`, the folder of `deriva-io`, so the example finds the files wherever you run it from.

::: code-group

```rust [crates/deriva-io/examples/io_data.rs]
//! Reads the course's data files with deriva-io, writes a tiny image file,
//! and shows how a damaged row is reported.

use std::error::Error;
use std::fs;

use deriva_io::{Columns, Corpus, ImageSet, parse_table, read_images};
use deriva_nn::Dataset;
use deriva_tensor::Tensor;

const IRIS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../deriva-engine/data/iris.csv"
);
const TEXT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../deriva-attention/data/declaration.txt"
);

fn main() -> Result<(), Box<dyn Error>> {
    let table = parse_table(&fs::read_to_string(IRIS)?, false, Columns::Labeled)?;
    let classes = table.classes();
    let data = table.to_dataset(&classes)?;
    println!(
        "iris.csv: {} rows, {} numbers per row, classes {classes:?}",
        data.examples(),
        data.width()
    );

    let corpus = Corpus::from_bytes(&fs::read(TEXT)?, 34)?;
    println!(
        "declaration.txt: {} characters, {} distinct",
        corpus.ids().len(),
        corpus.vocabulary().len()
    );

    // A plus and a cross, 3×3 pixels each.
    let pixels = vec![
        0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, //
        1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5,
    ];
    let images = Dataset::new(Tensor::from_vec(pixels, &[2, 9])?, vec![0, 1], 2)?;
    let names = vec!["plus".to_string(), "cross".to_string()];
    let set = ImageSet::new(3, 3, names, images)?;
    let text = set.to_text();
    print!("{text}");
    println!("read back identical: {}", read_images(&text)? == set);

    let damaged = "5.1,3.5,1.4,0.2,Iris-setosa\n4.9,3.0,1.4,O.2,Iris-setosa\n";
    match parse_table(damaged, false, Columns::Labeled) {
        Ok(_) => println!("the damaged rows were accepted"),
        Err(error) => println!("damaged rows: {error}"),
    }
    Ok(())
}
```

:::

::: code-group

```text [Output of: cargo run --quiet -p deriva-io --example io_data]
iris.csv: 150 rows, 4 numbers per row, classes ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
declaration.txt: 5932 characters, 60 distinct
deriva-images 1
size 3 3
classes plus cross
0,1,0,1,1,1,0,1,0,plus
1,0,1,0,1,0,1,0,0.5,cross
read back identical: true
damaged rows: line 2, field 4: "O.2" is not a number
```

:::

The Iris classes come out in the capstone's order because that order is also alphabetical. The text has 5,932 characters: the file's 5,933 bytes minus the final newline that `trim_end` removes. The damaged row has the letter `O` instead of the digit `0`, a mistake that is hard to see and easy to report.

## Experiments {#l1-experiments}

1. **Spaces.** Change one Iris line to `5.1, 3.5,1.4,0.2,Iris-setosa` in a copy of the file and read it with `parse_table`. Predict the error before running.
2. **Six decimals.** In a scratch copy of `images.rs`, write pixels with `format!("{value:.6}")` and run `cargo test -p deriva-io --test images`. Predict which tests fail before running, including whether the header test notices.
3. **Row order.** Shuffle the Iris file's lines (`sort -R` on Unix) and print `table.classes()`. Explain why the result does not change, and what would change with first-appearance numbering.

## Common mistakes and debugging {#l1-mistakes}

| Symptom | Cause | Fix |
| --- | --- | --- |
| `line 1: expected 2 fields, found 1` for a file that looks fine | The file uses semicolons, as some spreadsheet programs write in countries with decimal commas. | Export with commas, or convert the file. |
| `line 151: blank line between rows` | An empty line in the middle of the file, often from pasting two files together. | Remove it. Only empty lines at the end are ignored. |
| `line 4: unknown label "plus"` when reading images | A row's class is missing from the `classes` line. | Add it to line 3, in the position that gives the label you want. |
| ``error[E0432]: unresolved imports `deriva_io::Corpus`, `deriva_io::ImageSet`, `deriva_io::read_images` `` in the example | `lib.rs` is still the milestone version. | Replace it with the version from Step 8. |

## Completion criteria {#l1-completion}

- [ ] `cargo test -p deriva-io` passes, including the doc test.
- [ ] I can explain each rule of `parse_table` and point to the test that checks it.
- [ ] I can explain why table classes are sorted but image classes are listed.
- [ ] I can explain why the image file round-trips bit for bit and what would break it.
- [ ] `cargo run --quiet -p deriva-io --example io_data` prints the output above.

## Next {#l1-next}

[Saving and Loading Models](./02-saving-and-loading-models) adds versioned files for the three kinds of model to `deriva-io`.

---
track: implementation
lesson: Part VIII · Capstone
status: available
prerequisites:
  - text: Evaluating on Held-Out Data
    link: /course/part-8/research-foundations/held-out-evaluation
  - text: Training and Evaluation
    link: /course/part-4/theory/07-training-and-evaluation
  - text: Serialization
    link: /course/part-7/theory/08-serialization
companions:
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
  - text: Model Serialization
    link: /course/part-7/implementation/05-model-serialization
---

# Capstone: Iris Classifier

<LessonMeta />

Every earlier lesson trained on data the course generated. This capstone uses your engine, unchanged, on a small real dataset: 150 iris flowers from a table published in 1936, four measurements each, three species. You read the file with the standard library, split it with your own `Random`, scale it with Part IV's `Standardizer`, train an MLP through the Part VII engine with a Part V matrix kernel, save the model in the Part VII format, reload it and check that the reloaded model gives bit-identical scores.

The lesson adds no dependency and changes no engine file. It adds a data file, one shared module, one example and one integration test to `crates/deriva-engine`.

## Learning objective {#capstone-objective}

Run your engine end to end on a real dataset with a reproducible split, report its held-out loss and accuracy honestly, and show that a saved and reloaded model computes exactly the same predictions.

## Before you start {#capstone-before}

| Theory | What you use from it |
| --- | --- |
| [Held-out evaluation](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate) | What 30 validation rows can and cannot tell you. |
| [Three data roles](/course/part-4/theory/07-training-and-evaluation#data-splits) and [standardization](/course/part-4/theory/07-training-and-evaluation#standardization) | Split before fitting anything; fit the scaler on training rows only. |
| [Evaluate a fixed model](/course/part-4/theory/07-training-and-evaluation#evaluation) | `evaluate`, `predictions` and accuracy. |
| [Model-only archives](/course/part-7/theory/08-serialization#model-only) and [format validation](/course/part-7/theory/08-serialization#format-validation) | What the saved file contains, and what it leaves out. |
| [Rust primitives for reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) | `read_to_string`, `lines`, `split`, `parse::<f64>`, `#[path]`. |

Start from the learner workspace after [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine), which provides `Model`, `fit_with_backend` and `CpuBackend`. The Part VIII experiments before this page do not change any file it uses.

Tools: the existing Rust toolchain. No new crate. The outputs below were recorded on Apple M3 with macOS 27.2.1 and Rust 1.99.1.

## The dataset and its licence {#capstone-dataset}

The data is the **Iris** dataset: R. A. Fisher (1936), *Iris* [Dataset], UCI Machine Learning Repository, [doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76). The repository page states: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." ([licence text](https://creativecommons.org/licenses/by/4.0/)) That licence permits copying and adapting the data with credit, which is why the course can print it below. The measurements were published in R. A. Fisher, "The use of multiple measurements in taxonomic problems", *Annals of Eugenics* 7(2), 179–188 (1936), [doi.org/10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x). See the [bibliography](/reference/bibliography#part-viii-sources).

The file in Step 1 is `iris.data` from the repository's download (`iris.zip`), renamed to `iris.csv` and otherwise unchanged: 4,551 bytes, 150 rows, ending with an empty line. Its SHA-256 is `6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`. Each row is sepal length, sepal width, petal length and petal width in centimetres, then the species name. There is no header row.

The repository's description file records that rows 35 and 38 differ from Fisher's printed table. In this file both read `4.9,3.1,1.5,0.1,Iris-setosa`, identical to row 10, and rows 102 and 143 are also identical, so the file has 147 distinct rows. The capstone keeps the file exactly as distributed so its results are comparable with other uses of it. [Know your data file](/course/part-8/research-foundations/held-out-evaluation#heldout-data-quality)

## What you will build {#capstone-build}

```text
crates/deriva-engine/
  data/iris.csv              the dataset, unchanged
  examples/support/iris.rs   parse, split, save and load (shared)
  examples/iris_capstone.rs  the end-to-end run
  tests/iris.rs              parser, split and round-trip tests
```

**Overview only:**

```rust
pub fn parse(text: &str) -> Result<Dataset, DataError>;
pub fn class_counts(data: &Dataset) -> Vec<usize>;
pub fn split(data: &Dataset, validation: usize, seed: u64) -> Result<(Dataset, Dataset), NnError>;
pub fn save(model: &Model, path: &Path) -> Result<usize, StoreError>;
pub fn load(path: &Path) -> Result<Model, StoreError>;
```

## Step 1 — Add the data file {#capstone-data}

Copy the block exactly. The page cannot show the file's empty last line: the code block and its copy button end at the last row, and editors differ on whether they add a final newline. Your parser accepts the file either way. To make your copy byte-identical to the published file, end it with exactly one newline and one empty line, then check the hash:

```sh
printf '%s\n\n' "$(cat crates/deriva-engine/data/iris.csv)" > iris.tmp && mv iris.tmp crates/deriva-engine/data/iris.csv
shasum -a 256 crates/deriva-engine/data/iris.csv   # sha256sum on Linux
```

`$(cat …)` drops every trailing newline, and `printf` adds back exactly two, so the result is the same whatever your editor did. The hash printed should be the one above. It does not change line endings: on Windows, make sure your editor saves the file with LF (Unix) line endings, or the hash will differ.

The file lives inside the engine package so the example and the test can find it from `CARGO_MANIFEST_DIR`, whatever directory Cargo runs them from.

::: code-group

```csv [crates/deriva-engine/data/iris.csv]
5.1,3.5,1.4,0.2,Iris-setosa
4.9,3.0,1.4,0.2,Iris-setosa
4.7,3.2,1.3,0.2,Iris-setosa
4.6,3.1,1.5,0.2,Iris-setosa
5.0,3.6,1.4,0.2,Iris-setosa
5.4,3.9,1.7,0.4,Iris-setosa
4.6,3.4,1.4,0.3,Iris-setosa
5.0,3.4,1.5,0.2,Iris-setosa
4.4,2.9,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.4,3.7,1.5,0.2,Iris-setosa
4.8,3.4,1.6,0.2,Iris-setosa
4.8,3.0,1.4,0.1,Iris-setosa
4.3,3.0,1.1,0.1,Iris-setosa
5.8,4.0,1.2,0.2,Iris-setosa
5.7,4.4,1.5,0.4,Iris-setosa
5.4,3.9,1.3,0.4,Iris-setosa
5.1,3.5,1.4,0.3,Iris-setosa
5.7,3.8,1.7,0.3,Iris-setosa
5.1,3.8,1.5,0.3,Iris-setosa
5.4,3.4,1.7,0.2,Iris-setosa
5.1,3.7,1.5,0.4,Iris-setosa
4.6,3.6,1.0,0.2,Iris-setosa
5.1,3.3,1.7,0.5,Iris-setosa
4.8,3.4,1.9,0.2,Iris-setosa
5.0,3.0,1.6,0.2,Iris-setosa
5.0,3.4,1.6,0.4,Iris-setosa
5.2,3.5,1.5,0.2,Iris-setosa
5.2,3.4,1.4,0.2,Iris-setosa
4.7,3.2,1.6,0.2,Iris-setosa
4.8,3.1,1.6,0.2,Iris-setosa
5.4,3.4,1.5,0.4,Iris-setosa
5.2,4.1,1.5,0.1,Iris-setosa
5.5,4.2,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.0,3.2,1.2,0.2,Iris-setosa
5.5,3.5,1.3,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
4.4,3.0,1.3,0.2,Iris-setosa
5.1,3.4,1.5,0.2,Iris-setosa
5.0,3.5,1.3,0.3,Iris-setosa
4.5,2.3,1.3,0.3,Iris-setosa
4.4,3.2,1.3,0.2,Iris-setosa
5.0,3.5,1.6,0.6,Iris-setosa
5.1,3.8,1.9,0.4,Iris-setosa
4.8,3.0,1.4,0.3,Iris-setosa
5.1,3.8,1.6,0.2,Iris-setosa
4.6,3.2,1.4,0.2,Iris-setosa
5.3,3.7,1.5,0.2,Iris-setosa
5.0,3.3,1.4,0.2,Iris-setosa
7.0,3.2,4.7,1.4,Iris-versicolor
6.4,3.2,4.5,1.5,Iris-versicolor
6.9,3.1,4.9,1.5,Iris-versicolor
5.5,2.3,4.0,1.3,Iris-versicolor
6.5,2.8,4.6,1.5,Iris-versicolor
5.7,2.8,4.5,1.3,Iris-versicolor
6.3,3.3,4.7,1.6,Iris-versicolor
4.9,2.4,3.3,1.0,Iris-versicolor
6.6,2.9,4.6,1.3,Iris-versicolor
5.2,2.7,3.9,1.4,Iris-versicolor
5.0,2.0,3.5,1.0,Iris-versicolor
5.9,3.0,4.2,1.5,Iris-versicolor
6.0,2.2,4.0,1.0,Iris-versicolor
6.1,2.9,4.7,1.4,Iris-versicolor
5.6,2.9,3.6,1.3,Iris-versicolor
6.7,3.1,4.4,1.4,Iris-versicolor
5.6,3.0,4.5,1.5,Iris-versicolor
5.8,2.7,4.1,1.0,Iris-versicolor
6.2,2.2,4.5,1.5,Iris-versicolor
5.6,2.5,3.9,1.1,Iris-versicolor
5.9,3.2,4.8,1.8,Iris-versicolor
6.1,2.8,4.0,1.3,Iris-versicolor
6.3,2.5,4.9,1.5,Iris-versicolor
6.1,2.8,4.7,1.2,Iris-versicolor
6.4,2.9,4.3,1.3,Iris-versicolor
6.6,3.0,4.4,1.4,Iris-versicolor
6.8,2.8,4.8,1.4,Iris-versicolor
6.7,3.0,5.0,1.7,Iris-versicolor
6.0,2.9,4.5,1.5,Iris-versicolor
5.7,2.6,3.5,1.0,Iris-versicolor
5.5,2.4,3.8,1.1,Iris-versicolor
5.5,2.4,3.7,1.0,Iris-versicolor
5.8,2.7,3.9,1.2,Iris-versicolor
6.0,2.7,5.1,1.6,Iris-versicolor
5.4,3.0,4.5,1.5,Iris-versicolor
6.0,3.4,4.5,1.6,Iris-versicolor
6.7,3.1,4.7,1.5,Iris-versicolor
6.3,2.3,4.4,1.3,Iris-versicolor
5.6,3.0,4.1,1.3,Iris-versicolor
5.5,2.5,4.0,1.3,Iris-versicolor
5.5,2.6,4.4,1.2,Iris-versicolor
6.1,3.0,4.6,1.4,Iris-versicolor
5.8,2.6,4.0,1.2,Iris-versicolor
5.0,2.3,3.3,1.0,Iris-versicolor
5.6,2.7,4.2,1.3,Iris-versicolor
5.7,3.0,4.2,1.2,Iris-versicolor
5.7,2.9,4.2,1.3,Iris-versicolor
6.2,2.9,4.3,1.3,Iris-versicolor
5.1,2.5,3.0,1.1,Iris-versicolor
5.7,2.8,4.1,1.3,Iris-versicolor
6.3,3.3,6.0,2.5,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
7.1,3.0,5.9,2.1,Iris-virginica
6.3,2.9,5.6,1.8,Iris-virginica
6.5,3.0,5.8,2.2,Iris-virginica
7.6,3.0,6.6,2.1,Iris-virginica
4.9,2.5,4.5,1.7,Iris-virginica
7.3,2.9,6.3,1.8,Iris-virginica
6.7,2.5,5.8,1.8,Iris-virginica
7.2,3.6,6.1,2.5,Iris-virginica
6.5,3.2,5.1,2.0,Iris-virginica
6.4,2.7,5.3,1.9,Iris-virginica
6.8,3.0,5.5,2.1,Iris-virginica
5.7,2.5,5.0,2.0,Iris-virginica
5.8,2.8,5.1,2.4,Iris-virginica
6.4,3.2,5.3,2.3,Iris-virginica
6.5,3.0,5.5,1.8,Iris-virginica
7.7,3.8,6.7,2.2,Iris-virginica
7.7,2.6,6.9,2.3,Iris-virginica
6.0,2.2,5.0,1.5,Iris-virginica
6.9,3.2,5.7,2.3,Iris-virginica
5.6,2.8,4.9,2.0,Iris-virginica
7.7,2.8,6.7,2.0,Iris-virginica
6.3,2.7,4.9,1.8,Iris-virginica
6.7,3.3,5.7,2.1,Iris-virginica
7.2,3.2,6.0,1.8,Iris-virginica
6.2,2.8,4.8,1.8,Iris-virginica
6.1,3.0,4.9,1.8,Iris-virginica
6.4,2.8,5.6,2.1,Iris-virginica
7.2,3.0,5.8,1.6,Iris-virginica
7.4,2.8,6.1,1.9,Iris-virginica
7.9,3.8,6.4,2.0,Iris-virginica
6.4,2.8,5.6,2.2,Iris-virginica
6.3,2.8,5.1,1.5,Iris-virginica
6.1,2.6,5.6,1.4,Iris-virginica
7.7,3.0,6.1,2.3,Iris-virginica
6.3,3.4,5.6,2.4,Iris-virginica
6.4,3.1,5.5,1.8,Iris-virginica
6.0,3.0,4.8,1.8,Iris-virginica
6.9,3.1,5.4,2.1,Iris-virginica
6.7,3.1,5.6,2.4,Iris-virginica
6.9,3.1,5.1,2.3,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
6.8,3.2,5.9,2.3,Iris-virginica
6.7,3.3,5.7,2.5,Iris-virginica
6.7,3.0,5.2,2.3,Iris-virginica
6.3,2.5,5.0,1.9,Iris-virginica
6.5,3.0,5.2,2.0,Iris-virginica
6.2,3.4,5.4,2.3,Iris-virginica
5.9,3.0,5.1,1.8,Iris-virginica

```

:::

Iris data: R. A. Fisher (1936), via the UCI Machine Learning Repository, [doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Unmodified.

## Step 2 — Parse, split and store {#capstone-support}

This module is the only new logic. It turns text into a Part IV `Dataset`, deals rows into training and validation sets with a seed, and writes and reads Part VII archives. The example and the integration test both load it with `#[path]`, so neither the engine's public API nor its `Cargo.toml` changes. Cargo does not treat `examples/support/` as an example of its own, because it has no `main.rs`.

The parser's rule is that **nothing is skipped silently**. Empty lines after the last row are allowed, because the published file ends with one. Every other line must be a complete row, or the parser returns the first problem with its line number.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum DataError` with named fields, `Display`, `Error` | Each way a row can be wrong is a separate case with its line and field, so a test can assert exactly which failure occurred and a person can find the line. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `str::lines`, `rposition`, slicing `lines[..rows]` | Split on `\n` or `\r\n`, then find the last non-empty line so that only trailing empty lines are ignored. | [Reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) |
| `str::split(',')`, `Vec<&str>`, `split_last` | Borrow the fields without copying; check the count before separating the species from the four measurements. | [Reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) |
| `str::parse::<f64>`, `map_err`, `is_finite` | Convert each measurement and keep the original text in the error. `parse` accepts `NaN` and `inf`, so finiteness is a separate check. | [Special values](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |
| `SPECIES.iter().position` | The label is the species' index in one fixed array, so names and labels cannot disagree. | [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `Tensor::from_vec`, `Dataset::new`, `expect` | Build the `[rows, 4]` feature matrix and the labelled dataset. Every condition they check (shape, label range, finite values, at least one row) has already been checked, so a failure would be a bug in this function, not bad input. | [Three data roles](/course/part-4/theory/07-training-and-evaluation#data-splits) |
| `Dataset::split`, `Random::new(seed)`, `checked_sub` | Reuse Part IV's seeded Fisher-Yates shuffle. `checked_sub` turns an oversized request into `NotEnoughExamples` instead of an integer underflow panic. | [Reproducibility](/course/part-4/theory/07-training-and-evaluation#reproducibility) |
| `Model::to_bytes`, `Model::from_bytes`, `fs::write`, `fs::read` | Store the version-1 archive as a file. Loading validates the header, widths, length and finiteness before building any layer. | [Format validation](/course/part-7/theory/08-serialization#format-validation), [version 1 layout](/course/part-7/implementation/05-model-serialization#model-layout) |
| `enum StoreError` and `Error::source` | Keep "the file could not be read" apart from "the bytes are not a model", and expose the underlying error. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

**Alternatives not chosen.**

- *The `csv` crate.* It handles quoting, headers and escaped commas, none of which this file has. It would be the first registry dependency added for data loading, and the course adds dependencies only with a justified milestone.
- *Skipping malformed rows.* Common in quick scripts, and dangerous: a truncated download or a header row would silently shrink or change the dataset. The integration test checks that bad rows are reported.
- *`include_str!`.* It would embed the file in the binary at compile time and remove the I/O error path. Reading at run time is what a real tool does, and a changed file needs no rebuild.
- *A new `deriva-data` crate.* A public crate would need its own API decisions and documentation, for one dataset. A shared module keeps the capstone self-contained.
- *Saving the `Standardizer` with the model.* The Part VII format is model-only, and changing it would change a published format. A program that reloads the model must rebuild the scaler, for example by refitting it on the same training rows; this example reuses the one still in memory. Common mistakes explains what that implies.

::: code-group

```rust [crates/deriva-engine/examples/support/iris.rs]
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
```

:::

## Step 3 — Test the parser, the split and the round trip {#capstone-tests}

These are integration tests in the engine package. They exercise the shared module the way the example uses it. [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests)

- **Parser.** The shipped file gives 150 rows of width 4 and 50 rows per species. Windows line endings, trailing blank lines and a missing final newline are accepted. A missing or extra field, a non-number, a leading space, `NaN`, `inf`, an unknown species, a header row, a blank line before or between rows, an empty field from a stray comma and empty text are each rejected with the exact error and line. Species names must match exactly, without case folding or trimming.
- **Split.** On twenty rows whose only feature is their own index, the two parts have the requested sizes, share no row, cover every row, repeat for the same seed and change for another seed. Asking for more validation rows than exist, all of them, or none is an error. The tagged rows matter: Iris has duplicate rows, so comparing values from the real file could not prove that the parts are disjoint.
- **Round trip.** A saved model's file has the size the [layout](/course/part-7/implementation/05-model-serialization#model-layout) predicts ($11 + 4 \times 3 + 8 \times 67 = 559$ bytes for widths 4, 8, 3), reloads to the same bytes and gives bit-identical logits on all 150 rows. A missing file is an `Io` error and a corrupt one is `BadHeader`.

| Primitive | Why here |
| --- | --- |
| `#[path = "../examples/support/iris.rs"] mod iris;` | Test the exact module the example runs. |
| `assert_eq!` on `DataError` values | `DataError` derives `PartialEq`, so a test states the full expected error, including line and field. |
| `matches!` | For `StoreError` and `ModelError`, which derive no `PartialEq` (`StoreError` holds an `io::Error`), check only the variant. |
| `f64::to_bits` | Compare logits bit for bit, so even a last-digit difference fails. |
| `temp_dir`, `process::id`, `remove_file` before asserting | Each test uses its own file and removes it even when the assertion that follows fails. |

::: code-group

```rust [crates/deriva-engine/tests/iris.rs]
//! Iris capstone: the parser, the split and the saved-model round trip.

#[path = "../examples/support/iris.rs"]
mod iris;

use std::fs;
use std::path::PathBuf;

use deriva_engine::model::{HiddenActivation, Model, ModelError};
use deriva_nn::{Dataset, Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use iris::{DataError, StoreError};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const ROW: &str = "5.1,3.5,1.4,0.2,Iris-setosa";

fn error(text: &str) -> DataError {
    iris::parse(text).expect_err("the text has an invalid row")
}

#[test]
fn the_shipped_file_has_150_rows_in_three_equal_classes() {
    let data = iris::parse(&fs::read_to_string(DATA).unwrap()).unwrap();
    assert_eq!(data.examples(), 150);
    assert_eq!(data.width(), 4);
    assert_eq!(iris::class_counts(&data), [50, 50, 50]);
    assert_eq!(data.features().to_vec()[..4], [5.1, 3.5, 1.4, 0.2]);
    assert_eq!(data.labels()[0], 0);
    assert_eq!(data.labels()[149], 2);
}

#[test]
fn accepts_windows_line_endings_and_trailing_blank_lines() {
    let text = format!("{ROW}\r\n6.3,3.3,6.0,2.5,Iris-virginica\r\n\r\n\n");
    let data = iris::parse(&text).unwrap();
    assert_eq!(data.labels(), [0, 2]);
    assert_eq!(iris::parse(ROW).unwrap().examples(), 1);
}

#[test]
fn rejects_a_row_with_a_missing_or_extra_field() {
    let missing = format!("{ROW}\n4.9,3.0,1.4,Iris-setosa\n");
    assert_eq!(error(&missing), DataError::Fields { line: 2, found: 4 });
    assert_eq!(
        error(&missing).to_string(),
        "line 2: expected 5 fields, found 4"
    );
    let extra = format!("{ROW},1.0\n");
    assert_eq!(error(&extra), DataError::Fields { line: 1, found: 6 });
    // Empty fields count too: a trailing or doubled comma is not ignored.
    let trailing = format!("{ROW},");
    assert_eq!(error(&trailing), DataError::Fields { line: 1, found: 6 });
    let doubled = "5.1,3.5,,1.4,0.2,Iris-setosa";
    assert_eq!(error(doubled), DataError::Fields { line: 1, found: 6 });
}

#[test]
fn rejects_a_measurement_that_is_not_a_number() {
    let text = format!("{ROW}\n{ROW}\n4.9,3.0,x,0.2,Iris-setosa\n");
    let expected = DataError::Number {
        line: 3,
        field: 3,
        text: "x".into(),
    };
    assert_eq!(error(&text), expected);
    let spaced = DataError::Number {
        line: 1,
        field: 2,
        text: " 3.5".into(),
    };
    assert_eq!(error("5.1, 3.5,1.4,0.2,Iris-setosa"), spaced);
}

#[test]
fn rejects_nan_and_infinite_measurements() {
    let nan = "NaN,3.5,1.4,0.2,Iris-setosa";
    assert_eq!(error(nan), DataError::NotFinite { line: 1, field: 1 });
    let infinite = format!("{ROW}\n5.1,3.5,1.4,inf,Iris-setosa");
    assert_eq!(error(&infinite), DataError::NotFinite { line: 2, field: 4 });
}

#[test]
fn rejects_an_unknown_species() {
    let text = "5.1,3.5,1.4,0.2,setosa";
    let expected = DataError::Species {
        line: 1,
        name: "setosa".into(),
    };
    assert_eq!(error(text), expected);
    // Names match exactly: no case folding, no trimming.
    let spaced = DataError::Species {
        line: 1,
        name: "Iris-setosa ".into(),
    };
    assert_eq!(error("5.1,3.5,1.4,0.2,Iris-setosa "), spaced);
    assert!(matches!(
        error("5.1,3.5,1.4,0.2,iris-setosa"),
        DataError::Species { .. }
    ));
}

#[test]
fn rejects_a_header_a_blank_line_between_rows_and_empty_text() {
    let header = format!("sepal_length,sepal_width,petal_length,petal_width,species\n{ROW}");
    let expected = DataError::Number {
        line: 1,
        field: 1,
        text: "sepal_length".into(),
    };
    assert_eq!(error(&header), expected);
    assert_eq!(
        error(&format!("{ROW}\n\n{ROW}")),
        DataError::BlankLine { line: 2 }
    );
    assert_eq!(error(&format!("\n{ROW}")), DataError::BlankLine { line: 1 });
    assert_eq!(error(""), DataError::Empty);
    assert_eq!(error("\n\n"), DataError::Empty);
}

/// Twenty rows whose only feature is the row's own index.
fn tagged() -> Dataset {
    let tags = (0..20).map(f64::from).collect();
    let labels = (0..20).map(|row| row % 3).collect();
    Dataset::new(Tensor::from_vec(tags, &[20, 1]).unwrap(), labels, 3).unwrap()
}

fn tags(data: &Dataset) -> Vec<usize> {
    data.features().iter().map(|tag| tag as usize).collect()
}

#[test]
fn the_split_is_disjoint_complete_and_repeatable() {
    let data = tagged();
    let (train, validation) = iris::split(&data, 5, 1936).unwrap();
    assert_eq!((train.examples(), validation.examples()), (15, 5));
    let mut all = [tags(&train), tags(&validation)].concat();
    all.sort_unstable();
    assert_eq!(all, (0..20).collect::<Vec<_>>());

    let (again, repeated) = iris::split(&data, 5, 1936).unwrap();
    assert_eq!(
        (tags(&again), tags(&repeated)),
        (tags(&train), tags(&validation))
    );
    let (_, other) = iris::split(&data, 5, 1937).unwrap();
    assert_ne!(tags(&other), tags(&validation));
}

#[test]
fn the_split_rejects_impossible_sizes() {
    let data = tagged();
    let too_many = iris::split(&data, 21, 1).unwrap_err();
    let expected = NnError::NotEnoughExamples {
        requested: 21,
        available: 20,
    };
    assert_eq!(too_many.to_string(), expected.to_string());
    assert!(matches!(
        iris::split(&data, 20, 1),
        Err(NnError::Zero { .. })
    ));
    assert!(matches!(
        iris::split(&data, 0, 1),
        Err(NnError::Zero { .. })
    ));
}

/// A file name no other test or process uses.
fn temporary(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("deriva-iris-test-{}-{name}", std::process::id()))
}

#[test]
fn a_saved_model_reloads_with_the_same_bytes_and_logits() {
    let model = Model::new(
        &[4, 8, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )
    .unwrap();
    let path = temporary("round-trip");
    let size = iris::save(&model, &path).unwrap();
    let loaded = iris::load(&path);
    fs::remove_file(&path).unwrap();
    let loaded = loaded.unwrap();

    assert_eq!(size, 11 + 4 * 3 + 8 * (4 * 8 + 8 + 8 * 3 + 3));
    assert_eq!(loaded.to_bytes().unwrap(), model.to_bytes().unwrap());
    let data = iris::parse(&fs::read_to_string(DATA).unwrap()).unwrap();
    let input = Var::constant(data.features().clone());
    let bits = |model: &Model| -> Vec<u64> {
        let logits = model.forward(&input).unwrap().value();
        logits.iter().map(f64::to_bits).collect()
    };
    assert_eq!(bits(&loaded), bits(&model));
}

#[test]
fn loading_reports_a_missing_file_and_a_corrupt_archive() {
    let missing = temporary("missing");
    assert!(matches!(iris::load(&missing), Err(StoreError::Io(_))));

    let corrupt = temporary("corrupt");
    fs::write(&corrupt, b"not a model").unwrap();
    let result = iris::load(&corrupt);
    fs::remove_file(&corrupt).unwrap();
    assert!(matches!(
        result,
        Err(StoreError::Model(ModelError::BadHeader))
    ));
}
```

:::

Run them:

```bash
cargo test -p deriva-engine --test iris
```

All 11 tests pass.

## Step 4 — Train, save and reload {#capstone-run}

The example runs the whole pipeline once with settings fixed in the code: split seed 1936, model seed 7, widths 4, 8, 3 with tanh, Adam with learning rate 0.01, batches of 16, 60 epochs and no early stopping. These values were written before the first run and not adjusted afterwards, so no setting was chosen by looking at the validation rows. [What a held-out score estimates](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate)

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `env::args().nth(1)` and `parse` | An optional split seed for the experiments below; the default run takes none. A bad argument is an error, not a silent default. | [Rust data primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `Standardizer::fit(&train_raw)` then `apply` to both sets | Training statistics only, applied unchanged to validation. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization) |
| `Model::new` with `Random::new(MODEL_SEED)` | A savable MLP; the same generator then shuffles batches, so one seed fixes initialization and batch order. | [Model Serialization](/course/part-7/implementation/05-model-serialization) |
| `fit_with_backend(CpuBackend::PartV(Method::Packed), …)` | Train through the Part VII entry point with the Part V packed kernel for every matrix product, forward and backward. | [CPU training entry point](/course/part-7/implementation/06-integrated-training-engine#training-entry) |
| `FitSettings { patience: None, .. }` | Run every epoch and keep the last parameters. Early stopping would use the validation rows to choose an epoch, which would make them a selection set. | [Early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) |
| `evaluate`, `predictions`, `confusion_matrix` | Loss and accuracy of the final fixed model, the correct count, and which species are confused. | [Evaluate a fixed model](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `to_bits` comparison of two logit tensors | "Identical" means every bit, not "close". | [Rust byte encoding](/course/part-7/theory/08-serialization#rust-encoding) |
| `fs::remove_file` before `loaded?` | The temporary file is removed even if loading failed. | [Reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) |

**Alternatives not chosen.**

- *Early stopping on the validation rows.* It would usually lower the reported validation loss, and the lower number would no longer be an unbiased estimate. A three-way split would allow it, at the cost of an even smaller test set.
- *`CpuBackend::Reference`.* It printed the same output when this lesson was recorded, as Part VII's comparison of the Part V kernels with the reference leads you to expect. Using a Part V kernel shows that the capstone runs on the engine path you built in Parts V and VII.
- *Printing more digits.* Losses are printed with four decimals and accuracy as a count. Last-digit differences in `tanh` and `exp` between platforms' maths libraries would change more digits without changing what the run shows.
- *Writing the model into the project directory.* It would leave a file in your workspace on every run. The temporary directory is the right place for a file whose only purpose is the reload check.

::: code-group

```rust [crates/deriva-engine/examples/iris_capstone.rs]
//! Trains, saves and reloads an Iris classifier with the learner's engine.

#[path = "support/iris.rs"]
mod iris;

use std::error::Error;
use std::{env, fs, process};

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::metrics::{confusion_matrix, predictions};
use deriva_nn::{
    Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Standardizer, evaluate,
};
use deriva_tensor::{Tensor, Var};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const VALIDATION_ROWS: usize = 30;
const SPLIT_SEED: u64 = 1936;
const MODEL_SEED: u64 = 7;
const WIDTHS: [usize; 3] = [iris::FEATURES, 8, 3];
const SETTINGS: FitSettings = FitSettings {
    epochs: 60,
    batch_size: 16,
    patience: None,
};

/// The model's raw class scores for every row.
fn logits(model: &Model, data: &Dataset) -> Result<Tensor, Box<dyn Error>> {
    Ok(model
        .forward(&Var::constant(data.features().clone()))?
        .value())
}

fn report(name: &str, model: &Model, data: &Dataset) -> Result<Vec<usize>, Box<dyn Error>> {
    let result = evaluate(model, data)?;
    let predicted = predictions(&logits(model, data)?)?;
    let correct = predicted
        .iter()
        .zip(data.labels())
        .filter(|(p, l)| p == l)
        .count();
    println!(
        "{name}: loss {:.4}, accuracy {:.3} ({correct}/{})",
        result.loss,
        result.accuracy,
        data.examples()
    );
    Ok(predicted)
}

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the split seed, for experiments.
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => SPLIT_SEED,
    };
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    println!(
        "data: {} rows, {} features, rows per class {:?}",
        data.examples(),
        data.width(),
        iris::class_counts(&data)
    );

    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, seed)?;
    println!(
        "split (seed {seed}): train {} {:?}, validation {} {:?}",
        train_raw.examples(),
        iris::class_counts(&train_raw),
        validation_raw.examples(),
        iris::class_counts(&validation_raw)
    );

    // Statistics from the training rows only, applied to both sets.
    let scaler = Standardizer::fit(&train_raw)?;
    let train = scaler.apply(&train_raw)?;
    let validation = scaler.apply(&validation_raw)?;

    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let history = fit_with_backend(
        CpuBackend::PartV(Method::Packed),
        &model,
        &mut optimizer,
        &train,
        &validation,
        SETTINGS,
        &mut random,
    )?;
    println!("model: {WIDTHS:?} tanh, Adam 0.01, batch 16, Part V packed matmul");
    for record in history.iter().filter(|r| r.epoch == 1 || r.epoch % 15 == 0) {
        println!(
            "epoch {:>2}: train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
            record.epoch, record.train_loss, record.validation.loss, record.validation.accuracy
        );
    }

    report("train", &model, &train)?;
    let predicted = report("validation", &model, &validation)?;
    println!(
        "validation confusion (rows = true class): {:?}",
        confusion_matrix(&predicted, validation.labels(), validation.classes())?
    );

    // Save, reload in a fresh value, and compare on the validation rows.
    let path = env::temp_dir().join(format!("deriva-iris-{}.model", process::id()));
    let size = iris::save(&model, &path)?;
    let loaded = iris::load(&path);
    fs::remove_file(&path)?;
    let loaded = loaded?;
    let (before, after) = (logits(&model, &validation)?, logits(&loaded, &validation)?);
    let same_bits = before.shape() == after.shape()
        && before
            .iter()
            .zip(after.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    println!("saved {size} bytes; reloaded: {}", loaded.describe());
    println!(
        "reloaded logits bit-identical: {same_bits}; same predictions: {}",
        predictions(&after)? == predicted
    );
    Ok(())
}
```

:::

Run it from the workspace root:

```bash
cargo run --quiet -p deriva-engine --example iris_capstone
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example iris_capstone]
data: 150 rows, 4 features, rows per class [50, 50, 50]
split (seed 1936): train 120 [40, 41, 39], validation 30 [10, 9, 11]
model: [4, 8, 3] tanh, Adam 0.01, batch 16, Part V packed matmul
epoch  1: train loss 1.1839, validation loss 0.7652, accuracy 0.633
epoch 15: train loss 0.1705, validation loss 0.2199, accuracy 0.900
epoch 30: train loss 0.0684, validation loss 0.1353, accuracy 0.900
epoch 45: train loss 0.0474, validation loss 0.1290, accuracy 0.900
epoch 60: train loss 0.0389, validation loss 0.1399, accuracy 0.900
train: loss 0.0383, accuracy 0.992 (119/120)
validation: loss 0.1399, accuracy 0.900 (27/30)
validation confusion (rows = true class): [[10, 0, 0], [0, 8, 1], [0, 2, 9]]
saved 559 bytes; reloaded: Linear 4 -> 8, Tanh, Linear 8 -> 3
reloaded logits bit-identical: true; same predictions: true
```

:::

## Read the result {#capstone-read}

- **Data and split.** 150 rows, 50 per species, parsed with no row skipped. The seeded split is not stratified: the validation set holds 10, 9 and 11 flowers. [Stratification](/course/part-8/research-foundations/held-out-evaluation#heldout-stratification)
- **Epoch 1.** The training loss (1.1839) is higher than the validation loss (0.7652) because it averages batches measured *before* each of their updates, while the model was still near its random start. Validation is measured once, after the epoch. [One update and one epoch](/course/part-4/theory/07-training-and-evaluation#training-loop)
- **Later epochs.** Among the printed epochs, validation loss is lowest at epoch 45 (0.1290) and higher at epoch 60 (0.1399) while training loss is still falling: a mild sign of overfitting. The validation accuracy is 27 of 30 at every printed epoch from 15 on. Loss sees confidence; accuracy sees only the decisions.
- **Final model.** 119 of 120 training rows and 27 of 30 validation rows. One validation row is 3.3 points, and the approximate standard error at 0.9 on 30 rows is about 0.055. [One row is 3.3 points](/course/part-8/research-foundations/held-out-evaluation#heldout-granularity)
- **Confusion.** Every setosa is right. The three errors are one versicolor labelled virginica and two virginica labelled versicolor, the two species the repository's description says are not linearly separable from each other.
- **Reload.** The archive is 559 bytes, as Step 3 predicted. The reloaded model has the same layers and produces the same logits bit for bit, so it makes the same predictions.

This seed's 27 of 30 ties with seeds 11 and 15 for the lowest result among the 21 split seeds measured for the theory page, where seeds 1 to 20 ranged from 27 to 30 correct with a mean of 29.1. Neither number is "the" accuracy of the recipe. [The split changes the score](/course/part-8/research-foundations/held-out-evaluation#heldout-split-variation)

## Experiments {#capstone-experiments}

1. **Vary the split.** Predict the range of validation counts, then run `for seed in $(seq 1 20); do cargo run --quiet -p deriva-engine --example iris_capstone -- $seed | grep '^validation:'; done`. Compare with the table in [the theory page](/course/part-8/research-foundations/held-out-evaluation#heldout-split-variation). Record the counts, not only the mean.
2. **Stratify.** Write `stratified_split` in `support/iris.rs` that shuffles each class's row indices separately and takes 10 of each for validation (`Dataset::subset` builds a part from indices). Add a test that every class has exactly 10 validation rows. Then repeat Experiment 1. Does the spread of counts change?
3. **Cross-validate.** Shuffle once with a seed, cut the indices into 5 folds of 30 and train 5 models, each tested on its own fold. Report the five counts and their sum out of 150. [Cross-validation](/course/part-8/research-foundations/held-out-evaluation#heldout-cross-validation)
4. **Remove the scaler.** Train on `train_raw` and `validation_raw` directly. Predict first: sepal length reaches 7.9 cm in this file, while petal width never exceeds 2.5 cm. What changes in the epoch-1 loss and in the final counts?
5. **Corrected rows.** The repository also ships `bezdekIris.data`, which differs from `iris.data` in rows 35 and 38. Download it from the repository, parse it with your code and compare the duplicate count. Do not replace the lesson's file; save it under another name.

## Common mistakes {#capstone-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| A header row added to the CSV | `Error: Number { line: 1, field: 1, text: "sepal_length" }` | The file has no header; remove it. Do not make the parser skip the first line unconditionally, or a file without a header loses a flower. |
| A field lost while copying a row | For example `Error: Fields { line: 35, found: 4 }` | Recopy that row from the lesson. |
| Fitting the `Standardizer` on all 150 rows | No error; the validation rows have influenced the scaling | Fit on the training rows only, then apply to both sets. [Data leakage](/glossary/d-f#data-leakage) |
| Expecting the saved file to contain the scaler | A model loaded in another program gives wrong predictions on raw measurements | The archive holds only the network. A program that loads it must rebuild the same scaler, here by parsing the same file and repeating the same seeded split, or store the means and standard deviations separately. |
| Comparing reloaded outputs with a tolerance | A test passes even if a weight was stored with a changed bit | Compare `to_bits`; the format promises exact round trips for finite values. |
| Choosing settings by rerunning until validation looks good | A higher number that no longer estimates generalization | Fix settings first, or keep a test set you look at once. [Held-out evaluation](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate) |
| A relative path such as `"data/iris.csv"` | `Error: Os { code: 2, kind: NotFound, message: "No such file or directory" }` from `cargo run` at the workspace root. `cargo test` runs in the package directory, so the tests can still pass. | Build the path from `env!("CARGO_MANIFEST_DIR")`. |
| Reporting one split's accuracy as the model's accuracy | A claim that another seed contradicts | Report the split, the count out of $n$ and, if you can, several seeds or folds. |

## Completion criteria {#capstone-completion}

- [ ] `cargo test -p deriva-engine --test iris` passes all 11 tests.
- [ ] My run prints the output above, including `reloaded logits bit-identical: true`.
- [ ] I can explain why the parser rejects instead of skipping, and why `NaN` needs a separate check.
- [ ] I can explain why the scaler is fitted on 120 rows, and what a program that loads the saved model must do to use it.
- [ ] I can state what 27 of 30 does and does not show, using the resolution and the multi-seed results.
- [ ] I have run at least one experiment and recorded its counts.

## Next {#capstone-next}

Use this pipeline as a baseline for [Independent Research Projects](/course/part-8/research-projects/independent-research-projects): a stratified split, cross-validation or a dataset of your own are each a well-defined project.

---
track: implementation
lesson: Part XI · Implementation lesson 2
status: available
prerequisites:
  - text: File Formats and Versioning
    link: /course/part-11/theory/03-file-formats-and-versioning
  - text: Loading and Validating Data
    link: /course/part-11/theory/04-loading-and-validating-data
companions:
  - text: Loading Data
    link: /course/part-11/implementation/01-loading-data
  - text: The Umbrella Crate
    link: /course/part-11/implementation/03-the-umbrella-crate
---

# Saving and Loading Models

<LessonMeta />

Give each of the course's three kinds of model a versioned file: the MLP that classifies table rows (Parts IV and VII), the convolutional network that classifies images (Part IX), and the character transformer (Part X). All three share one container with a header and checked reads. Loading validates everything before it returns a model, and a reloaded model computes exactly the same bits as the one that was saved. Continue in the workspace of [Loading Data](./01-loading-data).

## Learning objective {#l2-objective}

Save and reload every model kind with bit-identical outputs and byte-identical files, and show that truncated, padded, mislabelled or numerically damaged files are rejected with a specific error before any large allocation.

## Before you start {#l2-before}

| Theory | Used for |
| --- | --- |
| [What a file must say about itself](../theory/03-file-formats-and-versioning#self-describing) | The 11-byte header and the kind byte. |
| [Encoding values in bytes](../theory/03-file-formats-and-versioning#encoding) | `Writer` and `Reader`: sizes, numbers, strings, parameters. |
| [Loading untrusted bytes](../theory/03-file-formats-and-versioning#untrusted) | The order of checks in every `from_bytes`. |
| [What a version number covers](../theory/03-file-formats-and-versioning#version-meaning) | What text-model version 1 implies. |
| [Reusing an existing format](../theory/03-file-formats-and-versioning#reuse) | The tabular file embeds Part VII's archive. |
| [What must travel with a model](../theory/04-loading-and-validating-data#statistics-travel) | Class names, scaler and vocabulary in the files. |
| [The public API](../theory/01-crates-workspaces-and-api-surfaces#api-surface) | Why `Scaler` exists next to Part IV's `Standardizer`. |
| [Model Serialization](/course/part-7/implementation/05-model-serialization) | The Part VII archive and its checks. |

Tools: no new third-party crate. Outputs recorded with Rust 1.99.1 on an Apple M3 (macOS); they are the same on every platform.

## What you will build {#l2-build}

```text
crates/deriva-io/
  Cargo.toml          (replaced: adds the engine and the vision crate)
  src/archive.rs      the container: header, Writer, Reader, ArchiveError
  src/scale.rs        Scaler: standardization you can save
  src/tabular.rs      TabularModel: classes + scaler + Part VII archive
  src/image_model.rs  CnnLayer, CnnSpec, ImageModel
  src/text_model.rs   TextModel and the transformer's parameter count
  src/lib.rs          (milestone version, then final)
  tests/support/mod.rs
  tests/archive.rs  tests/tabular.rs  tests/image_model.rs  tests/text_model.rs
  examples/io_models.rs
```

**Overview only:**

```rust
pub fn kind_of(bytes: &[u8]) -> Result<Kind, ArchiveError>;
impl TabularModel { pub fn new(classes: Vec<String>, scaler: Scaler, model: Model) -> Result<Self, ArchiveError>; pub fn predict(&self, raw: &Tensor) -> Result<Vec<usize>, NnError>; }
impl ImageModel { pub fn new(spec: CnnSpec, classes: Vec<String>, random: &mut Random) -> Result<Self, ArchiveError>; }
impl TextModel { pub fn new(vocabulary: Vocabulary, context: usize, model: Transformer) -> Result<Self, ArchiveError>; }
// each of the three:
pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError>;
pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError>;
```

### The three payloads {#l2-payloads}

Every file starts with the header of [Theory 3 §1](../theory/03-file-formats-and-versioning#self-describing): `DRVAIO\0\0`, version 1 as a little-endian `u16`, and the kind. Sizes are little-endian `u32`, numbers little-endian `f64`, strings a `u32` length and UTF-8 bytes, lists a `u32` count and their items.

| Kind | Payload after the header |
| --- | --- |
| 1 tabular | class names (count, names); feature count; that many means; that many standard deviations; the Part VII archive (length, bytes) |
| 2 image | class names; image rows; image columns; layer count; per layer a tag byte and its sizes (1 conv: size, step, padding, filters; 2 ReLU; 3 average pool: size, step; 4 global average pool; 5 linear: outputs); the parameters |
| 3 text | tokens, width, heads, blocks, MLP units; position flag (one byte, 0 or 1); context; the vocabulary (one string of all characters, sorted); the parameters |

*The parameters* means a count, then per tensor its rank (one byte), its dimensions and its numbers in row-major order, in the order the model's `parameters()` lists them.

### Three ways to rebuild a model {#l2-rebuild}

Loading must rebuild a working model, and the three crates make that possible in different ways:

- **The MLP** already has a format: Part VII's `Model::to_bytes` and `from_bytes`. The tabular file stores those bytes unchanged ([Theory 3 §4](../theory/03-file-formats-and-versioning#reuse)).
- **The CNN** is a Part IV `Sequential` of `Box<dyn Layer>`. A [trait object](/glossary/s-z#trait-object) cannot be asked what it is, so the architecture cannot be read back from a trained network. `CnnSpec` describes the architecture as data, and the network is always *built from* the description, both for training and for loading.
- **The transformer** keeps its sizes in `TransformerConfig`, but it has no constructor that takes weights. Loading builds a fresh `Transformer::new(config, …)` with throwaway random weights and then overwrites every parameter with Part III's `Var::set_value`, which checks each shape.

The CNN uses the same "build, then overwrite" approach, so the code that reads parameters is shared.

## Step 1 — Cargo.toml {#l2-cargo}

Replace the manifest. It adds `deriva-engine` for the Part VII archive and `deriva-vision` for the CNN layers. The engine needs Rust 1.87, so this crate does too ([Theory 1 §7](../theory/01-crates-workspaces-and-api-surfaces#msrv)). The engine depends on the GPU crate and so on `wgpu`, which every program that uses `deriva-io` now compiles. In this workspace that costs nothing extra, since the GPU crate is built anyway. A project that wanted the file formats without GPU code would have to split the engine. This trade-off of reuse against weight is recorded in [decision 0023](/architecture/decisions#_0023-ship-deriva-as-an-umbrella-crate-versioned-data-and-model-files-and-a-standard-library-command-line-program).

::: code-group

```toml [crates/deriva-io/Cargo.toml]
[package]
name = "deriva-io"
description = "Data files and versioned model files for Deriva."
version.workspace = true
edition.workspace = true
rust-version = "1.87"
license.workspace = true

# Models come from Parts IV, VII, IX and X; the MLP archive is Part VII's.
[dependencies]
deriva-attention = { path = "../deriva-attention" }
deriva-engine = { path = "../deriva-engine" }
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }
deriva-vision = { path = "../deriva-vision" }

[lints]
workspace = true
```

:::

## Step 2 — src/archive.rs {#l2-archive}

The container. `Writer::new(kind)` writes the header, and its methods append sizes, numbers, strings and parameters. `kind_of` checks a header and names the kind. `Reader::new(bytes, kind)` checks the header and the kind, then reads the payload front to back. Every read goes through one private function, `take`, which uses `split_at_checked` and reports `Truncated` instead of panicking. Every size is compared with a limit as it is read, and `finish` rejects trailing bytes ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted)). Three helpers write, read and check class names for both classifiers.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `to_le_bytes`, `from_le_bytes` on `u16`, `u32`, `f64` | Fixed-width little-endian encoding, as in Part VII. | [Encoding values in bytes](../theory/03-file-formats-and-versioning#encoding) |
| `u32::try_from(usize)` | A size that does not fit is an error, not a silently truncated number. | [Encoding values in bytes](../theory/03-file-formats-and-versioning#encoding) |
| `<[u8]>::split_at_checked` | A read past the end returns `None`, mapped to `Truncated`. | [Loading untrusted bytes](../theory/03-file-formats-and-versioning#untrusted) |
| `struct Reader<'a> { rest: &'a [u8] }` | The reader borrows the file's bytes; strings it returns are copied out. | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `#[repr(u8)] enum Kind` and `kind as u8` | The kind byte comes straight from the enum's discriminant. | [Enum](/glossary/d-f#enum) |
| `Var::set_value` (Part III) | Overwrites a leaf's value after checking its shape. | [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd) |
| `impl From<NnError> for ArchiveError` | `?` converts errors from building layers. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

**Alternatives not chosen.**

- *Serde with `bincode` or a similar crate.* Deriving `Serialize` would save writing `Writer` and `Reader`. But the course's types (layers behind trait objects, tensors with private storage) do not derive it without changes to earlier crates, the layout would be defined by a library's conventions rather than a table in this lesson, and the checks of §5 would still have to be written. Two dependencies for less control.
- *Reading the whole payload into a struct first, then validating.* Validation would come after allocation, which is exactly what a hostile file exploits.
- *A separate magic number per kind.* It works, but one header with a kind byte lets `inspect` describe any Deriva model file and gives the "expected an image model, found a text model" message for free.

::: code-group

```rust [crates/deriva-io/src/archive.rs]
//! The container every Deriva model file shares: a fixed header that says
//! which kind of model follows, then a payload read with checked, bounded
//! reads. Nothing is built from a file until its sizes have been checked.
//!
//! | Bytes | Contents |
//! | --- | --- |
//! | 0–7 | magic `b"DRVAIO\0\0"` |
//! | 8–9 | format version, little-endian `u16` (1) |
//! | 10 | kind: 1 tabular, 2 image, 3 text |
//! | 11… | the kind's payload |

use std::fmt;

use deriva_engine::model::ModelError;
use deriva_nn::NnError;
use deriva_tensor::{Tensor, TensorError, Var};

/// The first eight bytes of every model file.
pub const MAGIC: [u8; 8] = *b"DRVAIO\0\0";

/// The only format version this reader understands.
pub const VERSION: u16 = 1;

/// Bytes before the payload: magic, version and kind.
pub const HEADER: usize = 11;

/// The most parameter numbers a file may hold (32 MiB of `f64`).
pub const MAX_PARAMETERS: usize = 1 << 22;

/// The most bytes in one stored string.
pub const MAX_TEXT: usize = 1 << 16;

/// The most class names in one model.
pub const MAX_CLASSES: usize = 4096;

/// Which model a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// A multilayer perceptron on rows of numbers.
    Tabular = 1,
    /// A convolutional network on images.
    Image = 2,
    /// A character-level transformer.
    Text = 3,
}

impl Kind {
    /// The kind's name, as the command line prints it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Tabular => "tabular",
            Self::Image => "image",
            Self::Text => "text",
        }
    }

    /// The kind with its article, as in "an image model".
    pub fn described(self) -> &'static str {
        match self {
            Self::Tabular => "a tabular model",
            Self::Image => "an image model",
            Self::Text => "a text model",
        }
    }

    fn decode(byte: u8) -> Result<Self, ArchiveError> {
        match byte {
            1 => Ok(Self::Tabular),
            2 => Ok(Self::Image),
            3 => Ok(Self::Text),
            _ => Err(ArchiveError::UnknownKind(byte)),
        }
    }
}

/// Why a model could not be saved or loaded.
#[derive(Debug)]
pub enum ArchiveError {
    /// The file does not start with [`MAGIC`].
    BadHeader,
    /// The file was written in a format version this reader does not know.
    UnsupportedVersion(u16),
    /// The kind byte names no known model.
    UnknownKind(u8),
    /// The file holds another kind of model than the one asked for.
    WrongKind {
        /// The kind asked for.
        expected: Kind,
        /// The kind in the file.
        found: Kind,
    },
    /// The file ends before the payload does.
    Truncated,
    /// Bytes remain after the payload.
    TrailingBytes(usize),
    /// A size or count beyond the format's limits.
    TooLarge {
        /// What was counted.
        what: &'static str,
        /// The value found.
        value: usize,
        /// The largest value accepted.
        limit: usize,
    },
    /// A stored number is infinite or NaN.
    NonFinite {
        /// What the number was.
        what: &'static str,
    },
    /// The payload describes something that cannot exist.
    Invalid(String),
    /// The embedded Part VII model archive was rejected.
    Model(ModelError),
    /// A layer or tensor could not be built.
    Network(NnError),
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadHeader => f.write_str("not a Deriva model file"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported model file version {version}")
            }
            Self::UnknownKind(byte) => write!(f, "unknown model kind {byte}"),
            Self::WrongKind { expected, found } => write!(
                f,
                "expected {}, found {}",
                expected.described(),
                found.described()
            ),
            Self::Truncated => f.write_str("the file ends too early"),
            Self::TrailingBytes(count) => write!(f, "{count} unexpected bytes after the model"),
            Self::TooLarge { what, value, limit } => {
                write!(f, "{what} is {value}, more than the limit of {limit}")
            }
            Self::NonFinite { what } => write!(f, "{what} is not a finite number"),
            Self::Invalid(reason) => f.write_str(reason),
            Self::Model(error) => write!(f, "model archive: {error}"),
            Self::Network(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ArchiveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            Self::Network(error) => Some(error),
            _ => None,
        }
    }
}

impl From<NnError> for ArchiveError {
    fn from(error: NnError) -> Self {
        Self::Network(error)
    }
}

impl From<TensorError> for ArchiveError {
    fn from(error: TensorError) -> Self {
        Self::Network(error.into())
    }
}

/// Checks the header and returns the kind of model a file holds.
///
/// # Errors
///
/// [`ArchiveError::BadHeader`], [`ArchiveError::UnsupportedVersion`] or
/// [`ArchiveError::UnknownKind`].
pub fn kind_of(bytes: &[u8]) -> Result<Kind, ArchiveError> {
    let header = bytes.get(..HEADER).ok_or(ArchiveError::BadHeader)?;
    if header[..8] != MAGIC {
        return Err(ArchiveError::BadHeader);
    }
    let version = u16::from_le_bytes([header[8], header[9]]);
    if version != VERSION {
        return Err(ArchiveError::UnsupportedVersion(version));
    }
    Kind::decode(header[10])
}

/// Appends little-endian values after a header.
pub struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    /// Starts a file of the given kind.
    pub fn new(kind: Kind) -> Self {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.push(kind as u8);
        Self { bytes }
    }

    /// One byte.
    pub fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    /// A size as a little-endian `u32`.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::TooLarge`] if it does not fit in 32 bits.
    pub fn size(&mut self, what: &'static str, value: usize) -> Result<(), ArchiveError> {
        let word = u32::try_from(value).map_err(|_| ArchiveError::TooLarge {
            what,
            value,
            limit: u32::MAX as usize,
        })?;
        self.bytes.extend_from_slice(&word.to_le_bytes());
        Ok(())
    }

    /// A finite number as a little-endian `f64`.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::NonFinite`] for an infinity or NaN.
    pub fn number(&mut self, what: &'static str, value: f64) -> Result<(), ArchiveError> {
        if !value.is_finite() {
            return Err(ArchiveError::NonFinite { what });
        }
        self.bytes.extend_from_slice(&value.to_le_bytes());
        Ok(())
    }

    /// Bytes preceded by their length.
    ///
    /// # Errors
    ///
    /// As [`Writer::size`].
    pub fn blob(&mut self, what: &'static str, bytes: &[u8]) -> Result<(), ArchiveError> {
        self.size(what, bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    /// UTF-8 text preceded by its length in bytes.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::TooLarge`] beyond [`MAX_TEXT`] bytes.
    pub fn text(&mut self, what: &'static str, text: &str) -> Result<(), ArchiveError> {
        if text.len() > MAX_TEXT {
            let (value, limit) = (text.len(), MAX_TEXT);
            return Err(ArchiveError::TooLarge { what, value, limit });
        }
        self.blob(what, text.as_bytes())
    }

    /// Every parameter: how many, then each one's rank, dimensions and
    /// numbers in row-major order.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::NonFinite`] if training produced an infinity or NaN.
    pub fn parameters(&mut self, parameters: &[Var]) -> Result<(), ArchiveError> {
        self.size("parameters", parameters.len())?;
        for parameter in parameters {
            let value = parameter.value();
            let rank = u8::try_from(value.rank()).map_err(|_| {
                ArchiveError::Invalid("a parameter has more than 255 dimensions".into())
            })?;
            self.u8(rank);
            for &dimension in value.shape() {
                self.size("a parameter dimension", dimension)?;
            }
            for number in value.iter() {
                self.number("a parameter", number)?;
            }
        }
        Ok(())
    }

    /// The finished file.
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Reads a payload front to back. Every read checks that the bytes exist.
pub struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Checks the header and positions the reader after it.
    ///
    /// # Errors
    ///
    /// As [`kind_of`], and [`ArchiveError::WrongKind`] for another kind.
    pub fn new(bytes: &'a [u8], expected: Kind) -> Result<Self, ArchiveError> {
        let found = kind_of(bytes)?;
        if found != expected {
            return Err(ArchiveError::WrongKind { expected, found });
        }
        Ok(Self {
            rest: &bytes[HEADER..],
        })
    }

    /// Bytes not yet read.
    pub fn remaining(&self) -> usize {
        self.rest.len()
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], ArchiveError> {
        let (taken, rest) = self
            .rest
            .split_at_checked(count)
            .ok_or(ArchiveError::Truncated)?;
        self.rest = rest;
        Ok(taken)
    }

    /// One byte.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Truncated`] at the end of the file.
    pub fn u8(&mut self) -> Result<u8, ArchiveError> {
        Ok(self.take(1)?[0])
    }

    /// A `u32` size no larger than `limit`.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Truncated`], or [`ArchiveError::TooLarge`] above
    /// `limit`.
    pub fn size(&mut self, what: &'static str, limit: usize) -> Result<usize, ArchiveError> {
        let word = self.take(4)?.try_into().expect("four bytes");
        let value = u32::from_le_bytes(word) as usize;
        if value > limit {
            return Err(ArchiveError::TooLarge { what, value, limit });
        }
        Ok(value)
    }

    /// A finite `f64`.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Truncated`], or [`ArchiveError::NonFinite`].
    pub fn number(&mut self, what: &'static str) -> Result<f64, ArchiveError> {
        let word = self.take(8)?.try_into().expect("eight bytes");
        let value = f64::from_le_bytes(word);
        if !value.is_finite() {
            return Err(ArchiveError::NonFinite { what });
        }
        Ok(value)
    }

    /// Bytes preceded by their length, at most `limit` of them.
    ///
    /// # Errors
    ///
    /// As [`Reader::size`].
    pub fn blob(&mut self, what: &'static str, limit: usize) -> Result<&'a [u8], ArchiveError> {
        let count = self.size(what, limit)?;
        self.take(count)
    }

    /// UTF-8 text preceded by its length.
    ///
    /// # Errors
    ///
    /// As [`Reader::blob`], and [`ArchiveError::Invalid`] (`"… is not valid
    /// UTF-8"`) for bytes that are not UTF-8.
    pub fn text(&mut self, what: &'static str) -> Result<String, ArchiveError> {
        let bytes = self.blob(what, MAX_TEXT)?;
        let text = std::str::from_utf8(bytes)
            .map_err(|_| ArchiveError::Invalid(format!("{what} is not valid UTF-8")))?;
        Ok(text.to_string())
    }

    /// Reads values into `parameters`, which a freshly built model of the
    /// stored architecture provides. Every count and shape must match it.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] for another count or shape, and errors of
    /// the reads.
    pub fn parameters(&mut self, parameters: &[Var]) -> Result<(), ArchiveError> {
        let count = self.size("parameters", MAX_PARAMETERS)?;
        if count != parameters.len() {
            let needed = parameters.len();
            return Err(ArchiveError::Invalid(format!(
                "the file holds {count} parameters, the architecture has {needed}"
            )));
        }
        for (index, parameter) in parameters.iter().enumerate() {
            let rank = usize::from(self.u8()?);
            let shape = (0..rank)
                .map(|_| self.size("a parameter dimension", MAX_PARAMETERS))
                .collect::<Result<Vec<_>, _>>()?;
            let needed = parameter.shape();
            if shape != needed {
                return Err(ArchiveError::Invalid(format!(
                    "parameter {index} has shape {shape:?}, the architecture needs {needed:?}"
                )));
            }
            let values = (0..parameter.value().len())
                .map(|_| self.number("a parameter"))
                .collect::<Result<Vec<_>, _>>()?;
            parameter.set_value(Tensor::from_vec(values, &shape)?)?;
        }
        Ok(())
    }

    /// Checks that nothing is left.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::TrailingBytes`] if bytes remain.
    pub fn finish(self) -> Result<(), ArchiveError> {
        match self.rest.len() {
            0 => Ok(()),
            count => Err(ArchiveError::TrailingBytes(count)),
        }
    }
}

/// Writes class names: a count, then each name.
pub(crate) fn write_classes(writer: &mut Writer, classes: &[String]) -> Result<(), ArchiveError> {
    check_classes(classes, None)?;
    writer.size("classes", classes.len())?;
    for name in classes {
        writer.text("a class name", name)?;
    }
    Ok(())
}

/// Reads and checks class names.
pub(crate) fn read_classes(reader: &mut Reader<'_>) -> Result<Vec<String>, ArchiveError> {
    let count = reader.size("classes", MAX_CLASSES)?;
    let classes = (0..count)
        .map(|_| reader.text("a class name"))
        .collect::<Result<Vec<_>, _>>()?;
    check_classes(&classes, None)?;
    Ok(classes)
}

/// Class names must be non-empty and distinct; `outputs` is the number of
/// scores the network gives, if known.
pub(crate) fn check_classes(
    classes: &[String],
    outputs: Option<usize>,
) -> Result<(), ArchiveError> {
    if classes.is_empty() || classes.len() > MAX_CLASSES {
        let count = classes.len();
        return Err(ArchiveError::Invalid(format!(
            "{count} classes; a model needs between 1 and {MAX_CLASSES}"
        )));
    }
    for (index, name) in classes.iter().enumerate() {
        if name.is_empty() || classes[..index].contains(name) {
            return Err(ArchiveError::Invalid(format!(
                "class name {name:?} is empty or repeated"
            )));
        }
    }
    match outputs {
        Some(outputs) if outputs != classes.len() => Err(ArchiveError::Invalid(format!(
            "the network gives {outputs} scores for {} classes",
            classes.len()
        ))),
        _ => Ok(()),
    }
}
```

:::

## Step 3 — src/scale.rs {#l2-scale}

A saved tabular model needs the means and standard deviations the training rows were scaled with. Part IV's `Standardizer` keeps them private ([Theory 1 §4](../theory/01-crates-workspaces-and-api-surfaces#api-surface)), and Part XI does not modify earlier crates. `Scaler` therefore repeats `Standardizer::fit` and `apply` with the same tensor operations in the same order, and adds what saving needs: `mean()`, `std()` and `from_parts`, which checks saved statistics (same length, finite, deviations positive). The test `the_scaler_matches_part_four_bit_for_bit` compares the two, including a constant column.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `mean_axis(0, true)`, `try_sub`, `try_mul`, `zip_with` (Part III) | The same operations as `Standardizer::fit`, so the same rounding. | [Standardization](/glossary/s-z#standardization) |
| Statistics stored as `[1, width]` tensors | They broadcast over every row in `apply_features`. | [Broadcasting](/glossary/a-c#broadcasting) |
| `apply_features(&Tensor)` | Scales raw rows that have no labels, at prediction time. | [What must travel with a model](../theory/04-loading-and-validating-data#statistics-travel) |

**Alternative not chosen.** *Recovering the statistics from `Standardizer` by applying it to rows of zeros and ones.* That gives $-\mu/\sigma$ and $(1-\mu)/\sigma$, from which $\mu$ and $\sigma$ can be solved, but only up to rounding, so the saved model would not compute the same bits.

::: code-group

```rust [crates/deriva-io/src/scale.rs]
//! Standardization whose statistics can be saved with a model.
//!
//! Part IV's `Standardizer` keeps its means and standard deviations private,
//! so a saved model could not carry them. `Scaler` computes them with the
//! same tensor operations, in the same order, so it gives bit-identical
//! results, and it lets you read them and rebuild it from them.

use deriva_nn::{Dataset, NnError};
use deriva_tensor::Tensor;

/// Shifts and scales each feature to mean 0 and variance 1, using statistics
/// measured on the training rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaler {
    mean: Tensor,
    std: Tensor,
}

impl Scaler {
    /// Measures the mean and standard deviation of each feature. A constant
    /// feature is divided by 1, as in Part IV.
    ///
    /// # Errors
    ///
    /// [`NnError::NotFinite`] if a statistic overflows.
    pub fn fit(data: &Dataset) -> Result<Self, NnError> {
        let x = data.features();
        let mean = x.mean_axis(0, true)?;
        let spread = x.try_sub(&mean)?;
        let variance = spread.try_mul(&spread)?.mean_axis(0, true)?;
        if !mean.iter().chain(variance.iter()).all(f64::is_finite) {
            return Err(NnError::NotFinite {
                what: "standardization statistics",
            });
        }
        let std = variance.zip_with(&mean, "standardize", |variance, mean| {
            let std = variance.sqrt();
            if std <= 1e-12 * mean.abs() { 1.0 } else { std }
        })?;
        Ok(Self { mean, std })
    }

    /// A scaler from saved statistics.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no features, [`NnError::Shape`] if the lists
    /// differ in length, [`NnError::NotFinite`] for a non-finite statistic,
    /// and [`NnError::InvalidSetting`] for a standard deviation that is not
    /// positive.
    pub fn from_parts(mean: Vec<f64>, std: Vec<f64>) -> Result<Self, NnError> {
        if mean.is_empty() {
            return Err(NnError::Zero { what: "features" });
        }
        if mean.len() != std.len() {
            return Err(NnError::Shape {
                op: "scaler statistics",
                expected: vec![mean.len()],
                actual: vec![std.len()],
            });
        }
        if !mean.iter().chain(&std).all(|v| v.is_finite()) {
            return Err(NnError::NotFinite {
                what: "a standardization statistic",
            });
        }
        if let Some(&value) = std.iter().find(|&&s| s <= 0.0) {
            let name = "a standard deviation";
            return Err(NnError::InvalidSetting { name, value });
        }
        let width = mean.len();
        Ok(Self {
            mean: Tensor::from_vec(mean, &[1, width])?,
            std: Tensor::from_vec(std, &[1, width])?,
        })
    }

    /// The number of features.
    pub fn width(&self) -> usize {
        self.mean.len()
    }

    /// The mean of each feature.
    pub fn mean(&self) -> Vec<f64> {
        self.mean.to_vec()
    }

    /// The standard deviation of each feature (1 for a constant one).
    pub fn std(&self) -> Vec<f64> {
        self.std.to_vec()
    }

    /// Scales a `[rows, width]` matrix.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for another width.
    pub fn apply_features(&self, features: &Tensor) -> Result<Tensor, NnError> {
        if features.rank() != 2 || features.shape()[1] != self.width() {
            return Err(NnError::Shape {
                op: "standardize",
                expected: vec![features.shape().first().copied().unwrap_or(0), self.width()],
                actual: features.shape().to_vec(),
            });
        }
        Ok(features.try_sub(&self.mean)?.try_div(&self.std)?)
    }

    /// The dataset with every feature scaled.
    ///
    /// # Errors
    ///
    /// As [`Scaler::apply_features`], and [`NnError::NotFinite`] if a scaled
    /// value overflows.
    pub fn apply(&self, data: &Dataset) -> Result<Dataset, NnError> {
        let scaled = self.apply_features(data.features())?;
        Dataset::new(scaled, data.labels().to_vec(), data.classes())
    }
}
```

:::

## Step 4 — src/tabular.rs {#l2-tabular}

A `TabularModel` is the three things a raw row needs ([Theory 4 §6](../theory/04-loading-and-validating-data#statistics-travel)): class names, the scaler and the MLP. `new` checks that they fit. The first parameter of a Part VII model is the first weight matrix, shape `[inputs, hidden]`; the last is the output bias, one number per class. `predict` takes raw rows, so callers cannot forget to scale them. `from_bytes` reads the class names and statistics, hands the embedded archive to Part VII's own checked `Model::from_bytes`, checks for trailing bytes, then calls `new`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Model::to_bytes` / `from_bytes` (Part VII) | The MLP's format, reused unchanged. | [Reusing an existing format](../theory/03-file-formats-and-versioning#reuse) |
| `parameters().first()` / `.last()` and their shapes | The input and output widths, without access to Part VII's private fields. | [The public API](../theory/01-crates-workspaces-and-api-surfaces#api-surface) |
| `predictions` (Part IV metrics) | The class with the largest score; NaN scores are an error. | [Argmax](/glossary/a-c#argmax) |
| A closure that reads `width` numbers, called twice | Means and deviations are read the same way. | [Closures](/glossary/a-c#closure) |

::: code-group

```rust [crates/deriva-io/src/tabular.rs]
//! A saved classifier for rows of numbers: class names, the scaler fitted on
//! the training rows, and the Part VII model archive of the MLP.
//!
//! Payload of a tabular file (after the header in [`crate::archive`]):
//! class count and names; feature count, means and standard deviations;
//! the length of the Part VII archive and its bytes, unchanged.

use deriva_engine::model::Model;
use deriva_nn::metrics::predictions;
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

use crate::Scaler;
use crate::archive::{
    ArchiveError, Kind, Reader, Writer, check_classes, read_classes, write_classes,
};
use crate::csv::MAX_FEATURES;

/// Everything needed to classify a raw row: scale it, run the MLP, name the
/// class with the largest score.
pub struct TabularModel {
    classes: Vec<String>,
    scaler: Scaler,
    model: Model,
}

impl TabularModel {
    /// Puts the pieces together.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] unless the model takes one input per scaled
    /// feature and gives one score per class, and the class names are
    /// non-empty and distinct.
    pub fn new(classes: Vec<String>, scaler: Scaler, model: Model) -> Result<Self, ArchiveError> {
        let parameters = model.parameters();
        let (first, last) = match (parameters.first(), parameters.last()) {
            (Some(first), Some(last)) => (first.shape(), last.shape()),
            _ => return Err(ArchiveError::Invalid("a model without layers".into())),
        };
        if first[0] != scaler.width() {
            let (inputs, features) = (first[0], scaler.width());
            return Err(ArchiveError::Invalid(format!(
                "the network takes {inputs} inputs, the scaler has {features} features"
            )));
        }
        check_classes(&classes, Some(last[0]))?;
        Ok(Self {
            classes,
            scaler,
            model,
        })
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The statistics applied before the network.
    pub fn scaler(&self) -> &Scaler {
        &self.scaler
    }

    /// The network.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// One row of class scores (logits) per row of raw features.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for another number of features.
    pub fn scores(&self, features: &Tensor) -> Result<Tensor, NnError> {
        let scaled = self.scaler.apply_features(features)?;
        Ok(self.model.forward(&Var::constant(scaled))?.value())
    }

    /// The label with the largest score for each row.
    ///
    /// # Errors
    ///
    /// As [`TabularModel::scores`].
    pub fn predict(&self, features: &Tensor) -> Result<Vec<usize>, NnError> {
        predictions(&self.scores(features)?)
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter or statistic is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let mut writer = Writer::new(Kind::Tabular);
        write_classes(&mut writer, &self.classes)?;
        writer.size("features", self.scaler.width())?;
        for value in self.scaler.mean() {
            writer.number("a feature mean", value)?;
        }
        for value in self.scaler.std() {
            writer.number("a feature standard deviation", value)?;
        }
        let archive = self.model.to_bytes().map_err(ArchiveError::Model)?;
        writer.blob("the model archive", &archive)?;
        Ok(writer.finish())
    }

    /// Reads and checks a tabular file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]: wrong header or kind, truncation, trailing
    /// bytes, non-finite numbers, or pieces that do not fit together.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Tabular)?;
        let classes = read_classes(&mut reader)?;
        let width = reader.size("features", MAX_FEATURES)?;
        if width == 0 {
            return Err(ArchiveError::Invalid("a scaler without features".into()));
        }
        let mut read = |what| (0..width).map(|_| reader.number(what)).collect();
        let mean: Result<Vec<f64>, _> = read("a feature mean");
        let mean = mean?;
        let std: Result<Vec<f64>, _> = read("a feature standard deviation");
        let scaler = Scaler::from_parts(mean, std?)?;
        let archive = reader.blob("the model archive", u32::MAX as usize)?;
        let model = Model::from_bytes(archive).map_err(ArchiveError::Model)?;
        reader.finish()?;
        Self::new(classes, scaler, model)
    }
}
```

:::

## Step 5 — src/lib.rs, milestone 1 {#l2-milestone}

Save this version as `crates/deriva-io/src/lib.rs`, so the container and the tabular model can be tested before the other two kinds exist. Step 9 replaces it.

::: code-group

```rust [crates/deriva-io/src/lib.rs (milestone 1)]
//! Data files and model files for the Deriva engine. This version adds the
//! shared container and the tabular model; image and text models follow
//! later in the lesson.
//!
//! ```
//! use deriva_io::{Columns, parse_table};
//! let table = parse_table("5.1,3.5,setosa\n6.2,2.9,versicolor\n", false, Columns::Labeled)?;
//! let classes = table.classes();
//! let data = table.to_dataset(&classes)?;
//! assert_eq!((data.examples(), data.width(), data.labels()), (2, 2, &[0, 1][..]));
//! # Ok::<(), deriva_io::DataError>(())
//! ```

pub mod archive;
pub mod corpus;
pub mod csv;
pub mod error;
pub mod images;
pub mod scale;
pub mod tabular;

pub use archive::{ArchiveError, Kind, kind_of};
pub use corpus::Corpus;
pub use csv::{Columns, Table, parse_table};
pub use error::DataError;
pub use images::{ImageSet, read_images};
pub use scale::Scaler;
pub use tabular::TabularModel;
```

:::

## Step 6 — the container and tabular tests {#l2-tests-1}

`tests/support/mod.rs` holds helpers the model tests share: `bits` turns a tensor into the bit patterns of its numbers, so `assert_eq!` means "identical", not "close"; `every_prefix_fails` loads every proper prefix of a file and requires an error each time. The `#[allow(dead_code)]` on `names` is needed because each test file compiles the module separately, and the text-model tests do not use it.

::: code-group

```rust [crates/deriva-io/tests/support/mod.rs]
//! Helpers shared by the model-file tests.

use deriva_tensor::Tensor;

/// The bit pattern of every number, so that equal means identical.
pub fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor.iter().map(f64::to_bits).collect()
}

/// Every proper prefix of `bytes` must be rejected.
pub fn every_prefix_fails<T, E>(bytes: &[u8], load: impl Fn(&[u8]) -> Result<T, E>) {
    for end in 0..bytes.len() {
        assert!(
            load(&bytes[..end]).is_err(),
            "a prefix of {end} bytes loaded"
        );
    }
}

/// Owned names from string literals. The text-model tests do not need it.
#[allow(dead_code)]
pub fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}
```

:::

`tests/archive.rs` checks the header byte by byte, a full write-read cycle (including negative zero), every header error, truncation and trailing bytes, non-finite numbers in both directions, the text limit at its boundary, and parameters whose count or shape does not match.

::: code-group

```rust [crates/deriva-io/tests/archive.rs]
//! The shared container: header, kinds and bounded reads.

use deriva_io::archive::{
    ArchiveError, HEADER, Kind, MAGIC, MAX_TEXT, Reader, VERSION, Writer, kind_of,
};
use deriva_tensor::{Tensor, Var};

fn sample() -> Vec<u8> {
    let mut writer = Writer::new(Kind::Image);
    writer.u8(7);
    writer.size("a size", 300).unwrap();
    writer.number("a number", -0.0).unwrap();
    writer.text("a word", "héllo").unwrap();
    writer.finish()
}

#[test]
fn the_header_holds_magic_version_and_kind() {
    let bytes = sample();
    assert_eq!(bytes[..8], MAGIC);
    assert_eq!(bytes[..8], *b"DRVAIO\0\0");
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), VERSION);
    assert_eq!((bytes[10], HEADER), (2, 11));
    assert_eq!(kind_of(&bytes).unwrap(), Kind::Image);
    // One byte, a u32, an f64, then a u32 length and six UTF-8 bytes.
    assert_eq!(bytes.len(), HEADER + 1 + 4 + 8 + 4 + 6);
}

#[test]
fn a_reader_gives_back_what_the_writer_wrote() {
    let bytes = sample();
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    assert_eq!(reader.u8().unwrap(), 7);
    assert_eq!(reader.size("a size", 300).unwrap(), 300);
    let zero = reader.number("a number").unwrap();
    assert_eq!(zero.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(reader.text("a word").unwrap(), "héllo");
    assert_eq!(reader.remaining(), 0);
    reader.finish().unwrap();
}

#[test]
fn bad_headers_are_named() {
    let bytes = sample();
    assert!(matches!(
        kind_of(&bytes[..10]),
        Err(ArchiveError::BadHeader)
    ));
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert!(matches!(kind_of(&magic), Err(ArchiveError::BadHeader)));
    let mut last_magic = bytes.clone();
    last_magic[7] = 1;
    assert!(matches!(kind_of(&last_magic), Err(ArchiveError::BadHeader)));
    let mut version = bytes.clone();
    version[8] = 2;
    assert!(matches!(
        kind_of(&version),
        Err(ArchiveError::UnsupportedVersion(2))
    ));
    let mut kind = bytes.clone();
    kind[10] = 9;
    assert!(matches!(kind_of(&kind), Err(ArchiveError::UnknownKind(9))));
    for byte in [1, 3] {
        kind[10] = byte;
        assert!(kind_of(&kind).is_ok());
    }
    let error = Reader::new(&bytes, Kind::Text).err().unwrap();
    assert_eq!(
        error.to_string(),
        "expected a text model, found an image model"
    );
}

#[test]
fn every_read_is_checked() {
    let bytes = sample();
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    reader.u8().unwrap();
    let error = reader.size("a size", 299).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a size is 300, more than the limit of 299"
    );

    let short = &bytes[..bytes.len() - 1];
    let mut reader = Reader::new(short, Kind::Image).unwrap();
    reader.u8().unwrap();
    reader.size("a size", 300).unwrap();
    reader.number("a number").unwrap();
    assert!(matches!(
        reader.text("a word"),
        Err(ArchiveError::Truncated)
    ));

    let mut long = bytes.clone();
    long.extend_from_slice(&[0, 0]);
    let mut reader = Reader::new(&long, Kind::Image).unwrap();
    reader.u8().unwrap();
    reader.size("a size", 300).unwrap();
    reader.number("a number").unwrap();
    reader.text("a word").unwrap();
    assert!(matches!(
        reader.finish(),
        Err(ArchiveError::TrailingBytes(2))
    ));
}

#[test]
fn non_finite_numbers_and_long_texts_are_refused_both_ways() {
    let mut writer = Writer::new(Kind::Text);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            writer.number("a weight", value),
            Err(ArchiveError::NonFinite { what: "a weight" })
        ));
    }
    let long = "x".repeat(MAX_TEXT + 1);
    assert!(matches!(
        writer.text("a name", &long),
        Err(ArchiveError::TooLarge { .. })
    ));
    assert!(writer.text("a name", &long[1..]).is_ok());

    let mut bytes = Writer::new(Kind::Text).finish();
    bytes.extend_from_slice(&f64::NAN.to_le_bytes());
    bytes.extend_from_slice(&f64::NEG_INFINITY.to_le_bytes());
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&[0xff, 0xfe]);
    let mut reader = Reader::new(&bytes, Kind::Text).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            reader.number("a weight"),
            Err(ArchiveError::NonFinite { .. })
        ));
    }
    assert_eq!(
        reader.text("a name").unwrap_err().to_string(),
        "a name is not valid UTF-8"
    );
}

#[test]
fn parameters_must_match_the_architecture() {
    let a = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap());
    let b = Var::new(Tensor::vector(&[0.5]));
    let mut writer = Writer::new(Kind::Image);
    writer.parameters(&[a.clone(), b.clone()]).unwrap();
    let bytes = writer.finish();
    // Count, then per parameter: rank, dimensions, numbers.
    assert_eq!(bytes.len(), HEADER + 4 + (1 + 8 + 48) + (1 + 4 + 8));

    let fresh = [
        Var::new(Tensor::zeros(&[2, 3]).unwrap()),
        Var::new(Tensor::zeros(&[1]).unwrap()),
    ];
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    reader.parameters(&fresh).unwrap();
    reader.finish().unwrap();
    assert_eq!(fresh[0].value().to_vec(), a.value().to_vec());
    assert_eq!(fresh[1].value().to_vec(), [0.5]);

    let transposed = [Var::new(Tensor::zeros(&[3, 2]).unwrap()), b.clone()];
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(&transposed)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "parameter 0 has shape [2, 3], the architecture needs [3, 2]"
    );
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(std::slice::from_ref(&b))
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the file holds 2 parameters, the architecture has 1"
    );

    let extra = [fresh[0].clone(), fresh[1].clone(), b.clone()];
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(&extra)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the file holds 2 parameters, the architecture has 3"
    );

    a.set_value(Tensor::from_vec(vec![f64::NAN; 6], &[2, 3]).unwrap())
        .unwrap();
    let mut writer = Writer::new(Kind::Image);
    assert!(matches!(
        writer.parameters(&[a, b]),
        Err(ArchiveError::NonFinite {
            what: "a parameter"
        })
    ));
}
```

:::

`tests/tabular.rs` checks the scaler against Part IV bit for bit, rebuilding it from saved statistics, and every way statistics can be bad. It then checks the round trip: bit-identical scores, identical predictions and identical bytes when saving again. The size test confirms the Part VII archive is stored unchanged at the end of the file. The damage tests change one thing at a time: a missing byte (every prefix), an extra byte, the kind, a NaN mean, a negative deviation and the embedded archive's magic.

::: code-group

```rust [crates/deriva-io/tests/tabular.rs]
//! The tabular model file: scaler, classes and the Part VII archive.

mod support;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::{Scaler, TabularModel};
use deriva_nn::{Dataset, Init, NnError, Random, Standardizer};
use deriva_tensor::Tensor;
use support::{bits, every_prefix_fails, names};

fn data() -> Dataset {
    let values = vec![
        5.1, 3.5, 1.4, 7.0, 3.2, 4.7, 6.3, 3.3, 6.0, 4.9, 3.0, 1.4, 5.8, 2.7, 5.1,
    ];
    let features = Tensor::from_vec(values, &[5, 3]).unwrap();
    Dataset::new(features, vec![0, 1, 2, 0, 2], 3).unwrap()
}

fn model() -> TabularModel {
    let scaler = Scaler::fit(&data()).unwrap();
    let mut random = Random::new(7);
    let mlp = Model::new(
        &[3, 4, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut random,
    )
    .unwrap();
    TabularModel::new(names(&["a", "b", "c"]), scaler, mlp).unwrap()
}

#[test]
fn the_scaler_matches_part_four_bit_for_bit() {
    let mut features = data().features().to_vec();
    features[2] = 1e-3; // an awkward column
    let with_constant: Vec<f64> = features
        .chunks(3)
        .flat_map(|row| [row[0], row[1], 2.5])
        .collect();
    for values in [features, with_constant] {
        let set = Dataset::new(Tensor::from_vec(values, &[5, 3]).unwrap(), vec![0; 5], 1).unwrap();
        let ours = Scaler::fit(&set).unwrap().apply(&set).unwrap();
        let theirs = Standardizer::fit(&set).unwrap().apply(&set).unwrap();
        assert_eq!(bits(ours.features()), bits(theirs.features()));
    }
}

#[test]
fn saved_statistics_rebuild_the_same_scaler() {
    let scaler = Scaler::fit(&data()).unwrap();
    let rebuilt = Scaler::from_parts(scaler.mean(), scaler.std()).unwrap();
    assert_eq!(rebuilt, scaler);
    assert_eq!(scaler.width(), 3);
    let wrong = Tensor::zeros(&[2, 4]).unwrap();
    assert!(matches!(
        scaler.apply_features(&wrong),
        Err(NnError::Shape { .. })
    ));
    assert!(matches!(
        scaler.apply_features(&Tensor::zeros(&[3]).unwrap()),
        Err(NnError::Shape { .. })
    ));
}

#[test]
fn bad_statistics_are_refused() {
    let cases = [
        (vec![], vec![]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![f64::NAN], vec![1.0]),
        (vec![0.0], vec![f64::INFINITY]),
        (vec![0.0], vec![0.0]),
        (vec![0.0], vec![-1.0]),
    ];
    for (mean, std) in cases {
        assert!(
            Scaler::from_parts(mean.clone(), std.clone()).is_err(),
            "{mean:?} {std:?}"
        );
    }
    assert!(Scaler::from_parts(vec![0.0], vec![1e-300]).is_ok());
    for (mean, std) in [(vec![0.0, 1.0], vec![1.0]), (vec![0.0], vec![1.0, 1.0])] {
        assert!(matches!(
            Scaler::from_parts(mean, std),
            Err(NnError::Shape { .. })
        ));
    }
}

#[test]
fn a_reloaded_model_gives_bit_identical_scores() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let loaded = TabularModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.classes(), original.classes());
    assert_eq!(loaded.scaler(), original.scaler());
    let rows = data().features().clone();
    let (before, after) = (
        original.scores(&rows).unwrap(),
        loaded.scores(&rows).unwrap(),
    );
    assert_eq!(before.shape(), [5, 3]);
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(
        original.predict(&rows).unwrap(),
        loaded.predict(&rows).unwrap()
    );
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
}

#[test]
fn the_part_seven_archive_is_stored_unchanged() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let archive = original.model().to_bytes().unwrap();
    assert!(bytes.ends_with(&archive));
    // Header, three short class names, three means and deviations, the
    // archive's length and the archive.
    let classes = 4 + 3 * (4 + 1);
    let scaler = 4 + 2 * 3 * 8;
    assert_eq!(bytes.len(), 11 + classes + scaler + 4 + archive.len());
}

#[test]
fn damaged_files_are_refused() {
    let bytes = model().to_bytes().unwrap();
    every_prefix_fails(&bytes, TabularModel::from_bytes);
    let mut long = bytes.clone();
    long.push(0);
    assert!(matches!(
        TabularModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(1))
    ));
    let mut image = bytes.clone();
    image[10] = 2;
    assert!(matches!(
        TabularModel::from_bytes(&image),
        Err(ArchiveError::WrongKind { .. })
    ));
    // The first mean is the eight bytes after the class names and count.
    let first_mean = 11 + 4 + 3 * 5 + 4;
    let mut nan = bytes.clone();
    nan[first_mean..first_mean + 8].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(matches!(
        TabularModel::from_bytes(&nan),
        Err(ArchiveError::NonFinite { .. })
    ));
    let mut negative = bytes.clone();
    let first_std = first_mean + 3 * 8;
    negative[first_std..first_std + 8].copy_from_slice(&(-1.0_f64).to_le_bytes());
    assert!(matches!(
        TabularModel::from_bytes(&negative),
        Err(ArchiveError::Network(NnError::InvalidSetting { .. }))
    ));
    let mut archive = bytes.clone();
    let magic_of_archive = bytes.len() - model().model().to_bytes().unwrap().len();
    archive[magic_of_archive] = b'X';
    assert!(matches!(
        TabularModel::from_bytes(&archive),
        Err(ArchiveError::Model(_))
    ));
}

#[test]
fn pieces_that_do_not_fit_are_refused() {
    let scaler = Scaler::fit(&data()).unwrap();
    let mut random = Random::new(1);
    let mut mlp = |widths: &[usize]| {
        Model::new(widths, HiddenActivation::Relu, Init::He, &mut random).unwrap()
    };
    let error = TabularModel::new(names(&["a", "b", "c"]), scaler.clone(), mlp(&[4, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "the network takes 4 inputs, the scaler has 3 features"
    );
    let error = TabularModel::new(names(&["a", "b"]), scaler.clone(), mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "the network gives 3 scores for 2 classes"
    );
    let error = TabularModel::new(names(&["a", "a", "c"]), scaler.clone(), mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "class name \"a\" is empty or repeated"
    );
    let error = TabularModel::new(names(&["a", "", "c"]), scaler.clone(), mlp(&[3, 3])).err();
    assert!(error.is_some());
    let error = TabularModel::new(vec![], scaler, mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "0 classes; a model needs between 1 and 4096"
    );
}

#[test]
fn a_file_with_no_features_is_refused() {
    let mut writer = Writer::new(Kind::Tabular);
    writer.size("classes", 1).unwrap();
    writer.text("a class name", "a").unwrap();
    writer.size("features", 0).unwrap();
    let error = TabularModel::from_bytes(&writer.finish()).err().unwrap();
    assert_eq!(error.to_string(), "a scaler without features");
}
```

:::

### Milestone 1: run the tabular tests {#l2-m1-run}

You should see 8 passing tests.

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-io --test tabular]

running 8 tests
test a_file_with_no_features_is_refused ... ok
test bad_statistics_are_refused ... ok
test saved_statistics_rebuild_the_same_scaler ... ok
test the_part_seven_archive_is_stored_unchanged ... ok
test pieces_that_do_not_fit_are_refused ... ok
test the_scaler_matches_part_four_bit_for_bit ... ok
test a_reloaded_model_gives_bit_identical_scores ... ok
test damaged_files_are_refused ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

## Step 7 — src/image_model.rs {#l2-image}

`CnnLayer` lists the layers Part IX uses, and `CnnSpec` holds the input size and the layers in order. The private `plan` walks the layers once, tracking what flows between them: an image of `channels × rows × columns`, or a flat vector after a linear layer or global pooling. It checks each layer against that shape. A convolution needs an image, at least one filter and padding smaller than the window, and global pooling needs a square image. It counts parameters with checked arithmetic, capped at 2²² numbers, and caps the constant matrices of all window layers together at 2²⁴ entries (a file of 64 tiny convolutions would otherwise have few parameters but gigabytes of matrices). Two more limits bound the memory that *prediction* needs per image: at most 1,024 filters per convolution, and at most 2¹⁶ numbers per image between two layers or in a convolution's patch matrix. Without them, a 1 × 1 convolution with a million filters, only two million parameters, would turn one 8 × 8 image into 64 million numbers ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted)). A "too large" error reports the count that broke the limit; it shows `usize::MAX` only when the count itself overflowed. `build` turns the plan into Part IX layers in order, with He initialization. `CnnSpec::part_nine` is the two-convolution network of [MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn): with the same seed it draws the same weights as Part IX's `cnn` function.

`ImageModel::from_bytes` reads the class names and the description, computes the parameter count from the description, and compares it with the bytes that remain *before* building anything. Only then does it build the network with a throwaway seed and overwrite every parameter.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum Signal { Image(..), Flat(..) }` | What flows between layers decides which layers may follow. | [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture) |
| `match (*layer, signal)` on a tuple | Each pair (layer kind, input shape) is one arm, with guards for the rules. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `checked_mul`, `checked_add`, `try_fold` | Parameter counts and matrix sizes cannot wrap around. | [Checked arithmetic](/glossary/a-c#checked-arithmetic) |
| `Window::new`, `Conv2d::new`, `AvgPool2d::new`, `Linear::new` | The Part IV and IX constructors and their own checks. | [Convolution layer](/course/part-9/implementation/02-convolution-layer) |
| `Vec<Box<dyn Layer>>` and `Sequential::new` | The same container Part IX's networks use. | [Trait object](/glossary/s-z#trait-object) |
| `impl Layer for ImageModel` | The model trains with Part IV's `train_epoch` and `evaluate` directly. | [Trait](/glossary/s-z#trait) |

**Alternatives not chosen.**

- *Storing a fixed Part IX architecture with no description.* Simpler, but every other network would need a new format version. The description costs a few dozen bytes.
- *Downcasting `Box<dyn Layer>` with `std::any::Any`.* It would require adding `Any` to Part IV's `Layer` trait, a change to an earlier crate.
- *Building from tensors with `Conv2d::from_tensors`.* Possible for the CNN, but there is no such constructor for the transformer. One approach for both keeps a single parameter reader.

::: code-group

```rust [crates/deriva-io/src/image_model.rs]
//! A saved convolutional network: class names, the architecture as a list
//! of layer descriptions, and every parameter.
//!
//! Part IV's `Sequential` hides its layers behind `Box<dyn Layer>`, so the
//! architecture cannot be read back from a trained network. [`CnnSpec`]
//! describes it instead; the network is built from the description, both
//! when training starts and when a file is loaded.

use deriva_nn::metrics::predictions;
use deriva_nn::{Activation, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Conv2d, Window};

use crate::archive::{
    ArchiveError, Kind, MAX_PARAMETERS, Reader, Writer, check_classes, read_classes, write_classes,
};
use crate::images::MAX_SIDE;

/// The most layers in one description.
pub const MAX_LAYERS: usize = 64;

/// The most entries in all selection and averaging matrices of a network
/// together (128 MiB of `f64`). These constant matrices are built from the
/// architecture alone, so the parameter limit does not bound them, and every
/// window layer builds its own.
pub const MAX_MATRIX: usize = 1 << 24;

/// The most filters in one convolution.
pub const MAX_FILTERS: usize = 1024;

/// The most numbers one image may occupy between two layers, or in a
/// convolution's patch matrix (512 KiB of `f64` per image). Prediction
/// memory grows with this number times the images in a batch.
pub const MAX_ACTIVATION: usize = 1 << 16;

/// One layer of a convolutional network. Inputs are one-channel images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CnnLayer {
    /// A convolution with `filters` square filters of `size` pixels.
    Conv {
        /// Rows and columns of each filter.
        size: usize,
        /// Pixels the window moves at a time.
        step: usize,
        /// Rows and columns of zeros around the image.
        padding: usize,
        /// Number of filters, which become the output channels.
        filters: usize,
    },
    /// ReLU on every number.
    Relu,
    /// Average pooling with a square window.
    AvgPool {
        /// Rows and columns of each window.
        size: usize,
        /// Pixels the window moves at a time.
        step: usize,
    },
    /// The mean of each channel over the whole (square) image.
    GlobalAvgPool,
    /// A dense layer on the flattened input.
    Linear {
        /// Number of outputs.
        outputs: usize,
    },
}

/// The input size and the layers of a convolutional network.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CnnSpec {
    /// Rows of every input image.
    pub height: usize,
    /// Columns of every input image.
    pub width: usize,
    /// The layers, first to last.
    pub layers: Vec<CnnLayer>,
}

/// What a layer turns into once its sizes are known.
enum Planned {
    Conv(Window, usize, usize),
    Relu,
    Pool(Window, usize),
    Linear(usize, usize),
}

/// The data between two layers.
#[derive(Clone, Copy)]
enum Signal {
    Image(usize, usize, usize),
    Flat(usize),
}

impl Signal {
    /// Numbers per image; saturates instead of overflowing.
    fn len(self) -> usize {
        match self {
            Self::Image(channels, height, width) => {
                channels.saturating_mul(height).saturating_mul(width)
            }
            Self::Flat(len) => len,
        }
    }
}

impl CnnSpec {
    /// The Part IX network: two convolutions with ReLU, an average pool
    /// between them, a global average pool, and a linear layer giving one
    /// score per class.
    pub fn part_nine(height: usize, width: usize, classes: usize) -> Self {
        let conv = |filters| CnnLayer::Conv {
            size: 3,
            step: 1,
            padding: 1,
            filters,
        };
        Self {
            height,
            width,
            layers: vec![
                conv(8),
                CnnLayer::Relu,
                CnnLayer::AvgPool { size: 2, step: 2 },
                conv(16),
                CnnLayer::Relu,
                CnnLayer::GlobalAvgPool,
                CnnLayer::Linear { outputs: classes },
            ],
        }
    }

    /// Works out every layer's sizes without building anything. Returns
    /// the plan, the number of parameter numbers and of outputs.
    fn plan(&self) -> Result<(Vec<Planned>, usize, usize), ArchiveError> {
        if !(1..=MAX_SIDE).contains(&self.height) || !(1..=MAX_SIDE).contains(&self.width) {
            return Err(ArchiveError::Invalid(format!(
                "images of {}×{} pixels; each side must be between 1 and {MAX_SIDE}",
                self.height, self.width
            )));
        }
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return Err(ArchiveError::Invalid(format!(
                "{} layers; a network needs between 1 and {MAX_LAYERS}",
                self.layers.len()
            )));
        }
        let mut signal = Signal::Image(1, self.height, self.width);
        let (mut plan, mut parameters, mut entries) = (Vec::new(), 0_usize, 0_usize);
        for (index, layer) in self.layers.iter().enumerate() {
            let needs_image = || {
                ArchiveError::Invalid(format!("layer {index} needs an image, not a flat vector"))
            };
            let (planned, next, count) = match (*layer, signal) {
                (
                    CnnLayer::Conv {
                        size,
                        step,
                        padding,
                        filters,
                    },
                    Signal::Image(c, h, w),
                ) => {
                    if filters == 0 || padding >= size {
                        return Err(ArchiveError::Invalid(format!(
                            "layer {index}: a convolution needs filters and padding below its size"
                        )));
                    }
                    if filters > MAX_FILTERS {
                        let (value, limit) = (filters, MAX_FILTERS);
                        let what = "filters in a convolution";
                        return Err(ArchiveError::TooLarge { what, value, limit });
                    }
                    let window = sized_window(h, w, size, step, padding, &mut entries)?;
                    let patches = c
                        .saturating_mul(window.positions())
                        .saturating_mul(size * size);
                    check_activation(patches)?;
                    let count = c
                        .checked_mul(size * size)
                        .and_then(|n| n.checked_mul(filters))
                        .and_then(|n| n.checked_add(filters));
                    let (oh, ow) = (window.output_height(), window.output_width());
                    (
                        Planned::Conv(window, c, filters),
                        Signal::Image(filters, oh, ow),
                        count,
                    )
                }
                (CnnLayer::AvgPool { size, step }, Signal::Image(c, h, w)) => {
                    let window = sized_window(h, w, size, step, 0, &mut entries)?;
                    let (oh, ow) = (window.output_height(), window.output_width());
                    (Planned::Pool(window, c), Signal::Image(c, oh, ow), Some(0))
                }
                (CnnLayer::GlobalAvgPool, Signal::Image(c, h, w)) if h == w => {
                    let window = sized_window(h, w, h, 1, 0, &mut entries)?;
                    (Planned::Pool(window, c), Signal::Flat(c), Some(0))
                }
                (CnnLayer::GlobalAvgPool, Signal::Image(..)) => {
                    return Err(ArchiveError::Invalid(format!(
                        "layer {index}: global pooling needs a square image"
                    )));
                }
                (CnnLayer::Relu, signal) => (Planned::Relu, signal, Some(0)),
                (CnnLayer::Linear { outputs }, signal) if outputs > 0 => {
                    let inputs = signal.len();
                    let count = inputs
                        .checked_mul(outputs)
                        .and_then(|n| n.checked_add(outputs));
                    (
                        Planned::Linear(inputs, outputs),
                        Signal::Flat(outputs),
                        count,
                    )
                }
                (CnnLayer::Linear { .. }, _) => {
                    return Err(ArchiveError::Invalid(format!(
                        "layer {index}: a linear layer needs at least one output"
                    )));
                }
                (_, Signal::Flat(_)) => return Err(needs_image()),
            };
            // `usize::MAX` is reported only if the count itself overflowed.
            parameters = match count.and_then(|n| parameters.checked_add(n)) {
                Some(total) if total <= MAX_PARAMETERS => total,
                total => {
                    return Err(ArchiveError::TooLarge {
                        what: "parameter numbers",
                        value: total.unwrap_or(usize::MAX),
                        limit: MAX_PARAMETERS,
                    });
                }
            };
            check_activation(next.len())?;
            plan.push(planned);
            signal = next;
        }
        Ok((plan, parameters, signal.len()))
    }

    /// The number of parameter numbers the network will have.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] or [`ArchiveError::TooLarge`] for a
    /// description that cannot be built.
    pub fn parameter_count(&self) -> Result<usize, ArchiveError> {
        Ok(self.plan()?.1)
    }

    /// The number of scores the network gives per image.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::parameter_count`].
    pub fn outputs(&self) -> Result<usize, ArchiveError> {
        Ok(self.plan()?.2)
    }

    /// Builds the network with He-initialized weights, layer by layer.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::parameter_count`], and errors of the layers.
    pub fn build(&self, random: &mut Random) -> Result<Sequential, ArchiveError> {
        let mut layers: Vec<Box<dyn Layer>> = Vec::new();
        for planned in self.plan()?.0 {
            layers.push(match planned {
                Planned::Conv(window, channels, filters) => {
                    Box::new(Conv2d::new(window, channels, filters, Init::He, random)?)
                }
                Planned::Relu => Box::new(Activation::Relu),
                Planned::Pool(window, channels) => Box::new(AvgPool2d::new(window, channels)?),
                Planned::Linear(inputs, outputs) => {
                    Box::new(Linear::new(inputs, outputs, Init::He, random)?)
                }
            });
        }
        Ok(Sequential::new(layers))
    }
}

/// Refuses a layer whose numbers per image exceed [`MAX_ACTIVATION`].
fn check_activation(value: usize) -> Result<(), ArchiveError> {
    if value > MAX_ACTIVATION {
        let (what, limit) = ("numbers per image in a layer", MAX_ACTIVATION);
        return Err(ArchiveError::TooLarge { what, value, limit });
    }
    Ok(())
}

/// A window whose constant matrix, added to the `total` of the layers
/// before it, stays within [`MAX_MATRIX`] entries.
fn sized_window(
    height: usize,
    width: usize,
    size: usize,
    step: usize,
    padding: usize,
    total: &mut usize,
) -> Result<Window, ArchiveError> {
    let window = Window::new(height, width, size, step, padding)?;
    let entries = [window.positions(), size, size]
        .iter()
        .try_fold(window.pixels(), |n, &m| n.checked_mul(m))
        .and_then(|n| n.checked_add(*total));
    match entries {
        Some(entries) if entries <= MAX_MATRIX => {
            *total = entries;
            Ok(window)
        }
        _ => Err(ArchiveError::TooLarge {
            what: "entries of the window matrices",
            value: entries.unwrap_or(usize::MAX),
            limit: MAX_MATRIX,
        }),
    }
}

/// A convolutional network with its description and class names.
pub struct ImageModel {
    classes: Vec<String>,
    spec: CnnSpec,
    network: Sequential,
}

impl ImageModel {
    /// Builds a network from its description with random weights.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::build`], and [`ArchiveError::Invalid`] unless the
    /// network gives one score per class.
    pub fn new(
        spec: CnnSpec,
        classes: Vec<String>,
        random: &mut Random,
    ) -> Result<Self, ArchiveError> {
        check_classes(&classes, Some(spec.outputs()?))?;
        let network = spec.build(random)?;
        Ok(Self {
            classes,
            spec,
            network,
        })
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The architecture.
    pub fn spec(&self) -> &CnnSpec {
        &self.spec
    }

    /// One row of class scores per image (one image per row).
    ///
    /// # Errors
    ///
    /// If the images have another number of pixels.
    pub fn scores(&self, images: &Tensor) -> Result<Tensor, NnError> {
        Ok(self.forward(&Var::constant(images.clone()))?.value())
    }

    /// The label with the largest score for each image.
    ///
    /// # Errors
    ///
    /// As [`ImageModel::scores`].
    pub fn predict(&self, images: &Tensor) -> Result<Vec<usize>, NnError> {
        predictions(&self.scores(images)?)
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let mut writer = Writer::new(Kind::Image);
        write_classes(&mut writer, &self.classes)?;
        writer.size("image rows", self.spec.height)?;
        writer.size("image columns", self.spec.width)?;
        writer.size("layers", self.spec.layers.len())?;
        for layer in &self.spec.layers {
            let (tag, sizes) = match *layer {
                CnnLayer::Conv {
                    size,
                    step,
                    padding,
                    filters,
                } => (1, vec![size, step, padding, filters]),
                CnnLayer::Relu => (2, vec![]),
                CnnLayer::AvgPool { size, step } => (3, vec![size, step]),
                CnnLayer::GlobalAvgPool => (4, vec![]),
                CnnLayer::Linear { outputs } => (5, vec![outputs]),
            };
            writer.u8(tag);
            for value in sizes {
                writer.size("a layer size", value)?;
            }
        }
        writer.parameters(&self.network.parameters())?;
        Ok(writer.finish())
    }

    /// Reads and checks an image-model file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]. The description is checked, and the parameter
    /// bytes counted, before any layer is built.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Image)?;
        let classes = read_classes(&mut reader)?;
        let height = reader.size("image rows", MAX_SIDE)?;
        let width = reader.size("image columns", MAX_SIDE)?;
        let count = reader.size("layers", MAX_LAYERS)?;
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let tag = reader.u8()?;
            let mut size = || reader.size("a layer size", MAX_PARAMETERS);
            layers.push(match tag {
                1 => CnnLayer::Conv {
                    size: size()?,
                    step: size()?,
                    padding: size()?,
                    filters: size()?,
                },
                2 => CnnLayer::Relu,
                3 => CnnLayer::AvgPool {
                    size: size()?,
                    step: size()?,
                },
                4 => CnnLayer::GlobalAvgPool,
                5 => CnnLayer::Linear { outputs: size()? },
                _ => return Err(ArchiveError::Invalid(format!("unknown layer tag {tag}"))),
            });
        }
        let spec = CnnSpec {
            height,
            width,
            layers,
        };
        let needed = spec.parameter_count()?.saturating_mul(8);
        if reader.remaining() < needed {
            return Err(ArchiveError::Truncated);
        }
        // The weights drawn here are all replaced by the stored ones.
        let model = Self::new(spec, classes, &mut Random::new(0))?;
        reader.parameters(&model.network.parameters())?;
        reader.finish()?;
        Ok(model)
    }
}

impl Layer for ImageModel {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.network.forward(input)
    }

    fn parameters(&self) -> Vec<Var> {
        self.network.parameters()
    }

    fn describe(&self) -> String {
        self.network.describe()
    }
}
```

:::

## Step 8 — src/text_model.rs {#l2-text}

A `TextModel` is a transformer, the vocabulary it reads and writes, and its context length, which `TransformerConfig` does not record but `generate` needs. `parameter_count` computes the transformer's size from its configuration with checked arithmetic. Per block it counts two layer norms ($4d$ numbers), the attention projections ($4d^2$: query, key and value of width $d/h$ for each of $h$ heads, plus each head's output projection) and the MLP ($2dh_{\text{mlp}} + h_{\text{mlp}} + d$). On top come the embedding table ($Vd$), the final norm ($2d$) and the output layer ($dV + V$). A test compares the formula with real models of three sizes. The loader uses it to check the bytes before building.

Parameters do not bound everything. A forward pass holds the attention weights of every head, `heads · context²` numbers per block, so a file with few parameters but many heads and a long context could still demand gigabytes when `generate` runs it. `activation_count` estimates the numbers one forward pass over a full context holds (per block, the attention weights plus `context · (4·width + MLP units)` for the block's vectors) and both `new` and `from_bytes` refuse more than 2²⁴. Generation never runs the model on more than `context` tokens, so `--length` changes only the running time, not the memory.

The stored vocabulary is one string of characters, which must be sorted and free of repeats. That is exactly what `Vocabulary::from_text` produces from it, so rebuilding is just `from_text`. Format version 1 also *means* Part X's position codes and layer-norm epsilon of 1e-5 ([Theory 3 §4](../theory/03-file-formats-and-versioning#version-meaning)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Destructuring `let TransformerConfig { vocab: v, dim: d, .. } = *config` | Short names for the formula; `..` skips fields it does not use. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `Option` and `?` with `checked_*` | Any overflow makes the whole count `None`. | [Checked arithmetic](/glossary/a-c#checked-arithmetic) |
| `vocabulary.decode(&ids)` | Part X's `Vocabulary` has no accessor for its characters; decoding every id gives them in order. | [Vocabulary](/glossary/s-z#vocabulary) |
| `zip(chars().skip(1)).all(\|(a, b)\| a < b)` | Strictly increasing means sorted with no repeats. | [Iterator](/glossary/g-m#iterator) |

::: code-group

```rust [crates/deriva-io/src/text_model.rs]
//! A saved character language model: the transformer's sizes, its context
//! length, its vocabulary and every parameter.
//!
//! Format version 1 also fixes what the sizes do not say: sinusoidal
//! position codes (when enabled) and layer normalization with epsilon 1e-5,
//! exactly as Part X's `Transformer::new` builds them. A model built any
//! other way would need a new version.

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_nn::Random;

use crate::archive::{ArchiveError, Kind, MAX_PARAMETERS, Reader, Writer};
use crate::corpus::MAX_VOCABULARY;

/// The largest width, MLP size and context accepted.
pub const MAX_SIZE: usize = 4096;

/// The most transformer blocks accepted.
pub const MAX_BLOCKS: usize = 64;

/// The number of parameter numbers of a transformer, or `None` if it
/// overflows. Per block: two layer norms (`4d`), the attention projections
/// (`4d²`: query, key and value of width `d / heads` per head, plus an output
/// projection per head) and the MLP (`2dh + h + d`).
pub fn parameter_count(config: &TransformerConfig) -> Option<usize> {
    let TransformerConfig {
        vocab: v,
        dim: d,
        hidden: h,
        layers,
        ..
    } = *config;
    let square = d.checked_mul(d)?.checked_mul(4)?;
    let mlp = d
        .checked_mul(h)?
        .checked_mul(2)?
        .checked_add(h)?
        .checked_add(d)?;
    let block = square.checked_add(mlp)?.checked_add(d.checked_mul(4)?)?;
    let tables = v.checked_mul(d)?.checked_mul(2)?.checked_add(v)?;
    block
        .checked_mul(layers)?
        .checked_add(tables)?
        .checked_add(d.checked_mul(2)?)
}

/// The most numbers one forward pass over a full context may hold
/// (128 MiB of `f64`), as counted by [`activation_count`].
pub const MAX_ACTIVATION: usize = 1 << 24;

/// The numbers a forward pass over `context` tokens holds, roughly: per
/// block, the attention weights of every head (`heads · context²`) and the
/// block's vectors (`context · (4·width + MLP units)`). `None` on overflow.
/// Generation never runs the model on more than `context` tokens, so this
/// bounds its memory too, however many characters it adds.
pub fn activation_count(config: &TransformerConfig, context: usize) -> Option<usize> {
    let weights = config.heads.checked_mul(context)?.checked_mul(context)?;
    let vectors = config
        .dim
        .checked_mul(4)?
        .checked_add(config.hidden)?
        .checked_mul(context)?;
    weights.checked_add(vectors)?.checked_mul(config.layers)
}

fn check_activation(config: &TransformerConfig, context: usize) -> Result<(), ArchiveError> {
    match activation_count(config, context) {
        Some(count) if count <= MAX_ACTIVATION => Ok(()),
        count => Err(ArchiveError::TooLarge {
            what: "numbers in one forward pass",
            value: count.unwrap_or(usize::MAX),
            limit: MAX_ACTIVATION,
        }),
    }
}

/// A transformer with the vocabulary it reads and writes and the number of
/// tokens it looks at.
pub struct TextModel {
    vocabulary: Vocabulary,
    context: usize,
    model: Transformer,
}

impl TextModel {
    /// Puts the pieces together.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] unless the vocabulary has one token per
    /// row of the embedding table and the context is between 1 and
    /// [`MAX_SIZE`].
    pub fn new(
        vocabulary: Vocabulary,
        context: usize,
        model: Transformer,
    ) -> Result<Self, ArchiveError> {
        let tokens = model.config().vocab;
        if vocabulary.len() != tokens {
            let characters = vocabulary.len();
            return Err(ArchiveError::Invalid(format!(
                "a vocabulary of {characters} characters for a model of {tokens} tokens"
            )));
        }
        if !(1..=MAX_SIZE).contains(&context) {
            return Err(ArchiveError::Invalid(format!(
                "a context of {context} tokens; it must be between 1 and {MAX_SIZE}"
            )));
        }
        check_activation(&model.config(), context)?;
        Ok(Self {
            vocabulary,
            context,
            model,
        })
    }

    /// The characters the model knows.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// How many tokens each prediction looks back at.
    pub fn context(&self) -> usize {
        self.context
    }

    /// The transformer.
    pub fn model(&self) -> &Transformer {
        &self.model
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let config = self.model.config();
        let mut writer = Writer::new(Kind::Text);
        writer.size("tokens", config.vocab)?;
        writer.size("width", config.dim)?;
        writer.size("heads", config.heads)?;
        writer.size("blocks", config.layers)?;
        writer.size("MLP units", config.hidden)?;
        writer.u8(u8::from(config.positions));
        writer.size("context", self.context)?;
        let ids: Vec<usize> = (0..self.vocabulary.len()).collect();
        writer.text("the vocabulary", &self.vocabulary.decode(&ids))?;
        writer.parameters(&self.model.parameters())?;
        Ok(writer.finish())
    }

    /// Reads and checks a text-model file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]. Sizes are checked, and the parameter bytes
    /// counted, before the transformer is built.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Text)?;
        let config = TransformerConfig {
            vocab: reader.size("tokens", MAX_VOCABULARY)?,
            dim: reader.size("width", MAX_SIZE)?,
            heads: reader.size("heads", MAX_SIZE)?,
            layers: reader.size("blocks", MAX_BLOCKS)?,
            hidden: reader.size("MLP units", MAX_SIZE)?,
            positions: match reader.u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(ArchiveError::Invalid(format!(
                        "position flag {other}; it must be 0 or 1"
                    )));
                }
            },
        };
        let context = reader.size("context", MAX_SIZE)?;
        let characters = reader.text("the vocabulary")?;
        let sorted = characters
            .chars()
            .zip(characters.chars().skip(1))
            .all(|(a, b)| a < b);
        if !sorted {
            return Err(ArchiveError::Invalid(
                "the vocabulary is not sorted or repeats a character".into(),
            ));
        }
        let vocabulary = Vocabulary::from_text(&characters);
        // `usize::MAX` is reported only if the count itself overflowed.
        let count = match parameter_count(&config) {
            Some(count) if count <= MAX_PARAMETERS => count,
            count => {
                return Err(ArchiveError::TooLarge {
                    what: "parameter numbers",
                    value: count.unwrap_or(usize::MAX),
                    limit: MAX_PARAMETERS,
                });
            }
        };
        check_activation(&config, context)?;
        if reader.remaining() < count.saturating_mul(8) {
            return Err(ArchiveError::Truncated);
        }
        // The weights drawn here are all replaced by the stored ones.
        let model = Transformer::new(config, &mut Random::new(0))?;
        reader.parameters(&model.parameters())?;
        reader.finish()?;
        Self::new(vocabulary, context, model)
    }
}
```

:::

## Step 9 — src/lib.rs {#l2-lib}

The final version exposes the readers, the container and the three model kinds. Replace the milestone file.

::: code-group

```rust [crates/deriva-io/src/lib.rs]
//! Data files and model files for the Deriva engine.
//!
//! - Readers for comma-separated tables ([`parse_table`]), a small image
//!   format ([`read_images`]) and text corpora ([`Corpus`]). Every reader is
//!   strict and names the line of the first problem.
//! - Versioned files for the three kinds of model the course builds: an MLP
//!   on tables ([`TabularModel`]), a CNN on images ([`ImageModel`]) and a
//!   character transformer ([`TextModel`]). Loading checks the header, the
//!   version, every size and every number before a model is returned.
//!
//! ```
//! use deriva_io::{Columns, parse_table};
//! let table = parse_table("5.1,3.5,setosa\n6.2,2.9,versicolor\n", false, Columns::Labeled)?;
//! let classes = table.classes();
//! let data = table.to_dataset(&classes)?;
//! assert_eq!((data.examples(), data.width(), data.labels()), (2, 2, &[0, 1][..]));
//! # Ok::<(), deriva_io::DataError>(())
//! ```

pub mod archive;
pub mod corpus;
pub mod csv;
pub mod error;
pub mod image_model;
pub mod images;
pub mod scale;
pub mod tabular;
pub mod text_model;

pub use archive::{ArchiveError, Kind, kind_of};
pub use corpus::Corpus;
pub use csv::{Columns, Table, parse_table};
pub use error::DataError;
pub use image_model::{CnnLayer, CnnSpec, ImageModel};
pub use images::{ImageFile, ImageSet, read_image_file, read_images};
pub use scale::Scaler;
pub use tabular::TabularModel;
pub use text_model::TextModel;
```

:::

## Step 10 — image and text model tests {#l2-tests-2}

`tests/image_model.rs` checks the Part IX network's 1,316 parameters, the round trip, every layer kind, and each architecture rule with its message, including the filter and per-image limits at their boundaries. It also checks a damaged file: every prefix, trailing bytes, an unknown tag, a changed filter count and a NaN weight. The last test writes a valid header that promises a four-million-parameter network but holds no weights, and expects `Truncated`, found before the network is built.

::: code-group

```rust [crates/deriva-io/tests/image_model.rs]
//! The image model file: a checked architecture and every parameter.

mod support;

use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::{CnnLayer, CnnSpec, ImageModel};
use deriva_nn::{Layer, Random};
use deriva_tensor::Tensor;
use support::{bits, every_prefix_fails, names};

fn classes() -> Vec<String> {
    names(&["plus", "cross", "ell", "tee"])
}

fn images() -> Tensor {
    let mut random = Random::new(3);
    let pixels = (0..3 * 64).map(|_| random.normal()).collect();
    Tensor::from_vec(pixels, &[3, 64]).unwrap()
}

#[test]
fn the_part_nine_network_has_the_part_nine_size() {
    let spec = CnnSpec::part_nine(8, 8, 4);
    // conv 1→8: 9·8 + 8; conv 8→16: 72·16 + 16; linear 16→4: 64 + 4.
    assert_eq!(spec.parameter_count().unwrap(), 80 + 1168 + 68);
    assert_eq!(spec.outputs().unwrap(), 4);
    let model = ImageModel::new(spec, classes(), &mut Random::new(7)).unwrap();
    assert_eq!(model.parameter_count(), 1316);
    assert_eq!(model.scores(&images()).unwrap().shape(), [3, 4]);
}

#[test]
fn a_reloaded_model_gives_bit_identical_scores() {
    let model =
        ImageModel::new(CnnSpec::part_nine(8, 8, 4), classes(), &mut Random::new(7)).unwrap();
    let bytes = model.to_bytes().unwrap();
    let loaded = ImageModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.spec(), model.spec());
    assert_eq!(loaded.classes(), model.classes());
    let (before, after) = (
        model.scores(&images()).unwrap(),
        loaded.scores(&images()).unwrap(),
    );
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(
        model.predict(&images()).unwrap(),
        loaded.predict(&images()).unwrap()
    );
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
    assert_eq!(loaded.describe(), model.describe());
}

#[test]
fn every_layer_kind_survives_a_round_trip() {
    let spec = CnnSpec {
        height: 6,
        width: 5,
        layers: vec![
            CnnLayer::Conv {
                size: 2,
                step: 1,
                padding: 0,
                filters: 2,
            },
            CnnLayer::Relu,
            CnnLayer::AvgPool { size: 2, step: 1 },
            CnnLayer::Linear { outputs: 3 },
            CnnLayer::Relu,
            CnnLayer::Linear { outputs: 2 },
        ],
    };
    // conv: 4·2 + 2; the pooled 2×4×3 = 24 numbers feed 24·3 + 3; then 3·2 + 2.
    assert_eq!(spec.parameter_count().unwrap(), 10 + 75 + 8);
    let model = ImageModel::new(spec, names(&["a", "b"]), &mut Random::new(1)).unwrap();
    let loaded = ImageModel::from_bytes(&model.to_bytes().unwrap()).unwrap();
    assert_eq!(loaded.spec(), model.spec());
    let input = Tensor::from_vec((0..60).map(|i| i as f64 / 7.0).collect(), &[2, 30]).unwrap();
    assert_eq!(
        bits(&model.scores(&input).unwrap()),
        bits(&loaded.scores(&input).unwrap())
    );
}

#[test]
fn impossible_architectures_are_refused_before_building() {
    let conv = |size, padding, filters| CnnLayer::Conv {
        size,
        step: 1,
        padding,
        filters,
    };
    let message = |height, width, layers: Vec<CnnLayer>| {
        let spec = CnnSpec {
            height,
            width,
            layers,
        };
        spec.parameter_count().unwrap_err().to_string()
    };
    assert_eq!(
        message(0, 8, vec![CnnLayer::Relu]),
        "images of 0×8 pixels; each side must be between 1 and 32"
    );
    assert_eq!(
        message(8, 33, vec![CnnLayer::Relu]),
        "images of 8×33 pixels; each side must be between 1 and 32"
    );
    assert_eq!(
        message(8, 8, vec![]),
        "0 layers; a network needs between 1 and 64"
    );
    assert_eq!(
        message(8, 8, vec![CnnLayer::Relu; 65]),
        "65 layers; a network needs between 1 and 64"
    );
    assert_eq!(
        message(8, 8, vec![CnnLayer::Linear { outputs: 2 }, conv(3, 1, 4)]),
        "layer 1 needs an image, not a flat vector"
    );
    assert_eq!(
        message(
            8,
            8,
            vec![
                CnnLayer::GlobalAvgPool,
                CnnLayer::AvgPool { size: 2, step: 2 }
            ]
        ),
        "layer 1 needs an image, not a flat vector"
    );
    assert_eq!(
        message(8, 6, vec![CnnLayer::GlobalAvgPool]),
        "layer 0: global pooling needs a square image"
    );
    for layer in [conv(3, 3, 4), conv(3, 1, 0)] {
        assert_eq!(
            message(8, 8, vec![layer]),
            "layer 0: a convolution needs filters and padding below its size"
        );
    }
    assert_eq!(
        message(8, 8, vec![CnnLayer::Linear { outputs: 0 }]),
        "layer 0: a linear layer needs at least one output"
    );
    assert!(message(8, 8, vec![conv(9, 0, 1)]).contains("window"));
    assert_eq!(
        message(32, 32, vec![conv(5, 2, 8)]),
        "entries of the window matrices is 26214400, more than the limit of 16777216"
    );
    // 64 small convolutions have only 640 parameters, but each builds its own
    // 9,437,184-entry matrix: the second one already passes the limit.
    assert_eq!(
        message(32, 32, vec![conv(3, 1, 1); 64]),
        "entries of the window matrices is 18874368, more than the limit of 16777216"
    );
    // The Part IX network on 32×32 images needs about 11 million: allowed.
    assert!(CnnSpec::part_nine(32, 32, 4).parameter_count().is_ok());
    // A 3×3 window on 32×32 pixels needs 1024 · 1024 · 9 entries: allowed.
    let fits = CnnSpec {
        height: 32,
        width: 32,
        layers: vec![conv(3, 1, 8)],
    };
    assert_eq!(fits.parameter_count().unwrap(), 9 * 8 + 8);
    // The count, not a placeholder: 1024 · 4095 + 4095 = 4,197,375.
    assert_eq!(
        message(32, 32, vec![CnnLayer::Linear { outputs: 4095 }]),
        "parameter numbers is 4197375, more than the limit of 4194304"
    );
    // A 1×1 convolution with many filters has few parameters but huge
    // outputs: each 8×8 image would become 1,024 · 64 numbers.
    assert_eq!(
        message(8, 8, vec![conv(1, 0, 2000)]),
        "filters in a convolution is 2000, more than the limit of 1024"
    );
    assert_eq!(
        message(1, 1, vec![conv(1, 0, 1025)]),
        "filters in a convolution is 1025, more than the limit of 1024"
    );
    let most = CnnSpec {
        height: 1,
        width: 1,
        layers: vec![conv(1, 0, 1024)],
    };
    assert_eq!(most.parameter_count().unwrap(), 2048);
    assert_eq!(
        message(32, 32, vec![conv(1, 0, 1024)]),
        "numbers per image in a layer is 1048576, more than the limit of 65536"
    );
    // The patch matrix counts too: 64 channels · 1,024 positions · 9.
    assert_eq!(
        message(32, 32, vec![conv(1, 0, 64), conv(3, 1, 1)]),
        "numbers per image in a layer is 589824, more than the limit of 65536"
    );
    let wide = vec![CnnLayer::GlobalAvgPool, CnnLayer::Linear { outputs: 70000 }];
    assert_eq!(
        message(8, 8, wide),
        "numbers per image in a layer is 70000, more than the limit of 65536"
    );
    let spec = CnnSpec::part_nine(8, 8, 3);
    let error = ImageModel::new(spec, classes(), &mut Random::new(1))
        .err()
        .unwrap();
    assert_eq!(
        error.to_string(),
        "the network gives 3 scores for 4 classes"
    );
}

#[test]
fn damaged_files_are_refused() {
    let model =
        ImageModel::new(CnnSpec::part_nine(8, 8, 4), classes(), &mut Random::new(7)).unwrap();
    let bytes = model.to_bytes().unwrap();
    every_prefix_fails(&bytes, ImageModel::from_bytes);
    let mut long = bytes.clone();
    long.extend_from_slice(&[1, 2, 3]);
    assert!(matches!(
        ImageModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(3))
    ));
    // After the class names: rows, columns, layer count, then the first tag.
    let first_tag = 11 + 4 + (4 + 4) + (4 + 5) + (4 + 3) + (4 + 3) + 12;
    assert_eq!(bytes[first_tag], 1);
    let mut tag = bytes.clone();
    tag[first_tag] = 6;
    assert_eq!(
        ImageModel::from_bytes(&tag).err().unwrap().to_string(),
        "unknown layer tag 6"
    );
    let mut filters = bytes.clone();
    // Eight filters become nine: the stored weights no longer fit.
    filters[first_tag + 13] = 9;
    assert!(ImageModel::from_bytes(&filters).is_err());
    let mut nan = bytes.clone();
    let last = nan.len() - 8;
    nan[last..].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(matches!(
        ImageModel::from_bytes(&nan),
        Err(ArchiveError::NonFinite { .. })
    ));
}

#[test]
fn a_huge_declared_network_is_refused_without_building_it() {
    // A valid header that promises 4 million parameters but holds none.
    let mut writer = Writer::new(Kind::Image);
    writer.size("classes", 1).unwrap();
    writer.text("a class name", "a").unwrap();
    for size in [32, 32, 1] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(5);
    writer.size("outputs", 4000).unwrap();
    let error = ImageModel::from_bytes(&writer.finish()).err().unwrap();
    assert!(matches!(error, ArchiveError::Truncated));
}
```

:::

`tests/text_model.rs` checks the parameter formula, the round trip with bit-identical logits and identical bytes, damage to each field (position flag, vocabulary order, repeated character, heads that do not divide the width), mismatched pieces, and three declared models: one with too many parameters (the error shows the count, 6,444,064,772), one whose weights are missing, and one with few parameters whose eight heads over a 4,096-token context would need 134 million numbers per forward pass.

::: code-group

```rust [crates/deriva-io/tests/text_model.rs]
//! The text model file: sizes, context, vocabulary and parameters.

mod support;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_io::TextModel;
use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::text_model::{activation_count, parameter_count};
use deriva_nn::Random;
use support::{bits, every_prefix_fails};

fn config(vocab: usize) -> TransformerConfig {
    TransformerConfig {
        vocab,
        dim: 8,
        heads: 2,
        layers: 2,
        hidden: 12,
        positions: true,
    }
}

fn model() -> TextModel {
    let vocabulary = Vocabulary::from_text("hello, world");
    let transformer = Transformer::new(config(vocabulary.len()), &mut Random::new(4)).unwrap();
    TextModel::new(vocabulary, 6, transformer).unwrap()
}

#[test]
fn the_parameter_formula_matches_real_models() {
    for (vocab, dim, heads, layers, hidden) in
        [(9, 8, 2, 2, 12), (60, 32, 2, 1, 64), (3, 4, 4, 3, 1)]
    {
        let config = TransformerConfig {
            vocab,
            dim,
            heads,
            layers,
            hidden,
            positions: false,
        };
        let model = Transformer::new(config, &mut Random::new(1)).unwrap();
        let real: usize = model.parameters().iter().map(|p| p.value().len()).sum();
        assert_eq!(parameter_count(&config), Some(real));
    }
    let huge = TransformerConfig {
        dim: usize::MAX / 2,
        ..config(4)
    };
    assert_eq!(parameter_count(&huge), None);
}

#[test]
fn a_reloaded_model_gives_bit_identical_logits() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let loaded = TextModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.vocabulary(), original.vocabulary());
    assert_eq!(loaded.context(), 6);
    assert_eq!(loaded.model().config(), original.model().config());
    let tokens = original.vocabulary().encode("hello").unwrap();
    let before = original.model().forward(&tokens).unwrap().value();
    let after = loaded.model().forward(&tokens).unwrap().value();
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
}

#[test]
fn damaged_files_are_refused() {
    let bytes = model().to_bytes().unwrap();
    every_prefix_fails(&bytes, TextModel::from_bytes);
    let mut long = bytes.clone();
    long.push(9);
    assert!(matches!(
        TextModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(1))
    ));
    // Five sizes, then the position flag.
    let flag = 11 + 5 * 4;
    let mut positions = bytes.clone();
    positions[flag] = 2;
    assert_eq!(
        TextModel::from_bytes(&positions).err().unwrap().to_string(),
        "position flag 2; it must be 0 or 1"
    );
    // The vocabulary " ,dehlorw" follows the context: swap two characters.
    let vocabulary = flag + 1 + 4 + 4;
    assert_eq!(&bytes[vocabulary..vocabulary + 9], b" ,dehlorw");
    let mut unsorted = bytes.clone();
    unsorted.swap(vocabulary, vocabulary + 1);
    assert_eq!(
        TextModel::from_bytes(&unsorted).err().unwrap().to_string(),
        "the vocabulary is not sorted or repeats a character"
    );
    let mut repeated = bytes.clone();
    repeated[vocabulary + 1] = b' ';
    assert_eq!(
        TextModel::from_bytes(&repeated).err().unwrap().to_string(),
        "the vocabulary is not sorted or repeats a character"
    );
    let mut heads = bytes.clone();
    heads[11 + 8] = 3; // 3 heads do not divide a width of 8
    assert!(matches!(
        TextModel::from_bytes(&heads),
        Err(ArchiveError::Network(_))
    ));
}

#[test]
fn pieces_that_do_not_fit_are_refused() {
    let transformer = Transformer::new(config(5), &mut Random::new(1)).unwrap();
    let error = TextModel::new(Vocabulary::from_text("abcd"), 6, transformer).err();
    assert_eq!(
        error.unwrap().to_string(),
        "a vocabulary of 4 characters for a model of 5 tokens"
    );
    for context in [0, 4097] {
        let transformer = Transformer::new(config(4), &mut Random::new(1)).unwrap();
        let error = TextModel::new(Vocabulary::from_text("abcd"), context, transformer).err();
        assert_eq!(
            error.unwrap().to_string(),
            format!("a context of {context} tokens; it must be between 1 and 4096")
        );
    }
}

#[test]
fn a_huge_declared_model_is_refused_without_building_it() {
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 4096, 1, 64, 4096] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 8).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    let error = TextModel::from_bytes(&writer.finish()).err().unwrap();
    // The count itself, not a placeholder: no overflow happened.
    assert_eq!(
        error.to_string(),
        "parameter numbers is 6444064772, more than the limit of 4194304"
    );
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 8, 2, 1, 8] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 8).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    assert!(matches!(
        TextModel::from_bytes(&writer.finish()),
        Err(ArchiveError::Truncated)
    ));
}

#[test]
fn a_model_needing_huge_attention_matrices_is_refused() {
    // Few parameters, but 8 heads over a 4,096-token context would hold
    // 8 · 4096² attention weights in every forward pass.
    let config = TransformerConfig {
        heads: 8,
        layers: 1,
        ..config(4)
    };
    assert_eq!(
        activation_count(&config, 4096),
        Some(134_217_728 + 4096 * 44)
    );
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 8, 8, 1, 12] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 4096).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    let error = TextModel::from_bytes(&writer.finish()).err().unwrap();
    assert_eq!(
        error.to_string(),
        "numbers in one forward pass is 134397952, more than the limit of 16777216"
    );
    let transformer = Transformer::new(config, &mut Random::new(1)).unwrap();
    let error = TextModel::new(Vocabulary::from_text("abcd"), 4096, transformer).err();
    assert!(matches!(error, Some(ArchiveError::TooLarge { .. })));
    // The Part X model: 2 heads, context 32, width 32, MLP 64.
    let part_ten = TransformerConfig {
        vocab: 60,
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    assert_eq!(activation_count(&part_ten, 32), Some(2 * 1024 + 32 * 192));
}
```

:::

```sh
cargo test -p deriva-io
```

All 45 integration tests and the doc test pass. The model tests take under a second in a debug build.

## Step 11 — examples/io_models.rs {#l2-example}

The example builds one untrained model of each kind with fixed seeds, saves it to bytes, loads it and compares outputs bit for bit. It then shows two rejections. The weights depend on the platform's maths library (normal samples use `ln` and `cos`), but the printed sizes and comparisons do not, so this output is the same everywhere.

::: code-group

```rust [crates/deriva-io/examples/io_models.rs]
//! Builds one model of each kind, saves it to bytes, loads it back and
//! checks that the loaded model computes exactly the same numbers.

use std::error::Error;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_engine::model::{HiddenActivation, Model};
use deriva_io::{CnnSpec, ImageModel, Scaler, TabularModel, TextModel, kind_of};
use deriva_nn::{Dataset, Init, Random};
use deriva_tensor::Tensor;

fn same_bits(a: &Tensor, b: &Tensor) -> bool {
    a.shape() == b.shape()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn report(bytes: &[u8], same: bool) -> Result<(), Box<dyn Error>> {
    let kind = kind_of(bytes)?;
    println!(
        "{:<7} {:>6} bytes; reloaded output bit-identical: {same}",
        kind.name(),
        bytes.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut random = Random::new(7);
    let rows: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.5).collect();
    let rows = Tensor::from_vec(rows, &[3, 4])?;
    let data = Dataset::new(rows.clone(), vec![0, 1, 2], 3)?;
    let mlp = Model::new(
        &[4, 8, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut random,
    )?;
    let classes = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let tabular = TabularModel::new(classes, Scaler::fit(&data)?, mlp)?;
    let bytes = tabular.to_bytes()?;
    let loaded = TabularModel::from_bytes(&bytes)?;
    report(
        &bytes,
        same_bits(&tabular.scores(&rows)?, &loaded.scores(&rows)?),
    )?;

    let shapes = ["plus", "cross", "ell", "tee"].map(String::from).to_vec();
    let cnn = ImageModel::new(CnnSpec::part_nine(8, 8, 4), shapes, &mut random)?;
    let images = Tensor::from_vec((0..128).map(|i| f64::from(i % 5)).collect(), &[2, 64])?;
    let bytes = cnn.to_bytes()?;
    let loaded = ImageModel::from_bytes(&bytes)?;
    report(
        &bytes,
        same_bits(&cnn.scores(&images)?, &loaded.scores(&images)?),
    )?;

    let vocabulary = Vocabulary::from_text("to be or not to be");
    let config = TransformerConfig {
        vocab: vocabulary.len(),
        dim: 16,
        heads: 2,
        layers: 1,
        hidden: 32,
        positions: true,
    };
    let text = TextModel::new(vocabulary, 8, Transformer::new(config, &mut random)?)?;
    let tokens = text.vocabulary().encode("not to")?;
    let bytes = text.to_bytes()?;
    let loaded = TextModel::from_bytes(&bytes)?;
    let (a, b) = (
        text.model().forward(&tokens)?.value(),
        loaded.model().forward(&tokens)?.value(),
    );
    report(&bytes, same_bits(&a, &b))?;

    let mut damaged = bytes.clone();
    damaged.truncate(bytes.len() - 1);
    if let Err(error) = TextModel::from_bytes(&damaged) {
        println!("one byte short: {error}");
    }
    if let Err(error) = ImageModel::from_bytes(&bytes) {
        println!("text file read as an image model: {error}");
    }
    Ok(())
}
```

:::

::: code-group

```text [Output of: cargo run --quiet -p deriva-io --example io_models]
tabular    661 bytes; reloaded output bit-identical: true
image    10683 bytes; reloaded output bit-identical: true
text     19588 bytes; reloaded output bit-identical: true
one byte short: the file ends too early
text file read as an image model: expected an image model, found a text model
```

:::

The sizes follow from the payload table. The image file holds 1,316 parameter numbers, 10,528 bytes, plus 46 bytes for the parameter count and the six tensors' ranks and dimensions, 51 bytes of layer description, 12 bytes of sizes, 35 bytes of class names and the 11-byte header: 10,683 bytes. The text file holds 2,423 parameter numbers (19,384 bytes) for a vocabulary of 7 characters (space, `b`, `e`, `n`, `o`, `r`, `t`), in 21 tensors.

## Experiments {#l2-experiments}

1. **One flipped bit.** Come back to this after [Shipping All Three Models](./05-shipping-all-three-models), which saves a trained CNN as `runs/shapes.model`. Copy it, flip the lowest bit of the copy's last byte (`bytes[len - 1] ^= 1`, in a three-line Rust program), and run `predict-images` with both files on `runs/shapes-seen.txt`. Which check notices, and which does not? What would a checksum add ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted))? For comparison, on macOS: the loader accepts the copy, because its size and descriptions are unchanged and every bit pattern is a valid `f64`. The last 8 bytes are the last parameter, the output bias of `tee` (0.1395). Its last byte is the high byte of a little-endian `f64`, holding the sign and the top exponent bits, so the flip clears one exponent bit and divides the bias by $2^{16} = 65{,}536$, to 0.0000021. No prediction changes (180 of 200 are still correct); only the loss moves, from 0.2672 to 0.2686. A model can be damaged and still look healthy. (The example's untrained CNN is a poor test: its last bias is exactly 0, and the same flip turns it into about $7 \times 10^{-304}$, which changes nothing visible.)
2. **A wider MLP.** Change the example's MLP to `[4, 32, 3]`. Predict the new tabular file size from the payload table before running.
3. **Order matters.** In a scratch copy of `tabular.rs`, write the standard deviations before the means in `to_bytes` (but not in `from_bytes`). Which tests fail?

## Common mistakes and debugging {#l2-mistakes}

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0433]: cannot find module or crate `deriva_engine` in this scope`` (and ``unresolved import `deriva_vision` ``) | `Cargo.toml` still has Lesson 1's dependencies. | Replace it with the version from Step 1. |
| `the file holds 7 parameters, the architecture has 8` | The spec used to rebuild differs from the one trained, for example a layer was added after saving. | Save and load with the same code; the description is in the file for this reason. |
| Reloaded predictions differ slightly | A parameter was copied through `f32` or text with too few digits somewhere. | Copy `f64` bits only; compare with `bits`, not with a tolerance. |
| `parameter numbers is 4197375, more than the limit of 4194304` | The architecture is larger than the format allows (here a linear layer from 1,024 inputs to 4,095 outputs). If the count itself overflows, the error shows `18446744073709551615` (`usize::MAX`) instead. | Use a smaller architecture, or check the sizes in the file. |

## Completion criteria {#l2-completion}

- [ ] `cargo test -p deriva-io` passes.
- [ ] I can draw the header and each payload from memory.
- [ ] I can explain the three ways the models are rebuilt, and why.
- [ ] I can list the loader's checks in order for the image model and name the test for each.
- [ ] `cargo run --quiet -p deriva-io --example io_models` prints the output above.

## Next {#l2-next}

[The Umbrella Crate](./03-the-umbrella-crate) gathers every course crate, including `deriva-io`, under the name `deriva`.

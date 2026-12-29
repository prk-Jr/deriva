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

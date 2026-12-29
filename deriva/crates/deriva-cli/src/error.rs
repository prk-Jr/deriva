//! Everything that can stop the program, and the exit code each gives.

use std::fmt;
use std::io;
use std::path::PathBuf;

use deriva::attention::UnknownCharacter;
use deriva::engine::model::ModelError;
use deriva::prelude::{ArchiveError, DataError, NnError};

/// Why a command failed.
#[derive(Debug)]
pub enum CliError {
    /// The command line itself is wrong. Exit code 2.
    Usage(String),
    /// A file could not be read or written.
    Io {
        /// The file.
        path: PathBuf,
        /// What the operating system reported.
        source: io::Error,
    },
    /// A data file was rejected.
    Data {
        /// The file.
        path: PathBuf,
        /// The first problem in it.
        source: DataError,
    },
    /// A model file was rejected or could not be encoded.
    Archive {
        /// The file.
        path: PathBuf,
        /// The problem.
        source: ArchiveError,
    },
    /// A model could not be put together.
    Model(ArchiveError),
    /// The Part VII network could not be built.
    Engine(ModelError),
    /// Training or prediction failed.
    Network(NnError),
    /// A data file does not fit the model it is given to.
    Unusable(String),
    /// The prompt holds a character the model has never seen.
    Prompt(UnknownCharacter),
    /// Standard output could not be written.
    Output(io::Error),
}

impl CliError {
    /// 2 for a usage error, as many Unix tools do; 1 for every other
    /// failure. Success is 0.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            _ => 1,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => f.write_str(message),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Data { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Archive { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Model(error) => write!(f, "{error}"),
            Self::Engine(error) => write!(f, "{error}"),
            Self::Network(error) => write!(f, "{error}"),
            Self::Unusable(message) => f.write_str(message),
            Self::Prompt(error) => write!(f, "--prompt: {error}"),
            Self::Output(error) => write!(f, "cannot write the output: {error}"),
        }
    }
}

impl std::error::Error for CliError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Output(source) => Some(source),
            Self::Data { source, .. } => Some(source),
            Self::Archive { source, .. } | Self::Model(source) => Some(source),
            Self::Engine(error) => Some(error),
            Self::Network(error) => Some(error),
            Self::Prompt(error) => Some(error),
            Self::Usage(_) | Self::Unusable(_) => None,
        }
    }
}

/// Writing to standard output with `?`.
impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::Output(error)
    }
}

impl From<NnError> for CliError {
    fn from(error: NnError) -> Self {
        Self::Network(error)
    }
}

impl From<ModelError> for CliError {
    fn from(error: ModelError) -> Self {
        Self::Engine(error)
    }
}

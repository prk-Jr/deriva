//! Reading and writing files, with the path attached to every error.

use std::fs;
use std::io::Read;
use std::path::Path;

use deriva::prelude::{ArchiveError, DataError};

use crate::CliError;

/// The largest file the program reads: 64 MiB. A model file holds at most
/// 2²² parameter numbers (32 MiB), and every data file of the course is far
/// smaller. Without a limit, `deriva inspect /dev/zero` would read forever.
pub const MAX_FILE_BYTES: u64 = 64 << 20;

/// The bytes of a file of at most [`MAX_FILE_BYTES`] bytes.
pub fn read(path: &Path) -> Result<Vec<u8>, CliError> {
    read_at_most(path, MAX_FILE_BYTES)
}

/// The bytes of a file of at most `limit` bytes. One byte more than the
/// limit is read, to tell "exactly the limit" from "more".
pub fn read_at_most(path: &Path, limit: u64) -> Result<Vec<u8>, CliError> {
    let io = |source| CliError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut bytes = Vec::new();
    let file = fs::File::open(path).map_err(io)?;
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > limit {
        return Err(CliError::Unusable(format!(
            "{}: larger than the limit of {limit} bytes",
            path.display()
        )));
    }
    Ok(bytes)
}

/// The text of a file, which must be UTF-8.
pub fn read_text(path: &Path) -> Result<String, CliError> {
    let bytes = read(path)?;
    String::from_utf8(bytes).map_err(|error| {
        let before = &error.as_bytes()[..error.utf8_error().valid_up_to()];
        let line = 1 + before.iter().filter(|&&byte| byte == b'\n').count();
        data(path)(DataError::NotText { line })
    })
}

/// Writes a whole file, replacing any file of that name.
pub fn write(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    fs::write(path, bytes).map_err(|source| CliError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Checks, before any training, that a model could be saved at `path`: its
/// folder exists and `path` is not itself a folder. Nothing is created, so a
/// command that fails later leaves no file behind.
pub fn check_out(path: &Path) -> Result<(), CliError> {
    if path.is_dir() {
        return Err(CliError::Unusable(format!(
            "{}: is a folder, not a file",
            path.display()
        )));
    }
    // `m.bin` has the empty path as its parent: the current folder.
    let folder = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    if !folder.is_dir() {
        return Err(CliError::Unusable(format!(
            "{}: {} is not an existing folder",
            path.display(),
            folder.display()
        )));
    }
    Ok(())
}

/// Attaches a path to a data error.
pub fn data(path: &Path) -> impl Fn(DataError) -> CliError + '_ {
    move |source| CliError::Data {
        path: path.to_path_buf(),
        source,
    }
}

/// Attaches a path to a model-file error.
pub fn archive(path: &Path) -> impl Fn(ArchiveError) -> CliError + '_ {
    move |source| CliError::Archive {
        path: path.to_path_buf(),
        source,
    }
}

/// Reads a model file with the given loader.
pub fn load<T>(
    path: &Path,
    from_bytes: fn(&[u8]) -> Result<T, ArchiveError>,
) -> Result<T, CliError> {
    from_bytes(&read(path)?).map_err(archive(path))
}

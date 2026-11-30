//! Runs documentation tasks from Cargo.
//!
//! Usage (through the aliases in `.cargo/config.toml`):
//!
//! ```text
//! cargo run-docs     # npm run dev   (installs dependencies first if needed)
//! cargo build-docs   # npm run build (installs dependencies first if needed)
//! ```

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let task = std::env::args().nth(1).unwrap_or_else(|| "dev".to_string());
    let script = match task.as_str() {
        "dev" => "dev",
        "build" => "build",
        other => {
            eprintln!("xtask: unknown task `{other}` (expected `dev` or `build`)");
            return ExitCode::FAILURE;
        }
    };

    let docs = docs_dir();
    if !docs.join("node_modules").is_dir() {
        println!("xtask: docs/node_modules not found, running `npm install` first");
        if let Err(code) = npm(&docs, &["install"]) {
            return code;
        }
    }

    match npm(&docs, &["run", script]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => code,
    }
}

/// The `docs/` folder, located relative to this crate so the helper works no
/// matter which directory Cargo was started from.
fn docs_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("docs")
}

/// Runs npm with `args` inside `dir`, passing the terminal through so the dev
/// server's output and Ctrl-C work normally.
fn npm(dir: &Path, args: &[&str]) -> Result<(), ExitCode> {
    // On Windows npm is a batch script, `npm.cmd`.
    let program = if cfg!(windows) { "npm.cmd" } else { "npm" };
    let status = Command::new(program).args(args).current_dir(dir).status();
    match status {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => {
            eprintln!("xtask: `npm {}` failed ({status})", args.join(" "));
            Err(ExitCode::FAILURE)
        }
        Err(error) => {
            eprintln!("xtask: could not start npm: {error}. Is Node.js (>= 22.18) installed?");
            Err(ExitCode::FAILURE)
        }
    }
}

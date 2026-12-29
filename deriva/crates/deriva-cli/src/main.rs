//! The `deriva` program. Everything it does is in the `deriva_cli` library;
//! this file connects that library to the operating system.

use std::env;
use std::io::{self, ErrorKind, Write};
use std::process::ExitCode;

use deriva_cli::{CliError, run};

fn main() -> ExitCode {
    // `args_os` keeps arguments that are not valid UTF-8 (possible in file
    // names); `env::args` would panic on them.
    let words: Vec<_> = env::args_os().skip(1).collect();
    let (stdout, stderr) = (io::stdout(), io::stderr());
    let (mut out, mut err) = (stdout.lock(), stderr.lock());
    let result = run(&words, &mut out, &mut err);
    // Results written so far reach the terminal before any error message.
    let flushed = out.flush();
    match result.and(flushed.map_err(CliError::Output)) {
        Ok(()) => ExitCode::SUCCESS,
        // The reader went away (for example `| head`): not an error.
        Err(CliError::Output(error)) if error.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(err, "deriva: {error}");
            if error.exit_code() == 2 {
                let _ = writeln!(err, "Run 'deriva --help' for usage.");
            }
            ExitCode::from(error.exit_code())
        }
    }
}

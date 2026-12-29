//! Training reports are best effort, and files have a size limit: tested
//! through the library, without a process.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};

use deriva_cli::files::read_at_most;
use deriva_cli::{CliError, Report, run};

/// A standard output whose reader has gone: every write fails.
struct ClosedPipe;

impl Write for ClosedPipe {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::from(io::ErrorKind::BrokenPipe))
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::from(io::ErrorKind::BrokenPipe))
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("deriva-report-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_report_that_cannot_be_written_is_dropped_without_an_error() {
    let mut pipe = ClosedPipe;
    let mut report = Report::new(&mut pipe);
    assert!(report.is_open());
    writeln!(report, "epoch 1").unwrap();
    report.flush().unwrap();
    assert!(!report.is_open());
    let mut buffer = Vec::new();
    let mut report = Report::new(&mut buffer);
    writeln!(report, "epoch 1").unwrap();
    assert!(report.is_open());
    assert_eq!(buffer, b"epoch 1\n");
}

#[test]
fn training_still_saves_the_model_when_nobody_reads_the_report() {
    let dir = scratch("train");
    let (csv, model) = (dir.join("rows.csv"), dir.join("rows.bin"));
    let rows: String = (0..20)
        .map(|i| format!("{i},{},{}\n", 20 - i, if i < 10 { "low" } else { "high" }))
        .collect();
    fs::write(&csv, rows).unwrap();
    let words: Vec<OsString> = ["train-tabular", "--epochs", "2", "--out"]
        .iter()
        .map(OsString::from)
        .chain([model.clone().into_os_string()])
        .chain([csv.into_os_string()])
        .collect();
    let result = run(&words, &mut ClosedPipe, &mut io::sink());
    assert!(result.is_ok(), "{result:?}");
    assert!(model.exists(), "the model must be saved");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn predictions_stop_when_nobody_reads_them() {
    let dir = scratch("predict");
    let (csv, model) = (dir.join("rows.csv"), dir.join("rows.bin"));
    fs::write(&csv, "0,1,a\n1,0,b\n0,2,a\n2,0,b\n0,3,a\n").unwrap();
    let words = |list: &[&std::path::Path], first: &[&str]| -> Vec<OsString> {
        let mut all: Vec<OsString> = first.iter().map(OsString::from).collect();
        all.extend(list.iter().map(|p| p.as_os_str().to_owned()));
        all
    };
    run(
        &words(
            &[&csv],
            &["train-tabular", "--out", model.to_str().unwrap()],
        ),
        &mut io::sink(),
        &mut io::sink(),
    )
    .unwrap();
    let error = run(
        &words(&[&model, &csv], &["predict-tabular"]),
        &mut ClosedPipe,
        &mut io::sink(),
    )
    .unwrap_err();
    assert!(matches!(error, CliError::Output(ref e) if e.kind() == io::ErrorKind::BrokenPipe));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn files_above_the_limit_are_refused() {
    let dir = scratch("limit");
    let file = dir.join("ten.bin");
    fs::write(&file, [7_u8; 10]).unwrap();
    assert_eq!(read_at_most(&file, 10).unwrap().len(), 10);
    let error = read_at_most(&file, 9).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("{}: larger than the limit of 9 bytes", file.display())
    );
    let _ = fs::remove_dir_all(&dir);
}

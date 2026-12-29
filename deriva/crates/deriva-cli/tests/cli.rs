//! The real program: exit codes, standard output and standard error, and a
//! short run of every command on tiny data.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// A directory of its own for each test, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("deriva-cli-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, file: &str) -> String {
        self.0.join(file).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn deriva(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_deriva"))
        .args(args)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// Runs a command that must succeed and returns its standard output.
fn ok(args: &[&str]) -> String {
    let output = deriva(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        text(&output.stderr)
    );
    text(&output.stdout)
}

/// Runs a command that must fail with `code`; returns standard error.
fn fails(args: &[&str], code: i32) -> String {
    let output = deriva(args);
    assert_eq!(output.status.code(), Some(code), "{args:?}");
    assert!(
        output.stdout.is_empty(),
        "{args:?} wrote {:?}",
        text(&output.stdout)
    );
    text(&output.stderr)
}

/// Two classes of two-number rows that a line separates.
fn table(rows: usize) -> String {
    (0..rows)
        .map(|i| {
            let x = i as f64 / rows as f64;
            let label = if x < 0.5 { "low" } else { "high" };
            format!("{x},{},{label}\n", 1.0 - x)
        })
        .collect()
}

#[test]
fn help_and_version_succeed_on_standard_output() {
    let help = ok(&["--help"]);
    assert!(help.starts_with("deriva: train, save and use Deriva models\n"));
    assert!(help.contains("Exit status: 0 on success, 1 if a command fails, 2 for a usage error."));
    assert_eq!(
        ok(&["--version"]),
        format!("deriva {}\n", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn usage_errors_exit_with_2_and_point_to_help() {
    assert_eq!(
        fails(&[], 2),
        "deriva: no command given\nRun 'deriva --help' for usage.\n"
    );
    assert_eq!(
        fails(&["train-tabular", "x.csv", "--out"], 2),
        "deriva: --out needs a value\nRun 'deriva --help' for usage.\n"
    );
    assert_eq!(
        fails(&["generate", "missing.bin", "--prompt", ""], 2),
        "deriva: --prompt must not be empty\nRun 'deriva --help' for usage.\n"
    );
}

#[test]
fn failures_exit_with_1_and_name_the_file() {
    let scratch = Scratch::new("failures");
    let missing = scratch.path("missing.bin");
    let message = fails(&["inspect", &missing], 1);
    assert!(
        message.starts_with(&format!("deriva: {missing}: ")),
        "{message}"
    );
    assert!(!message.contains("--help"));

    let csv = scratch.path("bad.csv");
    fs::write(&csv, "1,2,a\n3,x,b\n").unwrap();
    let out = scratch.path("m.bin");
    assert_eq!(
        fails(&["train-tabular", &csv, "--out", &out], 1),
        format!("deriva: {csv}: line 2, field 2: \"x\" is not a number\n")
    );
    assert!(
        !Path::new(&out).exists(),
        "a failed run must not leave a model"
    );

    let junk = scratch.path("junk.bin");
    fs::write(&junk, b"not a model at all").unwrap();
    assert_eq!(
        fails(&["predict-tabular", &junk, &csv], 1),
        format!("deriva: {junk}: not a Deriva model file\n")
    );
}

#[test]
fn an_unusable_out_path_fails_before_training() {
    let scratch = Scratch::new("out");
    let csv = scratch.path("rows.csv");
    fs::write(&csv, table(20)).unwrap();
    let nowhere = scratch.path("nodir/m.bin");
    let folder = scratch.path("nodir");
    assert_eq!(
        fails(&["train-tabular", &csv, "--out", &nowhere], 1),
        format!("deriva: {nowhere}: {folder} is not an existing folder\n")
    );
    assert!(!Path::new(&folder).exists(), "nothing is created");
    let dir = scratch.path("models");
    fs::create_dir(&dir).unwrap();
    for command in ["train-tabular", "train-images", "train-text"] {
        assert_eq!(
            fails(&[command, &csv, "--out", &dir], 1),
            format!("deriva: {dir}: is a folder, not a file\n"),
            "{command}"
        );
    }
    // A bare file name is saved in the current folder, which exists: the
    // command gets as far as reading the data.
    fs::write(scratch.path("few.csv"), table(4)).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_deriva"))
        .args(["train-tabular", "few.csv", "--out", "m.bin"])
        .current_dir(&scratch.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).starts_with("deriva: 4 rows; "));
    assert!(!Path::new(&scratch.path("m.bin")).exists());
}

#[test]
fn tabular_models_train_predict_and_reload() {
    let scratch = Scratch::new("tabular");
    let (csv, model) = (scratch.path("rows.csv"), scratch.path("rows.bin"));
    fs::write(&csv, format!("x,y,class\n{}", table(20))).unwrap();
    let report = ok(&[
        "train-tabular",
        &csv,
        "--header",
        "--out",
        &model,
        "--epochs",
        "3",
    ]);
    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(
        lines[0],
        "data: 20 rows, 2 features, classes [\"high\", \"low\"]"
    );
    assert_eq!(lines[1], "split (seed 1936): train 16, validation 4");
    assert_eq!(
        lines[2],
        "model: [2, 8, 2] tanh, Adam 0.01, batch 16, 3 epochs, seed 7"
    );
    assert!(lines[3].starts_with("epoch  1: "));
    assert!(lines[4].starts_with("epoch  3: "));
    assert!(
        report.ends_with(&format!("saved {model} ("))
            || lines.last().unwrap().starts_with("saved ")
    );

    let output = deriva(&["predict-tabular", &model, &csv, "--header"]);
    assert!(output.status.success());
    let predicted = text(&output.stdout);
    assert_eq!(predicted.lines().count(), 20);
    assert!(predicted.lines().all(|l| l == "low" || l == "high"));
    let summary = text(&output.stderr);
    assert!(
        summary.starts_with(&format!("{csv}: 20 rows, accuracy ")),
        "{summary}"
    );

    let unlabeled = scratch.path("new.csv");
    fs::write(&unlabeled, "0.1,0.9\n0.95,0.05\n").unwrap();
    let output = deriva(&["predict-tabular", &model, &unlabeled]);
    assert_eq!(text(&output.stdout).lines().count(), 2);
    assert_eq!(
        text(&output.stderr),
        format!("{unlabeled}: 2 rows, no labels to compare with\n")
    );

    let wide = scratch.path("wide.csv");
    fs::write(&wide, "1,2,3,4\n").unwrap();
    assert_eq!(
        fails(&["predict-tabular", &model, &wide], 1),
        format!("deriva: {wide}: line 1: expected 3 fields, found 4\n")
    );
    let unknown = scratch.path("unknown.csv");
    fs::write(&unknown, "0.1,0.9,low\n0.2,0.8,medium\n").unwrap();
    assert_eq!(
        fails(&["predict-tabular", &model, &unknown], 1),
        format!("deriva: {unknown}: line 2: unknown label \"medium\"\n")
    );

    let inspect = ok(&["inspect", &model]);
    assert!(inspect.contains("a tabular model, format version 1"));
    assert!(inspect.contains("network: Linear 2 -> 8, Tanh, Linear 8 -> 2 (42 parameters)"));
    // The report starts before training finds too few rows to split.
    let few = scratch.path("few.csv");
    fs::write(&few, table(4)).unwrap();
    let output = deriva(&["train-tabular", &few, "--out", &model]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        text(&output.stderr),
        "deriva: 4 rows; training needs at least 5, because one row in five is held out for validation\n"
    );
}

#[test]
fn image_models_train_predict_and_reload() {
    let scratch = Scratch::new("images");
    let (train, model) = (scratch.path("train.txt"), scratch.path("cnn.bin"));
    let made = ok(&[
        "make-shapes",
        "--out",
        &train,
        "--per-class",
        "3",
        "--seed",
        "1",
    ]);
    assert_eq!(
        made,
        format!(
            "wrote 12 images of 8×8 to {train} (3 per shape, left columns 0-2, noise 0.25, seed 1)\n"
        )
    );
    assert!(
        fs::read_to_string(&train)
            .unwrap()
            .starts_with("deriva-images 1\nsize 8 8\nclasses plus cross ell tee\n")
    );
    let wide = scratch.path("wide.txt");
    assert_eq!(
        fails(&["make-shapes", "--out", &wide, "--columns", "2-9"], 1),
        "deriva: --columns 2-9: last left column (the shape would leave the image) cannot be 9\n"
    );
    assert!(!Path::new(&wide).exists());
    let report = ok(&["train-images", &train, "--out", &model, "--epochs", "2"]);
    assert!(
        report
            .contains("model: Part IX CNN, 1316 parameters; Adam 0.01, batch 20, 2 epochs, seed 7")
    );
    assert!(report.contains("\nepoch  1: train loss "));
    assert!(
        report.contains("\nepoch  2: train loss "),
        "the last epoch is always reported"
    );
    let output = deriva(&["predict-images", &model, &train]);
    assert!(output.status.success());
    assert_eq!(text(&output.stdout).lines().count(), 12);
    let summary = text(&output.stderr);
    assert!(
        summary.starts_with(&format!("{train}: 12 images, accuracy ")),
        "{summary}"
    );
    assert!(
        summary.contains("confusion (rows = true class [\"plus\", \"cross\", \"ell\", \"tee\"])")
    );
    assert!(ok(&["inspect", &model]).contains("an image model, format version 1"));

    // A file listing the classes in another order is renumbered by name.
    let text_file = fs::read_to_string(&train).unwrap();
    let reordered = scratch.path("reordered.txt");
    fs::write(
        &reordered,
        text_file.replace("classes plus cross ell tee", "classes tee ell cross plus"),
    )
    .unwrap();
    let a = deriva(&["predict-images", &model, &train]);
    let b = deriva(&["predict-images", &model, &reordered]);
    assert_eq!(a.stdout, b.stdout);
    // The summary (after the file name) is the same too: the true labels
    // were renumbered by name, not by position.
    let after_path = |bytes: &[u8]| text(bytes).split_once(": ").unwrap().1.to_string();
    assert_eq!(after_path(&a.stderr), after_path(&b.stderr));

    // Without labels the images are classified, and nothing is scored.
    let unlabelled = scratch.path("unlabelled.txt");
    let stripped: String = text_file
        .lines()
        .map(|line| match line.rsplit_once(',') {
            Some((pixels, _)) => format!("{pixels}\n"),
            None => format!("{line}\n"),
        })
        .collect();
    fs::write(&unlabelled, stripped).unwrap();
    let c = deriva(&["predict-images", &model, &unlabelled]);
    assert!(c.status.success());
    assert_eq!(
        c.stdout, a.stdout,
        "the same predictions with or without labels"
    );
    assert_eq!(
        text(&c.stderr),
        format!("{unlabelled}: 12 images, no labels to compare with\n")
    );
    assert_eq!(
        fails(&["train-images", &unlabelled, "--out", &model], 1),
        format!("deriva: {unlabelled}: the rows have no labels\n")
    );

    let small = scratch.path("small.txt");
    fs::write(
        &small,
        "deriva-images 1\nsize 2 2\nclasses plus\n0,1,0,1,plus\n",
    )
    .unwrap();
    assert_eq!(
        fails(&["predict-images", &model, &small], 1),
        format!("deriva: {small}: images of 2×2, but the model reads 8×8\n")
    );
    let narrow = scratch.path("narrow.txt");
    let row = format!("{}plus\n", "0,".repeat(56));
    fs::write(
        &narrow,
        format!("deriva-images 1\nsize 8 7\nclasses plus\n{row}"),
    )
    .unwrap();
    assert_eq!(
        fails(&["predict-images", &model, &narrow], 1),
        format!("deriva: {narrow}: images of 8×7, but the model reads 8×8\n")
    );
    let other = scratch.path("other.txt");
    fs::write(
        &other,
        text_file
            .replace("classes plus cross", "classes dot cross")
            .replace(",plus\n", ",dot\n"),
    )
    .unwrap();
    let message = fails(&["predict-images", &model, &other], 1);
    assert!(
        message.contains("class \"dot\" is not one of the model's classes"),
        "{message}"
    );
}

#[test]
fn text_models_train_generate_and_reload() {
    let scratch = Scratch::new("text");
    let (corpus, model) = (scratch.path("corpus.txt"), scratch.path("lm.bin"));
    fs::write(&corpus, "the cat sat on the mat. ".repeat(20)).unwrap();
    let report = ok(&["train-text", &corpus, "--out", &model, "--steps", "2"]);
    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(
        lines[0],
        "text: 479 characters, 11 distinct; train 431, validation 48 (the last tenth)"
    );
    assert!(lines[3].starts_with("step 2: batch loss "));
    let greedy = ok(&[
        "generate", &model, "--prompt", "the ", "--length", "5", "--greedy",
    ]);
    assert_eq!(greedy.chars().count(), 4 + 5 + 1);
    let a = ok(&[
        "generate", &model, "--prompt", "the ", "--length", "8", "--seed", "3",
    ]);
    let b = ok(&[
        "generate", &model, "--prompt", "the ", "--length", "8", "--seed", "3",
    ]);
    assert_eq!(a, b, "the same seed gives the same text");
    assert_eq!(
        fails(&["generate", &model, "--prompt", "dog"], 1),
        "deriva: --prompt: character 'd' at position 0 is not in the vocabulary\n"
    );
    assert!(ok(&["inspect", &model]).contains("context: 32 characters"));
    let short = scratch.path("short.txt");
    fs::write(&short, "too short").unwrap();
    assert_eq!(
        fails(&["train-text", &short, "--out", &model], 1),
        format!("deriva: {short}: 9 characters, at least 330 needed\n")
    );
    assert_eq!(
        fails(&["train-images", &model, "--out", &model], 1),
        format!("deriva: {model}: line 1: not valid UTF-8 text\n")
    );
}

#[cfg(unix)]
#[test]
fn endless_files_are_refused_at_the_size_limit() {
    assert_eq!(
        fails(&["inspect", "/dev/zero"], 1),
        "deriva: /dev/zero: larger than the limit of 67108864 bytes\n"
    );
}

#[test]
fn a_reader_that_stops_early_is_not_an_error() {
    let scratch = Scratch::new("pipe");
    let (csv, model) = (scratch.path("rows.csv"), scratch.path("rows.bin"));
    fs::write(&csv, table(20)).unwrap();
    ok(&["train-tabular", &csv, "--out", &model, "--epochs", "1"]);
    // 200,000 predictions are far more than a pipe holds, so the program is
    // still writing when the reading end closes.
    let many: String = (0..200_000).map(|i| format!("{},0.5\n", i % 7)).collect();
    let rows = scratch.path("many.csv");
    fs::write(&rows, many).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_deriva"))
        .args(["predict-tabular", &model, &rows])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(text(&output.stderr), "");
}

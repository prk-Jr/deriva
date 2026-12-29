---
track: implementation
lesson: Part XI · Implementation lesson 4
status: available
prerequisites:
  - text: Command-Line Programs
    link: /course/part-11/theory/02-command-line-programs
  - text: Crates, Workspaces and API Surfaces
    link: /course/part-11/theory/01-crates-workspaces-and-api-surfaces
companions:
  - text: The Umbrella Crate
    link: /course/part-11/implementation/03-the-umbrella-crate
  - text: Shipping All Three Models
    link: /course/part-11/implementation/05-shipping-all-three-models
---

# The Command-Line Program

<LessonMeta />

Build `deriva`, a program that trains, saves and uses all three kinds of model from a terminal: `train-tabular` and `predict-tabular` for tables, `make-shapes`, `train-images` and `predict-images` for images, `train-text` and `generate` for text, and `inspect` for any model file. It parses its arguments with the standard library, writes results to standard output and problems to standard error, and exits with 0, 1 or 2. Its default settings and seeds are those of the earlier lessons, so it reproduces their numbers. Continue in the workspace of [The Umbrella Crate](./03-the-umbrella-crate).

## Learning objective {#l4-objective}

Build a command-line program whose every rule (arguments, exit statuses, output streams, broken pipes) is covered by a test, and whose training commands call the same engine code as the earlier lessons.

## Before you start {#l4-before}

| Theory | Used for |
| --- | --- |
| [What a process receives](../theory/02-command-line-programs#process) | `args_os`, `PathBuf`, `ExitCode`. |
| [Subcommands, positionals and options](../theory/02-command-line-programs#vocabulary) | The grammar in `args.rs`. |
| [Ending the options with `--`](../theory/02-command-line-programs#arguments) | The `--` terminator. |
| [Exit statuses](../theory/02-command-line-programs#exit-status) | `CliError::exit_code`. |
| [Standard output and standard error](../theory/02-command-line-programs#streams) | `out` and `err` writers. |
| [Broken pipes](../theory/02-command-line-programs#broken-pipe) | The `BrokenPipe` arm in `main`. |
| [Determinism](../theory/02-command-line-programs#determinism) | Fixed defaults and seeds. |
| [Testing a command-line program](../theory/02-command-line-programs#testing) | Library tests and process tests. |
| [A hand-written parser, or `clap`](../theory/02-command-line-programs#clap) | Why there is no `clap`. |
| [Packages, crates and targets](../theory/01-crates-workspaces-and-api-surfaces#targets) | A library and a binary in one package. |

Tools: no new third-party crate. Outputs recorded with Rust 1.99.1 on an Apple M3 (macOS); the outputs in this lesson are the same on every platform.

## What you will build {#l4-build}

```text
crates/deriva-cli/
  Cargo.toml          a library and the binary `deriva`
  src/error.rs        CliError and exit codes
  src/args.rs         the parser: words → Command
  src/files.rs        reading and writing files with paths in errors
  src/tabular.rs      train-tabular, predict-tabular
  src/images.rs       make-shapes, train-images, predict-images
  src/text.rs         train-text, generate
  src/lib.rs          run() and inspect (milestone version, then final)
  src/main.rs         arguments in, exit code out
  tests/args.rs       the parser, without a process
  tests/cli.rs        the real program
  tests/report.rs     best-effort reports and the file-size limit
```

**Overview only:**

```rust
pub fn parse(words: &[OsString]) -> Result<Command, CliError>;
pub fn run(words: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), CliError>;
impl CliError { pub fn exit_code(&self) -> u8; }   // 2 for usage errors, 1 otherwise
```

The defaults of the training settings are not new choices. They are the settings of the earlier lessons:

| Command | Model | Settings (defaults) | Same as |
| --- | --- | --- | --- |
| `train-tabular` | `[features, 8, classes]` tanh MLP, Xavier | Adam 0.01, batch 16, 60 epochs, seed 7, split seed 1936, 1 row in 5 held out, Part V packed matmul | [Iris Capstone](/course/part-8/implementation-experiments/iris-capstone) |
| `train-images` | `CnnSpec::part_nine` | Adam 0.01, batch 20, 30 epochs, seed 7 | [MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn), the `cnn` arm |
| `train-text` | 1 block, width 32, 2 heads, MLP 64, context 32 | Adam 0.003, batch 16, 800 steps, seed 1 (windows seed 2), last tenth held out | [A Character Language Model](/course/part-10/implementation/05-character-language-model) |
| `make-shapes` | — | 150 per shape, left columns 0–2, noise 0.25, seed 1 | Part IX's training images |
| `generate` | — | 120 characters, temperature 0.8, seed 1; or `--greedy` | Part X's generation |

## Step 1 — Cargo.toml {#l4-cargo}

The package `deriva-cli` has a library (the default `src/lib.rs`) and a binary declared under `[[bin]]` with the name `deriva`. `doc = false` keeps `cargo doc` from documenting the binary, whose name equals the umbrella library's; the library documentation is what users need. The only dependency is the umbrella.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `[[bin]] name = "deriva"` | The executable's name differs from the package's. | [Packages, crates and targets](../theory/01-crates-workspaces-and-api-surfaces#targets) |
| `deriva = { path = "../deriva" }` | One dependency for the whole engine. | [The dependency graph](../theory/01-crates-workspaces-and-api-surfaces#graph) |

::: code-group

```toml [crates/deriva-cli/Cargo.toml]
[package]
name = "deriva-cli"
description = "The deriva command: train, save and use Deriva models from a terminal."
version.workspace = true
edition.workspace = true
rust-version = "1.87"
license.workspace = true

# The program is named `deriva`. Its library holds everything testable;
# `cargo doc` skips the binary, whose name equals the umbrella library's.
[[bin]]
name = "deriva"
path = "src/main.rs"
doc = false

[dependencies]
deriva = { path = "../deriva" }

[lints]
workspace = true
```

:::

## Step 2 — src/error.rs {#l4-error}

Every way a command can fail, each with what it needs to explain itself: a file error carries its path, a data error its path and the line inside, a model-file error its path. `exit_code` maps usage errors to 2 and everything else to 1 ([Theory 2 §3](../theory/02-command-line-programs#exit-status)). `From<io::Error>` maps to `Output`, so `writeln!(out, …)?` turns a failed write to standard output into an error that `main` can recognize as a broken pipe. File errors are built explicitly with their path, never through `?`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum CliError` wrapping `DataError`, `ArchiveError`, `NnError`, `ModelError`, `io::Error` | Keeps the original error, with its message, as the `source`. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `path.display()` | Prints a path that may not be UTF-8 without failing. | [What a process receives](../theory/02-command-line-programs#process) |
| `impl From<…>` for errors that need no context | `?` works for writes, training errors and Part VII errors. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

::: code-group

```rust [crates/deriva-cli/src/error.rs]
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
```

:::

## Step 3 — src/args.rs {#l4-args}

The parser turns the words after `deriva` into one `Command` value, before anything reads a file ([Theory 2 §2](../theory/02-command-line-programs#usage-errors)).

First, `parse` looks at the first word. `help`, `--help`, `-h`, `--version` and `-V` must stand alone (`deriva help me` is a usage error). Any other first word must be a known subcommand. That check comes before sorting, so `deriva bogus --help` reports the unknown command (status 2) instead of printing help. The rest of the words then go through two stages:

1. **Sorting.** `GRAMMARS` describes every subcommand: its positionals and its options, each marked as taking a value or not. `sort` walks the words. A word starting with `--` must be one of the subcommand's options; it may not appear twice, and if it takes a value the next word is its value. `--` alone ends the options. `--help` or `-h` means "print the help", but only where an option could stand: before `--`, and not as another option's value. So `deriva inspect -- --help` inspects a file named `--help`, and `deriva generate m --prompt --help` continues the text "--help". Every other word is a positional, and their number must match.

2. **Converting.** `parse` turns the sorted words into settings: numbers through `FromStr`, counts that must be at least 1, ranges such as `--columns 3-5`, limits such as `--length` up to 10,000, a `--prompt` that is not empty, and the rule that `--greedy` takes no `--seed` or `--temperature`.

The settings structs and their `Default` implementations hold the defaults from the table above, so the parser fills in only what the user changed, with struct update syntax (`..tabular`).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `OsString`, `to_str`, `into_string` | Arguments may not be UTF-8; file names stay `OsString`, numbers must be text. | [What a process receives](../theory/02-command-line-programs#process) |
| `const GRAMMARS: [Grammar; 8]` with `&'static` slices | The whole grammar as data, checked at compile time. | [Subcommands, positionals and options](../theory/02-command-line-programs#vocabulary) |
| `fn number<T: FromStr>` | One function parses `usize`, `u64` and `f64` options. | [Generic](/glossary/g-m#generic) |
| `let … else` | Early returns for "no such option" and "no command". | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `iter.next()` inside `while let Some(word) = words.next()` | An option takes the *next* word as its value. | [Iterator](/glossary/g-m#iterator) |
| `impl Default` and `..settings` | Defaults in one place. | [Struct update syntax](/glossary/s-z#struct-update-syntax) |

**Alternatives not chosen.**

- *`clap`.* See [Theory 2 §8](../theory/02-command-line-programs#clap): it would generate help, suggestions and completions, at the cost of new dependencies and compile time, for a grammar this size.
- *`--name=value` spelling.* Easy to add (split at `=`), but a second spelling for every option means more rules to test. The usage error names the option, so `--out=m.bin` gives `train-tabular has no option --out=m.bin`.
- *Parsing inside each command.* Usage errors would then appear after files were read, or halfway through training.

::: code-group

```rust [crates/deriva-cli/src/args.rs]
//! Turns the words after `deriva` into a [`Command`], using only the
//! standard library.
//!
//! The grammar is small: a subcommand, its positional arguments, and
//! options written `--name value` (or `--name` alone for a switch). `--`
//! ends the options, so a file whose name starts with `-` can still be
//! given. `--help` (or `-h`) counts wherever an option could stand, after a
//! known subcommand. Anything else is a usage error that names the problem.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::CliError;

/// Training settings for rows of numbers. The defaults are those of the
/// Part VIII Iris capstone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TabularSettings {
    /// Units in the hidden layer.
    pub hidden: usize,
    /// Passes over the training rows.
    pub epochs: usize,
    /// Rows per update.
    pub batch: usize,
    /// Adam's learning rate.
    pub learning_rate: f64,
    /// Seed of the weights and of the batch order.
    pub seed: u64,
    /// Seed of the train/validation split.
    pub split_seed: u64,
}

impl Default for TabularSettings {
    fn default() -> Self {
        Self {
            hidden: 8,
            epochs: 60,
            batch: 16,
            learning_rate: 0.01,
            seed: 7,
            split_seed: 1936,
        }
    }
}

/// Training settings for images. The defaults are those of the Part IX
/// comparison of an MLP and CNNs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageSettings {
    /// Passes over the images.
    pub epochs: usize,
    /// Images per update.
    pub batch: usize,
    /// Adam's learning rate.
    pub learning_rate: f64,
    /// Seed of the weights and of the batch order.
    pub seed: u64,
}

impl Default for ImageSettings {
    fn default() -> Self {
        Self {
            epochs: 30,
            batch: 20,
            learning_rate: 0.01,
            seed: 7,
        }
    }
}

/// Training settings for a character language model. The defaults are
/// those of the Part X character model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextSettings {
    /// Optimizer steps.
    pub steps: usize,
    /// Windows per step.
    pub batch: usize,
    /// Tokens per window, and the model's context.
    pub context: usize,
    /// Width of every position's vector.
    pub dim: usize,
    /// Attention heads.
    pub heads: usize,
    /// Units in each block's MLP.
    pub hidden: usize,
    /// Adam's learning rate.
    pub learning_rate: f64,
    /// Seed of the weights; the windows use `seed + 1`.
    pub seed: u64,
}

impl Default for TextSettings {
    fn default() -> Self {
        Self {
            steps: 800,
            batch: 16,
            context: 32,
            dim: 32,
            heads: 2,
            hidden: 64,
            learning_rate: 0.003,
            seed: 1,
        }
    }
}

/// How `generate` picks each character.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Always the most likely character.
    Greedy,
    /// A seeded random draw at a temperature.
    Sample {
        /// Above 1 flattens the distribution, below 1 sharpens it.
        temperature: f64,
        /// Seed of the draws.
        seed: u64,
    },
}

/// One thing the program can do.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Print the usage text.
    Help,
    /// Print the version.
    Version,
    /// Describe a model file.
    Inspect {
        /// The model file.
        model: PathBuf,
    },
    /// Train an MLP on a table of numbers and labels.
    TrainTabular {
        /// The comma-separated file.
        data: PathBuf,
        /// Where to save the model.
        out: PathBuf,
        /// Whether the file's first line holds column names.
        header: bool,
        /// How to train.
        settings: TabularSettings,
    },
    /// Classify the rows of a table.
    PredictTabular {
        /// The model file.
        model: PathBuf,
        /// The comma-separated file.
        data: PathBuf,
        /// Whether the file's first line holds column names.
        header: bool,
    },
    /// Write a file of synthetic shape images.
    MakeShapes {
        /// Where to write it.
        out: PathBuf,
        /// Images of each shape.
        per_class: usize,
        /// Seed of positions and noise.
        seed: u64,
        /// The first and last left column a shape may start at.
        columns: (usize, usize),
    },
    /// Train a CNN on an image file.
    TrainImages {
        /// The image file.
        data: PathBuf,
        /// Where to save the model.
        out: PathBuf,
        /// How to train.
        settings: ImageSettings,
    },
    /// Classify the images of an image file.
    PredictImages {
        /// The model file.
        model: PathBuf,
        /// The image file.
        data: PathBuf,
    },
    /// Train a character language model on a text.
    TrainText {
        /// The text file.
        corpus: PathBuf,
        /// Where to save the model.
        out: PathBuf,
        /// How to train.
        settings: TextSettings,
    },
    /// Continue a prompt with a language model.
    Generate {
        /// The model file.
        model: PathBuf,
        /// The text to continue.
        prompt: String,
        /// Characters to add.
        length: usize,
        /// How to pick them.
        sampling: Sampling,
    },
}

/// The most characters `generate` adds in one run.
pub const MAX_LENGTH: usize = 10_000;

/// The most images of each shape `make-shapes` draws.
pub const MAX_PER_CLASS: usize = 10_000;

/// What a subcommand accepts: its positional arguments, then its options.
/// An option with `true` takes a value; `false` is a switch.
struct Grammar {
    name: &'static str,
    positionals: &'static [&'static str],
    options: &'static [(&'static str, bool)],
}

/// Every subcommand except `help`, in the order the usage text lists them.
const GRAMMARS: [Grammar; 8] = [
    Grammar {
        name: "train-tabular",
        positionals: &["DATA"],
        options: &[
            ("out", true),
            ("header", false),
            ("epochs", true),
            ("seed", true),
            ("split-seed", true),
        ],
    },
    Grammar {
        name: "predict-tabular",
        positionals: &["MODEL", "DATA"],
        options: &[("header", false)],
    },
    Grammar {
        name: "make-shapes",
        positionals: &[],
        options: &[
            ("out", true),
            ("per-class", true),
            ("seed", true),
            ("columns", true),
        ],
    },
    Grammar {
        name: "train-images",
        positionals: &["DATA"],
        options: &[("out", true), ("epochs", true), ("seed", true)],
    },
    Grammar {
        name: "predict-images",
        positionals: &["MODEL", "DATA"],
        options: &[],
    },
    Grammar {
        name: "train-text",
        positionals: &["CORPUS"],
        options: &[("out", true), ("steps", true), ("seed", true)],
    },
    Grammar {
        name: "generate",
        positionals: &["MODEL"],
        options: &[
            ("prompt", true),
            ("length", true),
            ("seed", true),
            ("temperature", true),
            ("greedy", false),
        ],
    },
    Grammar {
        name: "inspect",
        positionals: &["MODEL"],
        options: &[],
    },
];

/// The arguments of one subcommand, sorted into positionals and options.
struct Matches {
    command: &'static str,
    positionals: Vec<OsString>,
    options: Vec<(&'static str, Option<OsString>)>,
}

impl Matches {
    fn path(&self, index: usize) -> PathBuf {
        PathBuf::from(&self.positionals[index])
    }

    fn has(&self, name: &str) -> bool {
        self.options.iter().any(|(option, _)| *option == name)
    }

    /// The value of an option, as text.
    fn text(&self, name: &str) -> Result<Option<String>, CliError> {
        let Some((_, value)) = self.options.iter().find(|(option, _)| *option == name) else {
            return Ok(None);
        };
        let value = value.clone().expect("options in the grammar with a value");
        value
            .into_string()
            .map(Some)
            .map_err(|_| usage(format!("--{name}: the value is not valid UTF-8")))
    }

    fn required_path(&self, name: &str) -> Result<PathBuf, CliError> {
        let found = self.options.iter().find(|(option, _)| *option == name);
        match found {
            Some((_, Some(value))) => Ok(PathBuf::from(value)),
            _ => Err(usage(format!("{} needs --{name}", self.command))),
        }
    }

    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, CliError> {
        match self.text(name)? {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| usage(format!("--{name}: {text:?} is not a valid number"))),
        }
    }

    /// A whole number of at least 1.
    fn count(&self, name: &str, default: usize) -> Result<usize, CliError> {
        match self.number(name, default)? {
            0 => Err(usage(format!("--{name} must be at least 1"))),
            value => Ok(value),
        }
    }
}

fn usage(message: String) -> CliError {
    CliError::Usage(message)
}

/// Sorts the words after the subcommand against its grammar. `None` means
/// that `--help` or `-h` appeared where an option could: before `--` and
/// not as another option's value.
fn sort(grammar: &Grammar, words: &[OsString]) -> Result<Option<Matches>, CliError> {
    let command = grammar.name;
    let mut matches = Matches {
        command,
        positionals: Vec::new(),
        options: Vec::new(),
    };
    let mut words = words.iter();
    let mut options_ended = false;
    while let Some(word) = words.next() {
        let text = word.to_str().unwrap_or("");
        if !options_ended && (text == "--help" || text == "-h") {
            return Ok(None);
        }
        if options_ended || !text.starts_with("--") {
            matches.positionals.push(word.clone());
            continue;
        }
        if text == "--" {
            options_ended = true;
            continue;
        }
        let name = &text[2..];
        let Some(&(name, takes_value)) = grammar.options.iter().find(|(n, _)| *n == name) else {
            return Err(usage(format!("{command} has no option --{name}")));
        };
        if matches.has(name) {
            return Err(usage(format!("--{name} is given twice")));
        }
        let value = if takes_value {
            let value = words
                .next()
                .ok_or_else(|| usage(format!("--{name} needs a value")))?;
            Some(value.clone())
        } else {
            None
        };
        matches.options.push((name, value));
    }
    let expected = grammar.positionals.len();
    let found = matches.positionals.len();
    if found != expected {
        let takes = match expected {
            0 => "no arguments".to_string(),
            1 => format!("1 argument ({})", grammar.positionals[0]),
            n => format!("{n} arguments ({})", grammar.positionals.join(" ")),
        };
        return Err(usage(format!("{command} takes {takes}, found {found}")));
    }
    Ok(Some(matches))
}

/// Parses the words after the program name.
///
/// # Errors
///
/// [`CliError::Usage`] for a missing or unknown subcommand, an unknown or
/// repeated option, a missing value, a wrong number of arguments, or a
/// value that does not parse.
pub fn parse(words: &[OsString]) -> Result<Command, CliError> {
    let Some((first, rest)) = words.split_first() else {
        return Err(usage("no command given".to_string()));
    };
    let first = first.to_str().unwrap_or("");
    let alone = |command| match rest.is_empty() {
        true => Ok(command),
        false => Err(usage(format!("{first} takes no arguments"))),
    };
    match first {
        "help" | "--help" | "-h" => return alone(Command::Help),
        "--version" | "-V" => return alone(Command::Version),
        _ => {}
    }
    let Some(grammar) = GRAMMARS.iter().find(|g| g.name == first) else {
        return Err(usage(format!("unknown command {first:?}")));
    };
    let Some(m) = sort(grammar, rest)? else {
        return Ok(Command::Help);
    };
    let (tabular, images, text) = (
        TabularSettings::default(),
        ImageSettings::default(),
        TextSettings::default(),
    );
    Ok(match grammar.name {
        "inspect" => Command::Inspect { model: m.path(0) },
        "train-tabular" => Command::TrainTabular {
            data: m.path(0),
            out: m.required_path("out")?,
            header: m.has("header"),
            settings: TabularSettings {
                epochs: m.count("epochs", tabular.epochs)?,
                seed: m.number("seed", tabular.seed)?,
                split_seed: m.number("split-seed", tabular.split_seed)?,
                ..tabular
            },
        },
        "predict-tabular" => Command::PredictTabular {
            model: m.path(0),
            data: m.path(1),
            header: m.has("header"),
        },
        "make-shapes" => Command::MakeShapes {
            out: m.required_path("out")?,
            per_class: at_most("per-class", m.count("per-class", 150)?, MAX_PER_CLASS)?,
            seed: m.number("seed", 1)?,
            columns: columns(m.text("columns")?)?,
        },
        "train-images" => Command::TrainImages {
            data: m.path(0),
            out: m.required_path("out")?,
            settings: ImageSettings {
                epochs: m.count("epochs", images.epochs)?,
                seed: m.number("seed", images.seed)?,
                ..images
            },
        },
        "predict-images" => Command::PredictImages {
            model: m.path(0),
            data: m.path(1),
        },
        "train-text" => Command::TrainText {
            corpus: m.path(0),
            out: m.required_path("out")?,
            settings: TextSettings {
                steps: m.count("steps", text.steps)?,
                seed: m.number("seed", text.seed)?,
                ..text
            },
        },
        _ => generate(&m)?,
    })
}

fn generate(m: &Matches) -> Result<Command, CliError> {
    let prompt = m
        .text("prompt")?
        .ok_or_else(|| usage("generate needs --prompt".to_string()))?;
    if prompt.is_empty() {
        return Err(usage("--prompt must not be empty".to_string()));
    }
    let length = at_most("length", m.count("length", 120)?, MAX_LENGTH)?;
    let greedy = m.has("greedy");
    if greedy && (m.has("seed") || m.has("temperature")) {
        return Err(usage(
            "--greedy takes no --seed or --temperature".to_string(),
        ));
    }
    let temperature: f64 = m.number("temperature", 0.8)?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(usage("--temperature must be a positive number".to_string()));
    }
    let sampling = if greedy {
        Sampling::Greedy
    } else {
        Sampling::Sample {
            temperature,
            seed: m.number("seed", 1)?,
        }
    };
    Ok(Command::Generate {
        model: m.path(0),
        prompt,
        length,
        sampling,
    })
}

fn at_most(name: &str, value: usize, limit: usize) -> Result<usize, CliError> {
    if value > limit {
        return Err(usage(format!("--{name} must be at most {limit}")));
    }
    Ok(value)
}

/// `A-B` with `A ≤ B`, or the default `0-2`.
fn columns(text: Option<String>) -> Result<(usize, usize), CliError> {
    let Some(text) = text else {
        return Ok((0, 2));
    };
    let bad = || {
        usage(format!(
            "--columns: {text:?} is not FIRST-LAST, such as 0-2"
        ))
    };
    let (first, last) = text.split_once('-').ok_or_else(bad)?;
    let (first, last): (usize, usize) = (
        first.parse().map_err(|_| bad())?,
        last.parse().map_err(|_| bad())?,
    );
    if first > last {
        return Err(usage(format!(
            "--columns: in {text:?}, FIRST must not exceed LAST"
        )));
    }
    Ok((first, last))
}
```

:::

## Step 4 — src/files.rs {#l4-files}

Small helpers that attach the path to every file error, so messages read `iris.csv: line 2, field 4: …` or `m.bin: the file ends too early`. `read_text` reports invalid UTF-8 with its line, like `Corpus`. `load` takes a model kind's `from_bytes` as a function pointer, so the same three lines load any model. Every read goes through `read_at_most` with a limit of 64 MiB, twice the largest model file the format allows ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted)). It reads one byte more than the limit through `Read::take`, so `deriva inspect /dev/zero`, a file that never ends, is refused after 64 MiB instead of filling the memory. `check_out` runs first in every training command. Training can take minutes, and only then is the model written, so a `--out` path whose folder does not exist, or that names a folder, would otherwise fail after all that work. The check opens nothing and creates nothing: a command that fails later must still leave no model behind. It cannot promise that the write will succeed (the folder may be read-only, or be removed during training), but it catches the common mistakes.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `fs::File::open`, `Read::take`, `read_to_end`; `fs::write` | Whole files, read with a size limit that holds even for files whose length the system cannot report. | [Loading untrusted bytes](../theory/03-file-formats-and-versioning#untrusted) |
| `impl Fn(DataError) -> CliError + '_` | A closure that remembers the path, for `map_err`. | [Closures](/glossary/a-c#closure) |
| `fn(&[u8]) -> Result<T, ArchiveError>` | `TabularModel::from_bytes` and friends passed as values. | [Function pointers](/course/theory/08-rust-building-blocks#rust-function-pointers) |

::: code-group

```rust [crates/deriva-cli/src/files.rs]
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
```

:::

## Step 5 — src/tabular.rs {#l4-tabular}

`train` repeats the Iris capstone's steps for any table: split with the split seed, fit the `Scaler` on the training rows only, build the Part VII `Model` with the model seed, and train with `fit_with_backend` and the Part V packed product. It then reports the same lines the capstone prints, and wraps classes, scaler and network in a `TabularModel`. `train_command` reads the file, trains, and saves.

`predict_command` reads the model first, so it knows how many features to expect (`Columns::Features`). If the file has labels, it checks them against the model's classes *before* printing anything, so a bad file prints no half-finished predictions. It then writes one class name per row to `out`, and the accuracy, when there are labels, to `err` ([Theory 2 §4](../theory/02-command-line-programs#streams)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Dataset::split` with `Random::new(split_seed)` | The capstone's seeded split. | [Splitting](../theory/04-loading-and-validating-data#split) |
| `fit_with_backend(CpuBackend::PartV(Method::Packed), …)` (Part VII) | The capstone's training call, so its numbers are reproduced. | [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine) |
| `&mut dyn Write` parameters | The report goes wherever the caller says: the terminal, or a buffer in a test. | [Standard output and standard error](../theory/02-command-line-programs#streams) |

::: code-group

```rust [crates/deriva-cli/src/tabular.rs]
//! `train-tabular` and `predict-tabular`: an MLP on rows of numbers.

use std::io::Write;
use std::path::Path;

use deriva::cpu::matmul::Method;
use deriva::engine::model::{HiddenActivation, Model};
use deriva::engine::{CpuBackend, training::fit_with_backend};
use deriva::nn::FitSettings;
use deriva::nn::metrics::predictions;
use deriva::prelude::*;

use crate::count_correct;
use crate::files::{archive, check_out, data, load, read_text, write};
use crate::{CliError, TabularSettings};

/// Trains on `data` and reports each step on `out`. One row in five, at
/// least one, is held out for validation; the scaler sees only the rest.
///
/// # Errors
///
/// [`CliError::Unusable`] for fewer than 5 rows, and errors of training.
pub fn train(
    data: &Dataset,
    classes: Vec<String>,
    settings: &TabularSettings,
    out: &mut dyn Write,
) -> Result<TabularModel, CliError> {
    let (rows, validation) = (data.examples(), data.examples() / 5);
    if validation == 0 {
        return Err(CliError::Unusable(format!(
            "{rows} rows; training needs at least 5, because one row in five is held out for validation"
        )));
    }
    let mut parts = data.split(
        &[rows - validation, validation],
        &mut Random::new(settings.split_seed),
    )?;
    let (validation, train) = (
        parts.pop().expect("two parts"),
        parts.pop().expect("two parts"),
    );
    writeln!(
        out,
        "split (seed {}): train {}, validation {}",
        settings.split_seed,
        train.examples(),
        validation.examples()
    )?;
    let scaler = Scaler::fit(&train)?;
    let (train, validation) = (scaler.apply(&train)?, scaler.apply(&validation)?);

    let mut random = Random::new(settings.seed);
    let widths = [data.width(), settings.hidden, classes.len()];
    let mlp = Model::new(&widths, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(mlp.parameters(), adam_settings)?;
    writeln!(
        out,
        "model: {widths:?} tanh, Adam {}, batch {}, {} epochs, seed {}",
        settings.learning_rate, settings.batch, settings.epochs, settings.seed
    )?;
    let fit = FitSettings {
        epochs: settings.epochs,
        batch_size: settings.batch,
        patience: None,
    };
    let backend = CpuBackend::PartV(Method::Packed);
    let history = fit_with_backend(
        backend,
        &mlp,
        &mut adam,
        &train,
        &validation,
        fit,
        &mut random,
    )?;
    for record in &history {
        if record.epoch == 1 || record.epoch % 15 == 0 || record.epoch == settings.epochs {
            writeln!(
                out,
                "epoch {:>2}: train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
                record.epoch, record.train_loss, record.validation.loss, record.validation.accuracy
            )?;
        }
    }
    let result = evaluate(&mlp, &validation)?;
    let logits = mlp.forward(&Var::constant(validation.features().clone()))?;
    let predicted = predictions(&logits.value())?;
    let correct = count_correct(&predicted, validation.labels());
    writeln!(
        out,
        "validation: loss {:.4}, accuracy {:.3} ({correct}/{})",
        result.loss,
        result.accuracy,
        validation.examples()
    )?;
    TabularModel::new(classes, scaler, mlp).map_err(CliError::Model)
}

/// `deriva train-tabular DATA --out MODEL`.
pub fn train_command(
    data_path: &Path,
    model_path: &Path,
    header: bool,
    settings: &TabularSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let table =
        parse_table(&read_text(data_path)?, header, Columns::Labeled).map_err(data(data_path))?;
    let classes = table.classes();
    let dataset = table.to_dataset(&classes).map_err(data(data_path))?;
    writeln!(
        out,
        "data: {} rows, {} features, classes {classes:?}",
        dataset.examples(),
        dataset.width()
    )?;
    let model = train(&dataset, classes, settings, out)?;
    let bytes = model.to_bytes().map_err(archive(model_path))?;
    write(model_path, &bytes)?;
    writeln!(
        out,
        "saved {} ({} bytes)",
        model_path.display(),
        bytes.len()
    )?;
    Ok(())
}

/// `deriva predict-tabular MODEL DATA`: one class name per row on `out`;
/// with labels, the accuracy on `err`.
pub fn predict_command(
    model_path: &Path,
    data_path: &Path,
    header: bool,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, TabularModel::from_bytes)?;
    let columns = Columns::Features(model.scaler().width());
    let table = parse_table(&read_text(data_path)?, header, columns).map_err(data(data_path))?;
    // Labels are checked first, so a bad file prints no predictions.
    let truth = match table.labels() {
        Some(_) => Some(table.to_dataset(model.classes()).map_err(data(data_path))?),
        None => None,
    };
    let predicted = model.predict(&table.features())?;
    for &label in &predicted {
        writeln!(out, "{}", model.classes()[label])?;
    }
    let rows = table.rows();
    let Some(truth) = truth else {
        writeln!(
            err,
            "{}: {rows} rows, no labels to compare with",
            data_path.display()
        )?;
        return Ok(());
    };
    let correct = count_correct(&predicted, truth.labels());
    writeln!(
        err,
        "{}: {rows} rows, accuracy {:.3} ({correct}/{rows})",
        data_path.display(),
        correct as f64 / rows as f64
    )?;
    Ok(())
}
```

:::

## Step 6 — src/lib.rs, milestone 1 {#l4-milestone-lib}

Save this as `crates/deriva-cli/src/lib.rs`. It runs help, version, `inspect` and the two tabular commands; the others answer that they are not available yet. `inspect` reads the header with `kind_of` and then loads the file as that kind. `HELP` is the text `--help` prints. `Report` wraps standard output for the training commands: their report is written best effort, so if nobody reads it any more (`deriva train-text … | head -n 1`), the rest of the report is dropped, training continues and the model is still saved ([Theory 2 §5](../theory/02-command-line-programs#broken-pipe)). Step 11 replaces this file.

::: code-group

```rust [crates/deriva-cli/src/lib.rs (milestone 1)]
//! The `deriva` command-line program, as a library so that it can be
//! tested without starting a process. `src/main.rs` only collects the
//! arguments, calls [`run`] and turns the result into an exit code.
//!
//! This first version runs the tabular commands and `inspect`; the image
//! and text commands are added later in the lesson.

pub mod args;
pub mod error;
pub mod files;
pub mod tabular;

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::Path;

use deriva::prelude::*;

pub use args::{Command, ImageSettings, Sampling, TabularSettings, TextSettings, parse};
pub use error::CliError;

/// The text `deriva --help` prints.
pub const HELP: &str = "\
deriva: train, save and use Deriva models

Usage: deriva <COMMAND> [ARGUMENTS] [OPTIONS]

Commands:
  train-tabular DATA --out MODEL     train an MLP on a CSV file (numbers, then a label)
      [--header] [--epochs N] [--seed S] [--split-seed S]
  predict-tabular MODEL DATA         print the class of every row
      [--header]
  make-shapes --out FILE             write synthetic 8×8 shape images
      [--per-class N] [--seed S] [--columns FIRST-LAST]
  train-images DATA --out MODEL      train a CNN on an image file
      [--epochs N] [--seed S]
  predict-images MODEL DATA          print the class of every image
  train-text CORPUS --out MODEL      train a character transformer on a text
      [--steps N] [--seed S]
  generate MODEL --prompt TEXT       continue a prompt
      [--length N] [--seed S] [--temperature T | --greedy]
  inspect MODEL                      describe a model file
  help                               print this text

Results go to standard output, problems to standard error.
Exit status: 0 on success, 1 if a command fails, 2 for a usage error.
";

/// The report of a command whose result is a file, written while the work
/// goes on, best effort. If a write fails (for example because the reader
/// of a pipe has gone away), the rest of the report is dropped and the work
/// continues, so the model is still saved. Commands whose standard output
/// *is* the result (predictions, generated text) stop instead.
pub struct Report<'a> {
    out: &'a mut dyn Write,
    open: bool,
}

impl<'a> Report<'a> {
    /// A report written to `out`.
    pub fn new(out: &'a mut dyn Write) -> Self {
        Self { out, open: true }
    }

    /// Whether every write so far has succeeded.
    pub fn is_open(&self) -> bool {
        self.open
    }
}

impl Write for Report<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.open && self.out.write_all(buf).is_err() {
            self.open = false;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.open && self.out.flush().is_err() {
            self.open = false;
        }
        Ok(())
    }
}

/// The number of predictions equal to their labels.
pub fn count_correct(predicted: &[usize], labels: &[usize]) -> usize {
    predicted.iter().zip(labels).filter(|(p, l)| p == l).count()
}

/// Parses the words after the program name and runs the command. Results
/// go to `out`; summaries meant for people, not for other programs, go to
/// `err`.
///
/// # Errors
///
/// Any [`CliError`]; its [`CliError::exit_code`] says how the process
/// should end.
pub fn run(words: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), CliError> {
    match parse(words)? {
        Command::Help => out.write_all(HELP.as_bytes())?,
        Command::Version => writeln!(out, "deriva {}", env!("CARGO_PKG_VERSION"))?,
        Command::Inspect { model } => inspect(&model, out)?,
        Command::TrainTabular {
            data,
            out: path,
            header,
            settings,
        } => tabular::train_command(&data, &path, header, &settings, &mut Report::new(out))?,
        Command::PredictTabular {
            model,
            data,
            header,
        } => tabular::predict_command(&model, &data, header, out, err)?,
        other => {
            return Err(CliError::Usage(format!(
                "{other:?} is not available yet in this version"
            )));
        }
    }
    Ok(())
}

/// `deriva inspect MODEL`: what a model file holds.
fn inspect(path: &Path, out: &mut dyn Write) -> Result<(), CliError> {
    let bytes = files::read(path)?;
    let kind = kind_of(&bytes).map_err(files::archive(path))?;
    writeln!(
        out,
        "{}: {}, format version {}, {} bytes",
        path.display(),
        kind.described(),
        deriva::io::archive::VERSION,
        bytes.len()
    )?;
    match kind {
        Kind::Tabular => {
            let model = TabularModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            writeln!(out, "features: {} (standardized)", model.scaler().width())?;
            let network = model.model();
            let count = network.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", network.describe())?;
        }
        Kind::Image => {
            let model = ImageModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            let spec = model.spec();
            writeln!(out, "images: {}×{}", spec.height, spec.width)?;
            let count = model.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", model.describe())?;
        }
        Kind::Text => {
            let model = TextModel::from_bytes(&bytes).map_err(files::archive(path))?;
            let c = model.model().config();
            let count: usize = model
                .model()
                .parameters()
                .iter()
                .map(|p| p.value().len())
                .sum();
            writeln!(out, "vocabulary: {} characters", model.vocabulary().len())?;
            writeln!(out, "context: {} characters", model.context())?;
            writeln!(
                out,
                "network: {} block(s), width {}, {} heads, MLP {} ({count} parameters)",
                c.layers, c.dim, c.heads, c.hidden
            )?;
        }
    }
    Ok(())
}
```

:::

## Step 7 — src/main.rs {#l4-main}

The binary does four things. It collects the arguments with `args_os`, skipping the program's own name. It calls `run` with locked standard output and standard error. It flushes standard output, so results appear before any error message. Finally it turns the result into an `ExitCode`. A failed write of kind `BrokenPipe` counts as success ([Theory 2 §5](../theory/02-command-line-programs#broken-pipe)). That error can only come from commands whose standard output *is* the result (predictions, generated text, help, `inspect`): the training commands write through `Report`, which never fails, so "status 0" from a training command always means the model was saved. Any other error is printed as `deriva: <message>`, plus a pointer to `--help` for usage errors.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `env::args_os().skip(1)` | The arguments, as `OsString`, without the program name. | [What a process receives](../theory/02-command-line-programs#process) |
| `io::stdout().lock()` | One lock for the whole run instead of one per write. | [Standard output and standard error](../theory/02-command-line-programs#streams) |
| `fn main() -> ExitCode`, `ExitCode::from(u8)` | Returns the status normally, so destructors run. | [Exit statuses](../theory/02-command-line-programs#exit-status) |
| `ErrorKind::BrokenPipe` | Recognizes a reader that stopped. | [Broken pipes](../theory/02-command-line-programs#broken-pipe) |
| `let _ = writeln!(err, …)` | If even standard error is closed, there is nowhere to report it. | [Broken pipes](../theory/02-command-line-programs#broken-pipe) |

**Alternative not chosen.** *`fn main() -> Result<(), CliError>`.* Rust would print the error with `Debug` formatting (`Error: Usage("…")`) and always exit with 1, so usage errors could not return 2.

::: code-group

```rust [crates/deriva-cli/src/main.rs]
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
```

:::

## Step 8 — tests/args.rs {#l4-args-tests}

The parser's tests need no process. They cover help and version everywhere, the defaults (checked against the earlier lessons' settings), options in any order, every command with and without options, a prompt that starts with `--`, where `--help` counts and where it does not, and 26 usage errors with their exact messages, among them an empty prompt.

::: code-group

```rust [crates/deriva-cli/tests/args.rs]
//! The argument parser, without starting a process.

use std::ffi::OsString;
use std::path::PathBuf;

use deriva_cli::{
    CliError, Command, ImageSettings, Sampling, TabularSettings, TextSettings, parse,
};

fn words(line: &str) -> Vec<OsString> {
    line.split_whitespace().map(OsString::from).collect()
}

fn usage(line: &str) -> String {
    match parse(&words(line)) {
        Err(CliError::Usage(message)) => message,
        other => panic!("{line:?} gave {other:?}"),
    }
}

#[test]
fn help_and_version_are_recognised_everywhere() {
    for line in [
        "help",
        "--help",
        "-h",
        "train-tabular --help",
        "generate x -h",
    ] {
        assert_eq!(parse(&words(line)).unwrap(), Command::Help, "{line}");
    }
    for line in ["--version", "-V"] {
        assert_eq!(parse(&words(line)).unwrap(), Command::Version);
    }
}

#[test]
fn help_is_an_option_only_where_an_option_can_stand() {
    // After `--`, and as an option's value, it is an ordinary word.
    let inspect = parse(&words("inspect -- --help")).unwrap();
    assert_eq!(
        inspect,
        Command::Inspect {
            model: "--help".into()
        }
    );
    let Command::Generate { prompt, .. } = parse(&words("generate m --prompt --help")).unwrap()
    else {
        panic!("not generate");
    };
    assert_eq!(prompt, "--help");
    // An unknown command stays an error, help or not.
    assert_eq!(usage("bogus --help"), "unknown command \"bogus\"");
    assert_eq!(usage("--version extra"), "--version takes no arguments");
    assert_eq!(usage("help me"), "help takes no arguments");
    assert_eq!(usage("-h me"), "-h takes no arguments");
}

#[test]
fn defaults_reproduce_the_earlier_parts() {
    let command = parse(&words("train-tabular iris.csv --out m.bin")).unwrap();
    let expected = Command::TrainTabular {
        data: PathBuf::from("iris.csv"),
        out: PathBuf::from("m.bin"),
        header: false,
        settings: TabularSettings::default(),
    };
    assert_eq!(command, expected);
    let settings = TabularSettings::default();
    assert_eq!(
        (settings.epochs, settings.seed, settings.split_seed),
        (60, 7, 1936)
    );
    let images = ImageSettings::default();
    assert_eq!((images.epochs, images.batch, images.seed), (30, 20, 7));
    let text = TextSettings::default();
    assert_eq!((text.steps, text.context, text.seed), (800, 32, 1));
}

#[test]
fn options_may_come_in_any_order() {
    let command = parse(&words(
        "train-tabular --seed 3 --header data.csv --epochs 5 --split-seed 9 --out m.bin",
    ))
    .unwrap();
    let Command::TrainTabular {
        data,
        header,
        settings,
        ..
    } = command
    else {
        panic!("{command:?}");
    };
    assert_eq!(data, PathBuf::from("data.csv"));
    assert!(header);
    assert_eq!(
        (settings.epochs, settings.seed, settings.split_seed),
        (5, 3, 9)
    );
    assert_eq!(settings.hidden, 8);
}

#[test]
fn every_command_parses() {
    let cases = [
        (
            "predict-tabular m.bin d.csv --header",
            Command::PredictTabular {
                model: "m.bin".into(),
                data: "d.csv".into(),
                header: true,
            },
        ),
        (
            "make-shapes --out s.txt --per-class 5 --seed 2 --columns 3-5",
            Command::MakeShapes {
                out: "s.txt".into(),
                per_class: 5,
                seed: 2,
                columns: (3, 5),
            },
        ),
        (
            "make-shapes --out s.txt",
            Command::MakeShapes {
                out: "s.txt".into(),
                per_class: 150,
                seed: 1,
                columns: (0, 2),
            },
        ),
        (
            "train-images s.txt --out c.bin --epochs 2 --seed 4",
            Command::TrainImages {
                data: "s.txt".into(),
                out: "c.bin".into(),
                settings: ImageSettings {
                    epochs: 2,
                    seed: 4,
                    ..ImageSettings::default()
                },
            },
        ),
        (
            "predict-images c.bin s.txt",
            Command::PredictImages {
                model: "c.bin".into(),
                data: "s.txt".into(),
            },
        ),
        (
            "train-text t.txt --out l.bin --steps 3 --seed 5",
            Command::TrainText {
                corpus: "t.txt".into(),
                out: "l.bin".into(),
                settings: TextSettings {
                    steps: 3,
                    seed: 5,
                    ..TextSettings::default()
                },
            },
        ),
        (
            "generate l.bin --prompt He --length 9 --seed 4 --temperature 0.5",
            Command::Generate {
                model: "l.bin".into(),
                prompt: "He".into(),
                length: 9,
                sampling: Sampling::Sample {
                    temperature: 0.5,
                    seed: 4,
                },
            },
        ),
        (
            "generate l.bin --greedy --prompt He",
            Command::Generate {
                model: "l.bin".into(),
                prompt: "He".into(),
                length: 120,
                sampling: Sampling::Greedy,
            },
        ),
        (
            "inspect -- --odd-name",
            Command::Inspect {
                model: "--odd-name".into(),
            },
        ),
    ];
    for (line, expected) in cases {
        assert_eq!(parse(&words(line)).unwrap(), expected, "{line}");
    }
}

#[test]
fn a_prompt_may_contain_spaces_and_dashes() {
    let mut line = words("generate l.bin --prompt");
    line.push(OsString::from("--He has "));
    let Command::Generate { prompt, .. } = parse(&line).unwrap() else {
        panic!("not generate");
    };
    assert_eq!(prompt, "--He has ");
}

#[test]
fn usage_errors_say_what_is_wrong() {
    let cases = [
        ("", "no command given"),
        ("fly", "unknown command \"fly\""),
        ("train-tabular d.csv", "train-tabular needs --out"),
        (
            "train-tabular --out m.bin",
            "train-tabular takes 1 argument (DATA), found 0",
        ),
        (
            "predict-tabular m.bin a.csv b.csv",
            "predict-tabular takes 2 arguments (MODEL DATA), found 3",
        ),
        (
            "make-shapes extra --out s",
            "make-shapes takes no arguments, found 1",
        ),
        ("train-tabular d.csv --out", "--out needs a value"),
        (
            "train-tabular d.csv --out a --out b",
            "--out is given twice",
        ),
        (
            "train-tabular d.csv --out a --steps 3",
            "train-tabular has no option --steps",
        ),
        (
            "train-tabular d.csv --out a --epochs ten",
            "--epochs: \"ten\" is not a valid number",
        ),
        (
            "train-tabular d.csv --out a --epochs 0",
            "--epochs must be at least 1",
        ),
        (
            "train-tabular d.csv --out a --seed -1",
            "--seed: \"-1\" is not a valid number",
        ),
        (
            "make-shapes --out s --columns 5-2",
            "--columns: in \"5-2\", FIRST must not exceed LAST",
        ),
        (
            "make-shapes --out s --columns 3-2",
            "--columns: in \"3-2\", FIRST must not exceed LAST",
        ),
        (
            "make-shapes --out s --columns 3",
            "--columns: \"3\" is not FIRST-LAST, such as 0-2",
        ),
        (
            "make-shapes --out s --columns a-2",
            "--columns: \"a-2\" is not FIRST-LAST, such as 0-2",
        ),
        (
            "make-shapes --out s --columns 0-b",
            "--columns: \"0-b\" is not FIRST-LAST, such as 0-2",
        ),
        (
            "make-shapes --out s --per-class 10001",
            "--per-class must be at most 10000",
        ),
        ("generate l.bin", "generate needs --prompt"),
        (
            "generate l.bin --prompt a --length 10001",
            "--length must be at most 10000",
        ),
        (
            "generate l.bin --prompt a --greedy --seed 2",
            "--greedy takes no --seed or --temperature",
        ),
        (
            "generate l.bin --prompt a --greedy --temperature 2",
            "--greedy takes no --seed or --temperature",
        ),
        (
            "generate l.bin --prompt a --temperature 0",
            "--temperature must be a positive number",
        ),
        (
            "generate l.bin --prompt a --temperature inf",
            "--temperature must be a positive number",
        ),
        (
            "generate l.bin --prompt a --temperature NaN",
            "--temperature must be a positive number",
        ),
    ];
    for (line, expected) in cases {
        assert_eq!(usage(line), expected, "{line}");
    }
    // An empty prompt is caught here, before the model file is read.
    let mut line = words("generate l.bin --prompt");
    line.push(OsString::from(""));
    match parse(&line) {
        Err(CliError::Usage(message)) => assert_eq!(message, "--prompt must not be empty"),
        other => panic!("an empty prompt gave {other:?}"),
    }
}

#[test]
fn only_usage_errors_exit_with_2() {
    let error = parse(&words("fly")).unwrap_err();
    assert_eq!(error.exit_code(), 2);
    let missing = CliError::Unusable("files do not fit".into());
    assert_eq!(missing.exit_code(), 1);
}
```

:::

### Milestone 1: the program runs {#l4-m1-run}

Print the help text through Cargo; everything after `--` goes to the program:

::: code-group

```text [Output of (milestone 1): cargo run --quiet -p deriva-cli -- --help]
deriva: train, save and use Deriva models

Usage: deriva <COMMAND> [ARGUMENTS] [OPTIONS]

Commands:
  train-tabular DATA --out MODEL     train an MLP on a CSV file (numbers, then a label)
      [--header] [--epochs N] [--seed S] [--split-seed S]
  predict-tabular MODEL DATA         print the class of every row
      [--header]
  make-shapes --out FILE             write synthetic 8×8 shape images
      [--per-class N] [--seed S] [--columns FIRST-LAST]
  train-images DATA --out MODEL      train a CNN on an image file
      [--epochs N] [--seed S]
  predict-images MODEL DATA          print the class of every image
  train-text CORPUS --out MODEL      train a character transformer on a text
      [--steps N] [--seed S]
  generate MODEL --prompt TEXT       continue a prompt
      [--length N] [--seed S] [--temperature T | --greedy]
  inspect MODEL                      describe a model file
  help                               print this text

Results go to standard output, problems to standard error.
Exit status: 0 on success, 1 if a command fails, 2 for a usage error.
```

:::

Then run the parser's tests (8 tests):

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-cli --test args]

running 8 tests
test a_prompt_may_contain_spaces_and_dashes ... ok
test defaults_reproduce_the_earlier_parts ... ok
test only_usage_errors_exit_with_2 ... ok
test help_and_version_are_recognised_everywhere ... ok
test every_command_parses ... ok
test options_may_come_in_any_order ... ok
test help_is_an_option_only_where_an_option_can_stand ... ok
test usage_errors_say_what_is_wrong ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

You can already train and use a tabular model. The next lesson does this with exact recorded output.

## Step 9 — src/images.rs {#l4-images}

`make_shapes_command` draws Part IX's images with `shape_images` and the given seed, and writes them in the image format of [Loading Data](./01-loading-data#l1-images). Because the format round-trips bit for bit, training from the file sees exactly the images Part IX trained on in memory. `train` builds `CnnSpec::part_nine` and runs Part IV's `train_epoch` and `evaluate`, using the same `Random` for the weights and the batch order, as Part IX does. `predict_command` reads the file with `read_image_file`, so the images may come without labels, and checks their size against the model. If the file has labels, it renumbers them by class *name* (`relabel`), so a file listing its classes in another order still scores correctly. It writes one class per image to `out`, and, when there are labels, the accuracy, loss and confusion matrix to `err`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `shape_images(per_class, first..=last, NOISE, …)` (Part IX) | Part IX's synthetic images, with a chosen range of positions. | [Synthetic Shape Images](/course/part-9/implementation/04-synthetic-shape-images) |
| `ImageModel` as `&dyn Layer` | `train_epoch` and `evaluate` accept it directly. | [Trait object](/glossary/s-z#trait-object) |
| `confusion_matrix` (Part IV) | Which shapes are mistaken for which. | [Accuracy](/glossary/a-c#accuracy) |

::: code-group

```rust [crates/deriva-cli/src/images.rs]
//! `make-shapes`, `train-images` and `predict-images`: a CNN on images.

use std::io::Write;
use std::path::Path;

use deriva::nn::metrics::confusion_matrix;
use deriva::prelude::*;
use deriva::vision::shapes::{SIDE, shape_images};

use crate::files::{archive, check_out, data, load, read_text, write};
use crate::{CliError, ImageSettings, count_correct};

/// The Part IX shapes, in label order.
pub const SHAPES: [&str; 4] = ["plus", "cross", "ell", "tee"];

/// The noise of the Part IX images.
pub const NOISE: f64 = 0.25;

/// `deriva make-shapes --out FILE`: seeded synthetic images, exactly as
/// Part IX draws them.
pub fn make_shapes_command(
    path: &Path,
    per_class: usize,
    seed: u64,
    (first, last): (usize, usize),
    out: &mut dyn Write,
) -> Result<(), CliError> {
    // The only setting `shape_images` can refuse here is the range.
    let name_the_option = |error: NnError| match error {
        NnError::InvalidSetting { .. } => {
            CliError::Unusable(format!("--columns {first}-{last}: {error}"))
        }
        other => CliError::Network(other),
    };
    let mut random = Random::new(seed);
    let images =
        shape_images(per_class, first..=last, NOISE, &mut random).map_err(name_the_option)?;
    let classes = SHAPES.map(String::from).to_vec();
    let set = ImageSet::new(SIDE, SIDE, classes, images).expect("shape images fit the format");
    write(path, set.to_text().as_bytes())?;
    writeln!(
        out,
        "wrote {} images of {SIDE}×{SIDE} to {} ({per_class} per shape, left columns {first}-{last}, noise {NOISE}, seed {seed})",
        set.data().examples(),
        path.display()
    )?;
    Ok(())
}

/// Trains the Part IX CNN on every image of `set`.
///
/// # Errors
///
/// If the architecture does not fit the images (it needs square images of
/// at least 2×2), and errors of training.
pub fn train(
    set: &ImageSet,
    settings: &ImageSettings,
    out: &mut dyn Write,
) -> Result<ImageModel, CliError> {
    let mut random = Random::new(settings.seed);
    let spec = CnnSpec::part_nine(set.height(), set.width(), set.classes().len());
    let model =
        ImageModel::new(spec, set.classes().to_vec(), &mut random).map_err(CliError::Model)?;
    writeln!(
        out,
        "model: Part IX CNN, {} parameters; Adam {}, batch {}, {} epochs, seed {}",
        model.parameter_count(),
        settings.learning_rate,
        settings.batch,
        settings.epochs,
        settings.seed
    )?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), adam_settings)?;
    for epoch in 1..=settings.epochs {
        let loss = train_epoch(&model, &mut adam, set.data(), settings.batch, &mut random)?;
        if epoch == 1 || epoch % 10 == 0 || epoch == settings.epochs {
            writeln!(out, "epoch {epoch:>2}: train loss {loss:.4}")?;
        }
    }
    let result = evaluate(&model, set.data())?;
    writeln!(
        out,
        "train: loss {:.4}, accuracy {:.3}",
        result.loss, result.accuracy
    )?;
    Ok(model)
}

/// `deriva train-images DATA --out MODEL`.
pub fn train_command(
    data_path: &Path,
    model_path: &Path,
    settings: &ImageSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let set = read_images(&read_text(data_path)?).map_err(data(data_path))?;
    writeln!(
        out,
        "data: {} images of {}×{}, classes {:?}",
        set.data().examples(),
        set.height(),
        set.width(),
        set.classes()
    )?;
    let model = train(&set, settings, out)?;
    let bytes = model.to_bytes().map_err(archive(model_path))?;
    write(model_path, &bytes)?;
    writeln!(
        out,
        "saved {} ({} bytes)",
        model_path.display(),
        bytes.len()
    )?;
    Ok(())
}

/// The file's labels renumbered in the model's class order, by name.
fn relabel(
    file: &ImageFile,
    labels: &[usize],
    classes: &[String],
    path: &Path,
) -> Result<Dataset, CliError> {
    let order = file
        .classes()
        .iter()
        .map(|name| {
            classes
                .iter()
                .position(|class| class == name)
                .ok_or_else(|| {
                    CliError::Unusable(format!(
                        "{}: class {name:?} is not one of the model's classes {classes:?}",
                        path.display()
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labels = labels.iter().map(|&label| order[label]).collect();
    Ok(Dataset::new(file.images().clone(), labels, classes.len())?)
}

/// `deriva predict-images MODEL DATA`: one class name per image on `out`;
/// for a file with labels, the accuracy, loss and confusion matrix on `err`.
pub fn predict_command(
    model_path: &Path,
    data_path: &Path,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, ImageModel::from_bytes)?;
    let file = read_image_file(&read_text(data_path)?).map_err(data(data_path))?;
    let (height, width) = (model.spec().height, model.spec().width);
    if (file.height(), file.width()) != (height, width) {
        return Err(CliError::Unusable(format!(
            "{}: images of {}×{}, but the model reads {height}×{width}",
            data_path.display(),
            file.height(),
            file.width()
        )));
    }
    // Labels are checked first, so a bad file prints no predictions.
    let truth = match file.labels() {
        Some(labels) => Some(relabel(&file, labels, model.classes(), data_path)?),
        None => None,
    };
    let predicted = model.predict(file.images())?;
    for &label in &predicted {
        writeln!(out, "{}", model.classes()[label])?;
    }
    let rows = predicted.len();
    let Some(truth) = truth else {
        writeln!(
            err,
            "{}: {rows} images, no labels to compare with",
            data_path.display()
        )?;
        return Ok(());
    };
    let correct = count_correct(&predicted, truth.labels());
    let result = evaluate(&model, &truth)?;
    writeln!(
        err,
        "{}: {rows} images, accuracy {:.3} ({correct}/{rows}), loss {:.4}",
        data_path.display(),
        result.accuracy,
        result.loss
    )?;
    let confusion = confusion_matrix(&predicted, truth.labels(), truth.classes())?;
    writeln!(
        err,
        "confusion (rows = true class {:?}): {confusion:?}",
        model.classes()
    )?;
    Ok(())
}
```

:::

## Step 10 — src/text.rs {#l4-text}

`train` is Part X's `attn_charlm` without the counting baselines. It splits the text at nine tenths, builds the validation windows from the tail, creates the transformer with the seed and the window sampler with seed + 1, and prints the validation loss every 100 steps and at the last step. `train_command` asks `Corpus` for at least `10 · (context + 1)` characters, so the validation tenth holds at least one window. `generate_command` encodes the prompt with the model's vocabulary (an unknown character is an error that names it) and calls Part X's `generate` with the model's context.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `ids.split_at(len * 9 / 10)` | The contiguous held-out tail. | [Splitting a text honestly](/course/part-10/theory/07-training-language-models#split) |
| `next_token_window`, `Transformer::train_step`, `mean_loss`, `generate` (Part X) | The Part X training and generation code, unchanged. | [Training Language Models](/course/part-10/theory/07-training-language-models) |
| `seed.wrapping_add(1)` | A second stream that cannot overflow even for `u64::MAX`. | [Seed](/glossary/s-z#seed) |

::: code-group

```rust [crates/deriva-cli/src/text.rs]
//! `train-text` and `generate`: a character-level transformer.

use std::io::Write;
use std::path::Path;

use deriva::prelude::*;

use crate::files::{archive, check_out, data, load, read, write};
use crate::{CliError, Sampling, TextSettings};

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// The characters a text needs: the validation tenth must hold at least one
/// window and its next character.
pub fn characters_needed(context: usize) -> usize {
    10 * (context + 1)
}

/// Trains a one-block transformer on the first nine tenths of the text and
/// reports the loss on the last tenth every 100 steps.
///
/// # Errors
///
/// Errors of the layers and of training.
pub fn train(
    corpus: &Corpus,
    settings: &TextSettings,
    out: &mut dyn Write,
) -> Result<TextModel, CliError> {
    let (ids, vocabulary, context) = (corpus.ids(), corpus.vocabulary(), settings.context);
    let (train, validation) = ids.split_at(ids.len() * 9 / 10);
    writeln!(
        out,
        "text: {} characters, {} distinct; train {}, validation {} (the last tenth)",
        ids.len(),
        vocabulary.len(),
        train.len(),
        validation.len()
    )?;
    let windows: Batch = (0..(validation.len() - 1) / context)
        .map(|i| next_token_window(validation, i * context, context))
        .collect::<Result<_, NnError>>()?;
    let config = TransformerConfig {
        vocab: vocabulary.len(),
        dim: settings.dim,
        heads: settings.heads,
        layers: 1,
        hidden: settings.hidden,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(settings.seed))?;
    let parameters = model.parameters();
    let count: usize = parameters.iter().map(|p| p.value().len()).sum();
    writeln!(
        out,
        "model: 1 block, width {}, {} heads, MLP {}, context {context}; {count} parameters",
        settings.dim, settings.heads, settings.hidden
    )?;
    writeln!(
        out,
        "training: Adam {}, batch {}, {} steps, seed {}",
        settings.learning_rate, settings.batch, settings.steps, settings.seed
    )?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(parameters, adam_settings)?;
    let mut random = Random::new(settings.seed.wrapping_add(1));
    for step in 1..=settings.steps {
        let batch: Batch = (0..settings.batch)
            .map(|_| next_token_window(train, random.below(train.len() - context), context))
            .collect::<Result<_, NnError>>()?;
        let loss = model.train_step(&mut adam, &batch, 0)?;
        if step % 100 == 0 || step == settings.steps {
            let valid = model.mean_loss(&windows, 0)?;
            writeln!(
                out,
                "step {step}: batch loss {loss:.4}, validation loss {valid:.4}, perplexity {:.2}",
                valid.exp()
            )?;
        }
    }
    TextModel::new(vocabulary.clone(), context, model).map_err(CliError::Model)
}

/// `deriva train-text CORPUS --out MODEL`.
pub fn train_command(
    corpus_path: &Path,
    model_path: &Path,
    settings: &TextSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let needed = characters_needed(settings.context);
    let corpus = Corpus::from_bytes(&read(corpus_path)?, needed).map_err(data(corpus_path))?;
    let model = train(&corpus, settings, out)?;
    let bytes = model.to_bytes().map_err(archive(model_path))?;
    write(model_path, &bytes)?;
    writeln!(
        out,
        "saved {} ({} bytes)",
        model_path.display(),
        bytes.len()
    )?;
    Ok(())
}

/// `deriva generate MODEL --prompt TEXT`: the prompt and its continuation.
pub fn generate_command(
    model_path: &Path,
    prompt: &str,
    length: usize,
    sampling: Sampling,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, TextModel::from_bytes)?;
    let ids = model
        .vocabulary()
        .encode(prompt)
        .map_err(CliError::Prompt)?;
    let mut decoding = match sampling {
        Sampling::Greedy => Decoding::Greedy,
        Sampling::Sample { temperature, seed } => Decoding::Sample {
            temperature,
            random: Random::new(seed),
        },
    };
    let tokens = generate(model.model(), &ids, length, model.context(), &mut decoding)?;
    writeln!(out, "{}", model.vocabulary().decode(&tokens))?;
    Ok(())
}
```

:::

## Step 11 — src/lib.rs {#l4-lib}

The final version adds the image and text modules and their commands. Replace the milestone file.

::: code-group

```rust [crates/deriva-cli/src/lib.rs]
//! The `deriva` command-line program, as a library so that it can be
//! tested without starting a process. `src/main.rs` only collects the
//! arguments, calls [`run`] and turns the result into an exit code.

pub mod args;
pub mod error;
pub mod files;
pub mod images;
pub mod tabular;
pub mod text;

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::Path;

use deriva::prelude::*;

pub use args::{Command, ImageSettings, Sampling, TabularSettings, TextSettings, parse};
pub use error::CliError;

/// The text `deriva --help` prints.
pub const HELP: &str = "\
deriva: train, save and use Deriva models

Usage: deriva <COMMAND> [ARGUMENTS] [OPTIONS]

Commands:
  train-tabular DATA --out MODEL     train an MLP on a CSV file (numbers, then a label)
      [--header] [--epochs N] [--seed S] [--split-seed S]
  predict-tabular MODEL DATA         print the class of every row
      [--header]
  make-shapes --out FILE             write synthetic 8×8 shape images
      [--per-class N] [--seed S] [--columns FIRST-LAST]
  train-images DATA --out MODEL      train a CNN on an image file
      [--epochs N] [--seed S]
  predict-images MODEL DATA          print the class of every image
  train-text CORPUS --out MODEL      train a character transformer on a text
      [--steps N] [--seed S]
  generate MODEL --prompt TEXT       continue a prompt
      [--length N] [--seed S] [--temperature T | --greedy]
  inspect MODEL                      describe a model file
  help                               print this text

Results go to standard output, problems to standard error.
Exit status: 0 on success, 1 if a command fails, 2 for a usage error.
";

/// The report of a command whose result is a file, written while the work
/// goes on, best effort. If a write fails (for example because the reader
/// of a pipe has gone away), the rest of the report is dropped and the work
/// continues, so the model is still saved. Commands whose standard output
/// *is* the result (predictions, generated text) stop instead.
pub struct Report<'a> {
    out: &'a mut dyn Write,
    open: bool,
}

impl<'a> Report<'a> {
    /// A report written to `out`.
    pub fn new(out: &'a mut dyn Write) -> Self {
        Self { out, open: true }
    }

    /// Whether every write so far has succeeded.
    pub fn is_open(&self) -> bool {
        self.open
    }
}

impl Write for Report<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.open && self.out.write_all(buf).is_err() {
            self.open = false;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.open && self.out.flush().is_err() {
            self.open = false;
        }
        Ok(())
    }
}

/// The number of predictions equal to their labels.
pub fn count_correct(predicted: &[usize], labels: &[usize]) -> usize {
    predicted.iter().zip(labels).filter(|(p, l)| p == l).count()
}

/// Parses the words after the program name and runs the command. Results
/// go to `out`; summaries meant for people, not for other programs, go to
/// `err`.
///
/// # Errors
///
/// Any [`CliError`]; its [`CliError::exit_code`] says how the process
/// should end.
pub fn run(words: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), CliError> {
    match parse(words)? {
        Command::Help => out.write_all(HELP.as_bytes())?,
        Command::Version => writeln!(out, "deriva {}", env!("CARGO_PKG_VERSION"))?,
        Command::Inspect { model } => inspect(&model, out)?,
        Command::TrainTabular {
            data,
            out: path,
            header,
            settings,
        } => tabular::train_command(&data, &path, header, &settings, &mut Report::new(out))?,
        Command::PredictTabular {
            model,
            data,
            header,
        } => tabular::predict_command(&model, &data, header, out, err)?,
        Command::MakeShapes {
            out: path,
            per_class,
            seed,
            columns,
        } => {
            let report = &mut Report::new(out);
            images::make_shapes_command(&path, per_class, seed, columns, report)?
        }
        Command::TrainImages {
            data,
            out: path,
            settings,
        } => images::train_command(&data, &path, &settings, &mut Report::new(out))?,
        Command::PredictImages { model, data } => images::predict_command(&model, &data, out, err)?,
        Command::TrainText {
            corpus,
            out: path,
            settings,
        } => text::train_command(&corpus, &path, &settings, &mut Report::new(out))?,
        Command::Generate {
            model,
            prompt,
            length,
            sampling,
        } => text::generate_command(&model, &prompt, length, sampling, out)?,
    }
    Ok(())
}

/// `deriva inspect MODEL`: what a model file holds.
fn inspect(path: &Path, out: &mut dyn Write) -> Result<(), CliError> {
    let bytes = files::read(path)?;
    let kind = kind_of(&bytes).map_err(files::archive(path))?;
    writeln!(
        out,
        "{}: {}, format version {}, {} bytes",
        path.display(),
        kind.described(),
        deriva::io::archive::VERSION,
        bytes.len()
    )?;
    match kind {
        Kind::Tabular => {
            let model = TabularModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            writeln!(out, "features: {} (standardized)", model.scaler().width())?;
            let network = model.model();
            let count = network.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", network.describe())?;
        }
        Kind::Image => {
            let model = ImageModel::from_bytes(&bytes).map_err(files::archive(path))?;
            writeln!(out, "classes: {:?}", model.classes())?;
            let spec = model.spec();
            writeln!(out, "images: {}×{}", spec.height, spec.width)?;
            let count = model.parameter_count();
            writeln!(out, "network: {} ({count} parameters)", model.describe())?;
        }
        Kind::Text => {
            let model = TextModel::from_bytes(&bytes).map_err(files::archive(path))?;
            let c = model.model().config();
            let count: usize = model
                .model()
                .parameters()
                .iter()
                .map(|p| p.value().len())
                .sum();
            writeln!(out, "vocabulary: {} characters", model.vocabulary().len())?;
            writeln!(out, "context: {} characters", model.context())?;
            writeln!(
                out,
                "network: {} block(s), width {}, {} heads, MLP {} ({count} parameters)",
                c.layers, c.dim, c.heads, c.hidden
            )?;
        }
    }
    Ok(())
}
```

:::

## Step 12 — tests/cli.rs {#l4-cli-tests}

These tests start the real program through `CARGO_BIN_EXE_deriva` ([Theory 2 §7](../theory/02-command-line-programs#testing)). Each test works in its own folder under the system's temporary directory, removed by `Drop` even when the test fails. They check help and version (status 0, standard output), usage errors (status 2, nothing on standard output, the hint on standard error) and failures (status 1, the file named, no model left behind). A `--out` path whose folder is missing, or that is itself a folder, is refused before training. Each kind of model is trained for one or two epochs or steps on tiny data, then used and inspected, with its error cases. An image file without labels is classified but not scored, and refused for training. On Unix, `inspect /dev/zero` checks the file-size limit. The last test closes the reading end of a pipe and checks that the program still exits with 0 and says nothing.

::: code-group

```rust [crates/deriva-cli/tests/cli.rs]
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
```

:::

`tests/report.rs` checks through the library what a process test cannot make reliable: a standard output that fails *every* write. Training then still returns `Ok` and saves its model, while `predict-tabular` stops with the `BrokenPipe` error that `main` turns into status 0. It also checks `read_at_most` at its limit and one byte below it.

::: code-group

```rust [crates/deriva-cli/tests/report.rs]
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
```

:::

```sh
cargo test -p deriva-cli
```

All 21 tests pass in a few seconds; the debug-mode training runs are tiny on purpose.

One error, as the user sees it. The `2>&1` sends the message to the output the lesson records, and `echo` shows the status:

::: code-group

```text [Output of: cargo run --quiet -p deriva-cli -- train-tabular data.csv 2>&1; echo "exit status $?"]
deriva: train-tabular needs --out
Run 'deriva --help' for usage.
exit status 2
```

:::

## Experiments {#l4-experiments}

1. **A panic instead of an error.** In a scratch copy of `main.rs`, replace the `BrokenPipe` arm's result with `ExitCode::from(1)` and run `cargo test -p deriva-cli --test cli`. Which test fails? Then replace `writeln!(out, …)?` in `predict_command` with `println!` and run `deriva predict-tabular … | head -n 1` on a large file. What do you see?
2. **`--name=value`.** Extend `sort` to accept `--seed=3`. Which tests must you add so that the new rule is as well covered as the others?
3. **Exit statuses in a script.** Write a three-line shell script that trains, then predicts only if training succeeded, using `&&`. Make the CSV invalid and check that the second command does not run.

## Common mistakes and debugging {#l4-mistakes}

| Symptom | Cause | Fix |
| --- | --- | --- |
| `cargo run -p deriva-cli --help` prints Cargo's help (`Run a binary or example of the local package`) | Without `--`, Cargo reads `--help` as its own option. (Arguments after the first word that is not a Cargo option are passed on, so forgetting `--` often goes unnoticed.) | `cargo run -p deriva-cli -- --help`. |
| `deriva: TrainImages { data: "s.txt", out: "m.bin", settings: ImageSettings { epochs: 30, batch: 20, learning_rate: 0.01, seed: 7 } } is not available yet in this version` | `lib.rs` is still the milestone version. | Replace it with Step 11's version. |
| ``error[E0432]: unresolved import `deriva_cli` `` in `main.rs` and the tests | The library target is missing: `src/lib.rs` was not created. | Create it; the binary and the tests both use the library. |
| Accuracy printed but predictions missing in a file | `2>` and `>` swapped, or `predictions.txt` opened by the same command. | Results are on standard output: `> predictions.txt`. |

## Completion criteria {#l4-completion}

- [ ] `cargo test -p deriva-cli` passes.
- [ ] I can explain each rule of the parser and name its test.
- [ ] I can say which output goes to which stream, and which exit status each failure gives.
- [ ] I can explain how `main` handles a broken pipe and why.
- [ ] I can explain why the defaults reproduce the earlier lessons.

## Next {#l4-next}

[Shipping All Three Models](./05-shipping-all-three-models) runs every command on the course's data, in release mode, and compares the results with Parts VIII, IX and X.

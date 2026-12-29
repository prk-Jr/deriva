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

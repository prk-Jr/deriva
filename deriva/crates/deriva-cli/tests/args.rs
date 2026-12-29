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

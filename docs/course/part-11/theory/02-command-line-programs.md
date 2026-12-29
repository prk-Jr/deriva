---
track: theory
lesson: Part XI · Theory lesson 2
status: available
prerequisites:
  - text: Crates, Workspaces and API Surfaces
    link: /course/part-11/theory/01-crates-workspaces-and-api-surfaces
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
companions:
  - text: The Command-Line Program
    link: /course/part-11/implementation/04-the-command-line-program
  - text: Shipping All Three Models
    link: /course/part-11/implementation/05-shipping-all-three-models
---

# Command-Line Programs

<LessonMeta />

A command-line program is started by typing its name and some words in a terminal, or by another program such as a shell script. It cannot ask follow-up questions or show a window. All it gets is a list of words, and it reports back through two text streams and one small number. This lesson explains those channels and the conventions that make a program pleasant to use and easy to script: how arguments are structured, what exit statuses mean, which output goes to standard output and which to standard error, and what happens when the reader stops reading. It ends with the choice the implementation makes, a parser written with the standard library only, and what the popular `clap` crate would add.

## Learning objectives

- Describe what a process receives when it starts (arguments, environment, standard streams) and how Rust exposes it.
- Use the vocabulary of command lines: subcommand, positional argument, option, switch, option value, and the `--` terminator.
- Explain exit statuses, the 0 / 1 / 2 convention, and how Rust's `ExitCode` returns them.
- Decide what goes to standard output and what to standard error, and explain redirection such as `2>&1 >/dev/null`.
- Explain a broken pipe and why a program should not report it as an error.
- Explain why the Deriva program is deterministic and how it is tested.
- Compare a hand-written parser with `clap`.

## 1. What a process receives {#process}

When the shell runs `deriva train-tabular iris.csv --out iris.model`, the operating system starts a new **process** and gives it:

- the **arguments**, a list of strings: `deriva`, `train-tabular`, `iris.csv`, `--out`, `iris.model`. The first is the program's name; the shell has already split the line at spaces and removed quotes;
- the **environment**, a set of `NAME=value` strings such as `PATH` and `HOME`;
- three open **standard streams**: standard input (number 0), standard output (1) and standard error (2). In a terminal all three are connected to the terminal; the shell can connect them to files or to other programs instead.

When the process ends it returns an **exit status**, a small integer, to whoever started it.

In Rust, `std::env::args_os()` returns the arguments as `OsString`s. There is also `std::env::args()`, which returns `String`s. Its [documentation](https://doc.rust-lang.org/std/env/fn.args.html) warns that it "will panic during iteration if any argument to the process is not valid Unicode". On Unix a file name can be any bytes except `/` and the zero byte, so such an argument is possible. The Deriva program uses `args_os` and keeps file names as `PathBuf`s, which can hold any bytes the operating system allows. It insists on UTF-8 only where text is really needed: numbers and the `--prompt`.

## 2. Subcommands, positionals and options {#vocabulary}

Programs that do several related things, like `git` or `cargo`, put a **subcommand** first: `cargo build`, `cargo test`. Deriva has eight: `train-tabular`, `predict-tabular`, `make-shapes`, `train-images`, `predict-images`, `train-text`, `generate` and `inspect`.

After the subcommand come two kinds of words:

- **Positional arguments** are identified by where they are. In `predict-tabular MODEL DATA`, the first word is the model and the second the data.
- **Options** are identified by a name starting with `--`. An option either takes a **value**, the next word (`--out iris.model`, `--seed 3`), or is a **switch** that is on when present (`--header`, `--greedy`). Options can appear in any order and between positionals.

These spellings follow long-standing Unix habits. Single-letter options such as `-o` are also common, but Deriva only uses `-h` (help) and `-V` (version), as many programs do.

### Ending the options with `--` {#arguments}

What if a file is called `--odd-name`? Without help, the parser would take it for an option. The POSIX standard's Utility Syntax Guidelines ([The Open Group Base Specifications Issue 8](https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap12.html), §12.2, Guideline 10) say: "The first **--** argument that is not an option-argument should be accepted as a delimiter indicating the end of options." Everything after it is positional. That is also why `cargo run -p deriva-cli -- --help` works: Cargo stops reading its own options at `--` and passes the rest to the program, which then sees `--help`.

### Usage errors {#usage-errors}

A **usage error** is a mistake in the command line itself: an unknown subcommand, an unknown option, a missing value, too many positionals, `--epochs ten`. A good program says exactly what is wrong, says where to find help, and does nothing else. In particular it does not start reading files or training. Deriva's parser turns the words into a `Command` value before anything runs, so every usage error is found first.

### Help text {#help}

`--help` prints a summary of the commands and options to standard output and exits with status 0. The user asked for it, so it is not an error. Deriva recognizes `help`, `--help` and `-h` on their own, and `--help` or `-h` after a known subcommand wherever an option could stand (`deriva generate --help`). After `--`, or as the value of an option, `--help` is an ordinary word: `deriva generate m.bin --prompt --help` continues the text "--help". After an unknown subcommand it is a usage error, since the subcommand is the mistake.

## 3. Exit statuses {#exit-status}

The exit status tells a calling program whether the command worked. Shells make it available as `$?`, and `&&` runs the next command only if the previous one returned 0:

```sh
deriva train-tabular iris.csv --out iris.model && deriva inspect iris.model
```

The universal rule is **0 means success, anything else means failure**. Beyond that there are conventions, not laws. Deriva uses three values:

| Status | Meaning | Examples |
| --- | --- | --- |
| 0 | success | a model was trained and saved; `--help` |
| 1 | the command ran but failed | a missing file, a malformed CSV line, a damaged model file |
| 2 | usage error: the command line was wrong | `--epochs 0`, an unknown option |

The 2-for-usage convention is common among Unix tools. `clap` follows it too: its [`Error::exit`](https://docs.rs/clap/latest/clap/error/struct.Error.html) "prints to `stderr` and exits with a status of `2`" for errors and prints to standard output with status 0 for help and version text. Distinguishing the two lets a script tell "I called it wrong" from "the data was bad".

In Rust, `main` can return `std::process::ExitCode`. `ExitCode::SUCCESS` is 0, and `ExitCode::from(2)` makes any value from 0 to 255. Returning it from `main`, instead of calling `std::process::exit`, lets the program end normally. The [`ExitCode` documentation](https://doc.rust-lang.org/std/process/struct.ExitCode.html) points out that `process::exit` terminates immediately, "so no destructors on the current stack or any other thread's stack will be run". Destructors include the one that flushes buffered output.

## 4. Standard output and standard error {#streams}

Both streams usually appear in the same terminal, so why two? Because they can be **redirected** separately, and they carry different things:

- **Standard output** carries the program's *result*, the thing a user might save to a file or feed to another program: the predicted classes, the generated text, the help text, a training report.
- **Standard error** carries messages *about* the run, meant for a person: error messages, and summaries that would get in the way of the result.

In Deriva, `predict-tabular` writes one class name per line to standard output and nothing else, so the output can be piped straight into another tool. The accuracy summary goes to standard error:

```sh
deriva predict-tabular iris.model iris.csv | sort | uniq -c   # count predictions per class
deriva predict-tabular iris.model iris.csv > predictions.txt  # the summary still shows
```

Shell redirections are read left to right. `> file` sends standard output (stream 1) to a file. `2>&1` makes stream 2 go wherever stream 1 goes *at that moment*. So `cmd 2>&1 >/dev/null` first points errors at the terminal or pipe where output was going, then throws output away, and leaves only the summary. The end-to-end lesson uses exactly this to show the summaries. These are the rules of the POSIX `sh` shell, which the recorded commands run in. The zsh shell (the default on macOS) behaves differently when one stream is redirected twice: with its default `MULTIOS` option it writes to *every* target, so `cmd 2>&1 >/dev/null | head` there sends standard output into the pipe as well. In zsh, run `unsetopt multios` first, or run such lines with `sh -c '…'`.

**Buffering.** Writing to a stream costs a system call, so programs collect output in a buffer and write it in larger pieces. Rust's [standard output](https://doc.rust-lang.org/std/io/fn.stdout.html) "is line-buffered when connected to a terminal", and its [standard error](https://doc.rust-lang.org/std/io/fn.stderr.html) "is not buffered". When both go to the same place, buffered output could appear after an error message that was written later. Deriva's `main` flushes standard output explicitly before it prints any error, so results come before the message that explains why the run stopped.

**`println!` versus `writeln!`.** `println!` writes to standard output and *panics* if the write fails. `writeln!(out, …)` writes to any `Write` value and returns a `Result`, so the failure can be handled. The Deriva library writes through `&mut dyn Write` parameters, `out` and `err`. That has two benefits: tests can pass in a `Vec<u8>` and read what would have been printed, and write failures become ordinary errors (next section).

## 5. Broken pipes {#broken-pipe}

In `deriva predict-tabular m.bin big.csv | head -n 3`, `head` exits after three lines and closes its end of the pipe. The next write by `deriva` then fails: the operating system reports **EPIPE**, a *broken pipe*. On Unix it also sends the signal SIGPIPE, which by default kills the writer silently. Rust programs ignore SIGPIPE when they start, so the write returns an error of kind `ErrorKind::BrokenPipe` instead. A program that uses `println!` then panics with "failed printing to stdout". That is a classic surprise for people writing their first Rust command-line tool.

A broken pipe is not the program's fault and not worth an error message: the reader simply wanted no more. What to do next depends on what standard output carries.

- **When standard output is the result** (predictions, generated text, help, `inspect`), there is nothing left worth doing. Deriva's `main` treats an output error of kind `BrokenPipe` as success, with no message. The test `a_reader_that_stops_early_is_not_an_error` checks this by writing 200,000 predictions, far more than a pipe holds, into a pipe whose reading end is already closed.
- **When the result is a file** (the training commands and `make-shapes`), standard output only carries a report about the work. Stopping would throw the work away and still exit with 0, which would make "0 = a model was trained and saved" false. So the report is written *best effort*: after a failed write the rest of the report is dropped, the work continues, and the model is saved. The test `training_still_saves_the_model_when_nobody_reads_the_report` gives training a standard output on which every write fails.

## 6. Determinism {#determinism}

Deriva's training commands use fixed settings and fixed seeds, so the same command on the same data gives the same model, byte for byte, on the same platform. This is the [seed](/glossary/s-z#seed) discipline of the whole course, carried over to a product: a bug report can say "this command gives this number", and anyone can reproduce it. The default settings are exactly those of the earlier lessons (the Iris capstone, the Part IX CNN comparison, the Part X character model). The end-to-end lesson therefore doubles as a test: if the program's numbers differed from those lessons, something between the files and the engine would be wrong. `--seed` and a few other options exist for experiments, not because the defaults are arbitrary.

Determinism has a limit the course has met before. Functions such as `tanh` and `exp` come from the platform's maths library, whose last bits can differ between operating systems. The same command can therefore print slightly different digits on Linux and macOS. The lessons record such outputs as macOS outputs.

## 7. Testing a command-line program {#testing}

Two layers of tests cover the program, and the library/binary split from [Theory 1 §2](./01-crates-workspaces-and-api-surfaces#targets) makes both possible:

- **Library tests** call `deriva_cli::parse` with lists of words and compare the resulting `Command` values or usage messages. They are fast and precise.
- **Process tests** start the real executable with `std::process::Command::new(env!("CARGO_BIN_EXE_deriva"))`. Cargo sets that variable for integration tests: "The absolute path to a binary target's executable" ([Cargo book, environment variables](https://doc.rust-lang.org/cargo/reference/environment-variables.html)). These tests check what only a process has: exit statuses, which bytes went to which stream, and the broken-pipe behaviour.

Training in the tests uses tiny data and one or two epochs, so `cargo test` stays fast in debug builds. The full runs, with their exact numbers, are in the end-to-end lesson and run in release mode.

## 8. A hand-written parser, or `clap` {#clap}

[`clap`](https://docs.rs/clap/latest/clap/) is the most widely used argument-parsing crate for Rust. You describe the command line, often with `#[derive(Parser)]` on a struct, and it generates the parser, the help text, error messages with suggestions ("did you mean `--seed`?"), shell completions, and support for options taken from environment variables. For a large, long-lived program it is usually the right choice.

Deriva's program parses with the standard library only, in `args.rs`: 528 lines, of which about 410 are code (the rest documentation and blank lines), for three reasons:

1. **The course's dependency rule.** Every dependency must be explained before it is used, and must earn its place. `clap` with its derive macros brings several crates and noticeably more compile time, for a grammar with eight subcommands and about a dozen options.
2. **Nothing is hidden.** Parsing is a small state machine: read a word, decide whether it is an option, take a value if the option needs one, check counts. Seeing it written out is part of understanding what `clap` does for you.
3. **The behaviour is fully specified by the tests.** Each rule in the parser (unknown option, repeated option, missing value, `--` terminator, ranges) has a test that names it.

What the hand-written parser does *not* do: `--name=value` spelling, grouped short options (`-xvf`), suggestions for typos, generated completions. If the program grew, those would be the reasons to switch, and the `Command` enum would barely change, because `clap`'s derive produces the same kind of value.

## Key ideas {#key-ideas}

- A process receives arguments, an environment and three standard streams, and returns an exit status. Rust's `args_os` keeps arguments that are not UTF-8; `args` would panic on them.
- A command line is a subcommand, positionals identified by position, and options identified by `--name`, with or without a value. `--` ends the options.
- Exit status 0 means success. Deriva uses 1 for failed commands and 2 for usage errors, as `clap` does, and returns them from `main` as an `ExitCode`.
- Results go to standard output, messages about the run to standard error. Writing through `writeln!` to a `&mut dyn Write` makes output testable and its failures handleable.
- A broken pipe means the reader stopped. Rust turns it into an error, which the program should treat as success.
- Fixed settings and seeds make every run reproducible, so the program's numbers can be compared with the lessons that built each model.

## Common misconceptions

- **"Errors should go to standard output so the user sees them."** Standard error is shown in the terminal too, and it still shows when standard output is redirected to a file.
- **"Exit status 1 and 2 mean the same thing."** Both are failures, but scripts can use the difference: 2 means the command was written wrongly.
- **"`--help` is an error because nothing useful was done."** The user asked for help and got it: status 0, on standard output.
- **"A panic on a closed pipe is harmless."** It prints an alarming message and a non-zero status that a script will treat as failure.
- **"`2>&1 >/dev/null` and `>/dev/null 2>&1` are the same."** Redirections are applied left to right. The first keeps standard error and discards standard output; the second discards both.

## Knowledge check

**Conceptual.** Why does `predict-tabular` print the accuracy to standard error instead of after the predictions on standard output?

**Mathematical.** A script runs three commands joined by `&&`. The first exits with 0, the second with 2. Which commands run, and what is the script's exit status if the line is the last one?

**Programming.** What is printed, and what is the exit status, for `deriva train-tabular data.csv --out a.bin --out b.bin`? Which function in `args.rs` decides it?

**Investigation.** In Bash, make a large file with `seq 200000 | awk '{print "5.0,3.4,1.5,0.2"}' > runs/many.csv`, run `cargo run --release --quiet -p deriva-cli -- predict-tabular runs/iris.model runs/many.csv | head -n 1` and then `echo "${PIPESTATUS[0]}"`. What does the 0 tell you? Why would the same test with the 150-row Iris file prove nothing?

::: details Answers

Standard output holds the result, one class per line, so a pipe or a file gets only classes; a summary line would look like a class name to the next program. The first and second commands run; the third does not, because the second failed; the line's status is 2, the status of the last command that ran. It prints `deriva: --out is given twice` and `Run 'deriva --help' for usage.` to standard error and exits with 2; `sort`, which sorts the words into positionals and options, rejects the repeated option. `PIPESTATUS[0]` is the exit status of `deriva` itself. With 200,000 predictions, far more than a pipe holds, the program is still writing when `head` exits, so it meets the broken pipe; 0 (and no message) shows it treated it as success. The 150 Iris predictions fit in the pipe's buffer, so the program may finish before `head` closes it, and the status says nothing about broken pipes.
:::

## Completion criteria

- [ ] I can describe what a process receives and returns.
- [ ] I can name the parts of a command line and explain `--`.
- [ ] I can explain the exit statuses the program uses and how `main` returns them.
- [ ] I can decide what belongs on standard output and on standard error, and read redirections.
- [ ] I can explain broken pipes and how the program handles them.
- [ ] I can explain why the program is deterministic and how it is tested.
- [ ] I can say what `clap` would add and why the program does without it.

## Next

Continue with [File Formats and Versioning](./03-file-formats-and-versioning). The program is built in [The Command-Line Program](../implementation/04-the-command-line-program).

New terms from this lesson: [command-line argument](/glossary/a-c#command-line-argument), [subcommand](/glossary/s-z#subcommand), [command-line option](/glossary/a-c#command-line-option), [usage error](/glossary/s-z#usage-error), [exit status](/glossary/d-f#exit-status), [standard output stream](/glossary/s-z#standard-output-stream), [standard error stream](/glossary/s-z#standard-error-stream), [redirection](/glossary/n-r#redirection), [broken pipe](/glossary/a-c#broken-pipe).

---
title: Part XI Checkpoint
---

# Part XI Checkpoint

Four tasks: explain, implement, debug and justify. Use your workspace after [Shipping All Three Models](../implementation/05-shipping-all-three-models). Do the first task without opening the lessons.

## 1. Explain without opening the lessons {#explain}

Answer in your own words, then compare with the reference points.

1. What is the difference between a package, a library target and a binary target, and why does `deriva-cli` have both targets?
2. Why is `deriva::nn::Dataset` the same type as `deriva_nn::Dataset`, and why does that matter for an umbrella crate?
3. Which of these is a breaking change for a `0.1.x` crate: adding a function, adding a variant to a public enum, fixing a bug in a function's body? Which version number would each release get after `0.1.3`?
4. What goes to standard output and what to standard error in `predict-tabular`, and why?
5. What does each of the 11 header bytes of a Deriva model file say?
6. List, in order, the checks `ImageModel::from_bytes` makes before it builds a network.
7. Why does a tabular model file contain means and standard deviations?
8. Why does the program reproduce the earlier lessons' numbers exactly, and on which platforms?

::: details Reference points
1. A package is a folder with a `Cargo.toml`; it can build one library (code other crates use) and binaries (programs with `main`). The library holds the logic so tests can call it; the binary `deriva` only connects it to arguments, streams and the exit status ([Theory 1 §2](../theory/01-crates-workspaces-and-api-surfaces#targets)).
2. `pub use` adds a path without copying; types made through one path fit functions named through another. Otherwise the umbrella's modules could not be combined ([Theory 1 §5](../theory/01-crates-workspaces-and-api-surfaces#umbrella)).
3. Adding a function: minor, `0.1.4`. Fixing a bug without changing signatures: patch, which for `0.y.z` Cargo also files under `0.1.4`. Adding an enum variant to an exhaustive public enum: breaking, `0.2.0` ([Theory 1 §6](../theory/01-crates-workspaces-and-api-surfaces#semver)).
4. One class name per row on standard output, so it can be piped or saved; the accuracy summary on standard error, for people ([Theory 2 §4](../theory/02-command-line-programs#streams)).
5. Bytes 0–7 the magic `DRVAIO\0\0`, 8–9 the format version as a little-endian `u16`, 10 the kind (1 tabular, 2 image, 3 text) ([Theory 3 §1](../theory/03-file-formats-and-versioning#self-describing)).
6. Magic, version and kind; class names (count capped, every read bounded); image size within 1–32; layer count capped; each layer's tag and sizes; the whole description planned (shapes, filters, padding, square for global pooling) with checked parameter and window-matrix counts; remaining bytes at least 8 × parameters. Along the way: at most 1,024 filters per convolution and 2¹⁶ numbers per image in any layer or patch matrix, and the window matrices of all layers together at most 2²⁴ entries. Only then is the network built, every parameter's shape and finiteness checked, and trailing bytes refused ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted)).
7. New rows must be scaled with the training statistics; otherwise the inputs mean something else (training–serving skew) ([Theory 4 §6](../theory/04-loading-and-validating-data#statistics-travel)).
8. Same data bits (exact text round trip, same sorted classes), same seeds and settings, same engine code in the same order, and model files that copy every bit. Exact equality holds on one platform; across platforms the maths library can change last bits of both runs ([Theory 2 §6](../theory/02-command-line-programs#determinism)).
:::

## 2. Implement: read class names without building the model {#implement}

`deriva inspect` builds the whole model just to print its class names. Write `class_names(bytes: &[u8]) -> Result<Vec<String>, ArchiveError>` that reads **only** the header and the class names of a tabular or image model file, and refuses a text model (`"a text model has no classes"`). Use the public `deriva_io::archive` API (`kind_of`, `Reader`, `MAX_CLASSES`); the helper the lessons use for class names is `pub(crate)`, so you must read the count and the names yourself. Put the function and its tests in `crates/deriva-io/tests/checkpoint_classes.rs`.

Your tests should show that:

- both classifiers answer with their classes;
- a file cut right after its class names still answers, while `TabularModel::from_bytes` refuses it, and a file cut one byte earlier gives `Truncated`;
- a wrong magic, a text model and a class count above the limit are refused.

Hints: a tabular payload starts with the class names, and so does an image payload. A tabular model needs a `Scaler` fitted on a small `Dataset` and a Part VII `Model`.

::::: details Reference solution (verified)
The solution and its three tests pass `scripts/check.sh` on the lessons through Part XI (`npm run verify:practice` checks this page).

::: code-group

```rust [crates/deriva-io/tests/checkpoint_classes.rs]
//! Checkpoint: read a classifier's class names from its file without
//! building the model.

use deriva_engine::model::{HiddenActivation, Model};
use deriva_io::archive::{ArchiveError, HEADER, Kind, MAX_CLASSES, Reader, Writer, kind_of};
use deriva_io::{CnnSpec, ImageModel, Scaler, TabularModel};
use deriva_nn::{Dataset, Init, Random};
use deriva_tensor::Tensor;

/// The class names of a tabular or image model file. Only the header and
/// the names are read, so a file whose weights are damaged still answers.
fn class_names(bytes: &[u8]) -> Result<Vec<String>, ArchiveError> {
    let kind = kind_of(bytes)?;
    if kind == Kind::Text {
        return Err(ArchiveError::Invalid("a text model has no classes".into()));
    }
    let mut reader = Reader::new(bytes, kind)?;
    let count = reader.size("classes", MAX_CLASSES)?;
    (0..count).map(|_| reader.text("a class name")).collect()
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}

fn tabular() -> Vec<u8> {
    let rows = Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], &[2, 2]).unwrap();
    let data = Dataset::new(rows, vec![0, 1], 2).unwrap();
    let mlp = Model::new(
        &[2, 3, 2],
        HiddenActivation::Relu,
        Init::He,
        &mut Random::new(1),
    )
    .unwrap();
    let model = TabularModel::new(names(&["no", "yes"]), Scaler::fit(&data).unwrap(), mlp).unwrap();
    model.to_bytes().unwrap()
}

#[test]
fn both_classifiers_answer() {
    assert_eq!(class_names(&tabular()).unwrap(), ["no", "yes"]);
    let shapes = names(&["plus", "cross", "ell", "tee"]);
    let cnn = ImageModel::new(
        CnnSpec::part_nine(8, 8, 4),
        shapes.clone(),
        &mut Random::new(7),
    );
    assert_eq!(
        class_names(&cnn.unwrap().to_bytes().unwrap()).unwrap(),
        shapes
    );
}

#[test]
fn damaged_weights_do_not_matter_but_damaged_names_do() {
    let bytes = tabular();
    // Header, count, then "no" and "yes" with their lengths.
    let names_end = HEADER + 4 + (4 + 2) + (4 + 3);
    assert_eq!(class_names(&bytes[..names_end]).unwrap(), ["no", "yes"]);
    assert!(TabularModel::from_bytes(&bytes[..names_end]).is_err());
    assert!(matches!(
        class_names(&bytes[..names_end - 1]),
        Err(ArchiveError::Truncated)
    ));
}

#[test]
fn other_files_are_refused() {
    let mut bytes = tabular();
    bytes[0] = b'X';
    assert!(matches!(class_names(&bytes), Err(ArchiveError::BadHeader)));
    let text = Writer::new(Kind::Text).finish();
    assert_eq!(
        class_names(&text).unwrap_err().to_string(),
        "a text model has no classes"
    );
    let mut writer = Writer::new(Kind::Image);
    writer.size("classes", MAX_CLASSES + 1).unwrap();
    assert!(matches!(
        class_names(&writer.finish()),
        Err(ArchiveError::TooLarge { .. })
    ));
}
```

:::

Why it is safe without building anything: `kind_of` checks the header, `Reader::new` re-checks it and the kind, `size` caps the count before any allocation, and every `text` read checks that its bytes exist. The function does not call `finish`, because it stops in the middle of the payload on purpose.
:::::

## 3. Debug failures that were actually observed {#debug}

Work on a scratch copy of your project. Move `tests/checkpoint_classes.rs` aside first, or expect it among the results. Make one change at a time, predict which tests fail, run `cargo test -p deriva-io -p deriva-cli --no-fail-fast`, compare, then restore the file. The failing sets below were observed, and continuous integration rechecks them (`npm run checkpoints:check`).

### A. Line numbers off by one {#bug-a}

In `crates/deriva-io/src/images.rs`, replace `reader.push(row, index + 4)?;` with `reader.push(row, index + 3)?;`.

::: details Observed failure and repair
Two tests failed, `headers_are_checked_line_by_line` and `every_row_must_agree_with_the_first`:

```text
  left: UnknownLabel { line: 4, label: "b" }
 right: UnknownLabel { line: 5, label: "b" }
```

and `Fields { line: 4, … }` against `Fields { line: 5, … }`. The first image is on line 4, after three header lines, so the index (from 0) needs 4 added. The reader still accepts and rejects the same files; only the reported location is wrong, and only tests that compare the exact error notice. (The first image's own field count is checked before `RowReader` with the literal line 4, which is why that error stays right.) Restore `+ 4`.
:::

### B. A limit that excludes itself {#bug-b}

In `crates/deriva-io/src/archive.rs`, replace `if value > limit {` with `if value >= limit {`.

::: details Observed failure and repair
Five tests failed: `a_reader_gives_back_what_the_writer_wrote` and `every_read_is_checked` (a size of 300 read with the limit 300), `a_huge_declared_network_is_refused_without_building_it` (the 32-pixel image sides now fail the size check instead of reaching the `Truncated` check), and two text-model tests whose sizes sit exactly at a limit:

```text
  left: "width is 4096, more than the limit of 4096"
 right: "parameter numbers is 6444064772, more than the limit of 4194304"
```

and `"context is 4096, more than the limit of 4096"`. The messages themselves show the bug: "4096, more than the limit of 4096". A limit is the largest value *accepted*. Restore `>`.
:::

### C. Dividing a constant feature by zero {#bug-c}

In `crates/deriva-io/src/scale.rs`, replace `{ 1.0 } else { std }` with `{ 0.0 } else { std }`.

::: details Observed failure and repair
Only `the_scaler_matches_part_four_bit_for_bit` failed: its data set with a constant column now gives a standard deviation of 0, the scaled column is $0/0$, and `apply` returns `NotFinite` (`Dataset::new` refuses non-finite features), so the test's `unwrap` panics. The round-trip tests pass, because their data has no constant column. Restore `1.0`, the rule Part IV uses.
:::

### D. Accepting trailing bytes {#bug-d}

In `crates/deriva-io/src/text_model.rs`, delete the line `reader.finish()?;` from `from_bytes`.

::: details Observed failure and repair
Only `damaged_files_are_refused` failed, at `assert!(matches!(TextModel::from_bytes(&long), Err(ArchiveError::TrailingBytes(1))))`: a file with one extra byte now loads. Every other damage is still caught, which is exactly why the trailing-byte rule needs its own test ([Theory 3 §5](../theory/03-file-formats-and-versioning#untrusted)). Restore the line.
:::

### E. Usage errors that look like failures {#bug-e}

In `crates/deriva-cli/src/error.rs`, replace `Self::Usage(_) => 2,` with `Self::Usage(_) => 1,`.

::: details Observed failure and repair
Two tests failed: `only_usage_errors_exit_with_2` in the library tests (`left: 1, right: 2`) and, through the real process, `usage_errors_exit_with_2_and_point_to_help` (`left: Some(1), right: Some(2)`). With the change, `main` also stops printing the `--help` hint, because it prints the hint only for status 2; the process test would have caught that next. Restore 2.
:::

### F. Six decimals {#bug-f}

In `crates/deriva-io/src/images.rs`, replace `text.push_str(&value.to_string());` with `text.push_str(&format!("{value:.6}"));`.

::: details Observed failure and repair
Three tests failed: `the_text_starts_with_a_versioned_header` (`"0.000000,1.000000,…"` instead of `"0,1,…"`), `reading_the_text_gives_back_the_same_bits` (1/3 and 1e-300 come back changed: 1e-300 becomes 0) and `noisy_values_survive_a_round_trip`. A model trained from such a file would see slightly different images, and the Part IX results would no longer be reproduced. Restore the default formatting ([Theory 3 §2](../theory/03-file-formats-and-versioning#text-or-binary)).
:::

## 4. Justify the architecture {#justify}

Explain why Part XI adds three crates instead of changing earlier ones; why the tabular file embeds the Part VII archive although that pulls in the GPU crate; why the CNN needs a `CnnSpec`; why the readers are strict; why the parser does not use `clap`; why model files refuse unknown versions instead of skipping unknown parts; and whether the public error enums should be `#[non_exhaustive]`.

::: details Reference reasoning
Earlier crates are published, verified lessons, and the product is generated from them, so Part XI builds on their public APIs and pays for it where they are closed (`Scaler`, build-then-overwrite loading). Reusing the Part VII archive keeps one verified definition of the MLP's layout; the GPU dependency costs nothing in this workspace, and splitting the engine is the remedy if it ever does. `Sequential` hides its layers behind trait objects, so the architecture must be kept as data, and building from the description at training time guarantees that the saved description is the one that was trained. Strict readers make bad data visible where it is, instead of in a worse model later. `clap` is the right tool for large programs; for eight subcommands, a tested parser of about 410 lines of code costs less than the dependencies and shows what such a library does. A model's weights can never be safely skipped, so "refuse unknown versions" is both simpler and honest; backward compatibility is kept by keeping old readers. `#[non_exhaustive]` would let a future release add error variants without a breaking change. The course's earlier enums do not use it, and nothing is published yet, so Part XI stays consistent; before a 1.0 release, adding it to `DataError`, `ArchiveError` and `CliError` would be a good idea (adding it later is itself a breaking change).
:::

## Completion criteria {#completion}

- [ ] I answered section 1 without the lessons and checked my answers.
- [ ] My `class_names` passes its tests and refuses what it should.
- [ ] I predicted the failing tests of at least four bugs before running them.
- [ ] I can defend each design decision of Part XI, including the ones I would change.

## Next {#next}

Part XI completes the course: the engine, its files and its program. The [roadmap](/course/roadmap) lists the course as a whole; revisit the experiments of earlier parts with `deriva` as your tool.

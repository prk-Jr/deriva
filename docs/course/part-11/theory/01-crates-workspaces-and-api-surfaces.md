---
track: theory
lesson: Part XI · Theory lesson 1
status: available
prerequisites:
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
  - text: Model Serialization
    link: /course/part-7/implementation/05-model-serialization
companions:
  - text: The Umbrella Crate
    link: /course/part-11/implementation/03-the-umbrella-crate
  - text: The Command-Line Program
    link: /course/part-11/implementation/04-the-command-line-program
---

# Crates, Workspaces and API Surfaces

<LessonMeta />

Ten parts built an engine as ten crates, each named after what it adds: `deriva-tensor`, `deriva-nn`, `deriva-vision` and so on. That suits learning, because every part adds one thing. It does not suit people who want to *use* the engine. They would need to know which of ten crates holds `Dataset` and which holds `Conv2d`. People who never write Rust cannot use it at all. Part XI turns the course's crates into a product: one crate to depend on, files to save models in, and a program to run from a terminal. This lesson covers the first of these. It explains how Cargo organizes code, what a crate's *public API* is, and how an umbrella crate gathers others behind one name without copying them. It also covers how version numbers promise compatibility.

## Learning objectives

- Distinguish a package, a crate, a library target and a binary target, and say which Deriva has where.
- Read Deriva's dependency graph and explain why it must have no cycles.
- Define a crate's public API, and explain why keeping fields private sometimes forces a copy (the Part XI `Scaler`).
- Explain how `pub use` re-exports work, why a re-exported type is the *same* type, and what a prelude is.
- State the semantic-versioning rules, including Cargo's rule for `0.y.z` versions, and give examples of breaking changes.
- Explain `rust-version` and why one crate's requirement spreads to the crates that depend on it.

## 1. From a course to a product {#product}

A **product** here means software that people other than its authors use without reading its source. For Deriva that means three new kinds of user:

| User | What they need | Part XI answer |
| --- | --- | --- |
| A Rust programmer | One dependency, one place to find names | the umbrella crate `deriva` with a `prelude` |
| Anyone with a terminal | Train and use models without writing code | the `deriva` command-line program |
| Both | Models that outlive the process that trained them | versioned model files in `deriva-io` |

None of this changes what the engine computes. The umbrella crate adds no code. The command-line program calls the same `fit`, `train_epoch` and `Transformer::train_step` that the earlier parts wrote. The [end-to-end lesson](../implementation/05-shipping-all-three-models) checks this: the program reproduces the Part VIII Iris results, the Part IX CNN results and the Part X language-model results digit for digit.

## 2. Packages, crates and targets {#targets}

You met these words in Part I. Here is how they apply to a product:

- A **[package](/glossary/n-r#package)** is a folder with a `Cargo.toml`. It has a name (`deriva-cli`), a version and dependencies.
- A **[crate](/glossary/a-c#crate)** is one unit the compiler builds: a tree of modules starting at a [crate root](/glossary/a-c#crate-root) file.
- A **target** is one crate that a package builds. A package may have at most one **library target** (normally `src/lib.rs`) and any number of **binary targets** (`src/main.rs`, or files listed under `[[bin]]`). Tests, examples and benchmarks are targets too.

A library is code for other code: it has no `main` and its public items can be used by other crates. A binary is a program: Cargo links it into an executable with a `main` function, which the operating system starts.

The command-line package uses both. Its `Cargo.toml` says:

```toml
[[bin]]
name = "deriva"
path = "src/main.rs"
```

The package is called `deriva-cli`, its library `deriva_cli` (Cargo replaces `-` with `_` in crate names), and its executable `deriva`. Keeping almost everything in the library and only a few lines in `main.rs` has a practical reason: the integration tests in `tests/` can call library functions directly, which they cannot do with a binary. Cargo also gives every integration test the path of each binary of its package in the environment variable `CARGO_BIN_EXE_<name>`, so tests can start the real program too. [Implementation lesson 4](../implementation/04-the-command-line-program) uses both kinds of test.

`cargo run -p deriva-cli -- train-tabular data.csv --out m.bin` builds and runs the binary. Everything after `--` goes to the program instead of to Cargo ([Theory 2 §3](./02-command-line-programs#arguments) explains why `--` means "stop reading options").

### The workspace {#workspace}

A **[workspace](/glossary/s-z#workspace)** is a set of packages built together, with one `Cargo.lock` and one `target/` folder. Deriva's root `Cargo.toml` is a [virtual manifest](/glossary/s-z#virtual-manifest) with `members = ["crates/*", "examples"]`. Because of that wildcard, Part XI adds three packages just by creating three folders. The root file never changes.

The workspace also shares settings. Each member writes `version.workspace = true`, so all crates have version `0.1.0` and move together. `[lints] workspace = true` applies the same lints everywhere, including `missing_docs`.

## 3. The dependency graph {#graph}

A crate's `[dependencies]` name the crates it uses. Drawing an arrow from each crate to each of its dependencies gives the **dependency graph**. Cargo requires it to be a [directed acyclic graph](/glossary/d-f#directed-acyclic-graph): if `a` depends on `b`, `b` must not depend, directly or indirectly, on `a`. The compiler builds a crate only after everything it depends on, so a cycle would have no possible order. This is the same [topological order](/glossary/s-z#topological-order) that the backward pass of Part II uses.

After Part XI the graph looks like this (arrows point to dependencies; Part I's `deriva-core` and Part II's `deriva-autograd` are used only by tests and the umbrella, so they are left out):

```text
deriva-cli ──► deriva (umbrella) ──► every course crate below
                    │
                    ▼
               deriva-io ──► deriva-engine ──► deriva-cpu, deriva-gpu, deriva-nn
                    │                                         │
                    ├──► deriva-vision ──► deriva-nn ─────────┤
                    └──► deriva-attention ──► deriva-nn ──► deriva-tensor
```

Two things to notice:

- **The program depends only on the umbrella.** `deriva-cli` names one dependency, `deriva`. It reaches `Dataset` as `deriva::prelude::Dataset` and the Part VII archive as `deriva::engine::model::Model`. If the course reorganized its crates, only the umbrella's re-exports would change.
- **`deriva-io` depends on `deriva-engine`, and so on `deriva-gpu` and `wgpu`.** That is the price of reusing the Part VII model archive for the MLP instead of inventing a new one. In this workspace the price is small, because every crate is compiled anyway. A project that wanted the file formats without GPU code would need to split the engine. [Implementation lesson 2](../implementation/02-saving-and-loading-models) records this trade-off.

## 4. The public API {#api-surface}

A crate's **public API** (its *API surface*) is everything another crate can name: `pub` items reachable through `pub` modules or re-exports, their `pub` fields and methods, and the traits they implement. Everything else is private and can change freely. Rust's visibility levels:

| Written | Visible to |
| --- | --- |
| (nothing) | the current module and its children |
| `pub(crate)` | the whole crate, but no other crate |
| `pub` | everyone who can reach the item's path |

Part XI uses all three. `deriva-io`'s comma-separated reader has a `RowReader` that the image reader shares, marked `pub(crate)`. It is a detail of how the crate is built, not something users should depend on.

Privacy protects **invariants**, rules that must always hold. Part IV's `Dataset` keeps its fields private so that no one can make a dataset whose label count differs from its row count. Privacy also has a cost, and Part XI meets it. Part IV's `Standardizer` keeps its means and standard deviations private, and offers only `fit` and `apply`. A saved model must store those statistics, because new rows need exactly the scaling the training rows had ([Theory 4 §6](./04-loading-and-validating-data#statistics-travel)). Part XI may not modify Part IV, so `deriva-io` has its own `Scaler`, computed with the same tensor operations in the same order. A test checks that the two give bit-identical results. That duplication is the price of a closed API. The usual fix, an accessor like `fn mean(&self) -> &Tensor`, would be a *minor* (non-breaking) addition to `deriva-nn` (§6).

## 5. Umbrella crates and re-exports {#umbrella}

A **re-export** makes an item available under a second path. In Rust it is written `pub use`:

```rust
pub use deriva_nn as nn;             // the whole crate, as the module `deriva::nn`
pub use deriva_tensor::{Tensor, Var}; // two items, as `deriva::Tensor` and `deriva::Var`
```

A re-export does not copy anything. `deriva::nn::Dataset` and `deriva_nn::Dataset` are two names for **one type**: a value made through one path can be passed to a function that names the other. This is what makes an umbrella crate work. An **umbrella crate** (also called a *facade*) has no code of its own; it depends on several crates and re-exports them under one name. The test `types_from_different_modules_fit_together` in [Implementation lesson 3](../implementation/03-the-umbrella-crate) checks the "one type" property. It builds a Part IV `Dataset`, passes it to the Part XI `Scaler`, and combines the result with a Part VII `Model`, all reached through `deriva::`.

### Preludes {#prelude}

A **prelude** is a module of the names most users need, meant to be imported all at once with a glob, `use deriva::prelude::*`. Rust's standard library has one, which is why `Vec`, `Option` and `String` need no `use`. A prelude trades explicitness for convenience. A glob import brings in names you did not write down. If two globs bring the same name, using it is an error. If a later version adds a name to the prelude, it can clash with one of yours. Two rules keep this manageable:

- **Curate.** List items one by one rather than re-exporting other preludes with more globs. Deriva's prelude names about 45 items and leaves rarely used or ambiguous ones, such as Part II's scalar `Value`, in their modules.
- **Prefer types and functions that appear together.** `Dataset`, `Adam`, `train_epoch` and `evaluate` appear in almost every training program, so they belong in the prelude. `confusion_matrix` does not.

### Alternatives not chosen {#umbrella-alternatives}

- **One big crate.** Merging everything into one crate would also give one name. It would lose the course's structure, in which each part's crate builds and tests on its own, and it would mean rewriting every earlier lesson.
- **Optional parts behind Cargo features.** A **feature** is a named switch in `Cargo.toml` that turns optional dependencies on or off. `deriva = { features = ["gpu"] }` could have made the GPU optional. It would gain nothing today, because `deriva-engine`, which `deriva-io` needs, always depends on `deriva-gpu`. Features are the natural next step if the engine is split.

## 6. Semantic versioning {#semver}

A version number such as `0.1.0` is a promise about compatibility. [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) writes it as MAJOR.MINOR.PATCH and says to increment

- MAJOR "when you make incompatible API changes",
- MINOR "when you add functionality in a backward compatible manner",
- PATCH "when you make backward compatible bug fixes".

It also says that "Major version zero (0.y.z) is for initial development. Anything MAY change at any time." Cargo is stricter and more useful. Its [SemVer Compatibility](https://doc.rust-lang.org/cargo/reference/semver.html) chapter says that `0.y.z` releases "can treat changes in 'y' as a major release, and 'z' as a minor release", because "only changes in the left-most non-zero component are considered incompatible". A dependency written `deriva = "0.1"` therefore accepts `0.1.7` but not `0.2.0`.

Whether a change is breaking depends on the public API (§4), not on how much code changed:

| Change to a public item | Kind |
| --- | --- |
| Add a new function, module or re-export | minor |
| Fix a bug without changing any signature | patch |
| Remove or rename a public item, or change its signature | major |
| Add a variant to a public `enum` | major, unless the enum is `#[non_exhaustive]` |

The enum row deserves a moment. Code that `match`es every variant of a public enum stops compiling when a variant is added, because the new variant is not covered. Cargo's chapter suggests marking an enum `#[non_exhaustive]` *when it is introduced*. That forces users to write a wildcard arm (`_ => …`), so new variants break nobody. Error enums are the typical case. Deriva's error enums (`DataError`, `ArchiveError`, `CliError`) are not marked, consistent with the earlier parts. For a published 1.0 crate they should be, and the [checkpoint](../practice/checkpoint) asks you to justify that.

**Format versions are a different promise.** A crate's version describes its API. The version stored in a *file* describes the file's layout. They change for different reasons. The next version of `deriva-io` could add a function (a minor change) and still write model files in format version 1. [Theory 3](./03-file-formats-and-versioning) covers file versions.

## 7. The minimum Rust version {#msrv}

`rust-version` in a manifest states the oldest compiler the crate supports. People call it the **MSRV** (minimum supported Rust version). Cargo refuses to build the crate with an older compiler and says why, instead of showing confusing errors. Deriva's workspace says 1.85. Part VII's engine and Part VI's GPU crate need 1.87, so they declare `rust-version = "1.87"`. A crate can never support an older compiler than its dependencies do. That is why `deriva-io`, `deriva` and `deriva-cli`, which all depend on the engine, also declare 1.87. The pinned toolchain in `rust-toolchain.toml` is newer still; the MSRV is a floor, not the version you build with.

## Key ideas {#key-ideas}

- A package can hold one library target and several binary targets. `deriva-cli` keeps its logic in a library, so tests can call it, and a short `main.rs` binary named `deriva`.
- Dependencies form an acyclic graph that Cargo builds in topological order. Part XI adds `deriva-io` (data and model files), the umbrella `deriva` and the program `deriva-cli` on top.
- The public API is everything other crates can name. Private fields protect invariants but can force duplication, as with the `Scaler` that mirrors Part IV's `Standardizer`.
- `pub use` re-exports one item under another path without copying it. An umbrella crate re-exports whole crates as modules and offers a short, curated prelude.
- Semantic versioning promises compatibility through MAJOR.MINOR.PATCH. Cargo treats the left-most non-zero part as major, so `0.1` → `0.2` is breaking. Adding a variant to an exhaustive public enum is a breaking change.
- `rust-version` is a floor that spreads upward: a crate needs at least what its dependencies need.

## Common misconceptions

- **"A re-export makes a copy of the type."** It adds a name. `deriva::nn::Dataset` *is* `deriva_nn::Dataset`.
- **"Version 0.1.0 means anything goes, so versions do not matter yet."** Cargo still treats `0.1.x` → `0.2.0` as breaking and will not upgrade across it automatically.
- **"Adding things is always safe."** Adding an enum variant, or a name to a glob-imported prelude, can break users' code.
- **"The crate version and the file format version are the same thing."** One describes code, the other describes bytes; each can change without the other.
- **"An umbrella crate makes programs bigger."** The compiler builds what the program depends on either way. The umbrella only adds names; it does not add code.

## Knowledge check

**Conceptual.** Why does `deriva-cli` have both `src/lib.rs` and `src/main.rs` instead of putting everything in `main.rs`?

**Mathematical.** A crate depends on `deriva = "0.1"`. Which of `0.1.0`, `0.1.9`, `0.2.0` and `1.0.0` can Cargo choose? Which would it choose for `deriva = "1.2"` among `1.2.0`, `1.9.3` and `2.0.0`?

**Programming.** `deriva-io` defines `pub enum Kind { Tabular, Image, Text }`. Version 0.1.1 adds `Audio`. Write a three-line user program that compiled with 0.1.0 and fails with 0.1.1. How would `#[non_exhaustive]` have prevented it?

**Investigation.** Run `cargo tree -p deriva-cli -e normal -i wgpu` in your workspace after Implementation lesson 4. The `-i` (invert) option prints the paths *to* `wgpu`: which crates bring it in?

::: details Answers

Integration tests can call a library's public functions but not a binary's, and they can run the binary through `CARGO_BIN_EXE_deriva`. A thin `main.rs` keeps both kinds of test possible. For `"0.1"`, Cargo can choose `0.1.0` or `0.1.9` (it picks the newest, `0.1.9`); `0.2.0` and `1.0.0` are incompatible. For `"1.2"`, `1.2.0` and `1.9.3` are compatible; `2.0.0` is not. A program that does `match kind { Kind::Tabular => 1, Kind::Image => 2, Kind::Text => 3 };` stops compiling, because `Kind::Audio` is not covered. With `#[non_exhaustive]` the compiler would have required a `_ =>` arm from the start. The inverted tree shows `wgpu` under `deriva-gpu`, which two crates depend on: the umbrella `deriva` (and so `deriva-cli`) directly, and `deriva-engine`, which `deriva-io` depends on. Removing the umbrella's `gpu` module alone would not remove `wgpu`. (A plain `cargo tree` hides it easily: repeated subtrees are printed once and marked `(*)`, and `--depth` cuts the rest.)
:::

## Completion criteria

- [ ] I can name Deriva's targets and say why the program has a library.
- [ ] I can draw the Part XI dependency graph and explain why it has no cycles.
- [ ] I can say what is in a crate's public API and what privacy costs.
- [ ] I can explain re-exports, umbrella crates and preludes, and their risks.
- [ ] I can apply the SemVer and Cargo `0.y.z` rules to concrete changes.
- [ ] I can explain why `rust-version` spreads to dependents.

## Next

Continue with [Command-Line Programs](./02-command-line-programs). The umbrella crate itself is built in [The Umbrella Crate](../implementation/03-the-umbrella-crate).

New terms from this lesson: [binary target](/glossary/a-c#binary-target), [library target](/glossary/g-m#library-target), [dependency graph](/glossary/d-f#dependency-graph), [public API](/glossary/n-r#public-api), [re-export](/glossary/n-r#re-export), [umbrella crate](/glossary/s-z#umbrella-crate), [prelude](/glossary/n-r#prelude), [semantic versioning](/glossary/s-z#semantic-versioning), [breaking change](/glossary/a-c#breaking-change), [minimum supported Rust version](/glossary/g-m#minimum-supported-rust-version).

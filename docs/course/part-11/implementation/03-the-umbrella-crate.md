---
track: implementation
lesson: Part XI · Implementation lesson 3
status: available
prerequisites:
  - text: Crates, Workspaces and API Surfaces
    link: /course/part-11/theory/01-crates-workspaces-and-api-surfaces
companions:
  - text: Saving and Loading Models
    link: /course/part-11/implementation/02-saving-and-loading-models
  - text: The Command-Line Program
    link: /course/part-11/implementation/04-the-command-line-program
---

# The Umbrella Crate

<LessonMeta />

Add the crate `deriva`: no code of its own, just every course crate under one name, and a prelude of the names most programs need. After this lesson a program depends on `deriva` alone, as the command-line program in the next lesson does. Continue in the workspace of [Saving and Loading Models](./02-saving-and-loading-models).

## Learning objective {#l3-objective}

Expose the whole engine through one dependency without copying anything, and show with a test that types reached through different modules of the umbrella are the same types.

## Before you start {#l3-before}

| Theory | Used for |
| --- | --- |
| [Packages, crates and targets](../theory/01-crates-workspaces-and-api-surfaces#targets) | A library-only package. |
| [The dependency graph](../theory/01-crates-workspaces-and-api-surfaces#graph) | Where the umbrella sits. |
| [Umbrella crates and re-exports](../theory/01-crates-workspaces-and-api-surfaces#umbrella) | `pub use … as …` and why it does not copy. |
| [Preludes](../theory/01-crates-workspaces-and-api-surfaces#prelude) | What goes in `deriva::prelude`, and what does not. |
| [The minimum Rust version](../theory/01-crates-workspaces-and-api-surfaces#msrv) | `rust-version = "1.87"`. |

Tools: no new third-party crate. The output below is the same on every platform.

## What you will build {#l3-build}

```text
crates/deriva/
  Cargo.toml
  src/lib.rs             re-exports and the prelude
  tests/umbrella.rs
  examples/deriva_tour.rs
```

**Overview only:** the modules `deriva::numerical`, `autograd`, `tensor`, `nn`, `cpu`, `gpu`, `engine`, `vision`, `attention` and `io`, one per course crate, and `deriva::prelude`.

## Step 1 — Cargo.toml {#l3-cargo}

One path dependency per course crate. The package is named `deriva`, so other crates write `deriva = { path = "../deriva" }` and refer to it as `deriva`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Ten path dependencies | Each course crate becomes reachable from this one. | [The dependency graph](../theory/01-crates-workspaces-and-api-surfaces#graph) |
| `rust-version = "1.87"` | The engine and GPU crates need it, so anything depending on them does. | [The minimum Rust version](../theory/01-crates-workspaces-and-api-surfaces#msrv) |

**Alternative not chosen.** *Cargo features to make parts optional*, for example `features = ["gpu"]`. Every useful configuration includes the engine for the model files, and the engine always pulls in the GPU crate, so a switch would turn nothing off ([Theory 1 §5](../theory/01-crates-workspaces-and-api-surfaces#umbrella-alternatives)).

::: code-group

```toml [crates/deriva/Cargo.toml]
[package]
name = "deriva"
description = "The Deriva deep-learning engine under one name: every course crate, re-exported."
version.workspace = true
edition.workspace = true
# deriva-engine and deriva-gpu need Rust 1.87, so everything that uses them does.
rust-version = "1.87"
license.workspace = true

# One path dependency per course crate. Nothing here adds code of its own.
[dependencies]
deriva-attention = { path = "../deriva-attention" }
deriva-autograd = { path = "../deriva-autograd" }
deriva-core = { path = "../deriva-core" }
deriva-cpu = { path = "../deriva-cpu" }
deriva-engine = { path = "../deriva-engine" }
deriva-gpu = { path = "../deriva-gpu" }
deriva-io = { path = "../deriva-io" }
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }
deriva-vision = { path = "../deriva-vision" }

[lints]
workspace = true
```

:::

## Step 2 — src/lib.rs {#l3-lib}

`pub use deriva_nn as nn;` makes the whole Part IV crate available as the module `deriva::nn`. Module names say what each part holds rather than repeating the `deriva-` prefix; Part I's crate becomes `numerical`, since a module called `core` would be confused with Rust's built-in `core` library. The table in the crate documentation maps modules to crates and course parts, and appears on the crate's front page in `cargo doc -p deriva --open`.

The prelude lists its items one by one ([Theory 1 §5](../theory/01-crates-workspaces-and-api-surfaces#prelude)): tensors and `Var`; layers, losses, optimizers and the training functions; the vision layers; the transformer, its configuration, vocabulary and generation; and the data readers and model files. Two kinds of names are left out on purpose. `Value` (Part II's scalar) would be ambiguous next to tensors, and Part VII's `Model` is a name too general for a glob import. Both stay one path away, as `deriva::autograd::Value` and `deriva::engine::model::Model`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub use crate_name as module;` | Re-exports a whole crate under a new module name. | [Umbrella crates and re-exports](../theory/01-crates-workspaces-and-api-surfaces#umbrella) |
| `pub mod prelude { pub use …; }` | A module meant for `use deriva::prelude::*`. | [Preludes](../theory/01-crates-workspaces-and-api-surfaces#prelude) |
| Intra-doc links `` [`nn`] `` and a doc test | The documentation links to each module, and its example compiles and runs with `cargo test`. | [Doc test](/glossary/d-f#doc-test) |

**Alternatives not chosen.**

- *`pub use deriva_nn::*;` at the top level.* Every name of every crate in one namespace: `deriva_tensor`, `deriva_nn` and `deriva_io` each have a module called `error`, which would collide, and readers could not tell where a name comes from.
- *Re-exporting each crate's own prelude.* The course crates do not have one, and globs of globs make clashes hard to trace.

::: code-group

```rust [crates/deriva/src/lib.rs]
//! # Deriva
//!
//! A deep-learning engine written from first principles in the Deriva
//! course. This crate adds no code of its own: it gathers the course's
//! crates under one name, so a program depends on `deriva` alone.
//!
//! | Module | Crate | What it holds | Course part |
//! | --- | --- | --- | --- |
//! | [`numerical`] | `deriva-core` | finite differences, gradient descent | I |
//! | [`autograd`] | `deriva-autograd` | scalar automatic differentiation | II |
//! | [`tensor`] | `deriva-tensor` | tensors and tensor autograd | III |
//! | [`nn`] | `deriva-nn` | layers, losses, optimizers, training | IV |
//! | [`cpu`] | `deriva-cpu` | parallel CPU kernels | V |
//! | [`gpu`] | `deriva-gpu` | GPU kernels through `wgpu` | VI |
//! | [`engine`] | `deriva-engine` | graphs, backends, the MLP archive | VII |
//! | [`vision`] | `deriva-vision` | convolution and pooling | IX |
//! | [`attention`] | `deriva-attention` | attention and transformers | X |
//! | [`io`] | `deriva-io` | data files and model files | XI |
//!
//! The [`prelude`] re-exports the names most programs need:
//!
//! ```
//! use deriva::prelude::*;
//!
//! let model = Sequential::mlp(&[2, 4, 3], Activation::Tanh, Init::Xavier, &mut Random::new(1))?;
//! let scores = model.forward(&Var::constant(Tensor::zeros(&[5, 2])?))?;
//! assert_eq!(scores.shape(), [5, 3]);
//! # Ok::<(), NnError>(())
//! ```

pub use deriva_attention as attention;
pub use deriva_autograd as autograd;
pub use deriva_core as numerical;
pub use deriva_cpu as cpu;
pub use deriva_engine as engine;
pub use deriva_gpu as gpu;
pub use deriva_io as io;
pub use deriva_nn as nn;
pub use deriva_tensor as tensor;
pub use deriva_vision as vision;

/// The types and functions most programs use, for `use deriva::prelude::*`.
///
/// It is a short, explicit list: names that clash or are rarely needed stay
/// in their modules (for example [`crate::autograd::Value`], the scalar
/// value of Part II, and [`crate::engine::model::Model`]).
pub mod prelude {
    pub use deriva_attention::{
        Decoding, Transformer, TransformerConfig, Vocabulary, generate, next_token_window,
    };
    pub use deriva_io::{
        ArchiveError, CnnLayer, CnnSpec, Columns, Corpus, DataError, ImageFile, ImageModel,
        ImageSet, Kind, Scaler, TabularModel, TextModel, kind_of, parse_table, read_image_file,
        read_images,
    };
    pub use deriva_nn::{
        Activation, Adam, AdamSettings, Dataset, Init, Layer, Linear, NnError, Optimizer, Random,
        Sequential, Sgd, SgdSettings, cross_entropy, evaluate, train_epoch,
    };
    pub use deriva_tensor::{Tensor, TensorError, Var};
    pub use deriva_vision::{AvgPool2d, Conv2d, Window};
}
```

:::

## Step 3 — tests/umbrella.rs {#l3-tests}

The first test reaches one result from Parts I, II, III, V and VI through the umbrella. The second checks the property that makes an umbrella work: types from different modules fit together. A Part IV `Dataset` goes into a Part XI `Scaler`, and the scaler and a Part VII `Model` go into a `TabularModel`, all named through `deriva::`. If `pub use` made copies, this would not compile. The GPU line names `Gpu::new` without calling it, because opening a device needs hardware; Part VI's tests do that.

::: code-group

```rust [crates/deriva/tests/umbrella.rs]
//! The umbrella's modules are the course crates themselves, not copies:
//! values made through one path work with functions reached through another.

use deriva::prelude::*;

#[test]
fn every_part_is_reachable_through_one_name() {
    // Part I: the derivative of x² at 3 is 6.
    let slope = deriva::numerical::central_difference(|x| x * x, 3.0, 1e-5).unwrap();
    assert!((slope - 6.0).abs() < 1e-8);

    // Part II: d/dx (x · x) at 3 is 6.
    let x = deriva::autograd::Value::new(3.0);
    let y = &x * &x;
    y.backward();
    assert_eq!(x.grad(), 6.0);

    // Parts III and V: the Part V kernel agrees with the Part III product.
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let product = deriva::cpu::matmul::matmul(&a, &a).unwrap();
    assert_eq!(product.to_vec(), a.matmul(&a).unwrap().to_vec());

    // Part VI: the constructor is reachable; opening a device (which needs
    // a GPU) is left to Part VI's own tests.
    let _open: fn() -> Result<deriva::gpu::Gpu, deriva::gpu::OpenError> = deriva::gpu::Gpu::new;
    assert_eq!(deriva::gpu::MAX_ELEMENTS, 1 << 20);
}

#[test]
fn types_from_different_modules_fit_together() {
    // A Part IV dataset, a Part XI scaler and a Part VII model archive.
    let data = Dataset::new(
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], &[2, 2]).unwrap(),
        vec![0, 1],
        2,
    )
    .unwrap();
    let scaler = Scaler::fit(&data).unwrap();
    let mlp = deriva::engine::model::Model::new(
        &[2, 3, 2],
        deriva::engine::model::HiddenActivation::Relu,
        Init::He,
        &mut Random::new(1),
    )
    .unwrap();
    let classes = vec!["a".to_string(), "b".to_string()];
    let model = TabularModel::new(classes, scaler, mlp).unwrap();
    let bytes = model.to_bytes().unwrap();
    assert_eq!(kind_of(&bytes).unwrap(), Kind::Tabular);

    // Part IX layers and Part X models through the prelude.
    let window = Window::new(4, 4, 3, 1, 1).unwrap();
    let conv = Conv2d::new(window, 1, 2, Init::He, &mut Random::new(2)).unwrap();
    assert_eq!(conv.parameter_count(), 9 * 2 + 2);
    let config = TransformerConfig {
        vocab: 3,
        dim: 4,
        heads: 1,
        layers: 1,
        hidden: 4,
        positions: true,
    };
    let transformer = Transformer::new(config, &mut Random::new(3)).unwrap();
    assert_eq!(transformer.forward(&[0, 2]).unwrap().shape(), [2, 3]);
}
```

:::

```sh
cargo test -p deriva
```

Two integration tests and the doc test pass.

## Step 4 — examples/deriva_tour.rs {#l3-example}

One line per part, with numbers you can check by hand: $d(x^2)/dx = 6$ at 3, $d(x^2+x)/dx = 7$, the square of a 2 × 2 matrix, a linear layer with chosen weights, the 80 parameters of an 8-filter 3 × 3 convolution ($9 \cdot 8 + 8$), and the 12,380 parameters of the Part X model from the formula of the previous lesson.

::: code-group

```rust [crates/deriva/examples/deriva_tour.rs]
//! One small result from each part of the course, all reached through the
//! single dependency `deriva`.

use std::error::Error;

use deriva::autograd::Value;
use deriva::numerical::central_difference;
use deriva::prelude::*;

fn main() -> Result<(), Box<dyn Error>> {
    // Part I: a finite-difference slope of x² at 3.
    let slope = central_difference(|x| x * x, 3.0, 1e-3)?;
    println!("numerical  d(x²)/dx at 3 ≈ {slope:.6}");

    // Part II: the exact derivative of x² + x by automatic differentiation.
    let x = Value::new(3.0);
    let y = &(&x * &x) + &x;
    y.backward();
    println!("autograd   d(x² + x)/dx at 3 = {}", x.grad());

    // Part III: a matrix product.
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    println!(
        "tensor     [[1, 2], [3, 4]]² = {:?}",
        a.matmul(&a)?.to_vec()
    );

    // Part IV: a linear layer with chosen weights.
    let layer = Linear::from_tensors(a.clone(), Tensor::vector(&[0.5, -0.5]))?;
    let out = layer.forward(&Var::constant(Tensor::from_vec(vec![1.0, 1.0], &[1, 2])?))?;
    println!("nn         [1, 1] · W + b = {:?}", out.value().to_vec());

    // Part IX: the size of a convolution layer.
    let conv = Conv2d::new(
        Window::new(8, 8, 3, 1, 1)?,
        1,
        8,
        Init::He,
        &mut Random::new(1),
    )?;
    println!(
        "vision     3×3 convolution, 8 filters: {} parameters",
        conv.parameter_count()
    );

    // Part X: the size of the character model, from its configuration.
    let config = TransformerConfig {
        vocab: 60,
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let count = deriva::io::text_model::parameter_count(&config).ok_or("too large")?;
    println!("attention  the Part X character model: {count} parameters");

    // Part XI: a table read from text.
    let table = parse_table("1,2,b\n3,4,a\n", false, Columns::Labeled)?;
    println!(
        "io         classes {:?}, {} rows",
        table.classes(),
        table.rows()
    );
    Ok(())
}
```

:::

::: code-group

```text [Output of: cargo run --quiet -p deriva --example deriva_tour]
numerical  d(x²)/dx at 3 ≈ 6.000000
autograd   d(x² + x)/dx at 3 = 7
tensor     [[1, 2], [3, 4]]² = [7.0, 10.0, 15.0, 22.0]
nn         [1, 1] · W + b = [4.5, 5.5]
vision     3×3 convolution, 8 filters: 80 parameters
attention  the Part X character model: 12380 parameters
io         classes ["a", "b"], 2 rows
```

:::

The Part I slope prints as `6.000000` because the central difference of a parabola is exact up to rounding ([Numerical Derivatives](/course/implementation/01-numerical-derivatives)).

## Experiments {#l3-experiments}

1. **A glob clash.** In a scratch example, write `use deriva::io::*;` and `use deriva::nn::*;`, then use `error::DataError::Empty`. The compiler answers ``error[E0659]: `error` is ambiguous`` with the note "ambiguous because of multiple glob imports of a name in the same module". Why does the prelude, which also comes from several crates, not have this problem?
2. **Documentation.** Run `cargo doc -p deriva --open` and follow the module table to `deriva::nn::Dataset`. Whose documentation do you see?
3. **Dependency tree.** Run `cargo tree -p deriva --depth 1`. How many direct dependencies does it list? Then run `cargo tree -p deriva --depth 2 --no-dedupe`. Which third-party crates appear one level further down, and under which course crates? You should find `rayon` under `deriva-cpu`, and `pollster` and the large `wgpu` under `deriva-gpu`. Without `--no-dedupe`, Cargo lists a crate's dependencies only where the crate first appears and marks later appearances with `(*)`. `deriva-gpu` first appears inside `deriva-engine`, where its dependencies would be at depth 3, below the limit, so `wgpu` is not shown at all.

## Common mistakes and debugging {#l3-mistakes}

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0432]: unresolved import `deriva::prelude::Value` `` | `Value` is not in the prelude. | Use `deriva::autograd::Value`. |

## Completion criteria {#l3-completion}

- [ ] `cargo test -p deriva` passes.
- [ ] I can explain why re-exported types are the same types, and point to the test that shows it.
- [ ] I can justify what is in the prelude and what is not.
- [ ] `cargo run --quiet -p deriva --example deriva_tour` prints the output above.

## Next {#l3-next}

[The Command-Line Program](./04-the-command-line-program) builds `deriva`, the program, on top of `deriva`, the crate.

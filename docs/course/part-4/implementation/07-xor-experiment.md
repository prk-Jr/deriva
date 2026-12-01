---
track: implementation
lesson: Part IV · Implementation lesson 7
status: available
prerequisites:
  - text: "What Is a Neuron?"
    link: /course/part-4/theory/01-what-is-a-neuron
  - text: "Activation Functions"
    link: /course/part-4/theory/03-activation-functions
  - text: "Layers and Networks"
    link: /course/part-4/theory/04-layers-and-networks
  - text: "Loss Functions"
    link: /course/part-4/theory/05-loss-functions
  - text: "Optimizers"
    link: /course/part-4/theory/06-optimizers
  - text: "Weight Initialization"
    link: /course/part-4/theory/09-weight-initialization
companions:
  - text: "What Is a Neuron?"
    link: /course/part-4/theory/01-what-is-a-neuron
---

# XOR Experiment

<LessonMeta />

Fit XOR, then separate the effects of nonlinearity and initialization through controlled variants. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Fit XOR, then separate the effects of nonlinearity and initialization through controlled variants.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [What Is a Neuron?](/course/part-4/theory/01-what-is-a-neuron) | Relate each weighted sum to the batch matrix calculation. |
| [Activation Functions](/course/part-4/theory/03-activation-functions) | Apply local nonlinear rules and preserve invalid numerical states. |
| [Layers and Networks](/course/part-4/theory/04-layers-and-networks) | Use trait objects and follow intermediate shapes through composition. |
| [Loss Functions](/course/part-4/theory/05-loss-functions) | Reduce predictions to a scalar with correct normalization and stable logits. |
| [Optimizers](/course/part-4/theory/06-optimizers) | Keep gradient buffers distinct from momentum and moment state. |
| [Weight Initialization](/course/part-4/theory/09-weight-initialization) | Sample reproducible weights at a justified scale with checked dimensions. |

Complete [Training Loop](/course/part-4/implementation/06-training-loop) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  examples/nn_xor.rs
```

**Overview only:** Existing model and training APIs; the new executable compares controlled XOR variants.

## Step 1 — Run and inspect

The XOR labels are [0,1,1,0]. The experiment deliberately trains and evaluates on all four truth-table rows: it demonstrates representation and optimization, not generalization. Do not describe this score as a held-out result.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `fn main() -> Result<(), Box<dyn Error>>`, `?` and `.into()` | Give typed model errors and the CLI message one return type at the program boundary. `?` converts and returns model errors. `format!` includes the unsupported input in the message, and `.into()` converts that string into a boxed error. | [Error handling](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `std::env::args`, `nth`, `unwrap_or_else` | Read one optional mode. With no argument, use the tanh-and-Xavier baseline. | [Command-line arguments](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `as_str` and `match` | Borrow the argument as a string slice and choose one activation and initialization pair. An unknown argument returns an error before building the model. | [String slices](/course/theory/08-rust-building-blocks#rust-collections-and-options), [patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Random::new(7)`, `Init::Xavier`, `Init::Zeros` | Start each run from the same random stream. The baseline and identity modes sample the same weight values. The zero mode keeps tanh and scales the same draws to zero. | [Randomness](/course/part-4/theory/09-weight-initialization#randomness), [symmetry](/course/part-4/theory/09-weight-initialization#symmetry) |
| `Sequential::mlp`, `Adam` and `FitSettings` | Build a fresh model and optimizer through the same code for each mode. Hold widths, Adam settings and the 250 full-batch updates fixed. Disabled patience gives every variant the same update budget. | [XOR](/course/part-4/theory/04-layers-and-networks#xor), [controlled comparisons](/course/part-4/theory/06-optimizers#comparison) |
| `evaluate`, `predictions`, `println!` | Show how cross-entropy changes during fitting, then print accuracy and the four class IDs in truth-table order. Loss can change while accuracy and predictions stay the same. | [Loss versus accuracy](/course/part-4/theory/05-loss-functions#metrics) |

Separate programs for each variant would duplicate the model and optimizer setup. An accidental change to widths, learning rate or epoch count in one program could then account for a difference attributed to the selected mode. Giving the identity run a different seed would change both its activation and its starting weights, so differences in final loss would no longer isolate the activation. The zero mode changes initialization and keeps tanh.

Separate fallback conditions could accept a misspelling and label the result with a mode that never ran. The match groups the two settings in each supported case and rejects all other values. A dedicated command-line error enum would add a type for one diagnostic here.

::: code-group

```rust [crates/deriva-nn/examples/nn_xor.rs]
//! XOR separates nonlinear capacity from optimization.
use std::error::Error;

use deriva_nn::metrics::predictions;
use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Sequential,
    evaluate, fit,
};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), Box<dyn Error>> {
    let variant = std::env::args().nth(1).unwrap_or_else(|| "tanh".into());
    let (activation, init) = match variant.as_str() {
        "tanh" => (Activation::Tanh, Init::Xavier),
        "identity" => (Activation::Identity, Init::Xavier),
        "zeros" => (Activation::Tanh, Init::Zeros),
        other => {
            return Err(
                format!("unknown XOR mode '{other}' (use tanh, identity, or zeros)").into(),
            );
        }
    };
    let data = Dataset::new(
        Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])?,
        vec![0, 1, 1, 0],
        2,
    )?;
    let mut random = Random::new(7);
    let model = Sequential::mlp(&[2, 8, 2], activation, init, &mut random)?;
    let mut optimizer = Adam::new(
        model.parameters(),
        AdamSettings {
            learning_rate: 0.03,
            ..AdamSettings::default()
        },
    )?;
    println!(
        "variant: {variant}; before loss: {:.6}",
        evaluate(&model, &data)?.loss
    );
    let settings = FitSettings {
        epochs: 250,
        batch_size: 4,
        patience: None,
    };
    fit(&model, &mut optimizer, &data, &data, settings, &mut random)?;
    let result = evaluate(&model, &data)?;
    let logits = model.forward(&Var::constant(data.features().clone()))?;
    println!(
        "after loss: {:.6}; accuracy: {:.3}",
        result.loss, result.accuracy
    );
    println!("predictions: {:?}", predictions(&logits.value())?);
    Ok(())
}
```

:::

Run from the learner workspace root:

```bash
cargo test -p deriva-nn
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run --quiet --example nn_xor
```

::: code-group

```text [Output of: cargo run --quiet --example nn_xor]
variant: tanh; before loss: 0.692588
after loss: 0.000323; accuracy: 1.000
predictions: [0, 1, 1, 0]
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/data.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/edge_cases.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `tests/loss.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/optimizer.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/training.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Run `cargo run --quiet --example nn_xor -- identity` and `cargo run --quiet --example nn_xor -- zeros`. Predict each outcome first. Measured reference outputs and their interpretation are in [Training Experiments](/course/part-4/practice/experiments).

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

The identity model cannot represent the nonlinear decision boundary XOR needs. The all-zero model is a dead start: zero hidden activations and output weights block both weight gradients, and the balanced full batch cancels the output bias gradient. With every gradient zero, Adam leaves the parameters and loss unchanged. The [MLP symmetry test](/course/part-4/implementation/03-multilayer-perceptron#step-3-—-tests-sequential-rs) uses equal nonzero weights to show that hidden units can receive equal gradients even when the gradients flow. Accuracy alone can hide loss differences.

Run `cargo run --quiet --example nn_xor -- bogus` to check how the example handles an unsupported name. The command exits with status 1 before training and prints:

> `Error: "unknown XOR mode 'bogus' (use tanh, identity, or zeros)"`

Use one of the listed names to select a variant. Run without an argument for the seeded `tanh` baseline.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [First Classification Model](/course/part-4/implementation/08-first-classification-model).

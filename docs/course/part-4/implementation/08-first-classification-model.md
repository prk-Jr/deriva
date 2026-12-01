---
track: implementation
lesson: Part IV · Implementation lesson 8
status: available
prerequisites:
  - text: "Training and Evaluation"
    link: /course/part-4/theory/07-training-and-evaluation
  - text: "Overfitting and Regularization"
    link: /course/part-4/theory/08-overfitting-and-regularization
  - text: "Weight Initialization"
    link: /course/part-4/theory/09-weight-initialization
companions:
  - text: "Training and Evaluation"
    link: /course/part-4/theory/07-training-and-evaluation
---

# First Classification Model

<LessonMeta />

Run a three-class experiment with distinct training, validation and test data and preprocessing fitted on training rows only. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Run a three-class experiment with distinct training, validation and test data and preprocessing fitted on training rows only.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Training and Evaluation](/course/part-4/theory/07-training-and-evaluation) | Order minibatch updates and reserve validation/test data correctly. |
| [Overfitting and Regularization](/course/part-4/theory/08-overfitting-and-regularization) | Implement coupled decay and parameter-only early stopping with stated limitations. |
| [Weight Initialization](/course/part-4/theory/09-weight-initialization) | Sample reproducible weights at a justified scale with checked dimensions. |

Complete [XOR Experiment](/course/part-4/implementation/07-xor-experiment) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  examples/nn_classification.rs
```

**Overview only:** Existing model and training APIs; the new executable reserves test data until selection finishes.

## Step 1 — Run and inspect

The model sees 108 training rows. Validation chooses the best epoch; the 36 test rows are used only after that choice. One deterministic split does not estimate uncertainty: repeat with other seeds and report the distribution before claiming generalization.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `fn main() -> Result<(), NnError>` and `?` | Surface generation, preprocessing, fitting and evaluation failures through the same return type. | [Error handling](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| Three seeded `Random` instances | Give noise, split order and model initialization separate starting states. The model stream continues into batch shuffling. | [Reproducibility](/course/part-4/theory/07-training-and-evaluation#reproducibility) |
| `Standardizer::fit` and `apply` | Fit column means and scales on the 108 training rows. Apply those same statistics to each split so every row reaches the model in the same feature coordinates. | [Standardization](/course/part-4/theory/07-training-and-evaluation#standardization) |
| `fit`, `FitSettings`, `min_by`, `total_cmp`, `unwrap` | Restore the best parameters with patience enabled and report the epoch of minimum recorded validation loss. Successful fitting with a positive epoch budget produces at least one finite validation record. | [Early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping), [comparison primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `Var::constant` and `predictions` | Reuse the layer's forward interface for fixed test features. Read the resulting logits as values for argmax without calling backward. | [Evaluation](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `evaluate`, `confusion_matrix`, `println!` | Report loss and accuracy under the same restored model on each split. Row totals in the test confusion matrix show how many test examples belong to each true class. Off-diagonal cells identify which labels were confused. | [Loss versus accuracy](/course/part-4/theory/05-loss-functions#metrics), [metrics implementation](/course/part-4/implementation/06-training-loop) |

Using the data generator's stream for splitting and initialization would couple the later draws to how many noise samples the generator consumes. Fitting a scaler separately on each split would give the model different centering and scale at evaluation. Fitting once on all rows would leak validation and test statistics into training.

Wrapping test features with `Var::new` would mark them as eligible for gradients even though this forward pass only needs scores. Reporting test accuracy alone would miss which classes the split contains and where errors occur. For this run, the diagonal entries show how many test rows were correctly assigned to each of the three classes.

::: code-group

```rust [crates/deriva-nn/examples/nn_classification.rs]
//! A reproducible three-class experiment with untouched test data.
use deriva_nn::metrics::{confusion_matrix, predictions};
use deriva_nn::synthetic::spirals;
use deriva_nn::{
    Activation, Adam, AdamSettings, FitSettings, Init, Layer, NnError, Random, Sequential,
    Standardizer, evaluate, fit,
};
use deriva_tensor::Var;
fn main() -> Result<(), NnError> {
    let data = spirals(60, 3, 0.03, &mut Random::new(11))?;
    let parts = data.split(&[108, 36, 36], &mut Random::new(12))?;
    let scaler = Standardizer::fit(&parts[0])?;
    let train = scaler.apply(&parts[0])?;
    let validation = scaler.apply(&parts[1])?;
    let test = scaler.apply(&parts[2])?;
    let mut random = Random::new(13);
    let model = Sequential::mlp(&[2, 16, 16, 3], Activation::Tanh, Init::Xavier, &mut random)?;
    let mut optimizer = Adam::new(
        model.parameters(),
        AdamSettings {
            learning_rate: 0.02,
            ..AdamSettings::default()
        },
    )?;
    let settings = FitSettings {
        epochs: 120,
        batch_size: 27,
        patience: Some(20),
    };
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )?;
    let best = records
        .iter()
        .min_by(|a, b| a.validation.loss.total_cmp(&b.validation.loss))
        .unwrap();
    println!(
        "rows: train {}, validation {}, test {}",
        train.examples(),
        validation.examples(),
        test.examples()
    );
    println!("epochs: {}; best epoch: {}", records.len(), best.epoch);
    for (name, dataset) in [
        ("train", &train),
        ("validation", &validation),
        ("test", &test),
    ] {
        let result = evaluate(&model, dataset)?;
        println!(
            "{name}: loss {:.6}; accuracy {:.3}",
            result.loss, result.accuracy
        );
    }
    let logits = model.forward(&Var::constant(test.features().clone()))?;
    let predicted = predictions(&logits.value())?;
    println!(
        "test confusion: {:?}",
        confusion_matrix(&predicted, test.labels(), test.classes())?
    );
    Ok(())
}
```

:::

Run from the learner workspace root:

```bash
cargo test -p deriva-nn
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run --quiet --example nn_classification
```

::: code-group

```text [Output of: cargo run --quiet --example nn_classification]
rows: train 108, validation 36, test 36
epochs: 66; best epoch: 46
train: loss 0.034160; accuracy 0.991
validation: loss 0.030196; accuracy 0.972
test: loss 0.032812; accuracy 1.000
test confusion: [[11, 0, 0], [0, 11, 0], [0, 0, 14]]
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

Change initialization seed 13 while retaining data seeds 11 and 12. Then keep initialization fixed and change split seed 12. Record best epoch, validation loss and final test accuracy separately; do not select settings using the best test score.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

Do not refit preprocessing on validation or test data. Compare the restored model to the best validation record, not necessarily the final record. The reported test score belongs to one small synthetic sample.

Change the split sizes in `examples/nn_classification.rs` from `[108, 36, 36]` to `[108, 36, 37]` and run `cargo run --quiet --example nn_classification`. The requested split is one row too large:

> `Error: NotEnoughExamples { requested: 181, available: 180 }`

The generator gives 60 examples for each of three classes. Restore the original split sizes to use exactly 180 rows.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Complete the [Neural Network Exercises](/course/part-4/practice/exercises), [Training Experiments](/course/part-4/practice/experiments) and [Part IV Checkpoint](/course/part-4/practice/checkpoint).

---
track: implementation
lesson: Part XII · Implementation lesson 6
status: available
prerequisites:
  - text: Batch Normalization in Code
    link: /course/part-12/implementation/05-batch-normalization
  - text: MLP versus CNN
    link: /course/part-9/implementation/05-mlp-versus-cnn
  - text: A Character Language Model
    link: /course/part-10/implementation/05-character-language-model
companions:
  - text: Part XII Experiments
    link: /course/part-12/practice/experiments
---

# Measuring the Techniques

<LessonMeta />

Four experiments on data already in the course:

- **E1:** dropout on Part IX's MLP, which overfits;
- **E2:** batch and layer normalization in a deep MLP;
- **E3:** learning-rate schedules on Part X's character model;
- **E4:** gradient clipping at learning rates that are too high.

Each experiment first reproduces a number an earlier part published, which shows the harness is the same harness. Then it changes one thing. The last step adds `deriva-train` to the umbrella crate `deriva`. Continue in the workspace of [Batch Normalization in Code](/course/part-12/implementation/05-batch-normalization).

## Learning objective {#l6-objective}

Run four experiments whose settings were written down before the first run, and report their results as found, including the ones that went against the prediction. Then make the new crate reachable through `deriva::train` and the prelude.

## Before you start {#l6-before}

| Theory or lesson | Used for |
| --- | --- |
| [Part IX's experiment](/course/part-9/implementation/05-mlp-versus-cnn#capstone-settings) | E1's data, model, optimizer and seeds. |
| [Part X's language model](/course/part-10/implementation/05-character-language-model) | E3's text, model, batches and seeds. |
| [Dropout and Training Modes](/course/part-12/theory/04-dropout-and-training-modes) | Predictions for E1. |
| [Batch Normalization](/course/part-12/theory/05-batch-normalization) | Predictions for E2. |
| [Learning-Rate Schedules](/course/part-12/theory/02-learning-rate-schedules) and [Clipping](/course/part-12/theory/03-exploding-gradients-and-clipping) | Predictions for E3 and E4. |
| [Crates, Workspaces and API Surfaces](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#umbrella) | The umbrella crate's re-exports. |

Every experiment runs in release mode, as in Parts IX to XI. The trained numbers depend on the last bits of `exp`, `ln` and `cos`, so the recorded outputs are compared on macOS only. They were recorded with Rust 1.99.1 on an Apple M3.

## What you will build {#l6-build}

```text
crates/deriva-train/
  Cargo.toml                         (replaced) two dev-dependencies
  examples/train_dropout_shapes.rs   E1
  examples/train_normalization.rs    E2
  examples/train_schedule_lm.rs      E3
  examples/train_clipping.rs         E4
crates/deriva/
  Cargo.toml                         (replaced) depends on deriva-train
  src/lib.rs                         (replaced) the train module and prelude items
  tests/train.rs                     new
```

## Step 1 — Cargo.toml {#l6-cargo}

The experiments use Part IX's shape images and Part X's transformer and layer norm. They are **dev-dependencies**, available to examples and tests but not to the library, so a program that depends on `deriva-train` does not pull them in.

::: code-group

```toml [crates/deriva-train/Cargo.toml]
[package]
name = "deriva-train"
description = "Learning-rate schedules, gradient clipping, dropout, batch normalization and a gather-based loss for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }

[dev-dependencies]
deriva-attention = { path = "../deriva-attention" }
deriva-core = { path = "../deriva-core" }
deriva-vision = { path = "../deriva-vision" }

[lints]
workspace = true
```

:::

## Step 2 — E1: dropout on an MLP that overfits {#l6-e1}

**Question.** Part IX's MLP reached a training loss of 0.0170 but classified only 58% of fresh images at the positions it trained on. Does dropout after its 19 hidden units narrow that gap?

**Settings, fixed in advance:**

- Part IX's data, model (64-19-4, relu, He, model seed 7) and training (Adam 0.01, batches of 20, 30 epochs);
- dropout after the hidden activation with rates 0, 0.1, 0.3 and 0.5, dropout seed 11;
- a new **validation set** of 200 images at the seen positions, data seed 4, for choosing a rate. The two test sets only report.

**Prediction.** A higher training loss with every rate above 0. Possibly better seen-position results. No help at unseen positions, because dropout gives no translation invariance.

The dropout layer has its own generator, and the linear layers are built in the order `Sequential::mlp` uses. The rate-0 arm is therefore Part IX's MLP bit for bit. Its line must show 0.0170, 0.580 and 0.225.

::: code-group

```rust [crates/deriva-train/examples/train_dropout_shapes.rs]
//! Experiment E1: does dropout reduce the overfitting of Part IX's MLP?
//! Same data, model, optimizer and seeds as Part IX lesson 5, with dropout
//! after the hidden layer and a validation set for choosing the rate.

use std::env;
use std::error::Error;

use deriva_nn::{
    Activation, Adam, AdamSettings, Init, Layer, Linear, Random, Sequential, evaluate, train_epoch,
};
use deriva_train::{Dropout, Mode};
use deriva_vision::shapes::{SIDE, shape_images};

const NOISE: f64 = 0.25;
const MODEL_SEED: u64 = 7;
const DROPOUT_SEED: u64 = 11;
const EPOCHS: usize = 30;
const BATCH: usize = 20;
const RATES: [f64; 4] = [0.0, 0.1, 0.3, 0.5];

/// Part IX's MLP, 64-19-4, with dropout after the hidden activation.
/// `Linear::new` is called in the same order as `Sequential::mlp`, and the
/// dropout layer has its own generator, so the weights equal Part IX's.
fn mlp(rate: f64, mode: &Mode, random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Linear::new(SIDE * SIDE, 19, Init::He, random)?),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(rate, mode, DROPOUT_SEED)?),
        Box::new(Linear::new(19, 4, Init::He, random)?),
    ]))
}

fn main() -> Result<(), Box<dyn Error>> {
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => MODEL_SEED,
    };
    let train = shape_images(150, 0..=2, NOISE, &mut Random::new(1))?;
    let seen = shape_images(50, 0..=2, NOISE, &mut Random::new(2))?;
    let unseen = shape_images(50, 3..=5, NOISE, &mut Random::new(3))?;
    let validation = shape_images(50, 0..=2, NOISE, &mut Random::new(4))?;
    println!(
        "model seed {seed}; Adam 0.01, batch {BATCH}, {EPOCHS} epochs; validation: data seed 4"
    );
    println!("rate | train loss | validation loss, acc | seen loss, acc | unseen loss, acc");
    for rate in RATES {
        let mode = Mode::new();
        let mut random = Random::new(seed);
        let model = mlp(rate, &mode, &mut random)?;
        let settings = AdamSettings {
            learning_rate: 0.01,
            ..AdamSettings::default()
        };
        let mut adam = Adam::new(model.parameters(), settings)?;
        let mut loss = f64::NAN;
        for _ in 0..EPOCHS {
            loss = mode.training(|| train_epoch(&model, &mut adam, &train, BATCH, &mut random))?;
        }
        let [v, s, u] = [&validation, &seen, &unseen].map(|set| evaluate(&model, set));
        let (v, s, u) = (v?, s?, u?);
        println!(
            "{rate:.1}  | {loss:.4}     | {:.4}, {:.3}        | {:.4}, {:.3}  | {:.4}, {:.3}",
            v.loss, v.accuracy, s.loss, s.accuracy, u.loss, u.accuracy
        );
        if rate == 0.5 {
            // Forgetting evaluation mode: every evaluation draws new masks.
            let again = mode.training(|| -> Result<[f64; 2], Box<dyn Error>> {
                Ok([
                    evaluate(&model, &seen)?.accuracy,
                    evaluate(&model, &seen)?.accuracy,
                ])
            })?;
            println!(
                "rate 0.5 evaluated in training mode, twice: seen accuracy {:.3}, then {:.3}",
                again[0], again[1]
            );
        }
    }
    Ok(())
}
```

:::

```bash
cargo run --release --quiet --example train_dropout_shapes
```

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example train_dropout_shapes]
model seed 7; Adam 0.01, batch 20, 30 epochs; validation: data seed 4
rate | train loss | validation loss, acc | seen loss, acc | unseen loss, acc
0.0  | 0.0170     | 1.3944, 0.625        | 1.4993, 0.580  | 5.1337, 0.225
0.1  | 0.1751     | 1.3471, 0.600        | 1.3658, 0.570  | 5.2491, 0.210
0.3  | 0.3943     | 1.1374, 0.590        | 1.0974, 0.585  | 4.4071, 0.195
0.5  | 0.6451     | 1.0284, 0.550        | 0.9544, 0.610  | 3.0119, 0.190
rate 0.5 evaluated in training mode, twice: seen accuracy 0.560, then 0.540
```

:::

**What it shows:**

- **The anchor holds.** Rate 0 prints Part IX's numbers exactly.
- **Dropout regularizes.** The training loss rises from 0.0170 to 0.6451 as the rate goes from 0 to 0.5. That loss is the last epoch's, measured inside `mode.training`, so dropout is active in it. In evaluation mode the same rate-0.5 network has a training loss of 0.3132 (practice experiment [E7](/course/part-12/practice/experiments#e7-unscaled)), still well above rate 0's.
- **Loss and accuracy disagree.** Validation loss falls steadily, from 1.3944 to 1.0284, while validation *accuracy* falls too, from 0.625 to 0.550. Choosing a rate by validation loss picks 0.5, and choosing by accuracy picks 0. The selection criterion was not fixed before this run, so both are reported. The lower loss with no better accuracy means the network became less confident in its wrong answers, rather than right more often.
- **No help at unseen positions,** as predicted. Unseen accuracy stays near the 25% of guessing, while the unseen loss falls overall (it rises slightly at rate 0.1).
- **Forgetting evaluation mode** gives two different accuracies, 0.560 and 0.540, for the same network on the same images.

One model seed is one sample. Over model seeds 1 to 10 (practice experiment [E1-seeds](/course/part-12/practice/experiments#e1-seeds)), the mean validation loss fell from 1.490 at rate 0 to 1.106 at rate 0.5. Mean validation accuracy fell from 0.609 to 0.547, and mean unseen accuracy stayed between 0.226 and 0.232. Seed 7 is not a typical seed. Its rate-0.5 validation loss (1.0284) is the lowest of the ten, and its seen-position accuracy rises with dropout (0.580 to 0.610), while the ten-seed mean falls (0.590 to 0.559).

## Step 3 — E2: normalization in a deep MLP {#l6-e2}

**Question.** Six hidden layers of 32 relu units, trained with SGD. Does normalizing after each linear layer let the network train at higher learning rates? Does it matter whether the normalization is over the batch (batch norm) or over the features of each example (layer norm)?

**Settings, fixed in advance:**

- spirals, 3 classes, noise 0.2, 300 training points (data seed 1) and 300 validation points (seed 2);
- He initialization, model seed 7;
- SGD with momentum 0.9, batches of 30, 40 epochs, rates 0.01, 0.03, 0.1 and 0.3.

The loop is Part IV's `train_epoch` inside the mode's training scope. A run whose loss stops being finite reports its epoch.

**Prediction.** The normalized networks tolerate the higher rates better. It is not known by how much on a problem this small.

Then, for the batch-normalized network trained at rate 0.1, the validation accuracy is measured with batches of 2, 8, 32 and 300 in both modes. This uses a fixed shuffled order (seed 5), because the spirals list their points class by class. Evaluation mode is measured first. The running statistics are snapshotted before and restored after every training-mode batch, because a training-mode pass updates them.

::: code-group

```rust [crates/deriva-train/examples/train_normalization.rs]
//! Experiment E2: no normalization, batch normalization and layer
//! normalization in a deep MLP on spirals, at four learning rates; then how
//! a batch-normalized network's predictions depend on the batch.

use std::error::Error;

use deriva_attention::LayerNorm;
use deriva_nn::metrics::{accuracy, predictions};
use deriva_nn::{
    Activation, Dataset, Init, Layer, Linear, NnError, Random, Sequential, Sgd, SgdSettings,
    evaluate, train_epoch,
};
use deriva_tensor::Var;
use deriva_train::{BatchNorm, BatchNormSettings, Mode, RunningStats};

const WIDTH: usize = 32;
const HIDDEN_LAYERS: usize = 6;
const EPOCHS: usize = 40;
const BATCH: usize = 30;
const RATES: [f64; 4] = [0.01, 0.03, 0.1, 0.3];

#[derive(Clone, Copy, PartialEq)]
enum Norm {
    None,
    Batch,
    Layer,
}

/// 2 -> 32 x 6 -> 3 with relu; the normalization follows each hidden linear
/// layer. Returns the batch-norm statistics handles too.
fn network(
    norm: Norm,
    mode: &Mode,
    random: &mut Random,
) -> Result<(Sequential, Vec<RunningStats>), NnError> {
    let mut layers: Vec<Box<dyn Layer>> = Vec::new();
    let mut stats = Vec::new();
    let mut inputs = 2;
    for _ in 0..HIDDEN_LAYERS {
        layers.push(Box::new(Linear::new(inputs, WIDTH, Init::He, random)?));
        match norm {
            Norm::None => {}
            Norm::Batch => {
                let layer = BatchNorm::new(WIDTH, mode, BatchNormSettings::default())?;
                stats.push(layer.stats());
                layers.push(Box::new(layer));
            }
            Norm::Layer => layers.push(Box::new(LayerNorm::new(WIDTH, 1e-5)?)),
        }
        layers.push(Box::new(Activation::Relu));
        inputs = WIDTH;
    }
    layers.push(Box::new(Linear::new(WIDTH, 3, Init::He, random)?));
    Ok((Sequential::new(layers), stats))
}

/// Trains; returns the validation evaluation, or the epoch where the loss
/// stopped being finite.
fn train(
    model: &Sequential,
    mode: &Mode,
    rate: f64,
    sets: [&Dataset; 2],
    random: &mut Random,
) -> Result<Result<(f64, f64), usize>, NnError> {
    let settings = SgdSettings {
        learning_rate: rate,
        momentum: 0.9,
        weight_decay: 0.0,
    };
    let mut sgd = Sgd::new(model.parameters(), settings)?;
    for epoch in 1..=EPOCHS {
        match mode.training(|| train_epoch(model, &mut sgd, sets[0], BATCH, random)) {
            Ok(_) => {}
            Err(NnError::NotFinite { .. }) => return Ok(Err(epoch)),
            Err(other) => return Err(other),
        }
    }
    match mode.evaluating(|| evaluate(model, sets[1])) {
        Ok(e) => Ok(Ok((e.loss, e.accuracy))),
        Err(NnError::NotFinite { .. }) => Ok(Err(EPOCHS)),
        Err(other) => Err(other),
    }
}

/// Accuracy over `data` in batches of `size`, in training or evaluation mode.
/// The running statistics are restored after every training-mode batch.
fn batched_accuracy(
    model: &Sequential,
    mode: &Mode,
    stats: &[RunningStats],
    data: &Dataset,
    size: usize,
    training: bool,
) -> Result<f64, NnError> {
    let mut predicted = Vec::new();
    let rows: Vec<usize> = (0..data.examples()).collect();
    for chunk in rows.chunks(size) {
        let batch = Var::constant(data.subset(chunk)?.features().clone());
        let logits = if training {
            let saved: Vec<_> = stats.iter().map(RunningStats::snapshot).collect();
            let logits = mode.training(|| model.forward(&batch))?;
            for (s, snapshot) in stats.iter().zip(saved) {
                s.restore(snapshot)?;
            }
            logits
        } else {
            mode.evaluating(|| model.forward(&batch))?
        };
        predicted.extend(predictions(&logits.value())?);
    }
    accuracy(&predicted, data.labels())
}

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the model seed, for experiments.
    let seed: u64 = match std::env::args().nth(1) {
        Some(text) => text.parse()?,
        None => 7,
    };
    let train_set = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(1))?;
    let validation = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(2))?;
    println!(
        "spirals: train {}, validation {}; MLP 2-{WIDTH}x{HIDDEN_LAYERS}-3, relu, He",
        train_set.examples(),
        validation.examples()
    );
    println!(
        "SGD momentum 0.9, batch {BATCH}, {EPOCHS} epochs, model seed {seed}; validation loss / accuracy"
    );
    print!("{:<8}", "rate");
    for name in ["none", "batch norm", "layer norm"] {
        print!("{name:>18}");
    }
    println!();
    let mut kept = None;
    for rate in RATES {
        print!("{rate:<8}");
        for norm in [Norm::None, Norm::Batch, Norm::Layer] {
            let mode = Mode::new();
            let mut random = Random::new(seed);
            let (model, stats) = network(norm, &mode, &mut random)?;
            match train(&model, &mode, rate, [&train_set, &validation], &mut random)? {
                Ok((loss, acc)) => print!("{:>18}", format!("{loss:.4} / {acc:.3}")),
                Err(epoch) => print!("{:>18}", format!("not finite ({epoch})")),
            }
            if norm == Norm::Batch && rate == 0.1 {
                kept = Some((model, mode, stats));
            }
        }
        println!();
    }

    // The batch-normalized network trained at rate 0.1, in a fixed shuffled
    // order: spirals lists the points class by class.
    let (model, mode, stats) = kept.expect("rate 0.1 is in the list");
    let mut order: Vec<usize> = (0..validation.examples()).collect();
    Random::new(5).shuffle(&mut order);
    let shuffled = validation.subset(&order)?;
    println!("batch norm, rate 0.1: validation accuracy by batch size");
    for size in [2, 8, 32, 300] {
        let eval = batched_accuracy(&model, &mode, &stats, &shuffled, size, false)?;
        let train = batched_accuracy(&model, &mode, &stats, &shuffled, size, true)?;
        println!("  batch {size:>3}: evaluation mode {eval:.3}, training mode {train:.3}");
    }
    Ok(())
}
```

:::

```bash
cargo run --release --quiet --example train_normalization
```

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example train_normalization]
spirals: train 300, validation 300; MLP 2-32x6-3, relu, He
SGD momentum 0.9, batch 30, 40 epochs, model seed 7; validation loss / accuracy
rate                  none        batch norm        layer norm
0.01        0.6535 / 0.693    0.6459 / 0.713    0.7390 / 0.683
0.03        0.6675 / 0.700    0.6557 / 0.700    0.7029 / 0.707
0.1         0.8037 / 0.687    0.6570 / 0.720    0.8179 / 0.610
0.3         1.1009 / 0.333    0.7747 / 0.647    1.0153 / 0.433
batch norm, rate 0.1: validation accuracy by batch size
  batch   2: evaluation mode 0.720, training mode 0.503
  batch   8: evaluation mode 0.720, training mode 0.627
  batch  32: evaluation mode 0.720, training mode 0.680
  batch 300: evaluation mode 0.720, training mode 0.723
```

:::

**What it shows:**

- **At low rates the three networks are close.** At 0.01 and 0.03 the three accuracies are within 0.03 of each other.
- **Batch norm degrades most gracefully.** At 0.3 the unnormalized network ends at 0.333, the accuracy of always answering one class, and layer norm reaches 0.433. Batch norm keeps 0.647.
- **Nothing became non-finite** in this run. The failure at high rates is a network that stops discriminating, not one that blows up.
- **Layer norm at rate 0.1** did worse than no normalization on this seed (0.610 against 0.687). Over ten seeds that does not hold (below).
- **Training mode depends on the batch.** With batches of 2, training-mode accuracy is 0.503. Each pair is normalized by its own mean and variance, which are poor estimates. As the batch grows the estimate improves, and at 300 the batch statistics give 0.723. Evaluation mode gives 0.720 at every size, because the running statistics do not depend on the batch.

One seed is one sample, so the same table was run for model seeds 1 to 10 (the example takes the seed as its first argument; seed 7 is among them). The ten-seed summary, measured on the same machine:

```text
validation accuracy over model seeds 1-10, mean [min, max]
rate                      none              batch norm              layer norm
0.01       0.708 [0.693, 0.727]     0.725 [0.710, 0.743]     0.689 [0.653, 0.740]
0.03       0.698 [0.670, 0.727]     0.713 [0.697, 0.733]     0.691 [0.643, 0.723]
0.1        0.658 [0.577, 0.727]     0.714 [0.680, 0.757]     0.663 [0.610, 0.703]
0.3        0.333 [0.333, 0.333]     0.684 [0.620, 0.743]     0.359 [0.333, 0.477]
rate 0.1: layer norm above no normalization in 6 of 10 seeds
rate 0.3: no normalization predicted one class (0.333) in 10 of 10; layer norm in 7 of 10; batch norm in 0 of 10
no run's loss became non-finite
```

Over ten seeds, the seed-7 conclusions that survive are these. Batch norm is the only arm that never collapsed to one class at rate 0.3. Layer norm collapsed there in 7 of 10 seeds, and no normalization in all 10. Batch norm also has the highest mean accuracy at every rate. At rate 0.1, layer norm against no normalization is a coin toss (6 of 10). Why layer norm behaves differently from batch norm here was not measured.

## Step 4 — E3: schedules on the character model {#l6-e3}

**Question.** Part X trained its character model with a constant Adam rate of 0.003 for 800 steps and reached a validation loss of 2.4545. Does a schedule do better in the same 800 steps?

**Settings, fixed in advance:** Part X's text, split, model (width 32, 2 heads, MLP 64, model seed 1), batches (16 windows of 32, batch seed 2) and Adam settings. The arms, all through `Scheduled`, are:

- the constant rate (the anchor, which must print 2.4545 at step 800);
- 80 warmup steps, then cosine to 0 over the remaining 720;
- step decay, halving every 300 steps.

**Prediction.** The cosine arm ends lower than the constant one. It is not known by how much.

Part X measured about 12 seconds per run in release on an Apple M3. The default run has three arms. `-- all` adds warmup alone and the clipping arms of E4. On the machine used for this lesson, four arms of a variant took 49 seconds, about 12 seconds each. The six arms of `-- all` took 110 seconds in a run that shared the machine with other builds.

::: code-group

```rust [crates/deriva-train/examples/train_schedule_lm.rs]
//! Experiment E3: learning-rate schedules on Part X's character model, and
//! clipping it at ten times its learning rate. Same text, model, batches
//! and seeds as Part X lesson 5.

use std::error::Error;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary, next_token_window};
use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Random};
use deriva_train::{LrSchedule, Schedule, Scheduled, gradient_norm};

const CONTEXT: usize = 32;
const STEPS: usize = 800;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// One arm: a name, the base rate, the schedule and an optional clip.
struct Arm {
    name: &'static str,
    rate: f64,
    schedule: LrSchedule,
    clip: Option<f64>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../deriva-attention/data/declaration.txt"
    );
    let file = std::fs::read_to_string(path)?;
    let text = file.trim_end();
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    let split = ids.len() * 9 / 10;
    let (train, validation) = (&ids[..split], &ids[split..]);
    let windows: Batch = (0..(validation.len() - 1) / CONTEXT)
        .map(|i| next_token_window(validation, i * CONTEXT, CONTEXT))
        .collect::<Result<_, NnError>>()?;
    let config = TransformerConfig {
        vocab: vocab.len(),
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let arms = [
        Arm {
            name: "constant 0.003",
            rate: 0.003,
            schedule: LrSchedule::constant(),
            clip: None,
        },
        Arm {
            name: "warmup 80 + cosine",
            rate: 0.003,
            schedule: LrSchedule::new(
                80,
                Schedule::Cosine {
                    total: STEPS - 80,
                    floor: 0.0,
                },
            )?,
            clip: None,
        },
        Arm {
            name: "step 300, x0.5",
            rate: 0.003,
            schedule: LrSchedule::new(
                0,
                Schedule::Step {
                    every: 300,
                    gamma: 0.5,
                },
            )?,
            clip: None,
        },
        Arm {
            name: "warmup 80 + constant",
            rate: 0.003,
            schedule: LrSchedule::new(80, Schedule::Constant)?,
            clip: None,
        },
        Arm {
            name: "constant 0.03",
            rate: 0.03,
            schedule: LrSchedule::constant(),
            clip: None,
        },
        Arm {
            name: "0.03, clip 1",
            rate: 0.03,
            schedule: LrSchedule::constant(),
            clip: Some(1.0),
        },
    ];
    // Three arms by default (about 12 s each in release on an Apple M3);
    // `-- all` adds warmup alone and the two runs at ten times the rate.
    let all = std::env::args().nth(1).as_deref() == Some("all");
    let chosen: Vec<Arm> = arms
        .into_iter()
        .enumerate()
        .filter(|(i, _)| all || *i < 3)
        .map(|(_, arm)| arm)
        .collect();
    println!("validation loss at steps 200, 400, 600, 800 (Part X: 2.4545 at step 800)");
    for arm in chosen {
        let model = Transformer::new(config, &mut Random::new(1))?;
        let settings = AdamSettings {
            learning_rate: arm.rate,
            ..AdamSettings::default()
        };
        let mut optimizer = Scheduled::new(Adam::new(model.parameters(), settings)?, arm.schedule);
        if let Some(max_norm) = arm.clip {
            optimizer = optimizer.with_clipping(max_norm)?;
        }
        let mut random = Random::new(2);
        let mut losses = Vec::new();
        let mut norms = Vec::new();
        for step in 1..=STEPS {
            let batch: Batch = (0..BATCH)
                .map(|_| next_token_window(train, random.below(train.len() - CONTEXT), CONTEXT))
                .collect::<Result<_, NnError>>()?;
            model.train_step(&mut optimizer, &batch, 0)?;
            if step <= 100 {
                // The step leaves the (clipped) gradients in place; the norm
                // before clipping comes from the optimizer when it clips.
                let norm = match optimizer.last_gradient_norm() {
                    Some(norm) => norm,
                    None => gradient_norm(optimizer.parameters())?,
                };
                norms.push(norm);
            }
            if step % 200 == 0 {
                losses.push(format!("{:.4}", model.mean_loss(&windows, 0)?));
            }
        }
        norms.sort_by(f64::total_cmp);
        println!(
            "{:<22} {}  (gradient norm, first 100 steps: median {:.3}, max {:.3})",
            arm.name,
            losses.join(" "),
            norms[norms.len() / 2],
            norms[norms.len() - 1]
        );
    }
    Ok(())
}
```

:::

```bash
cargo run --release --quiet --example train_schedule_lm
```

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example train_schedule_lm]
validation loss at steps 200, 400, 600, 800 (Part X: 2.4545 at step 800)
constant 0.003         2.4867 2.3927 2.4365 2.4545  (gradient norm, first 100 steps: median 0.379, max 1.507)
warmup 80 + cosine     2.5363 2.4209 2.3755 2.3628  (gradient norm, first 100 steps: median 0.453, max 1.533)
step 300, x0.5         2.4867 2.4056 2.3933 2.3889  (gradient norm, first 100 steps: median 0.379, max 1.507)
```

:::

The constant arm reproduces Part X's 2.4545. Its factor is always exactly 1, so the wrapper leaves every step of Adam untouched ([why that holds](/course/part-12/implementation/03-schedules-and-clipping#l3-scheduled)).

The other arms were measured with `-- all` on the same machine:

```text
warmup 80 + constant   2.5352 2.3983 2.3802 2.3612  (gradient norm, first 100 steps: median 0.453, max 1.533)
constant 0.03          2.3899 2.3823 2.4625 2.4917  (gradient norm, first 100 steps: median 0.356, max 1.507)
0.03, clip 1           2.4018 2.3253 2.4581 2.5221  (gradient norm, first 100 steps: median 0.355, max 1.507)
```

**What it shows:**

- **Both schedules beat the constant rate at step 800,** 2.3628 and 2.3889 against 2.4545. Only the cosine arm's result was predicted. Step decay was not.
- **The constant rate is not monotone.** Its validation loss was lowest at step 400 (2.3927) and rose afterwards.
- **Warmup alone does as well as warmup plus cosine.** Warmup 80 + constant reaches 2.3612, slightly *below* the cosine arm's 2.3628. Practice experiment [E8](/course/part-12/practice/experiments#e8-warmup) found that cosine *without* warmup also reaches 2.3753. Each change from the constant rate helped by a similar amount, so these runs cannot say which part of a schedule matters here.
- **One run per arm, one seed each.** How much a different seed would move these numbers was not measured, so differences in the third decimal cannot rank the arms. Practice experiment E8 varies the warmup length.

## Step 5 — E4: clipping at rates that are too high {#l6-e4}

**Question.** At learning rates where training goes wrong, does clipping the gradient norm to 1 rescue it?

**Settings, fixed in advance.** Two settings, both run:

- **Primary:** E2's network without normalization, with SGD (momentum 0.9) at rates 0.3 and 1.0, with and without clipping. SGD's step is proportional to the gradient, so clipping should matter most here.
- **Secondary:** the character model with Adam at 0.03, ten times Part X's rate (the last two lines above). Adam divides each step by the root of its second-moment average, so the step length depends mainly on the rate, not on the gradient's size. Clipping should matter less.

The loop is written out so that every update's gradient norm is read before the step, which changes nothing. It counts how often the norm exceeds 1.

::: code-group

```rust [crates/deriva-train/examples/train_clipping.rs]
//! Experiment E4: clipping the gradient norm of SGD in E2's deep MLP
//! without normalization, at two high learning rates.

use std::error::Error;

use deriva_nn::metrics::predictions;
use deriva_nn::{
    Activation, Init, Layer, Linear, NnError, Optimizer, Random, Sequential, Sgd, SgdSettings,
    cross_entropy, evaluate,
};
use deriva_tensor::Var;
use deriva_train::{LrSchedule, Scheduled, gradient_norm};

const EPOCHS: usize = 40;
const BATCH: usize = 30;
const MAX_NORM: f64 = 1.0;

fn network(random: &mut Random) -> Result<Sequential, NnError> {
    let mut layers: Vec<Box<dyn Layer>> = Vec::new();
    let mut inputs = 2;
    for _ in 0..6 {
        layers.push(Box::new(Linear::new(inputs, 32, Init::He, random)?));
        layers.push(Box::new(Activation::Relu));
        inputs = 32;
    }
    layers.push(Box::new(Linear::new(32, 3, Init::He, random)?));
    Ok(Sequential::new(layers))
}

/// What one run measured.
struct Run {
    norms: Vec<f64>,
    clipped: usize,
    updates: usize,
    stopped: Option<usize>,
}

/// Trains with an explicit batch loop so that every update's gradient norm
/// is seen before the step, and a loss that stops being finite is recorded
/// with its update number instead of ending the program.
fn train(
    model: &Sequential,
    rate: f64,
    clip: bool,
    data: &deriva_nn::Dataset,
    random: &mut Random,
) -> Result<Run, NnError> {
    let settings = SgdSettings {
        learning_rate: rate,
        momentum: 0.9,
        weight_decay: 0.0,
    };
    let inner = Sgd::new(model.parameters(), settings)?;
    let mut optimizer = Scheduled::new(inner, LrSchedule::constant());
    if clip {
        optimizer = optimizer.with_clipping(MAX_NORM)?;
    }
    let mut run = Run {
        norms: Vec::new(),
        clipped: 0,
        updates: 0,
        stopped: None,
    };
    for _ in 0..EPOCHS {
        // The same batches as Part IV's train_epoch, which E2 uses.
        let mut order: Vec<usize> = (0..data.examples()).collect();
        random.shuffle(&mut order);
        for rows in order.chunks(BATCH) {
            let batch = data.subset(rows)?;
            let logits = model.forward(&Var::constant(batch.features().clone()))?;
            run.updates += 1;
            let loss = match cross_entropy(&logits, batch.labels()) {
                Ok(loss) if loss.value().item().is_some_and(f64::is_finite) => loss,
                Ok(_) | Err(NnError::NotFinite { .. }) => {
                    run.stopped = Some(run.updates);
                    return Ok(run);
                }
                Err(other) => return Err(other),
            };
            optimizer.zero_grad();
            loss.backward()?;
            // Reading the norm changes nothing; the clipped arm clips in step.
            let norm = match gradient_norm(optimizer.parameters()) {
                Ok(norm) => norm,
                Err(NnError::NotFinite { .. }) => {
                    run.stopped = Some(run.updates);
                    return Ok(run);
                }
                Err(other) => return Err(other),
            };
            if run.norms.len() < 100 {
                run.norms.push(norm);
            }
            if norm > MAX_NORM {
                run.clipped += 1;
            }
            optimizer.step()?;
        }
    }
    Ok(run)
}

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the model seed, for experiments.
    let seed: u64 = match std::env::args().nth(1) {
        Some(text) => text.parse()?,
        None => 7,
    };
    let train_set = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(1))?;
    let validation = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(2))?;
    println!(
        "E2's MLP without normalization; SGD momentum 0.9, batch {BATCH}, {EPOCHS} epochs, model seed {seed}; clip at {MAX_NORM}"
    );
    for rate in [0.3, 1.0] {
        for clip in [false, true] {
            let mut random = Random::new(seed);
            let model = network(&mut random)?;
            let run = train(&model, rate, clip, &train_set, &mut random)?;
            let mut first = run.norms.clone();
            first.sort_by(f64::total_cmp);
            let median = first[first.len() / 2];
            let largest = first.last().copied().unwrap_or(f64::NAN);
            let result = match run.stopped {
                Some(update) => format!("loss not finite at update {update}"),
                None => {
                    let e = evaluate(&model, &validation)?;
                    let features = Var::constant(validation.features().clone());
                    let mut classes = predictions(&model.forward(&features)?.value())?;
                    classes.sort_unstable();
                    classes.dedup();
                    format!(
                        "validation loss {:.4}, accuracy {:.3}, classes predicted {}",
                        e.loss,
                        e.accuracy,
                        classes.len()
                    )
                }
            };
            println!(
                "rate {rate}, {}: first 100 norms median {median:.3}, max {largest:.3e}; above {MAX_NORM} in {} of {} updates; {result}",
                if clip { "clipped" } else { "unclipped" },
                run.clipped,
                run.updates
            );
        }
    }
    Ok(())
}
```

:::

```bash
cargo run --release --quiet --example train_clipping
```

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example train_clipping]
E2's MLP without normalization; SGD momentum 0.9, batch 30, 40 epochs, model seed 7; clip at 1
rate 0.3, unclipped: first 100 norms median 0.410, max 4.979e0; above 1 in 25 of 400 updates; validation loss 1.1009, accuracy 0.333, classes predicted 1
rate 0.3, clipped: first 100 norms median 0.819, max 4.979e0; above 1 in 40 of 400 updates; validation loss 1.1009, accuracy 0.333, classes predicted 1
rate 1, unclipped: first 100 norms median 0.363, max 1.132e16; above 1 in 16 of 400 updates; validation loss 1.2795, accuracy 0.333, classes predicted 1
rate 1, clipped: first 100 norms median 0.394, max 4.979e0; above 1 in 21 of 400 updates; validation loss 1.2795, accuracy 0.333, classes predicted 1
```

:::

**What it shows:**

- **The anchor holds.** The unclipped arm at 0.3 uses the same batches as E2's `train_epoch`, and it reproduces E2's 1.1009 / 0.333.
- **Gradients do explode.** At rate 1.0, unclipped, one of the first 100 gradient norms was $1.1\times10^{16}$.
- **On this seed, clipping changed no outcome.** All four runs end predicting a single class (accuracy 0.333). Clipped and unclipped runs end at the same validation loss to four decimals, although their trajectories differ: the medians of their first 100 norms differ. Why they end at the same loss was not measured.
- **The Adam runs (E3's last two lines).** At ten times the rate, clipping changed the validation loss at step 800 from 2.4917 to 2.5221, slightly worse. Neither run diverged.

Seed 7 turned out to be a poor guide. The same experiment for model seeds 1 to 10 (the example takes the seed as its first argument), measured on the same machine:

```text
validation accuracy (classes predicted), or the update where the loss became non-finite
seed     0.3 unclipped     0.3 clipped     1.0 unclipped     1.0 clipped
7            0.333 (1)       0.333 (1)         0.333 (1)       0.333 (1)
1            0.333 (1)       0.550 (3)    not finite @28       0.333 (1)
2            0.333 (1)       0.533 (3)         0.333 (1)       0.333 (1)
3            0.333 (1)       0.507 (3)    not finite @29       0.333 (1)
4            0.333 (1)       0.333 (1)         0.333 (1)       0.333 (1)
5            0.333 (1)       0.333 (1)         0.333 (1)       0.333 (1)
6            0.333 (1)       0.333 (1)         0.333 (1)       0.333 (1)
8            0.333 (1)       0.333 (1)    not finite @18       0.333 (1)
9            0.333 (1)       0.333 (1)    not finite @12       0.333 (1)
10           0.333 (1)       0.333 (1)         0.333 (1)       0.333 (1)
```

Over ten seeds:

- **Clipping prevented divergence in these runs.** At rate 1.0, four unclipped runs became non-finite within 30 updates. All ten clipped runs stayed finite.
- **Clipping does not make rate 1.0 work.** Every clipped run still ended predicting a single class.
- **At rate 0.3 clipping helps on some seeds.** Every unclipped run ended predicting one class. Clipped, three seeds of ten learned all three classes (0.507 to 0.550). The other seven still collapsed.
- **Normalization did more.** In E2's ten-seed table, batch norm at rate 0.3 reached 0.620 to 0.743 on every seed. Clipping limits the *size* of a step. A possible reason it did less is that a bounded step does not keep a network's layers passing a useful signal, but that mechanism was not measured.

The prediction was partly right. Clipping did matter for SGD: in these runs it prevented every divergence and rescued three seeds at 0.3. But "keeps training finite" turned out to be far from "trains well".

## Step 6 — The umbrella crate learns `train` {#l6-umbrella}

Part XI's umbrella crate promises every course crate under one name. It gets one more module and a few prelude names. This is Part XI's `Cargo.toml` and `src/lib.rs` with three additions: a dependency, a `pub use deriva_train as train;`, and a prelude line. The prelude leaves out `deriva_train::cross_entropy`, because the prelude already has Part IV's function of that name.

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
deriva-train = { path = "../deriva-train" }
deriva-vision = { path = "../deriva-vision" }

[lints]
workspace = true
```

:::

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
//! | [`train`] | `deriva-train` | schedules, clipping, dropout, batch normalization | XII |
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
pub use deriva_train as train;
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
    pub use deriva_train::{
        BatchNorm, BatchNormSettings, Dropout, LrSchedule, Mode, Phase, Schedule, Scheduled,
        clip_gradient_norm, fit_with_mode,
    };
    pub use deriva_vision::{AvgPool2d, Conv2d, Window};
}
```

:::

A new test file shows the training crate's layers inside a `Sequential` from the same prelude, and the scheduled optimizer as an `Optimizer`.

::: code-group

```rust [crates/deriva/tests/train.rs]
//! Part XII through the umbrella: the training crate's layers and optimizer
//! wrapper fit the Part IV types reached through the same prelude.

use deriva::prelude::*;

#[test]
fn dropout_and_batch_norm_sit_in_a_sequential_network() {
    let mode = Mode::new();
    let mut random = Random::new(1);
    let model = Sequential::new(vec![
        Box::new(Linear::new(2, 4, Init::He, &mut random).unwrap()),
        Box::new(BatchNorm::new(4, &mode, BatchNormSettings::default()).unwrap()),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(0.5, &mode, 2).unwrap()),
        Box::new(Linear::new(4, 3, Init::He, &mut random).unwrap()),
    ]);
    let batch = Var::constant(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap());
    let trained = mode.training(|| model.forward(&batch)).unwrap();
    assert_eq!(trained.shape(), [2, 3]);
    assert_eq!(mode.phase(), Phase::Eval);
    let first = model.forward(&batch).unwrap().value();
    assert_eq!(first, model.forward(&batch).unwrap().value());
}

#[test]
fn a_scheduled_adam_is_an_optimizer() {
    let p = Var::new(Tensor::vector(&[1.0]));
    let adam = Adam::new(vec![p.clone()], AdamSettings::default()).unwrap();
    let schedule = LrSchedule::new(2, Schedule::Constant).unwrap();
    let mut optimizer = Scheduled::new(adam, schedule).with_clipping(1.0).unwrap();
    p.try_mul(&p).unwrap().sum().backward().unwrap();
    optimizer.step().unwrap();
    assert_eq!(optimizer.last_factor(), Some(0.5));
    assert!(deriva::train::gradient_norm(optimizer.parameters()).is_ok());
    let _: fn(&[Var], f64) -> Result<f64, NnError> = clip_gradient_norm;
}
```

:::

```bash
cargo test -p deriva
cargo run --quiet -p deriva --example deriva_tour
```

The tests pass, two of them in the new file. Part XI's tour prints what it printed before, because it uses no Part XII name:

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

The command-line program `deriva` is unchanged. It trains the three model types of Part XI with their published settings, and its model files cannot store running statistics.

## Experiments {#l6-experiments}

The [practice experiments](/course/part-12/practice/experiments) take each question further: more seeds, batch sizes, batch norm in Part IX's CNN, the cost of `gather`, non-inverted dropout and the warmup length.

## Common mistakes and debugging {#l6-mistakes}

**Running without `--release`.** The numbers are the same, but E3 takes minutes per arm instead of seconds.

**Changing a setting after seeing a result.** A better number that no longer estimates anything. Fix the settings first. If one changes, say so and report every run.

**Calling a training-mode pass "evaluation".** In E2 the batch-size table restores the running statistics after every training-mode batch. Without that, the evaluation-mode numbers measured afterwards would come from changed statistics.

## Completion criteria {#l6-completion}

- [ ] Each of my four experiment outputs matches the ones above (on macOS), or I can explain why it differs on my platform.
- [ ] E1's rate-0 line and E3's constant line reproduce Part IX and Part X exactly.
- [ ] I can state what each experiment found, including the predictions that failed.
- [ ] `cargo test -p deriva` passes, and the tour prints what it printed in Part XI.

## Next {#l6-next}

Practise with the [Part XII exercises](/course/part-12/practice/exercises), then the [experiments](/course/part-12/practice/experiments) and the [checkpoint](/course/part-12/practice/checkpoint).

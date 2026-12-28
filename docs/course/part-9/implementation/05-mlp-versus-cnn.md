---
track: implementation
lesson: Part IX · Capstone
status: available
prerequisites:
  - text: "Pooling and CNN Architecture"
    link: /course/part-9/theory/06-pooling-and-cnn-architecture
  - text: "Evaluating on Held-Out Data"
    link: /course/part-8/research-foundations/held-out-evaluation
companions:
  - text: "Pooling and CNN Architecture"
    link: /course/part-9/theory/06-pooling-and-cnn-architecture
---

# Capstone: MLP versus CNN

<LessonMeta />

Train three models on shapes that appear only in the left part of the image, then test them on new images with shapes at the same places and at places none of them has seen: an MLP, a convolutional network that averages over all positions, and a convolutional network with a flattened head. Every setting was fixed before the first run. The lesson adds one example and changes no other file.

## Learning objective {#capstone-objective}

Run a pre-specified comparison with two test sets, read what it shows about learning and about transfer to new positions, and measure how much the result depends on the random seed.

## Before you start {#capstone-before}

| Prerequisite | Use here |
| --- | --- |
| [The capstone network](/course/part-9/theory/06-pooling-and-cnn-architecture#architecture) | The three models, their shapes and parameter counts. |
| [Designing a fair comparison](/course/part-9/theory/06-pooling-and-cnn-architecture#fair-comparison) | Why the settings, the two test sets and the raw pixels were chosen. |
| [What a held-out score estimates](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate) | Why no setting may be chosen by looking at test results. |
| [Rust used in the capstone](/course/part-9/theory/06-pooling-and-cnn-architecture#rust-capstone) | The `Build` function-pointer type. |

Finish [Synthetic Shape Images](/course/part-9/implementation/04-synthetic-shape-images) first.

## What you will build {#capstone-build}

```text
crates/deriva-vision/
  examples/vision_translation.rs  new
```

## Step 1 — The settings, fixed in advance {#capstone-settings}

These values were written down before the first training run and have not been changed since:

| Setting | Value |
| --- | --- |
| Training images | 150 per class (600), left columns 0 to 2, data seed 1 |
| Seen-position test | 50 per class (200), left columns 0 to 2, data seed 2 |
| Unseen-position test | 50 per class (200), left columns 3 to 5, data seed 3 |
| Noise | standard deviation 0.25, raw pixels (no standardization) |
| MLP | widths $[64, 19, 4]$, relu, He: 1315 parameters |
| CNN | conv $3 \times 3$ 1→8, relu, average $2 \times 2$, conv $3 \times 3$ 8→16, relu, global average, linear 16→4, He: 1316 parameters |
| Flattened-head CNN | conv $3 \times 3$ 1→8, relu, average $2 \times 2$, linear 128→4, He: 596 parameters |
| Training | Adam, learning rate 0.01, batches of 20, 30 epochs, no early stopping |
| Model seed | 7 (initialisation and batch order); an optional argument replaces it |

The first run's output is the one printed below. The only change after it was in the pooling matrix's code (`+=` became `=`, which gives identical numbers because no pixel appears twice in one window); the output was re-recorded afterwards and is byte-for-byte the same.

## Step 2 — The example {#capstone-example}

Each model is built by a function of type `Build`, trained with Part IV's `train_epoch` for 30 epochs, and measured with `evaluate` on both test sets. The training loop does not use `fit`, which would need a validation set: no test set influences training.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Sequential::new(vec![Box::new(Conv2d ..), ..])` | Convolution, activation, pooling and linear layers in one network, through the `Layer` trait. | [Rust: one interface, one more layer](/course/part-9/theory/03-channels-filters-and-sharing#rust-conv-layer) |
| `Sequential::mlp` | Part IV's MLP builder for the comparison model. | [Layers and Networks](/course/part-4/theory/04-layers-and-networks#shape-trace) |
| `type Build = fn(&mut Random) -> ..` and `[(&str, Build); 3]` | Three model builders in one array, trained by one function. | [Rust used in the capstone](/course/part-9/theory/06-pooling-and-cnn-architecture#rust-capstone) |
| `Random::new(seed)` passed to the builder, then to `train_epoch` | One generator fixes initialisation and then batch order, as in Part VIII's capstone. | [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) |
| `train_epoch` and `evaluate` | The training step and the measurement of a fixed model, unchanged from Part IV. | [Evaluate a fixed model](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `env::args().nth(1)` and `parse` | An optional model seed for the repeated runs below; a bad argument is an error, not a silent default. | [Rust data and comparison primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |

**Alternatives not chosen.**

- *`fit` with the seen-position set as validation.* With `patience: None` it would change nothing, but it would evaluate a test set every epoch and invite choosing an epoch by its score.
- *Early stopping.* It would select the epoch with a test set, which would then no longer estimate anything ([early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping)).
- *Data augmentation.* Training on shifted copies of the images would teach the MLP the missing positions ([data augmentation](/glossary/d-f#data-augmentation)). It answers a different question, whether the data can supply what the architecture does not; [Experiments](/course/part-9/practice/experiments) tries it.
- *A bigger MLP.* More hidden units would give the MLP more parameters than the CNN and still no weights trained on the right-hand columns; the experiments page tries 64 hidden units.

::: code-group

```rust [crates/deriva-vision/examples/vision_translation.rs]
//! An MLP and two small CNNs trained on shapes at the left of the image,
//! then tested on new images with shapes at the left and at the right.

use std::env;
use std::error::Error;

use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, Init, Layer, Linear, Random, Sequential, evaluate,
    train_epoch,
};
use deriva_vision::shapes::{SIDE, shape_images};
use deriva_vision::{AvgPool2d, Conv2d, Window};

const NOISE: f64 = 0.25;
const SEEN: std::ops::RangeInclusive<usize> = 0..=2;
const UNSEEN: std::ops::RangeInclusive<usize> = 3..=5;
const MODEL_SEED: u64 = 7;
const EPOCHS: usize = 30;
const BATCH: usize = 20;
const LEARNING_RATE: f64 = 0.01;

/// Pixels, then 19 hidden units: about the same parameter count as `cnn`.
fn mlp(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    let sizes = [SIDE * SIDE, 19, 4];
    Ok(Sequential::mlp(&sizes, Activation::Relu, Init::He, random)?)
}

/// Two convolutions, then the mean of each feature map over all positions.
fn cnn(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Conv2d::new(
            Window::new(8, 8, 3, 1, 1)?,
            1,
            8,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 8)?),
        Box::new(Conv2d::new(
            Window::new(4, 4, 3, 1, 1)?,
            8,
            16,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::global(4, 4, 16)?),
        Box::new(Linear::new(16, 4, Init::He, random)?),
    ]))
}

/// One convolution, then a linear layer on the flattened feature maps.
fn flat(random: &mut Random) -> Result<Sequential, Box<dyn Error>> {
    Ok(Sequential::new(vec![
        Box::new(Conv2d::new(
            Window::new(8, 8, 3, 1, 1)?,
            1,
            8,
            Init::He,
            random,
        )?),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 8)?),
        Box::new(Linear::new(8 * 4 * 4, 4, Init::He, random)?),
    ]))
}

type Build = fn(&mut Random) -> Result<Sequential, Box<dyn Error>>;

fn main() -> Result<(), Box<dyn Error>> {
    // An optional first argument replaces the model seed, for experiments.
    let seed = match env::args().nth(1) {
        Some(text) => text.parse()?,
        None => MODEL_SEED,
    };
    let train = shape_images(150, SEEN, NOISE, &mut Random::new(1))?;
    let seen = shape_images(50, SEEN, NOISE, &mut Random::new(2))?;
    let unseen = shape_images(50, UNSEEN, NOISE, &mut Random::new(3))?;
    println!(
        "images: train {}, seen-position test {}, unseen-position test {}",
        train.examples(),
        seen.examples(),
        unseen.examples()
    );
    println!("model seed {seed}; Adam {LEARNING_RATE}, batch {BATCH}, {EPOCHS} epochs");
    let arms: [(&str, Build); 3] = [("mlp", mlp), ("cnn", cnn), ("flat", flat)];
    for (name, build) in arms {
        run(name, build, seed, [&train, &seen, &unseen])?;
    }
    Ok(())
}

fn run(name: &str, build: Build, seed: u64, sets: [&Dataset; 3]) -> Result<(), Box<dyn Error>> {
    let [train, seen, unseen] = sets;
    let mut random = Random::new(seed);
    let model = build(&mut random)?;
    let settings = AdamSettings {
        learning_rate: LEARNING_RATE,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let mut loss = f64::NAN;
    for _ in 0..EPOCHS {
        loss = train_epoch(&model, &mut optimizer, train, BATCH, &mut random)?;
    }
    let (a, b) = (evaluate(&model, seen)?, evaluate(&model, unseen)?);
    println!(
        "{name}: {} parameters; {}",
        model.parameter_count(),
        model.describe()
    );
    println!(
        "  last epoch train loss {loss:.4}; seen: loss {:.4}, accuracy {:.3}; unseen: loss {:.4}, accuracy {:.3}",
        a.loss, a.accuracy, b.loss, b.accuracy
    );
    Ok(())
}
```

:::

## Step 3 — Run it {#capstone-run}

Run it in a release build. In a debug build the same run took 65 and 76 seconds in two runs on the machine used for this lesson, against about 2 seconds in release; the numbers it printed were identical.

```bash
cargo run --release --quiet --example vision_translation
```

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example vision_translation]
images: train 600, seen-position test 200, unseen-position test 200
model seed 7; Adam 0.01, batch 20, 30 epochs
mlp: 1315 parameters; Linear 64 -> 19, Relu, Linear 19 -> 4
  last epoch train loss 0.0170; seen: loss 1.4993, accuracy 0.580; unseen: loss 5.1337, accuracy 0.225
cnn: 1316 parameters; Conv2d 1x8x8 -> 8x8x8 (3x3, step 1, padding 1), Relu, AvgPool2d 8x8x8 -> 8x4x4 (2x2, step 2), Conv2d 8x4x4 -> 16x4x4 (3x3, step 1, padding 1), Relu, AvgPool2d 16x4x4 -> 16x1x1 (4x4, step 1), Linear 16 -> 4
  last epoch train loss 0.1208; seen: loss 0.2672, accuracy 0.900; unseen: loss 0.4349, accuracy 0.835
flat: 596 parameters; Conv2d 1x8x8 -> 8x8x8 (3x3, step 1, padding 1), Relu, AvgPool2d 8x8x8 -> 8x4x4 (2x2, step 2), Linear 128 -> 4
  last epoch train loss 0.2268; seen: loss 0.5527, accuracy 0.825; unseen: loss 3.5321, accuracy 0.270
```

:::

The noise and the initial weights come from `Random::normal`, and the loss uses `exp` and `ln`; their last bits can differ between platforms' maths libraries, and 30 epochs of training can carry such a difference into the printed digits. The output is therefore compared exactly only on macOS. On another platform, expect the same pattern, not necessarily the same digits.

## Read the result {#capstone-read}

- **The MLP fits the training images, not the shapes.** Its last-epoch training loss, 0.0170, is the lowest of the three, yet it classifies only 58 % of fresh images at the positions it trained on. On unseen positions it is right 22.5 % of the time, below the 25 % of guessing.
- **The CNN learns and transfers.** 90 % at seen positions and 83.5 % at unseen ones. Its training loss is higher than the MLP's: it fits the noise less.
- **Equivariance is not enough.** The flattened-head CNN reaches 82.5 % at seen positions, close to the CNN, but 27 % at unseen ones. Its convolution moves its features with the shape; its head has separate weights for each position and was never trained with shapes on the right.
- **Resolution.** Each test set has 200 images, so one image is half a percentage point.

## Step 4 — Repeat over seeds {#capstone-seeds}

One run is one sample. Repeat the whole comparison with model seeds 1 to 10, the data unchanged:

```bash
for seed in $(seq 1 10); do
  cargo run --release --quiet --example vision_translation -- $seed | grep 'accuracy'
done
```

Measured on Apple Silicon (M-series), Rust 1.99.1, accuracies on the seen and unseen test sets:

| Model seed | MLP seen / unseen | CNN seen / unseen | Flattened seen / unseen |
| --- | --- | --- | --- |
| 1 | 0.555 / 0.215 | 0.925 / 0.845 | 0.820 / 0.265 |
| 2 | 0.555 / 0.200 | 0.925 / 0.890 | 0.810 / 0.365 |
| 3 | 0.515 / 0.230 | 0.900 / 0.935 | 0.800 / 0.295 |
| 4 | 0.550 / 0.215 | 0.910 / 0.820 | 0.785 / 0.290 |
| 5 | 0.540 / 0.230 | 0.935 / 0.915 | 0.795 / 0.280 |
| 6 | 0.610 / 0.245 | 0.940 / 0.895 | 0.785 / 0.290 |
| 7 | 0.580 / 0.225 | 0.900 / 0.835 | 0.825 / 0.270 |
| 8 | 0.700 / 0.225 | 0.950 / 0.900 | 0.780 / 0.300 |
| 9 | 0.650 / 0.255 | 0.910 / 0.890 | 0.815 / 0.215 |
| 10 | 0.645 / 0.265 | 0.925 / 0.930 | 0.780 / 0.245 |

Over these ten seeds the CNN's unseen-position accuracy ranged from 0.820 to 0.935 (mean 0.885), while the MLP's ranged from 0.200 to 0.265 and the flattened-head CNN's from 0.215 to 0.365. In every seed the global-average CNN is far above both other models on unseen positions; the flattened-head CNN and the MLP are close there, and in seeds 9 and 10 the flattened-head CNN is below the MLP. The [theory page](/course/part-9/theory/06-pooling-and-cnn-architecture#results) summarises these numbers and states their limits: one synthetic task, one training-set size, and seeds that vary only the model.

## Experiments {#capstone-experiments}

[Experiments](/course/part-9/practice/experiments) gives measured results for these:

1. Train every model on all positions (left columns 0 to 5). Does the MLP's gap close?
2. Vary the noise: 0.1 and 0.4.
3. Give the MLP 64 hidden units.
4. Vary the data seeds as well as the model seed.

## Common mistakes {#capstone-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| Running without `--release` | The same numbers after more than a minute instead of about 2 seconds | Add `--release`. |
| Changing settings after looking at the unseen-position accuracy | A better number that no longer estimates anything | Fix settings first; if you change one, say so and report every run. |
| Standardizing the images | Ink at unseen positions scaled by about four; a different experiment | Use raw pixels ([why](/course/part-9/theory/06-pooling-and-cnn-architecture#fair-comparison)). |
| Pooling with the wrong channel count after a convolution | `Error: Shape { op: "avg_pool2d input", .. }` at the first batch | Give the pooling layer the previous layer's number of filters. |
| Reporting one seed as "the" accuracy | A claim the next seed contradicts | Report the seed, the count out of 200, and the spread over seeds. |

## Completion criteria {#capstone-completion}

- [ ] My run prints the output above (on macOS), or the same pattern on another platform.
- [ ] I can explain why the MLP has the lowest training loss and the lowest test accuracy.
- [ ] I can explain the difference between the two CNNs' unseen-position results.
- [ ] I have repeated the comparison over several seeds and can state what the spread allows me to claim.

## Next {#capstone-next}

Practise with [Convolution Exercises](/course/part-9/practice/exercises) and [Convolution Experiments](/course/part-9/practice/experiments), then take the [Part IX Checkpoint](/course/part-9/practice/checkpoint).

---
title: Convolution Experiments
---

# Convolution Experiments

Finish [Capstone: MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn). Every reference result below was measured by running `vision_translation` in a release build, with one change at a time and everything else as in the capstone (model seed 7), with Rust 1.99.1 on Apple Silicon (M-series). They are single seeded runs on one machine, not guarantees for other seeds or platforms; the capstone's [ten-seed table](/course/part-9/implementation/05-mlp-versus-cnn#capstone-seeds) shows how much one seed can move a result.

For each experiment record: question, prediction, the one change, command, seed, observation and explanation. Keep an unchanged copy of the example and restore it after each experiment.

The command is always:

```bash
cargo run --release --quiet --example vision_translation
```

The reference values are accuracies on the seen-position and unseen-position test sets (200 images each; chance is 0.25). The unchanged capstone gives:

| Model | Seen | Unseen |
| --- | --- | --- |
| MLP $[64, 19, 4]$ | 0.580 | 0.225 |
| CNN, global average | 0.900 | 0.835 |
| CNN, flattened head | 0.825 | 0.270 |

## 1. Can data supply what the architecture lacks? {#exp-all-positions}

**Question.** If the training images include every position, does the MLP catch up? **Prediction.** Write down each model's two accuracies before running.

**Change.** In `main`, replace `shape_images(150, SEEN, NOISE, &mut Random::new(1))` for the training set by `shape_images(150, 0..=5, NOISE, &mut Random::new(1))`. The two test sets stay as they are, so "unseen" positions are now seen in training.

Measured:

| Model | Seen | Unseen |
| --- | --- | --- |
| MLP | 0.545 | 0.525 |
| CNN, global average | 0.890 | 0.920 |
| CNN, flattened head | 0.715 | 0.735 |

**Interpretation.** With shapes everywhere in training, the MLP's two accuracies become similar (0.545 and 0.525): the gap between seen and unseen positions was about missing training positions. But spreading the same 600 images over twice as many positions did not raise the MLP above 0.55; it still fits the training images rather than the shapes. The flattened-head CNN also closes its gap, at a lower level than before on seen positions. The CNN with global averaging is about where it was. This is a form of [data augmentation](/glossary/d-f#data-augmentation) done by the generator: it can teach positions, but each position costs training images.

## 2. How does noise change the picture? {#exp-noise}

**Question.** Does the CNN's advantage depend on the noise level? **Prediction.** For noise 0.1 and 0.4, predict all six accuracies.

**Change.** `const NOISE: f64 = 0.1;`, then `0.4`.

Measured:

| Model | Noise 0.1: seen | unseen | Noise 0.4: seen | unseen |
| --- | --- | --- | --- | --- |
| MLP | 0.990 | 0.225 | 0.340 | 0.250 |
| CNN, global average | 0.990 | 0.995 | 0.710 | 0.545 |
| CNN, flattened head | 0.990 | 0.380 | 0.540 | 0.280 |

**Interpretation.** At low noise every model learns the seen positions almost perfectly, and the difference between them is entirely about transfer: only global averaging carries the shapes to new columns. At high noise every model does worse, the MLP is near chance even at seen positions, and the CNN's unseen accuracy falls further than its seen accuracy. The ordering on unseen positions is the same at all three noise levels in these runs.

## 3. Does a bigger MLP help? {#exp-wide-mlp}

**Question.** With more than three times the CNN's parameters, does the MLP transfer? **Prediction.** Predict its parameter count and both accuracies.

**Change.** In `mlp`, `let sizes = [SIDE * SIDE, 64, 4];`.

Measured: 4420 parameters; seen 0.695, unseen 0.215 (the two CNNs are unchanged, because the MLP is built and trained separately with its own generator).

**Interpretation.** More hidden units fit the training images more closely (last-epoch training loss 0.0029 against 0.0170) and helped a little at seen positions, but unseen positions stay at chance. The weights connected to columns 5 to 7 were never shaped by any shape there; adding more of them changes nothing about that.

## 4. Change the data, not the model {#exp-data-seeds}

**Question.** The capstone's ten seeds varied only the model. Does the result survive a different sample of images? **Prediction.** Predict whether the ordering on unseen positions changes.

**Change.** Use data seeds 11, 12 and 13 instead of 1, 2 and 3 (the three `Random::new` calls in `main`).

Measured:

| Model | Seen | Unseen |
| --- | --- | --- |
| MLP | 0.630 | 0.220 |
| CNN, global average | 0.920 | 0.800 |
| CNN, flattened head | 0.800 | 0.250 |

**Interpretation.** Different images move every number by a few points, and this CNN's unseen accuracy (0.800) is below the lowest of the ten model seeds (0.820). The ordering is unchanged. One data sample is still one sample; repeat with more data seeds, or combine data and model seeds, before claiming a spread.

## 5. Your own investigations {#exp-open}

These have no reference results; record yours.

1. **Max pooling.** After the [checkpoint](/course/part-9/practice/checkpoint#implement), replace the CNN's $2 \times 2$ average by your `MaxPool2d`. Keep global *average* pooling at the end. Fix the comparison in advance: same seeds, same settings, all ten model seeds.
2. **Step instead of pooling.** Replace the first average pooling by a step of 2 in the first convolution (`Window::new(8, 8, 3, 2, 1)`), and give the second convolution the new $4 \times 4$ input. Predict the parameter count and the effect on unseen positions.
3. **Fewer training images.** Halve the training set to 75 per class. Which model loses most at seen positions?
4. **Time per epoch.** Time one epoch of each model in a release build (`Instant`, as in `vision_cost`). Which model is slowest, and is that what parameter counts predict? Report medians of several runs.

## Record in your journal

For every experiment: the question, the prediction, the exact change, the command, the seeds, the six numbers, and one paragraph of interpretation that says what the run does not show. Restore the example before the next experiment.

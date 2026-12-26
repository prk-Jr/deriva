---
title: Training Experiments
---

# Training Experiments

Finish [XOR Experiment](/course/part-4/implementation/07-xor-experiment) and [First Classification Model](/course/part-4/implementation/08-first-classification-model). Every reference result below was captured from the actual Rust examples with Rust 1.99.1 on Apple Silicon. These are deterministic seeded examples on this environment, not guarantees for other seeds or performance measurements.

For each experiment record: question, prediction, one changed variable, exact command, seed, observation and explanation. Preserve an unchanged reference copy.

## 1. Does depth without nonlinearity solve XOR?

**Question.** Can extra affine layers learn the exclusive-or truth table? **Prediction.** Draw the four points and try a straight boundary first.

Run the unchanged tanh model, then the identity variant. The executable changes only the activation choice; initial weights use the same seeded stream and all other settings stay fixed.

```bash
cargo run --quiet --example nn_xor
cargo run --quiet --example nn_xor -- identity
```

Measured reference:

```text
variant: tanh; before loss: 0.692588
after loss: 0.000323; accuracy: 1.000
predictions: [0, 1, 1, 0]
variant: identity; before loss: 0.699076
after loss: 0.693147; accuracy: 0.500
predictions: [0, 0, 1, 1]

```

**Interpretation.** The tanh run finds the four labels. The identity network remains affine however many layers it has. The identity result does not prove the optimizer is faulty. XOR is evaluated on its entire truth table here; there is no held-out generalization claim.

## 2. Why is all-zero initialization a dead start? {#_2-does-zero-initialization-break-hidden-unit-symmetry}

**Question.** Can the full-batch XOR run make any parameter update from all zeros? **Prediction.** Trace the gradients of both weight matrices and both biases before running.

```bash
cargo run --quiet --example nn_xor -- zeros
```

Measured reference:

```text
variant: zeros; before loss: 0.693147
after loss: 0.693147; accuracy: 0.500
predictions: [0, 0, 0, 0]

```

**Interpretation.** This run is a dead start. The hidden activations are zero because tanh(0) = 0, so the output weights receive zero gradients. The output weights themselves are zero, so the first layer receives zero gradients as well. The output bias gradients cancel because the full batch contains two examples of each class and the initial probabilities are both 0.5. Every gradient stays zero, so Adam's numerator is zero and its denominator is positive. The loss therefore stays at $\ln 2$, printed as `0.693147`.

For a symmetry demonstration with gradients that flow, run `cargo test -p deriva-nn --test sequential equal_hidden_weights_receive_equal_gradients_in_one_pass`. The [MLP lesson](/course/part-4/implementation/03-multilayer-perceptron) checks that equally connected hidden units have equal, nonzero weight gradients on one backward pass.

Next change only seed 7 in the tanh example to seeds 8, 9 and 10. Record every outcome, including failed runs.

## 3. Is a minibatch mean the same as an epoch mean?

**Question.** With four rows and batch size three, does averaging two batch losses give the correct per-example epoch average? **Prediction.** Give the single-row last batch the same weight as each of the first three rows.

```bash
cargo run --quiet --example nn_training
cargo test -p deriva-nn --test training the_epoch_loss_weights_batches_by_their_size
```

Measured example stdout:

```text
before: 0.693147
epochs: 40; updates per epoch: 2
validation loss: 0.141838; accuracy: 1.000

```

The test holds the learning rate near zero to isolate weighting from parameter movement. It checks the weighted epoch average against evaluation on the whole dataset to tolerance 1e-9. Now change batch size to four in the example. Predict one update per epoch instead of two, then run. Record your measured result; fewer steps is a confounding change, not just a change of gradient noise.

## 4. What does validation actually select?

**Question.** Do the final epoch's weights always give the best validation loss? **Prediction.** Compare an early-stopped run with a fixed-length run before looking at the reference.

```bash
cargo run --quiet --example nn_classification
cargo test -p deriva-nn --test training early_stopping_restores_the_best_parameters
```

Measured classification stdout:

```text
rows: train 108, validation 36, test 36
epochs: 66; best epoch: 46
train: loss 0.034160; accuracy 0.991
validation: loss 0.030196; accuracy 0.972
test: loss 0.032812; accuracy 1.000
test confusion: [[11, 0, 0], [0, 11, 0], [0, 0, 14]]

```

The model stops after twenty epochs without a new best validation loss and restores epoch 46's parameters. The confusion matrix uses true classes as rows and predictions as columns. The tiny synthetic test split does not justify a general statement about expected accuracy. The test deliberately uses contradictory train/validation labels so validation worsens, then verifies restoration exactly.

For your controlled edit, change `patience: Some(20)` to `None` while keeping epochs 120. The returned model is now the final model. Record validation loss and epoch count. Do not choose between these settings using test accuracy: that would turn the test set into another validation set.

## 5. Can numerical failure look like success?

**Question.** What happens when logits differ by more than f64 can represent? **Prediction.** Calculate `-1e308 - 1e308` before running.

In `nn_losses`, replace the logits `[1000.0, 0.0]` by `[1e308, -1e308]`, keeping the shape and label unchanged. Run `cargo run --quiet --example nn_losses` and inspect the error. The integration test `unrepresentable_shifted_logits_are_reported` checks both labels and requires an error. Shifting avoids exponential overflow for normal finite gaps, but cannot expand f64's range.

Also run that test and two related regressions:

```bash
cargo test -p deriva-nn --test loss unrepresentable_shifted_logits_are_reported
cargo test -p deriva-nn --test activation relu_family_preserves_nonfinite_gradient_failures
cargo test -p deriva-nn --test edge_cases overflowing_standardization_does_not_turn_huge_features_into_zero
```

These passing regressions ensure a broken numerical state remains NaN or becomes an error. They do not make arbitrary overflowing training safe.

## Completion criteria

- [ ] Write predictions before running.
- [ ] Record every seed and failed run.
- [ ] Change one setting at a time and identify confounding changes.
- [ ] Keep test data out of model and preprocessing selection.
- [ ] Restore the reference files and run `scripts/check.sh`.

## Next {#next}

Continue to [Part IV Checkpoint](/course/part-4/practice/checkpoint).

---
title: Part XI Experiments
---

# Part XI Experiments

Experiments with the finished program. Each has a question, a prediction to write down first, what to change, how to run it, and reference results measured on an Apple M3 with macOS and Rust 1.99.1. Training digits can differ on other platforms. Use the workspace after [Shipping All Three Models](../implementation/05-shipping-all-three-models), run from its root, and keep the `runs/` folder from that lesson. The commands use `deriva` as shorthand for `cargo run --release --quiet -p deriva-cli --`; define it once per shell with `deriva() { cargo run --release --quiet -p deriva-cli -- "$@"; }`. They are written for `sh` or `bash`. In zsh, `2>&1 >/dev/null | head` also copies standard output into the pipe (zsh's `MULTIOS` option), so run `unsetopt multios` once in that shell first. (Running the lines with `sh -c '…'` does not work here: a new `sh` does not know the `deriva` function.)

## 1. Was the capstone's split unlucky? {#exp-split}

**Question.** The program reproduces the capstone's validation result, 27 of 30. Is that typical of this model on Iris?

**Prediction.** Write down how many of 8 other split seeds you expect to give 30/30.

**Change and run.**

```sh
for s in 1 2 3 4 5 6 7 8; do printf 'split %s: ' $s; deriva train-tabular crates/deriva-engine/data/iris.csv --out runs/e1.model --split-seed $s | grep '^validation:'; done
```

**Reference results.**

```text
split 1: validation: loss 0.0616, accuracy 1.000 (30/30)
split 2: validation: loss 0.0571, accuracy 1.000 (30/30)
split 3: validation: loss 0.0823, accuracy 0.967 (29/30)
split 4: validation: loss 0.0589, accuracy 1.000 (30/30)
split 5: validation: loss 0.1321, accuracy 0.967 (29/30)
split 6: validation: loss 0.0387, accuracy 1.000 (30/30)
split 7: validation: loss 0.0728, accuracy 0.967 (29/30)
split 8: validation: loss 0.0117, accuracy 1.000 (30/30)
```

(The `split N:` labels come from the loop's `printf`; the rest of each line is the program's.) Seed 1936 gave 27/30, worse than any of these eight: with 30 validation rows, one row is 3.3 points of accuracy, and which flowers land in the validation set matters as much as the model. The capstone's [held-out evaluation](/course/part-8/research-foundations/held-out-evaluation#heldout-split-variation) page discusses this spread.

## 2. Training–serving skew, measured {#exp-skew}

**Question.** What happens if new measurements arrive in millimetres instead of centimetres?

**Prediction.** The model scales its inputs with the training statistics. Predict the accuracy on the whole file in millimetres, and which class the model will favour.

**Change and run.** Multiply every measurement by 10 and predict with the centimetre model:

```sh
awk -F, -v OFS=, 'NF==5 {print $1*10,$2*10,$3*10,$4*10,$5}' crates/deriva-engine/data/iris.csv > runs/iris-mm.csv
deriva predict-tabular runs/iris.model runs/iris-mm.csv 2>&1 >/dev/null
deriva predict-tabular runs/iris.model runs/iris-mm.csv 2>/dev/null | sort | uniq -c
```

**Reference results.**

```text
runs/iris-mm.csv: 150 rows, accuracy 0.667 (100/150)
  50 Iris-setosa
 100 Iris-virginica
```

Nothing failed, and no message warned. Every flower now looks enormous after scaling, so all versicolor become virginica. The setosa are still right, because their tiny petals still separate them. The file format cannot catch a change of units; only a check of the incoming values against the saved statistics could ([Theory 4 §6](../theory/04-loading-and-validating-data#statistics-travel)). Exercise: add a warning to `predict-tabular` when a scaled value exceeds 10 in absolute value.

## 3. Does the CNN depend on its seed? {#exp-cnn-seed}

**Question.** Part IX reported one seed. How much do the seen and unseen accuracies move with the model seed?

**Prediction.** Write down a range for the unseen accuracy over seeds 1–3.

**Change and run.**

```sh
for s in 1 2 3; do
  deriva train-images runs/shapes-train.txt --out runs/s$s.model --seed $s | grep '^train:'
  deriva predict-images runs/s$s.model runs/shapes-seen.txt 2>&1 >/dev/null | head -n 1
  deriva predict-images runs/s$s.model runs/shapes-unseen.txt 2>&1 >/dev/null | head -n 1
done
```

**Reference results.**

| Seed | Train accuracy | Seen accuracy (loss) | Unseen accuracy (loss) |
| --- | --- | --- | --- |
| 1 | 0.962 | 0.925 (0.2321) | 0.845 (0.4507) |
| 2 | 0.988 | 0.925 (0.1893) | 0.890 (0.3768) |
| 3 | 0.968 | 0.900 (0.2610) | 0.935 (0.2149) |
| 7 (default) | 0.983 | 0.900 (0.2672) | 0.835 (0.4349) |

The unseen accuracy ranges from 0.835 to 0.935 over four seeds, a wider spread than the seen accuracy. With seed 3 it is even *higher* than the seen accuracy. One seed is not enough to compare architectures, which Part IX's experiments also show.

## 4. Data instead of architecture {#exp-all-columns}

**Question.** Part IX asked whether data can supply what the architecture lacks. With the program, the experiment is two commands: train on shapes at every position.

**Prediction.** Predict the unseen accuracy when the training images use left columns 0–5.

**Change and run.**

```sh
deriva make-shapes --out runs/all.txt --columns 0-5
deriva train-images runs/all.txt --out runs/all.model | tail -n 2
deriva predict-images runs/all.model runs/shapes-unseen.txt 2>&1 >/dev/null
```

**Reference results.**

```text
train: loss 0.1078, accuracy 0.985
saved runs/all.model (10683 bytes)
runs/shapes-unseen.txt: 200 images, accuracy 0.920 (184/200), loss 0.2208
confusion (rows = true class ["plus", "cross", "ell", "tee"]): [[47, 2, 0, 1], [2, 47, 1, 0], [0, 1, 43, 6], [0, 1, 2, 47]]
```

0.920 at the "unseen" positions, which the model has now seen, against 0.835 for the default model. The seen-position test set gives 0.890 (loss 0.2991): the training images are spread over twice as many positions, so each position has fewer examples. The file size does not change, because the architecture is the same.

## 5. Half the text {#exp-half-text}

**Question.** How does the language model's held-out loss change with half the training text?

**Prediction.** Predict the step at which the validation loss is lowest, and whether the final loss is above or below the full text's 2.4545.

**Change and run.** `head -c` keeps the first 2,966 bytes, about half of the file:

```sh
head -c 2966 crates/deriva-attention/data/declaration.txt > runs/half.txt
deriva train-text runs/half.txt --out runs/half.model | grep -E '^text|step (400|800)'
```

**Reference results.**

```text
text: 2965 characters, 56 distinct; train 2668, validation 297 (the last tenth)
step 400: batch loss 1.8880, validation loss 2.5003, perplexity 12.19
step 800: batch loss 1.5555, validation loss 2.7684, perplexity 15.93
```

The training loss falls further than with the full text (1.5555 against 1.6379) while the validation loss rises more (2.7684 against 2.4545): more overfitting with less data. The two runs are not strictly comparable, though. The validation tail is a different passage, and the vocabulary has 56 characters instead of 60. Run the whole log to find the lowest validation loss.

## Your own investigations {#exp-open}

- Make a CSV from any small public dataset with numeric features (check its licence), train on it and report the validation accuracy for three split seeds.
- Measure the size of `runs/lm.model` for widths 16, 32 and 64. This needs a small change to `TextSettings`, so do it in a scratch copy. Compare the sizes with the parameter formula.
- Write a 40-byte file that `inspect` accepts as an image model header but that declares a four-million-parameter network. Confirm that `deriva inspect` refuses it at once.

## Record in your journal {#exp-journal}

For each experiment: the question, your prediction, the exact command, the result, and one sentence on what surprised you. Note the platform: training digits can differ from the reference results on Linux.

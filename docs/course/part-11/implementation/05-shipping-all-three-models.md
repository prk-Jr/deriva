---
track: implementation
lesson: Part XI · Implementation lesson 5
status: available
prerequisites:
  - text: Command-Line Programs
    link: /course/part-11/theory/02-command-line-programs
  - text: Loading and Validating Data
    link: /course/part-11/theory/04-loading-and-validating-data
companions:
  - text: The Command-Line Program
    link: /course/part-11/implementation/04-the-command-line-program
---

# Shipping All Three Models

<LessonMeta />

Use the finished program the way its users will. Train a tabular classifier on the Iris file, an image classifier on synthetic shapes, and a character language model on the Declaration excerpt. Save each one, use it from a new process, inspect the files, and see how the program reports mistakes. Every training run reproduces, number for number, the run of the lesson that built the model in memory. That is the strongest check this part has that data files, model files and the program connect the engine without changing what it computes. This lesson adds no code. Continue in the workspace of [The Command-Line Program](./04-the-command-line-program).

## Learning objective {#l5-objective}

Run every command of `deriva` on real data, explain each line it prints, and show that the program, its files and the earlier lessons agree exactly.

## Before you start {#l5-before}

| Theory | Used for |
| --- | --- |
| [Standard output and standard error](../theory/02-command-line-programs#streams) | Reading the redirections below. |
| [Determinism](../theory/02-command-line-programs#determinism) | Why the numbers must match the earlier lessons. |
| [Round trips](../theory/03-file-formats-and-versioning#round-trip) | Why a model used from a new process must give the same text. |
| [What must travel with a model](../theory/04-loading-and-validating-data#statistics-travel) | Why `predict-tabular` takes raw measurements. |

**Release mode.** Every command uses `cargo run --release`. Optimized code trained the language model in about 12 seconds on an Apple M3 (one timed run); a debug build is much slower. The first release build compiles the whole engine, including `wgpu`; later commands start at once.

**Platforms.** The outputs were recorded with Rust 1.99.1 on an Apple M3 running macOS. Training uses `tanh`, `exp` and the normal samples behind the noisy images, whose last bits come from the platform's maths library. Outputs that depend on them are marked as macOS outputs. On Linux the same commands run, but digits may differ. File sizes, headers and error messages are the same everywhere.

**Where files go.** The commands write data and models into a folder `runs/` at the root of your workspace. It is not part of the engine; add `runs/` to your `.gitignore`.

## Step 1 — Build the program {#l5-build}

::: code-group

```text [Output of: mkdir -p runs && cargo run --release --quiet -p deriva-cli -- --version]
deriva 0.1.0
```

:::

## Step 2 — A tabular classifier {#l5-tabular}

Train on the Iris file of [the capstone](/course/part-8/implementation-experiments/iris-capstone). No option is needed: the defaults are the capstone's settings.

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- train-tabular crates/deriva-engine/data/iris.csv --out runs/iris.model]
data: 150 rows, 4 features, classes ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
split (seed 1936): train 120, validation 30
model: [4, 8, 3] tanh, Adam 0.01, batch 16, 60 epochs, seed 7
epoch  1: train loss 1.1839, validation loss 0.7652, accuracy 0.633
epoch 15: train loss 0.1705, validation loss 0.2199, accuracy 0.900
epoch 30: train loss 0.0684, validation loss 0.1353, accuracy 0.900
epoch 45: train loss 0.0474, validation loss 0.1290, accuracy 0.900
epoch 60: train loss 0.0389, validation loss 0.1399, accuracy 0.900
validation: loss 0.1399, accuracy 0.900 (27/30)
saved runs/iris.model (698 bytes)
```

:::

Compare with the capstone's output: the split (120 and 30 rows), every loss and accuracy, and the final 27 of 30 are the same. The program read the CSV with `parse_table`, sorted the classes into the capstone's order, split, scaled and trained exactly as the capstone does. The file is 698 bytes: the capstone's 559-byte Part VII archive plus class names and scaling statistics, as [Theory 3's knowledge check](../theory/03-file-formats-and-versioning#knowledge-check) computes.

What is in the file:

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- inspect runs/iris.model]
runs/iris.model: a tabular model, format version 1, 698 bytes
classes: ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
features: 4 (standardized)
network: Linear 4 -> 8, Tanh, Linear 8 -> 3 (67 parameters)
```

:::

Classify every row of the file. The predictions go to standard output, and the summary to standard error. Here `2>&1 >/dev/null` keeps only the summary ([Theory 2 §4](../theory/02-command-line-programs#streams)):

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- predict-tabular runs/iris.model crates/deriva-engine/data/iris.csv 2>&1 >/dev/null]
crates/deriva-engine/data/iris.csv: 150 rows, accuracy 0.973 (146/150)
```

:::

146 of 150, but 120 of those rows were used for training, so this number is optimistic. The honest estimate is the validation accuracy printed during training. The predictions themselves are one class name per line, ready for other tools:

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- predict-tabular runs/iris.model crates/deriva-engine/data/iris.csv 2>/dev/null | head -n 3]
Iris-setosa
Iris-setosa
Iris-setosa
```

:::

`head` stops reading after three lines. Had the program still been writing, it would have met a closed pipe and treated it as success ([Theory 2 §5](../theory/02-command-line-programs#broken-pipe)). Here the 150 short lines fit in the pipe's buffer, so this run shows nothing about that; the test `a_reader_that_stops_early_is_not_an_error` and the Theory 2 investigation use 200,000 lines.

New flowers, without labels: three measurements typed into a file. The model takes raw centimetres and scales them itself with the statistics it saved.

::: code-group

```text [Output of (macOS): printf '5.0,3.4,1.5,0.2\n6.4,3.2,4.5,1.5\n7.7,3.0,6.1,2.3\n' > runs/new-flowers.csv && cargo run --release --quiet -p deriva-cli -- predict-tabular runs/iris.model runs/new-flowers.csv 2>/dev/null]
Iris-setosa
Iris-versicolor
Iris-virginica
```

:::

A training report is written best effort. Here `head` keeps only its first line, and the model is saved all the same, which `inspect` confirms:

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- train-tabular crates/deriva-engine/data/iris.csv --out runs/iris-again.model | head -n 1 && cargo run --release --quiet -p deriva-cli -- inspect runs/iris-again.model | head -n 1]
data: 150 rows, 4 features, classes ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
runs/iris-again.model: a tabular model, format version 1, 698 bytes
```

:::

Whether or not a write met the closed pipe this time, training ran to the end ([Theory 2 §5](../theory/02-command-line-programs#broken-pipe)). The file is byte for byte the same as `runs/iris.model`, because training is deterministic; check it with `cmp runs/iris.model runs/iris-again.model`.

## Step 3 — An image classifier {#l5-images}

Write the three image sets of [MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn): 150 training images per shape with shapes in the left columns 0–2 (seed 1), 50 test images per shape at the same positions (seed 2), and 50 at unseen positions 3–5 (seed 3).

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- make-shapes --out runs/shapes-train.txt && cargo run --release --quiet -p deriva-cli -- make-shapes --out runs/shapes-seen.txt --per-class 50 --seed 2 && cargo run --release --quiet -p deriva-cli -- make-shapes --out runs/shapes-unseen.txt --per-class 50 --seed 3 --columns 3-5]
wrote 600 images of 8×8 to runs/shapes-train.txt (150 per shape, left columns 0-2, noise 0.25, seed 1)
wrote 200 images of 8×8 to runs/shapes-seen.txt (50 per shape, left columns 0-2, noise 0.25, seed 2)
wrote 200 images of 8×8 to runs/shapes-unseen.txt (50 per shape, left columns 3-5, noise 0.25, seed 3)
```

:::

Each file starts with the format's header:

::: code-group

```text [Output of: head -n 3 runs/shapes-train.txt]
deriva-images 1
size 8 8
classes plus cross ell tee
```

:::

Train the Part IX CNN on the 600 training images:

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- train-images runs/shapes-train.txt --out runs/shapes.model]
data: 600 images of 8×8, classes ["plus", "cross", "ell", "tee"]
model: Part IX CNN, 1316 parameters; Adam 0.01, batch 20, 30 epochs, seed 7
epoch  1: train loss 1.3968
epoch 10: train loss 0.4670
epoch 20: train loss 0.2323
epoch 30: train loss 0.1208
train: loss 0.1079, accuracy 0.983
saved runs/shapes.model (10683 bytes)
```

:::

Test it at seen and unseen positions:

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- predict-images runs/shapes.model runs/shapes-seen.txt 2>&1 >/dev/null]
runs/shapes-seen.txt: 200 images, accuracy 0.900 (180/200), loss 0.2672
confusion (rows = true class ["plus", "cross", "ell", "tee"]): [[46, 3, 1, 0], [4, 45, 0, 1], [3, 0, 44, 3], [4, 1, 0, 45]]
```

:::

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- predict-images runs/shapes.model runs/shapes-unseen.txt 2>&1 >/dev/null]
runs/shapes-unseen.txt: 200 images, accuracy 0.835 (167/200), loss 0.4349
confusion (rows = true class ["plus", "cross", "ell", "tee"]): [[39, 3, 0, 8], [6, 42, 0, 2], [6, 1, 38, 5], [0, 1, 1, 48]]
```

:::

These are Part IX's numbers for the `cnn` arm: last training loss 0.1208, then loss 0.2672 and accuracy 0.900 at seen positions, loss 0.4349 and accuracy 0.835 at unseen ones. Here the images went through text files, and the model through a binary file and a new process. Both round trips are exact, so nothing changed. The confusion matrices add what Part IX did not print: at unseen positions the largest single confusion is pluses taken for tees, 8 of 50.

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- inspect runs/shapes.model]
runs/shapes.model: an image model, format version 1, 10683 bytes
classes: ["plus", "cross", "ell", "tee"]
images: 8×8
network: Conv2d 1x8x8 -> 8x8x8 (3x3, step 1, padding 1), Relu, AvgPool2d 8x8x8 -> 8x4x4 (2x2, step 2), Conv2d 8x4x4 -> 16x4x4 (3x3, step 1, padding 1), Relu, AvgPool2d 16x4x4 -> 16x1x1 (4x4, step 1), Linear 16 -> 4 (1316 parameters)
```

:::

Images to classify usually come without labels. `head -n 5` keeps the header and the first two images of the seen-position file, and `rev | cut -d, -f2- | rev` removes the last comma-separated field of each line, the class name (`cut` leaves lines without a comma, the header lines, unchanged):

::: code-group

```text [Output of (macOS): head -n 5 runs/shapes-seen.txt | rev | cut -d, -f2- | rev > runs/unlabelled.txt && cargo run --release --quiet -p deriva-cli -- predict-images runs/shapes.model runs/unlabelled.txt 2>&1]
plus
plus
runs/unlabelled.txt: 2 images, no labels to compare with
```

:::

Both are pluses, the class of the file's first images. With no labels there is nothing to score, and the summary on standard error says so.

## Step 4 — A character language model {#l5-text}

Train on the Declaration excerpt of [A Character Language Model](/course/part-10/implementation/05-character-language-model):

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- train-text crates/deriva-attention/data/declaration.txt --out runs/lm.model]
text: 5932 characters, 60 distinct; train 5338, validation 594 (the last tenth)
model: 1 block, width 32, 2 heads, MLP 64, context 32; 12380 parameters
training: Adam 0.003, batch 16, 800 steps, seed 1
step 100: batch loss 2.4026, validation loss 2.5962, perplexity 13.41
step 200: batch loss 2.2212, validation loss 2.4867, perplexity 12.02
step 300: batch loss 2.1643, validation loss 2.4017, perplexity 11.04
step 400: batch loss 1.8988, validation loss 2.3927, perplexity 10.94
step 500: batch loss 1.9045, validation loss 2.3990, perplexity 11.01
step 600: batch loss 1.9132, validation loss 2.4365, perplexity 11.43
step 700: batch loss 1.6972, validation loss 2.4611, perplexity 11.72
step 800: batch loss 1.6379, validation loss 2.4545, perplexity 11.64
saved runs/lm.model (99297 bytes)
```

:::

Every validation loss equals Part X's, step by step, including the overfitting after step 400. Now generate from the saved file, in a new process. Greedy decoding:

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- generate runs/lm.model --prompt "He has " --length 120 --greedy]
He has se to them ane to the peoples to the powers of the powers of the powers of the powers of the powers of the powers of the
```

:::

Sampling at temperature 0.8 with seed 4, Part X's settings:

::: code-group

```text [Output of (macOS): cargo run --release --quiet -p deriva-cli -- generate runs/lm.model --prompt "He has " --length 120 --seed 4]
He has nverent and of them feopesendes inforutent inatred legistte of Governmed.
Forlele, Sy le pindistos Nof taboluted inequby
```

:::

Both texts are character for character the ones Part X printed from the model still in memory. Part X showed them with Rust's `{:?}` formatting, which writes the newline as `\n`; here it is a real line break. The default temperature is 0.8, so `--seed 4` alone reproduces the sample.

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- inspect runs/lm.model]
runs/lm.model: a text model, format version 1, 99297 bytes
vocabulary: 60 characters
context: 32 characters
network: 1 block(s), width 32, 2 heads, MLP 64 (12380 parameters)
```

:::

## Step 5 — Mistakes, as users make them {#l5-errors}

A model file of the wrong kind:

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- predict-images runs/lm.model runs/shapes-seen.txt 2>&1; echo "exit status $?"]
deriva: runs/lm.model: expected an image model, found a text model
exit status 1
```

:::

A file cut short, as by a failed download (`head -c 100` keeps the first 100 bytes):

::: code-group

```text [Output of: head -c 100 runs/lm.model > runs/broken.model && cargo run --release --quiet -p deriva-cli -- inspect runs/broken.model 2>&1; echo "exit status $?"]
runs/broken.model: a text model, format version 1, 100 bytes
deriva: runs/broken.model: the file ends too early
exit status 1
```

:::

`inspect` printed what the header says (a text model, version 1) before reading the payload failed. The description went to standard output and the error to standard error; `2>&1` shows both.

A prompt with a character the model never saw:

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- generate runs/lm.model --prompt "#1" 2>&1; echo "exit status $?"]
deriva: --prompt: character '#' at position 0 is not in the vocabulary
exit status 1
```

:::

A data file given to the wrong command (an image file is not a table):

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- train-tabular runs/shapes-seen.txt --out runs/x.model 2>&1; echo "exit status $?"]
deriva: runs/shapes-seen.txt: line 1: expected 2 fields, found 1
exit status 1
```

:::

A usage error, which exits with 2 instead of 1:

::: code-group

```text [Output of: cargo run --release --quiet -p deriva-cli -- generate runs/lm.model --greedy --seed 4 --prompt "He" 2>&1; echo "exit status $?"]
deriva: --greedy takes no --seed or --temperature
Run 'deriva --help' for usage.
exit status 2
```

:::

Every message above starts with the program's name and names the file or option involved. The data-file message gives the line, and nothing was written: `runs/x.model` does not exist.

## What the program shows {#l5-summary}

| Model | Earlier lesson (in memory) | `deriva` (files, new processes) |
| --- | --- | --- |
| Iris MLP | validation 27/30, loss 0.1399 | validation 27/30, loss 0.1399 |
| Part IX CNN | seen 0.900 (loss 0.2672), unseen 0.835 (loss 0.4349) | the same |
| Part X transformer | validation loss 2.4545 at step 800; the greedy and sampled texts | the same, from the saved file |

These numbers are macOS numbers; on another platform both columns change together, because both run the same code with the same maths library. The match does not prove the models are good, and Parts VIII–X discuss how good they are. It proves something narrower: reading data from files, saving models, and loading them in a new process changed none of the arithmetic.

## Experiments {#l5-experiments}

1. **Another split.** Run `train-tabular` with `--split-seed 7` and compare the validation accuracy with the capstone's [experiments](/course/part-8/implementation-experiments/iris-capstone#capstone-experiments), which change the split seed too. Run it twice and confirm the model files are byte-identical (`cmp`).
2. **Your own table.** Make a CSV of two features and two classes (for example points inside and outside a circle) with a header line, train with `--header`, and predict unlabelled points.
3. **Fewer steps.** Train the language model with `--steps 400`. Before running, predict the final validation loss from the log above. Why can you predict it exactly?
4. **A different shape set.** Train the CNN on `--columns 0-5` images (all positions) and test on the unseen set. Compare with Part IX's [experiment 1](/course/part-9/practice/experiments#exp-all-positions).

## Common mistakes and debugging {#l5-mistakes}

| Symptom | Cause | Fix |
| --- | --- | --- |
| `deriva: runs/iris.model: runs is not an existing folder` from a training command, or `deriva: runs/iris.model: No such file or directory (os error 2)` from `predict-tabular` or `inspect` | The `runs/` folder is missing, or the command ran from another directory. | Run from the workspace root after `mkdir -p runs`. |
| Training is far slower than described | A debug build: `--release` is missing. | Add `--release` after `cargo run`. |
| Digits differ from this page on Linux | The platform's maths library. | Expected; compare with your own run of the earlier lesson, which differs the same way. |
| `cargo run` prints `Compiling …` lines into a recorded output | `--quiet` is missing. | Add `--quiet`. |
| With `2>&1 >/dev/null`, the predictions appear too (in zsh, piped into `head`) | zsh's `MULTIOS` option writes to every redirection target ([Theory 2 §4](../theory/02-command-line-programs#streams)). | Run `unsetopt multios` first, or run the line with `sh -c '…'`. |

## Completion criteria {#l5-completion}

- [ ] I trained, saved, inspected and used all three kinds of model with `deriva`.
- [ ] I can explain each line of every training report.
- [ ] I can explain why the numbers equal those of Parts VIII, IX and X.
- [ ] I can explain each error message above and its exit status.

## Next {#l5-next}

Practise in [Part XI exercises](../practice/exercises) and [experiments](../practice/experiments), then take the [checkpoint](../practice/checkpoint).

---
title: Part XI Exercises
---

# Part XI Exercises

Exercises for Shipping Deriva: by hand, predict then run, and explain. Work through them after [Shipping All Three Models](../implementation/05-shipping-all-three-models), in the workspace you built. Answers are in the collapsed blocks; try first.

## By hand {#ex-by-hand}

### 1. Bytes of a header {#ex-header}

Write the first 11 bytes of an image-model file in hexadecimal.

::: details Answer
`44 52 56 41 49 4F 00 00` (`DRVAIO` and two zero bytes), `01 00` (version 1, little-endian), `02` (image). See [Theory 3 §1](../theory/03-file-formats-and-versioning#self-describing).
:::

### 2. A file's size {#ex-size}

A tabular model has classes `a` and `bb`, 3 features, and an MLP `[3, 4, 2]` with ReLU. The Part VII archive has an 11-byte header, a 4-byte width per layer width, and 8 bytes per parameter. How many bytes is the Deriva file?

::: details Answer
Parameters: $3\cdot4+4+4\cdot2+2=26$, so the archive is $11+3\cdot4+26\cdot8=231$ bytes. The Deriva file adds its header (11), the class count (4), the names $(4+1)+(4+2)=11$, the feature count (4), means and deviations $2\cdot3\cdot8=48$, and the archive's length (4): $11+4+11+4+48+4+231=313$ bytes.
:::

### 3. Parameters of a transformer {#ex-parameters}

Use the formula of [Saving and Loading Models](../implementation/02-saving-and-loading-models#l2-text) for a vocabulary of 10, width 8, 2 heads, 2 blocks and an MLP of 16. Check it against `parameter_count` in a test if you like.

::: details Answer
Per block: $4d^2=256$, layer norms $4d=32$, MLP $2dh+h+d=256+16+8=280$: 568. Two blocks: 1,136. Embedding and output: $Vd+dV+V=80+80+10=170$. Final norm $2d=16$. Total $1{,}136+170+16=1{,}322$. The number of heads does not appear: the heads share the width.
:::

### 4. Label numbers {#ex-labels}

A table's rows have the labels `cat`, `Dog`, `cat`, `ant`, `dog`, in that order. What label number does each row get? What would the numbers be with first-appearance order?

::: details Answer
Sorted (by Unicode code point, so capitals first): `Dog` 0, `ant` 1, `cat` 2, `dog` 3. Rows: 2, 0, 2, 1, 3. First appearance: `cat` 0, `Dog` 1, `ant` 2, `dog` 3, rows 0, 1, 0, 2, 3. `Dog` and `dog` are different classes in both: the reader does not change case, as it does not trim spaces ([Theory 4 §1](../theory/04-loading-and-validating-data#csv)).
:::

### 5. Redirections {#ex-redirections}

For `deriva predict-tabular m.bin d.csv`, which of these leave only the summary in the terminal, and which only the predictions? (a) `> out.txt` (b) `2> err.txt` (c) `2>&1 >/dev/null` (d) `>/dev/null 2>&1`

::: details Answer
(a) only the summary on screen (predictions in the file). (b) only the predictions on screen. (c) only the summary, sent where standard output was going. (d) nothing at all: standard output goes to `/dev/null` first, then standard error follows it. See [Theory 2 §4](../theory/02-command-line-programs#streams).
:::

## Predict, then run {#ex-predict}

### 6. Exit statuses {#ex-exit}

Predict the status of each command, then check with `echo $?`: `deriva`, `deriva --help`, `deriva inspect nothing.bin`, `deriva generate x --length 0 --prompt a`, `deriva make-shapes --out runs/s.txt --columns 2-9`.

::: details Answer
2 (no command), 0 (help), 1 (missing file), 2 (`--length must be at least 1`), 1. The last one parses (2-9 is a valid range), but Part IX's `shape_images` refuses column 9, because the shape would leave the image (`deriva: --columns 2-9: last left column (the shape would leave the image) cannot be 9`). That is a failure of the command, not of its spelling.
:::

### 7. A table with a header {#ex-header-run}

Make `runs/xy.csv` with the header `x,y,class` and the rows `0,0,in`, `0,1,in`, `1,0,in`, `3,3,out`, `3,4,out`, `4,3,out`. Predict the first line of `train-tabular`'s report without `--header`, and then with it.

::: details Answer
Without `--header`: `deriva: runs/xy.csv: line 1, field 1: "x" is not a number`. With it: `data: 6 rows, 2 features, classes ["in", "out"]`, then `split (seed 1936): train 5, validation 1`. One row in five, rounded down, is held out.
:::

### 8. Damage one byte {#ex-damage}

Change byte 10 of `runs/iris.model` to `3` (for example with `printf '\x03' | dd of=runs/iris.model bs=1 seek=10 conv=notrunc`). Predict what `deriva inspect` and `deriva predict-tabular` print. Restore the file by training again.

::: details Answer
`inspect` reads the header as a text model, prints `runs/iris.model: a text model, format version 1, 698 bytes`, then fails while reading the payload as one: `heads is 1936290377, more than the limit of 4096`. The text reader took the class count (3) as the number of tokens, the length of `Iris-setosa` (11) as the width, and the four bytes `Iris` as the number of heads: $\texttt{0x73697249}=1{,}936{,}290{,}377$. The limit stops it there, before anything is built. `predict-tabular` says `runs/iris.model: expected a tabular model, found a text model`.
:::

## Explain {#ex-explain}

### 9. Why the Scaler {#ex-scaler}

Explain to someone who has not read Part XI why `deriva-io` has a `Scaler` when Part IV already has a `Standardizer`, and how you know the two agree.

::: details Answer
A saved tabular model must contain the scaling statistics, so that new rows are scaled like the training rows. Part IV's `Standardizer` keeps them private and Part XI does not change earlier crates, so `deriva-io` repeats the computation with the same operations in the same order and exposes the numbers. The test `the_scaler_matches_part_four_bit_for_bit` compares the two outputs bit for bit, including a constant column.
:::

### 10. Why reproduce {#ex-reproduce}

The program's default settings copy the earlier lessons. Explain what you learn when its numbers equal theirs, and what you do *not* learn.

::: details Answer
You learn that reading the data from files, saving the models and loading them in a new process changed none of the arithmetic: same data bits, same weights, same operations in the same order. You do not learn that the models are good (that is what held-out evaluation in Parts VIII–X is for), or that the numbers would match on another platform, where the maths library can change the last bits of both runs.
:::

### 11. Strict or lenient {#ex-strict}

A user complains that `deriva` refuses their CSV because one row in ten thousand has an empty field, and asks for an option to skip such rows. Argue for and against.

::: details Answer
For: the user knows their data, and repairing a large file can be tedious. Against: skipped rows silently change what the model learns, and the report would no longer describe the training data. A middle way keeps the reader strict and adds a separate, explicit cleaning step (or an option such as `--skip-invalid` that *reports* how many rows and which lines it skipped), so the decision is visible. [Theory 4 §2](../theory/04-loading-and-validating-data#strict)
:::

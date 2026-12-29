---
track: theory
lesson: Part XI · Theory lesson 4
status: available
prerequisites:
  - text: File Formats and Versioning
    link: /course/part-11/theory/03-file-formats-and-versioning
  - text: Iris Capstone
    link: /course/part-8/implementation-experiments/iris-capstone
companions:
  - text: Loading Data
    link: /course/part-11/implementation/01-loading-data
  - text: Shipping All Three Models
    link: /course/part-11/implementation/05-shipping-all-three-models
---

# Loading and Validating Data

<LessonMeta />

Every model in the course so far learned from data that a lesson built in code, or from one file read by a parser written for that one file. The Iris capstone's reader, for example, knew there were four measurements and three species names. A product must read files it has never seen: any number of columns, any class names, files with a header line or without, files saved on Windows. When such a file is wrong, the reader must say exactly where. This lesson covers the comma-separated format and what Deriva supports of it, how to validate strictly and report problems usefully, how class names become label numbers, and what must be stored with a model so that new data is treated exactly like training data. It also covers the two other inputs, image files and text corpora.

## Learning objectives

- Describe the comma-separated values format, the parts of RFC 4180 that Deriva supports, and the parts it refuses.
- Explain strict validation, fail-fast reporting and why errors carry line and field numbers.
- Explain how class names are mapped to label numbers, and why sorted order is used for tables.
- Decide whether a table row carries a label when the number of features is known.
- Explain why scaling statistics and class names travel with a model, and what training–serving skew is.
- Describe the normalization applied to text corpora and the limits on every input.

## 1. Comma-separated values {#csv}

A **CSV** file stores a table as text: one row per line, fields separated by commas. It is the most common way to exchange tabular data, but for a long time it had no standard. [RFC 4180](https://www.rfc-editor.org/rfc/rfc4180) (Y. Shafranovich, October 2005) documents the common form. Its main rules:

- each record is on its own line, ended by a line break, written CRLF (`\r\n`); the last record may lack one;
- an optional header line with the same number of fields may come first;
- fields may be enclosed in double quotes, and fields containing commas, quotes or line breaks should be; a quote inside a quoted field is doubled (`""`).

Deriva's tables are numbers followed by a class label, for example a row of the Iris data:

```text
5.1,3.5,1.4,0.2,Iris-setosa
```

**What Deriva supports.** Line breaks `\n` or `\r\n`; an optional header (the `--header` option), which must have as many fields as the rows; any number of numeric columns, up to 4,096; a label in the last column; empty lines *after* the last row, which editors often add.

**What it refuses.** Quoted fields. Supporting quotes properly means handling commas and line breaks inside fields, so a "row" can span several lines. Half-supporting them (stripping quotes but not handling embedded commas) would silently misread some files. Deriva refuses any field containing `"` with an error that names the line and field. Numbers never need quotes, and a label that needs them can be renamed. A real CSV library such as the `csv` crate handles quoting fully; [Implementation lesson 1](../implementation/01-loading-data) explains why the course does without it.

**Spaces are not trimmed.** `5.1, 3.5` has the field `" 3.5"`, and Rust's `f64` parser rejects the leading space. Deriva reports it (`line 1, field 2: " 3.5" is not a number`) instead of guessing. Trimming would be convenient, but a label with a trailing space would then silently become a different class from the same label without it.

## 2. Strict validation {#strict}

A **strict** reader accepts exactly what the format allows and rejects everything else. A **lenient** reader skips or repairs what it does not understand. Leniency feels friendly, but in machine learning it is dangerous: a reader that silently skips malformed rows trains on less data than the user thinks, and one that turns `"n/a"` into 0 trains on made-up values. Nothing crashes, so nobody notices. Deriva's readers are strict:

| Rule | Error, with an example message |
| --- | --- |
| Every row has the same number of fields as the first | `line 7: expected 5 fields, found 4` |
| Every number parses as `f64` | `line 2, field 4: "O.2" is not a number` |
| Every number is finite (`NaN`, `inf` parse, but are refused) | `line 3, field 1: not a finite number` |
| No quotes | `line 1, field 5: quoted fields are not supported` |
| Labels are not empty | `line 9: empty label` |
| No empty line between rows | `line 4: blank line between rows` |
| At least one row | `no rows` |

Rejecting `NaN` follows a rule the course has applied since Part II: NaN must stay visible. One NaN feature makes the standardization statistics NaN, which makes every scaled value and every prediction NaN.

### Fail fast, with a location {#fail-fast}

Deriva stops at the **first** problem (**fail fast**) and reports its line, counting from 1 as editors do, and its field, also counting from 1. The alternative, collecting every problem and reporting all of them, helps when a file has many independent mistakes. It is more code, and the first error often causes the next hundred (one missing comma shifts every later field). Fixing one problem and running again is usually quick, as long as the message points to the exact spot. The image reader reports image rows by their real line in the file, after its three header lines, so `line 5` is the fifth line in your editor.

## 3. From class names to labels {#labels}

A network outputs one score per class, numbered 0, 1, 2…, so every class name must get a number. Two rules are possible:

- **Order of first appearance.** The first label seen becomes 0, and so on. Shuffling the rows of the file then changes the numbering, so the same data could give a model whose output 0 means a different class.
- **Sorted order.** Deriva's choice for tables: the distinct labels, sorted. The numbering depends only on the *set* of labels, not on the row order. The test `class_numbers_do_not_depend_on_row_order` checks this. For the Iris file sorted order happens to equal the capstone's order (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`), which is one reason the program reproduces the capstone exactly.

The image format makes the list **explicit**: its third line, `classes plus cross ell tee`, lists the names in label order. That keeps Part IX's numbering (plus = 0, cross = 1, …), which the exact reproduction of Part IX needs. It also means a file can declare a class that has no images.

Once a model is trained, **its** class list is the authority. `predict-tabular` maps the labels of a new file through the model's list, so a label the model never saw is an error (`line 2: unknown label "medium"`), not a new class. `predict-images` renumbers a file whose header lists the classes in another order by name, so `classes tee ell cross plus` still means what the model means.

## 4. Rows with and without labels {#with-or-without}

At training time every row needs a label. At prediction time the labels are usually unknown, but a labelled file is useful too, because then the program can report accuracy. Deriva accepts both. The trick is that the model knows how many features it takes. With 4 features, a row of 4 fields has no label and a row of 5 has one. The first row decides, and every later row must agree; a file mixing the two is an error. Without a known width this would be ambiguous, which is why training always expects a label. Image files follow the same rule: their header gives the size, so a row of `rows · columns` pixels has no label and a row with one more field has one. `predict-images` classifies either kind and reports accuracy only when there are labels; `train-images` refuses a file without them (`the rows have no labels`).

## 5. Splitting {#split}

`train-tabular` holds out one row in five as a [validation set](/glossary/s-z#validation-set), chosen by a seeded shuffle, exactly like the Iris capstone's 30 of 150 rows. It needs at least 5 rows, and says so if the file has fewer. The split is about honest reporting, not about the model file: the saved model is the one trained on the other four fifths, and its validation accuracy is printed. Images and text follow their own parts' practice: the shapes come as separate training and test files (seen and unseen positions, as in Part IX), and the language model holds out the last tenth of the text, a contiguous tail, so that overlapping windows cannot leak (Part X).

## 6. What must travel with a model {#statistics-travel}

The MLP never sees raw measurements. It sees [standardized](/glossary/s-z#standardization) ones: each feature minus its training mean, divided by its training standard deviation. A new row must be scaled with **the same** numbers. Scaling it with its own statistics, or not at all, gives the network inputs on a different scale from anything it learned. Accuracy collapses, and nothing reports an error. This mismatch between how data is prepared for training and for use has a name: **training–serving skew**.

The cure is to treat preparation as part of the model. A Deriva tabular file holds, in one place:

1. the class names, so predictions can be printed as names;
2. the scaler's means and standard deviations, computed on the training rows only (computing them on all rows would be [data leakage](/glossary/d-f#data-leakage));
3. the MLP itself, as a Part VII archive.

`TabularModel::predict` takes **raw** rows and applies all three steps itself, so a caller cannot forget one. The CNN needs no scaler, because its pixels are already on a fixed scale. The language model needs its **vocabulary**, the sorted list of characters, because token numbers mean nothing without it.

## 7. Text corpora and limits {#corpus}

A text corpus is the simplest input: a UTF-8 file. Deriva normalizes it in two steps, so that the same text always gives the same tokens:

- `\r\n` becomes `\n`, so a file saved on Windows does not add a carriage-return token;
- trailing whitespace is removed, so a final newline (present or not, depending on the editor) does not change the vocabulary.

Bytes that are not valid UTF-8 are reported with the line of the first bad byte. A corpus must be long enough for training: the last tenth must hold at least one 32-character window and its next character, so `train-text` needs at least 330 characters.

Every reader also has **limits**: 64 MiB per file (the program refuses to read more, so even an endless file such as `/dev/zero` fails cleanly), 4,096 numbers per row, image sides of at most 32 pixels and at most 256 classes, at most 4,096 distinct characters in a text. Each limit protects the next stage. A 64 × 64 image would need about 151 million entries for one 3 × 3 convolution's selection matrix ([Theory 3 §5](./03-file-formats-and-versioning#untrusted)), and a vocabulary of 100,000 characters would make the output layer enormous. A limit gives a clear error instead of an out-of-memory crash.

## Key ideas {#key-ideas}

- CSV is one record per line with comma-separated fields. Deriva supports `\n` and `\r\n` line breaks, an optional header and a final label column, and refuses quoted fields rather than half-supporting them.
- Strict validation rejects malformed rows instead of skipping or repairing them. Deriva fails fast and names the line and field, counting from 1.
- Table classes are numbered in sorted order, so row order cannot change the numbering. The image format lists its classes explicitly. A trained model's own class list decides at prediction time.
- With a known feature count, a row's field count tells whether it has a label; every row must agree.
- Scaling statistics, class names and the vocabulary are part of the model, saved with it, so new data is prepared exactly like training data. Forgetting them causes training–serving skew.
- Text is normalized (`\r\n` → `\n`, trailing whitespace removed), and every input has limits that turn impossible sizes into clear errors.

## Common misconceptions

- **"A lenient reader is more user-friendly."** It hides problems until they show up as a bad model, far from their cause.
- **"`NaN` is a number, so a numeric column may contain it."** It parses, but it poisons every statistic it touches. Missing values need a decision, not a parser default.
- **"The scaler is preprocessing, not part of the model."** Without its numbers the model's inputs mean something different. It must be saved with the weights.
- **"The order of classes does not matter."** It decides which output means which class. It must be fixed by a rule (sorted) or by the file (an explicit list), and kept with the model.
- **"Trimming spaces is always harmless."** For labels it can merge or split classes silently.

## Knowledge check

**Conceptual.** A colleague's CSV export writes `"Iris-setosa"` with quotes. What does Deriva report, and why does it not just strip the quotes?

**Mathematical.** A training table has a feature with mean 5.84 and standard deviation 0.83. A new row has the value 7.0 for that feature. What value does the network see? What would it see if the new data were scaled with its own statistics and the new file held only that one row?

**Programming.** The model takes 4 features. What does `parse_table` return for a file whose first row has 4 fields and second row 5?

**Investigation.** Save `crates/deriva-engine/data/iris.csv` with Windows line endings (for example `sed 's/$/\r/'`) and run `train-tabular` on it. Does anything change in the output? Why?

::: details Answers

`line 1, field 5: quoted fields are not supported`. Stripping quotes without handling commas and line breaks inside quoted fields would silently misread other files, so the reader refuses all quoting. $(7.0-5.84)/0.83\approx1.40$. With a single row, its own mean is 7.0 and its spread is zero (treated as 1), so the network would see 0, the value of an average flower. `Err(DataError::Fields { line: 2, expected: 4, found: 5 })`: the first row decided "no labels". Nothing changes: `str::lines` removes the `\r` before `\n`, so every field parses exactly as before.
:::

## Completion criteria

- [ ] I can state the CSV rules Deriva follows and the ones it refuses, with reasons.
- [ ] I can explain strict validation and fail-fast reporting with locations.
- [ ] I can explain how labels are numbered for tables, images and prediction.
- [ ] I can explain how a row's field count decides whether it has a label.
- [ ] I can explain training–serving skew and what a tabular model file stores against it.
- [ ] I can describe corpus normalization and the reasons for each input limit.

## Next

Build the readers in [Loading Data](../implementation/01-loading-data).

New terms from this lesson: [CSV](/glossary/a-c#csv), [strict validation](/glossary/s-z#strict-validation), [fail fast](/glossary/d-f#fail-fast), [label mapping](/glossary/g-m#label-mapping), [training–serving skew](/glossary/s-z#training-serving-skew), [text normalization](/glossary/s-z#text-normalization).

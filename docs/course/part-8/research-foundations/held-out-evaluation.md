---
track: research
lesson: Part VIII · Research Foundations 4
status: available
prerequisites:
  - text: Training and Evaluation
    link: /course/part-4/theory/07-training-and-evaluation
  - text: Overfitting and Regularization
    link: /course/part-4/theory/08-overfitting-and-regularization
  - text: Reproducible Measurements
    link: /course/part-8/research-foundations/reproducible-measurements
companions:
  - text: "Capstone: Iris Classifier"
    link: /course/part-8/implementation-experiments/iris-capstone
---

# Evaluating on Held-Out Data

<LessonMeta />

Every model so far has learned from data the course generated. The capstone trains on 150 measured flowers. A real dataset raises questions a generator hides: what one score means, how much it depends on which rows were held back, and what the file itself gets wrong. This page answers them for a small dataset, so you can read the capstone's result without overclaiming it.

## Learning objectives {#heldout-objectives}

- Explain what a held-out accuracy estimates and what it cannot.
- Compute the resolution and rough uncertainty of an accuracy measured on a few rows.
- Explain why the split itself changes the score, and how stratification and cross-validation respond to that.
- Recognize data-quality issues (duplicates, recorded errors) that affect evaluation.
- Name the Rust standard-library primitives the capstone uses to read text data.

## 1. What a held-out score estimates {#heldout-estimate}

**Held-out data** is data the model never received gradients from. [Part IV](/course/part-4/theory/07-training-and-evaluation#data-splits) separated three roles: training rows supply gradients, validation rows inform choices, and test rows are kept for one final assessment. The capstone uses two of them: 120 training rows and 30 validation rows, with every setting (widths, learning rate, epochs, seeds) fixed in the code before the first run. Nothing is chosen by looking at validation results, so the 30 rows play the role of a test set for that one run.

The quantity of interest is **generalization**: how the model does on flowers it has not seen, drawn the same way as the dataset. A held-out score estimates it under two assumptions. The held-out rows must come from the same population as future inputs. And they must not have influenced the model, directly or through choices. [Generalization](/course/part-4/theory/08-overfitting-and-regularization#generalization)

When either assumption fails, the score describes something narrower. If you rerun with a new learning rate because the validation accuracy looked low, the validation set has started to select the model. Its score is then optimistic, as early stopping's is. A fresh test set, untouched by those choices, would restore the estimate. [Early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping)

## 2. One row is 3.3 points {#heldout-granularity}

Accuracy on $n$ held-out rows is $k/n$, where $k$ is the number classified correctly. With $n = 30$ it can only take the 31 values $0, \tfrac{1}{30}, \tfrac{2}{30}, \dots, 1$. One flower moves it by $\tfrac{1}{30} \approx 0.033$. Two models that differ by "3 points" on 30 rows differ by one flower.

How far could $k/n$ be from the true accuracy $p$? Suppose each held-out row is an independent draw that the fixed model gets right with probability $p$. Then $k$ follows a **binomial distribution**, and the spread of $k/n$ around $p$ has the **standard error**

$$\operatorname{SE} = \sqrt{\frac{p(1-p)}{n}}.$$

Here $p(1-p)$ is the variance of one right-or-wrong outcome (1 for right, 0 for wrong) and dividing by $n$ averages $n$ of them. We do not know $p$, so we substitute the measured accuracy. For 27 of 30, $\sqrt{0.9 \times 0.1 / 30} \approx 0.055$. A spread of about two standard errors on each side, roughly 0.79 to 1.0, is a reasonable order-of-magnitude reading. It is not an exact interval: the formula is an approximation that is poor near 0 and 1 and for small $n$, and at 30 of 30 it gives a standard error of 0, which is plainly too confident. What the arithmetic does show is that 30 rows cannot separate models whose true accuracies differ by a few points.

## 3. The split changes the score {#heldout-split-variation}

The standard error above treats the trained model as fixed and the 30 held-out rows as a random sample. Changing the split changes more than that: a different seed gives a different training set, so a different trained model, as well as different test rows. The formula does not cover that variation.

The capstone accepts the split seed as an argument, so you can measure this directly. With the lesson's fixed settings on Apple M3 (macOS 27.2.1, Rust 1.99.1), split seeds 1 to 20 gave these validation results out of 30:

| Correct of 30 | Seeds | Count |
| ---: | --- | ---: |
| 30 | 1, 2, 4, 6, 8, 10, 14, 17 | 8 |
| 29 | 3, 5, 7, 13, 16, 18, 19, 20 | 8 |
| 28 | 9, 12 | 2 |
| 27 | 11, 15 | 2 |

The mean over these 20 runs is 29.1 of 30 (0.970). The lesson's default seed, 1936, was chosen before any run and gives 27 of 30, at the low end of this range. A report of that one run alone would understate the model. A report of seed 1 alone would claim a perfect classifier. Neither is wrong about its own split; each says little about the next one.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="heldout-splits" viewBox="0 0 340 412" role="img" aria-labelledby="heldout-splits-title heldout-splits-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="heldout-splits-title">The held-out split and how the score varies over 20 split seeds</title>
    <desc id="heldout-splits-desc">The 150 Iris rows are split into 120 training rows, which supply gradients, and 30 held-out rows; accuracy on 30 rows moves in steps of one thirtieth, about 0.033. Bar chart of the number correct out of 30 over split seeds 1 to 20: 27 correct for 2 seeds (11 and 15), 28 for 2 seeds (9 and 12), 29 for 8 seeds and 30 for 8 seeds. The default seed 1936 gives 27; seed 1 gives 30. The mean is 29.1 of 30, 0.970.</desc>
    <text x="10" y="16" font-size="13" font-weight="600" fill="currentColor">150 rows</text>
    <rect x="10" y="24" width="256" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="138" y="44" text-anchor="middle" font-size="13" fill="currentColor">120 training rows</text>
    <rect x="266" y="24" width="64" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="298" y="44" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">30</text>
    <text x="138" y="72" text-anchor="middle" font-size="12" fill="currentColor">supply gradients</text>
    <text x="298" y="72" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">held out</text>
    <text x="10" y="98" font-size="13" fill="currentColor">accuracy on 30 rows moves in steps of 1/30 ≈ 0.033</text>
    <text x="10" y="128" font-size="13" font-weight="600" fill="currentColor">correct of 30, split seeds 1 to 20</text>
    <rect x="40" y="270" width="64" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="72" y="264" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">2 seeds</text>
    <text x="72" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">27</text>
    <rect x="114" y="270" width="64" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="146" y="264" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">2 seeds</text>
    <text x="146" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">28</text>
    <rect x="188" y="162" width="64" height="144" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="220" y="156" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">8 seeds</text>
    <text x="220" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">29</text>
    <rect x="262" y="162" width="64" height="144" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="294" y="156" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">8 seeds</text>
    <text x="294" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">30</text>
    <path d="M34 306L332 306" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="72" y="342" text-anchor="middle" font-size="12" fill="currentColor">↑ default seed</text>
    <text x="72" y="358" text-anchor="middle" font-size="12" fill="currentColor">1936 gives 27</text>
    <text x="10" y="402" font-size="12" fill="currentColor">(1936 is not one of seeds 1 to 20)</text>
    <text x="294" y="342" text-anchor="middle" font-size="12" fill="currentColor">seed 1 gives 30</text>
    <text x="10" y="384" font-size="13" fill="currentColor">mean 29.1 of 30 (0.970)</text>
  </svg>
  <figcaption>The same recipe on twenty different splits, from the table above (measured on Apple M3). Each split trains a different model and tests different rows, so one split's score says little about the next.</figcaption>
</figure>

These 20 runs are not independent measurements either. Their training sets overlap heavily, so their spread understates what fresh data would show. They tell you how sensitive this recipe is to the split, which is what a single split hides.

## 4. Class balance and stratification {#heldout-stratification}

Iris has exactly 50 flowers per species. A plain random split need not keep that balance. Seed 10 above put 13 setosa, 4 versicolor and 13 virginica in the validation set. Versicolor and virginica overlap, and setosa is easy, so a validation set with few versicolor rows tests less of the hard boundary.

A **stratified split** draws the same fraction from each class separately: 10 of each species for a 30-row validation set. It removes one source of split-to-split variation. The capstone uses Part IV's unstratified `Dataset::split` and prints the class counts instead, so the imbalance is visible. Writing a stratified split is one of the lesson's experiments.

## 5. Use every row once: cross-validation {#heldout-cross-validation}

With 150 rows, holding 30 back costs a fifth of the data. **$k$-fold cross-validation** divides the rows into $k$ parts (folds), trains $k$ models, each on $k-1$ folds, and tests each on its remaining fold. Every row is tested exactly once, by a model that never trained on it. The $k$ fold scores give a mean and a spread from non-overlapping test sets.

Cross-validation evaluates a *recipe* (architecture, settings, seeds), not one trained model: it produces $k$ models. If you then choose settings by comparing cross-validation scores, those scores become selection scores again, and an untouched test set is still needed for an unbiased final number.

## 6. Know your data file {#heldout-data-quality}

The UCI copy of Iris records its own problems. Its description file states that rows 35 and 38 differ from Fisher's published table. Both rows now read `4.9,3.1,1.5,0.1,Iris-setosa`, the same as row 10, so that row appears three times. Rows 102 and 143 are also identical. The file has 147 distinct rows.

Two consequences matter for evaluation. A duplicated row can land on both sides of a split, so the model is tested on a flower it trained on. With two duplicate groups among 150 rows the effect is small here, but in larger scraped datasets duplicates can inflate held-out scores badly. And "correcting" rows 35 and 38 would make results incomparable with everyone who uses the UCI file. The capstone keeps the file byte for byte as distributed and states the known differences, rather than silently editing data.

## 7. What 150 rows can and cannot show {#heldout-limits}

They can show that the engine works end to end on real measurements: parsing, scaling, training through the Part VII path, saving and reloading. They can show that a small MLP separates these species far better than chance (one in three). They can show how much a single split's score moves.

They cannot rank two models that differ by a few points. They cannot show how the model behaves on flowers measured differently, other species, or other conditions: the population is one 1936 sample. They cannot say anything about speed or scale. The dataset's own description calls it an "exceedingly simple domain": setosa is linearly separable from the other two species, so a high score does not show that depth or nonlinearity was needed.

## 8. Rust primitives for reading a data file {#heldout-rust-io}

The capstone reads the file with the standard library only. Each primitive below was chosen over an external crate because the format is fixed and tiny.

| Primitive | What it does | Why it matters here |
| --- | --- | --- |
| `std::fs::read_to_string(path)` | Reads a whole file into a `String`, or returns an `io::Error` | 4,551 bytes fit in memory; there is no reason to stream. Invalid UTF-8 is an error, not garbled text. |
| `env!("CARGO_MANIFEST_DIR")` and `concat!` | Compile-time text: the package's directory, joined to a relative path | `cargo run` and `cargo test` use different working directories; an absolute path built at compile time works from both. |
| `str::lines()` | Iterates over lines, removing `\n` or `\r\n` | A file saved on Windows parses the same; no manual `\r` handling. A final empty line from a trailing `\n\n` still appears and must be handled. |
| `str::split(',')` | Iterates over the pieces between commas | Iris has no quoted fields or embedded commas. A general CSV reader would need quoting rules, which is why real projects use a crate such as `csv`. |
| `str::parse::<f64>()` | Converts text to a number, or returns `ParseFloatError` | It accepts `NaN`, `inf` and `infinity`. A successful parse is not a finite measurement, so the parser checks `is_finite` separately. It rejects leading spaces. |
| `slice::split_last` and `Iterator::position` | Separate the last field; find a name's index in a list | The class label is a position in a fixed array, so labels and names cannot drift apart. |
| `std::env::temp_dir()` and `std::process::id()` | The system's temporary directory; this process's number | The saved model goes outside the project, under a name another running process will not use. |
| `#[path = "support/iris.rs"] mod iris;` | Loads a module from a chosen file | The example and the integration test share one parser without adding it to the engine's public API, as Part II's [micrograd lesson](/course/part-2/implementation/07-micrograd-style-experiments) does. |

Error handling follows [Part I](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and): every failure is a variant of an `enum` with the line number, returned through `Result`. A parser that skips bad rows silently would change the dataset without telling anyone.

## Common misconceptions {#heldout-misconceptions}

- **"The validation accuracy is the model's accuracy."** It is one measurement on 30 rows from one split, with a resolution of one row.
- **"Training more and checking validation each time is harmless."** Choosing anything by validation results turns validation into part of training; only an untouched set gives an unbiased final estimate.
- **"A perfect score proves a perfect model."** On 30 rows, 30 of 30 is common for a model that would make mistakes on new data; seeds 1 to 20 above show it.
- **"Fixing obvious errors in a public dataset is always right."** It makes results incomparable with others who use the published file; document the issue instead, or publish the corrected file under a new name.

## Knowledge check {#heldout-check}

**Conceptual.** The capstone fixes every setting before running and never looks at validation results to choose anything. Why does that matter for reading its validation accuracy?

**Mathematical.** A model gets 57 of 60 held-out rows right. What is the accuracy, how much does one row move it, and what is the approximate standard error?

**Programming.** `"NaN".parse::<f64>()` returns `Ok`. Which line of the capstone's parser stops a NaN measurement from reaching the model, and what error does it report?

**Investigation.** Run the capstone with split seeds 10 and 11. Compare the validation class counts and the confusion matrices. Which species pair accounts for the errors?

::: details Answers

Because no choice depended on the validation rows, they act as a test set for that run, and the score is an estimate of generalization for that split rather than a selection score. 57/60 = 0.95; one row moves it by about 0.017; $\sqrt{0.95 \times 0.05 / 60} \approx 0.028$. The `if !value.is_finite()` check returns `DataError::NotFinite` with the line and field. Seed 10 holds back 13, 4 and 13 flowers and classifies all 30 correctly; seed 11 holds back 9, 8 and 13 and labels 3 virginica as versicolor. In all 21 runs measured for this page (seeds 1 to 20 and 1936), every error was between versicolor and virginica and setosa was never confused. A validation set with only 4 versicolor rows offers few chances to make that mistake.
:::

## Completion criteria {#heldout-completion}

- [ ] I can state the resolution and rough standard error of an accuracy measured on $n$ rows.
- [ ] I can explain why one split's score is not a property of the model alone.
- [ ] I can describe stratification and $k$-fold cross-validation and what each controls.
- [ ] I can name the known issues in the UCI Iris file and why the capstone keeps it unchanged.

## Next {#heldout-next}

Continue to [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation), the first advanced theory lesson. The [Iris capstone](/course/part-8/implementation-experiments/iris-capstone), at the end of the implementation experiments, puts this page into practice.

New terms from this lesson: [Held-out data](/glossary/g-m#held-out-data), [Standard error](/glossary/s-z#standard-error), [Stratified split](/glossary/s-z#stratified-split), [Cross-validation](/glossary/a-c#cross-validation).

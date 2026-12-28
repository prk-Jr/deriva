---
track: theory
lesson: Part IV · Theory lesson 7
status: available
prerequisites:
  - text: Optimizers
    link: /course/part-4/theory/06-optimizers
companions:
  - text: Training Loop
    link: /course/part-4/implementation/06-training-loop
---

# Training and Evaluation

<LessonMeta />

A training loop is short, but its order matters. A convincing experiment also needs data that was not used for updates. This lesson separates the mechanics of fitting parameters from the evidence used to judge a fitted model.

## Learning objectives

- State the order of forward, loss, gradient clearing, backward and update.
- Distinguish batches, updates and epochs, including a smaller final batch.
- Separate training, validation and test data without leaking preprocessing information.
- Explain standardization, dataset ownership and deterministic comparisons.
- Distinguish an epoch's changing-model loss from evaluation of one fixed model.

## 1. One update and one epoch {#training-loop}

A **batch** is the set of examples used for one update. A **mini-batch** is smaller than the full training set. An **epoch** visits the training examples once; one epoch can contain many parameter updates.

For each batch, the implementation does:

1. Put the batch features in a constant `Var`; parameters remain trainable leaves.
2. Call the model's forward pass to compute logits.
3. Build a scalar loss from logits and target labels; check that its value is finite.
4. Clear the parameter gradients with `zero_grad`.
5. Run `backward` on the scalar loss.
6. Ask the optimizer to `step`.
7. Keep scalar measurements, then let the temporary graph go out of scope.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="training-loop" viewBox="0 0 340 368" role="img" aria-labelledby="training-loop-title training-loop-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="training-loop-title">The order of one training update, repeated for every batch</title>
    <desc id="training-loop-desc">Seven steps for each batch: 1, put the batch features in a constant Var while parameters stay trainable leaves. 2, forward pass to logits. 3, scalar loss from logits and labels, checked to be finite. 4, zero_grad clears the parameter gradients. 5, backward on the scalar loss. 6, the optimizer step updates the parameters. 7, keep scalar measurements and drop the temporary graph. An arrow returns from step 7 to step 1 for the next batch, which builds a fresh graph.</desc>
    <rect x="1" y="1" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="19" font-size="13" font-weight="600" fill="currentColor">1</text>
    <text x="140" y="19" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Batch features → constant Var</text>
    <text x="140" y="36" text-anchor="middle" font-size="13" fill="currentColor">parameters stay trainable leaves</text>
    <path d="M132 43L132 54" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 49.8L132 54L135.5 49.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="55" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="73" font-size="13" font-weight="600" fill="currentColor">2</text>
    <text x="140" y="73" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Forward pass</text>
    <text x="140" y="90" text-anchor="middle" font-size="13" fill="currentColor">the model computes logits</text>
    <path d="M132 97L132 108" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 103.8L132 108L135.5 103.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="109" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="127" font-size="13" font-weight="600" fill="currentColor">3</text>
    <text x="140" y="127" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Scalar loss</text>
    <text x="140" y="144" text-anchor="middle" font-size="13" fill="currentColor">from logits and labels; check finite</text>
    <path d="M132 151L132 162" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 157.8L132 162L135.5 157.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="163" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="181" font-size="13" font-weight="600" fill="currentColor">4</text>
    <text x="140" y="181" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">zero_grad</text>
    <text x="140" y="198" text-anchor="middle" font-size="13" fill="currentColor">clear the parameter gradients</text>
    <path d="M132 205L132 216" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 211.8L132 216L135.5 211.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="217" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="235" font-size="13" font-weight="600" fill="currentColor">5</text>
    <text x="140" y="235" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">backward</text>
    <text x="140" y="252" text-anchor="middle" font-size="13" fill="currentColor">on the scalar loss</text>
    <path d="M132 259L132 270" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 265.8L132 270L135.5 265.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="271" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="289" font-size="13" font-weight="600" fill="currentColor">6</text>
    <text x="140" y="289" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Optimizer step</text>
    <text x="140" y="306" text-anchor="middle" font-size="13" fill="currentColor">update the parameters</text>
    <path d="M132 313L132 324" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M128.5 319.8L132 324L135.5 319.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="1" y="325" width="262" height="42" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="13" y="343" font-size="13" font-weight="600" fill="currentColor">7</text>
    <text x="140" y="343" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Keep scalar measurements</text>
    <text x="140" y="360" text-anchor="middle" font-size="13" fill="currentColor">then drop the temporary graph</text>
    <path d="M263 346L299 346L299 22L264 22" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M268.2 18.5L264 22L268.2 25.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="329" y="184" text-anchor="middle" font-size="13" fill="currentColor" transform="rotate(-90 329 184)">next batch: a fresh graph</text>
  </svg>
  <figcaption>Clearing (step 4) may also come before the forward pass, but never between backward and the step. With 10 examples and batches of 4, one epoch goes round this loop three times, for batches of 4, 4 and 2.</figcaption>
</figure>

Clearing can also happen before forward; it must happen before the backward call whose gradients should stand alone. It must not happen between that backward call and the update. The next batch needs a fresh forward graph because the parameters have changed.

If a non-finite loss is discovered before backward, the current batch does not update parameters. Earlier batches in the same epoch may already have updated them; an epoch is not an all-or-nothing transaction. Likewise, an error is evidence to diagnose, not an instruction to replace NaN with zero.

## 2. Shuffling and the final batch {#batching}

With 10 examples and batch size 4, an epoch has batches of sizes 4, 4 and 2: three updates, not two. Dropping the last batch would omit examples. Shuffling the row indices before dividing into batches changes which examples contribute together and reduces dependence on a fixed ordering. A seeded generator makes that order reproducible for a fixed sequence of calls.

A mean loss from each batch must be weighted by its number of examples when reporting an epoch average. If batch losses are $\ell_1,\ell_2,\ell_3$, the average is

$$(4\ell_1+4\ell_2+2\ell_3)/10,$$

not $(\ell_1+\ell_2+\ell_3)/3$. Here $\ell_k$ is the mean scalar loss reported for batch $k$.

There is another distinction: each batch's loss was measured **before its own update**, with different parameter values across the epoch. This training average is a useful trace, but is not the loss of the final epoch model on the full training set. To measure that, run evaluation after the epoch with one fixed model.

## 3. Three data roles {#data-splits}

**Training data** supplies the gradients. **Validation data** informs model choices, such as width, learning rate and stopping time. **Test data** is reserved for a final assessment after those choices. Validation affects the experiment indirectly even though no backward pass runs on it.

A **data leak** occurs when information that should be unavailable during learning influences fitting or model selection. Splitting after fitting preprocessing on all examples leaks information. Tuning repeatedly against the test score makes that test set another validation set.

For synthetic independent examples, a seeded random row split is a useful teaching method. It is not universally appropriate. If rows come from the same person, group or time sequence, related rows may need to stay together or time order may need preserving. Our small synthetic experiments do not settle those application-specific choices.

A split's sizes describe how many examples to take. Their sum must not exceed the available rows, and counts must be checked for integer overflow before slicing. Empty datasets and empty requested subsets are errors in this part, because a mean loss and accuracy need examples. Labels must identify valid classes. A dataset with shape $[N,0]$ is allowed as a container with no features, but cannot be passed to our positive-input-width linear layers.

## 4. Standardize from training statistics only {#standardization}

A feature measured in thousands and another measured in fractions can create very different gradient scales. **Standardization** recenters and rescales each input column using statistics fitted on training data.

For feature $j$ across $N$ training examples, define its mean $\mu_j$ and population variance $s_j^2$ by

$$\mu_j=\frac1N\sum_{r=1}^{N}X_{rj},\qquad
s_j^2=\frac1N\sum_{r=1}^{N}(X_{rj}-\mu_j)^2.$$

The nonnegative square root $s_j$ is the standard deviation. It is zero when all values in that column are identical in exact arithmetic. Transform an entry to $X'_{rj}=(X_{rj}-\mu_j)/s_j$. The prime means "transformed", not a derivative in this notation.

For a constant or numerically negligible-spread feature, dividing by zero or a tiny number is unhelpful. The implementation replaces such a scale with 1, leaving a constant column centered at zero. Its threshold is a numerical policy stated in the code, not a universal definition of constant data.

Fit these statistics once on the training subset and apply them unchanged to training, validation and test subsets. The validation mean after transformation need not be zero; only the training statistics define the transformation. A feature-width mismatch must report an error rather than broadcast accidentally.

Even finite raw inputs can overflow while calculating means or squared deviations. The implementation rejects non-finite derived statistics, so they cannot silently turn huge inputs into reassuring zeros. For data with truly extreme ranges, a more robust statistics algorithm would be a separate milestone.

## 5. Evaluate a fixed model {#evaluation}

`evaluate` computes cross-entropy and accuracy without calling backward or the optimizer. **Accuracy** is the number of correct class predictions divided by the number of examples. An accuracy of 1 means all examples in that set were classified correctly, not that every future example will be correct.

Prediction chooses a largest class logit. Ties require a deterministic policy; neither tied class has a numerically higher score. The metrics implementation documents which index it chooses. The standalone prediction helper rejects NaN because it has no meaningful score ordering. It permits ordered infinities, which can determine an argmax but are not valid training logits: the cross-entropy called by training and evaluation rejects non-finite input logits and non-finite results produced by shifting. A valid class decision alone therefore does not establish a numerically valid loss.

Our `evaluate` still creates a transient autograd graph because the layer's parameters require gradients. No backward call means it leaves parameter gradient buffers unchanged, but is not the same as a dedicated `no_grad` execution mode. The graph is dropped when local handles are released. This bounded implementation favors reusing one forward path over adding an execution context now.

Model selection records validation loss after each epoch. [Early stopping](./08-overfitting-and-regularization#early-stopping) can restore the best parameter snapshot. Test data stays outside that loop. Report both loss and accuracy: confidence and class decisions answer different questions.

## 6. Rust data and comparison primitives {#rust-data}

`Dataset` owns a feature `Tensor` and a `Vec<usize>` of class labels. A label is an index, so `usize` matches indexing; it is not a differentiable floating-point input. Construction checks matrix rank, nonempty examples, label count, label range and finite features. It permits a zero-width feature matrix as a container; the linear layers require positive widths. `Result` propagates validation failures; the `NnError` enum distinguishes invalid settings, shapes and data instead of collapsing them into a string. Tensor errors retain the underlying cause through the error conversion.

`&[usize]` is a borrowed list of row indices. `subset` gathers matching rows and labels into a new dataset. Shuffled rows can be scattered or repeated, so a single contiguous view cannot represent every selection.

In the [training loop](../implementation/06-training-loop), each call to `subset` first copies **all** feature values with `Tensor::to_vec`, then copies the selected rows from that temporary vector. With $N$ rows, $D$ features per row and batch size $B$, the first copy alone moves $ND\lceil N/B\rceil$ values per epoch. For a fixed positive feature width and $1\le B\le N$, that grows as $\Theta(N^2/B)$. This is data preparation work, separate from forward and backward computation. Borrowing the contiguous feature slice would let the gather copy just the chosen rows, totaling $ND$ feature values across an epoch.

`chunks(batch_size)` borrows successive groups of indices, including the final short group. `windows(2)` in the MLP constructor instead visits overlapping adjacent width pairs: $[2,8,3]$ yields $[2,8]$ then $[8,3]$. Both are standard slice methods; they express different grouping rules.

An `Option<usize>` such as early-stopping patience distinguishes `None` (disabled) from `Some(n)` (configured). Zero patience is rejected; it is not the disabled setting. A `Vec<EpochRecord>` stores small numeric records rather than full loss graphs.

Floating-point values do not have an ordinary total order because NaN is unordered. `partial_cmp` therefore returns an `Option<Ordering>`; `total_cmp` gives a deterministic ordering over all bit-level cases, including NaN and signed zeros. A comparison such as `min_by` needs an `Ordering`, so examples can use `total_cmp` for recorded finite losses. This does **not** make NaN a valid model score. Validate numerical health before interpreting an ordered minimum. `Ordering` is the standard enum with `Less`, `Equal` and `Greater` cases.

The XOR experiment reads a controlled variant from `std::env::args()`, an iterator of owned `String` values. Position 0 is conventionally the executable name; `nth(1)` skips it and returns the next argument as `Option<String>`. `unwrap_or_else` supplies a fallback only for `None`: the closure `|| "tanh".into()` takes no arguments and converts the borrowed string literal into an owned `String` through `Into`. This keeps the default run repeatable while permitting the documented `identity` and `zeros` experiment variants. A full command-line parser is unnecessary for these few controlled choices.

An iterator's `min_by` returns an `Option`, because an empty sequence has no minimum. The classification example uses `unwrap` only after a fixed positive epoch count and a successful `fit` guarantee a nonempty history. In a general tool with user-selected zero epochs, handle `None` explicitly instead.

## 7. Reproducible does not mean universal {#reproducibility}

Record model widths, activation, initialization, random seeds, data split, batch size, optimizer settings, stopping rule and software versions. Changing the order of random calls can change initialization or shuffling even when the seed is unchanged. Separate generators for data, splitting and model initialization make experiments easier to compare.

A deterministic tiny example is a regression check, not a universal learning result. Compare multiple seeds for broader claims; report the distribution of outcomes and any failures. The [browser playground](/visual-lab/neural-network-playground) trains on all its displayed points and has no separate test set. It demonstrates fitting and architecture, not held-out generalization.

## Key ideas {#key-ideas}

- Each update runs forward, builds a scalar loss, clears the gradients with `zero_grad`, runs `backward` and asks the optimizer to `step`. Clearing must happen before that backward call, never between it and the update, and the next batch needs a fresh forward graph.
- An epoch visits the training examples once and can contain many updates. The smaller final batch is kept, and an epoch average weights each batch's mean loss by its number of examples.
- Each batch's loss is measured before its own update, so the training average is a trace, not the loss of the final model. To measure that, evaluate one fixed model after the epoch.
- Training data supplies the gradients, validation data informs model choices, and test data is reserved for a final assessment. A data leak lets information that should be unavailable influence fitting or model selection.
- Standardization recenters and rescales each feature with the mean and standard deviation fitted on the training subset only, then applies them unchanged to training, validation and test subsets.
- `evaluate` computes cross-entropy and accuracy without calling backward or the optimizer; report both. Record seeds and settings, and treat a deterministic tiny example as a regression check, not a universal result.

## Common misconceptions

- **One epoch means one update.** It does only when the full dataset forms one batch.
- **Validation data is untouched because it has no gradient.** It influences model selection.
- **The last batch can be ignored in the average.** Its examples deserve the same per-example weight.
- **Evaluation automatically disables autograd.** Our implementation avoids backward but still constructs a temporary graph.

## Knowledge check

**Conceptual.** Why must test data remain outside early-stopping decisions?

**Mathematical.** Two batches have sizes 3 and 1 with mean losses 2 and 6. What is the example-weighted mean, and how many updates occur?

**Programming.** Why store `f64` losses in history rather than `Var` losses? Does `total_cmp` validate a loss?

**Investigation.** Fit a standardizer on training data, then transform validation data. Predict whether each validation column must have mean zero. Check before deciding that a nonzero mean is a preprocessing bug.

::: details Answers

Stopping time is a model choice; consulting test data for it leaks evaluation information. The average is $(3\cdot2+1\cdot6)/4=3$ and there are two updates. Scalar records avoid retaining old graphs. `total_cmp` only defines ordering, including for NaN; it does not validate the values. Validation columns need not have mean zero because they use the training subset's mean and scale, not statistics fitted on themselves.
:::

## Completion criteria

- [ ] I can write the training-step order and locate gradient clearing.
- [ ] I can count updates and weight a final short batch correctly.
- [ ] I can explain data leakage and training-only preprocessing.
- [ ] I can distinguish changing-model training averages from fixed-model evaluation.

## Next

[Overfitting and Regularization](./08-overfitting-and-regularization) explains why fitting the training set is insufficient. [Training Loop](../implementation/06-training-loop) implements the mechanics; [First Classification Model](../implementation/08-first-classification-model) uses separate datasets.

New terms from this lesson: [epoch](/glossary/d-f#epoch), [mini-batch](/glossary/g-m#mini-batch), [training set](/glossary/s-z#training-set), [validation set](/glossary/s-z#validation-set), [test set](/glossary/s-z#test-set), [data leakage](/glossary/d-f#data-leakage), [standardization](/glossary/s-z#standardization).

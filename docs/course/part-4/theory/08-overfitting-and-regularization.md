---
track: theory
lesson: Part IV · Theory lesson 8
status: available
prerequisites:
  - text: Training and Evaluation
    link: /course/part-4/theory/07-training-and-evaluation
companions:
  - text: First Classification Model
    link: /course/part-4/implementation/08-first-classification-model
---

# Overfitting and Regularization

<LessonMeta />

A model can become very good at the examples it has seen and remain poor on new ones. Regularization is a way to constrain fitting; evaluation determines whether those constraints help for the task. Neither a low training loss nor a bigger network is a substitute for that evidence.

## Learning objectives

- Distinguish underfitting, overfitting and a generalization gap.
- Derive the squared-weight penalty gradient and its connection to SGD weight decay.
- Explain validation-based early stopping and parameter snapshots.
- State the limits of tiny-data and single-seed evidence.

## 1. Fitting and generalizing are different {#generalization}

**Generalization** means useful behavior on examples not used to choose the model. An observed test result estimates that behavior for the sampled data and task; it is not a guarantee for every future distribution.

**Underfitting** describes failing to capture relevant structure even in training data. The model might be too limited, optimization might not have progressed far enough, or inputs might omit needed information. **Overfitting** describes fitting details of the training sample that do not carry over well to unseen examples.

A **generalization gap** is a difference between training and held-out performance. Compare the same metric, preprocessing and fixed model on both sets. A high average loss measured during a changing training epoch and a low post-epoch validation loss are not directly comparable evidence of an inverted gap.

If both fixed-model training and validation losses are high, investigate capacity, features, optimization and bugs before naming overfitting. If training loss keeps falling while validation loss worsens, overfitting is a useful hypothesis. Other explanations include a distribution mismatch, noisy validation data or a preprocessing error. Look for evidence rather than diagnosing from one number.

## 2. A penalty for large weights {#weight-decay}

Let $L_{\mathrm{data}}$ be the mean prediction loss, $W$ denote all weight entries, and $\lambda\geq0$ be a configured penalty strength. An **L2 penalty** adds half the sum of squared weight entries:

$$L_{\mathrm{total}}=L_{\mathrm{data}}+\frac\lambda2\sum_k W_k^2.$$

The subscript $k$ visits every scalar weight. "L2" refers to the Euclidean norm: $\sum_kW_k^2=\lVert W\rVert_2^2$. The factor $1/2$ makes the derivative simple:

$$\frac{\partial L_{\mathrm{total}}}{\partial W_k}=g_k+\lambda W_k,$$

where $g_k$ is the data-loss gradient. Plain SGD gives

$$W_k\leftarrow W_k-\eta(g_k+\lambda W_k)=(1-\eta\lambda)W_k-\eta g_k.$$

The multiplication by $1-\eta\lambda$ motivates the name **weight decay**. It encourages smaller weights under suitable settings; it does not guarantee better validation results. If $\eta\lambda$ is too large, even the "shrink" interpretation breaks down.

This part's SGD adds the penalty gradient before its momentum recurrence. Its `weight_decay` is **coupled L2 regularization**, not a separate decay applied independently of momentum. We apply it to rank-2-or-higher parameters, which are weight matrices in our dense layers, and leave rank-1 biases alone. That is a convenient convention for this model family, not a general rule that every vector is a bias.

For a weight of 2, data gradient 0, rate 0.1 and decay 0.5 with zero momentum, the new weight is $2-0.1(1)=1.9$. A bias vector with those same scalar values remains 2 under this policy. The printed training loss remains the **data loss**; the optimizer's added penalty does not automatically appear in that loss value or its gradient buffer.

Adam here has no weight-decay setting. Adding $\lambda W$ to Adam's gradient is not equivalent to multiplying weights by $1-\eta\lambda$ separately, because Adam rescales and averages the supplied gradient. A decoupled AdamW implementation is outside this part. Do not present this SGD option as if it already implemented AdamW.

## 3. Stop using validation evidence {#early-stopping}

**Early stopping** selects a training duration from validation behavior. After each epoch, record validation loss. When it is a new strict minimum, save the model parameters and remember that epoch. If no improvement occurs for the configured **patience**, stop.

For validation losses $[0.8,0.6,0.7,0.65,0.66]$ and patience 2, epoch 2 is best. Epochs 3 and 4 give two consecutive non-improvements, so training stops after epoch 4 and restores epoch 2's parameters. A tie is not a strict improvement in this implementation. Patience counts epochs, not batches or seconds.

Restoring only the most recent model would defeat the point: the last epoch might already be worse. `FitSettings::patience` is `None` to disable early stopping and retain the last epoch. With `Some(n)`, the training function restores the best observed epoch's parameter values. A patience of 0 is rejected.

The snapshot is a `Vec<Tensor>` holding the immutable values returned by parameter handles. Because tensors share immutable storage, cloning a snapshot does not eagerly copy every element. Subsequent updates replace parameter values, so the earlier snapshot remains unchanged. Saving gradient buffers is unnecessary for evaluating a selected model.

The routine restores **model parameters only**, not momentum velocity, Adam averages, random-generator state or gradient buffers. This is sufficient for evaluating the selected model. To resume ordinary training after restoration, create a fresh optimizer and clear gradients; exact continuation from that historical epoch would require a complete training-state checkpoint, which is outside this part. `EpochRecord` remains a record of the run, not of a replay after restoration.

## 4. Other constraints and their scope {#alternatives}

A smaller architecture reduces the functions the model can represent, but can also underfit. Gathering more representative training examples can help identify patterns, but duplicated or leaked examples add little trustworthy evidence. Data quality and split design are part of the problem.

**Dropout** randomly removes activation contributions during training and uses a corresponding inference convention. **Data augmentation** creates task-appropriate altered examples. These are useful ideas, but not implemented by this part's `Layer` interface or training loop. Dropout would require distinguishing training and evaluation behavior, unlike the fixed activations here. Mentioning a technique is not claiming the engine supports it. [Part XII](/course/part-12/theory/04-dropout-and-training-modes) later adds dropout, with an explicit training and evaluation mode.

We begin with the explicit SGD penalty and early stopping because they reuse the model and optimizer separation already built. They reveal the roles of objective, update rule and selection criterion without adding hidden execution modes.

## 5. Design a fair experiment {#experiment}

The [classification example](../implementation/08-first-classification-model) uses this course's Adam, which has no decay setting. Inspect the weight update in [the SGD optimizer's test](../implementation/05-optimizers). From the learner workspace root, run `cargo test -p deriva-nn --test optimizer weight_decay_shrinks_weights_but_not_biases`. Before running, predict which of the two parameters changes under a zero data gradient.

To design a separate classification comparison, use SGD in both runs and change only its decay. Hold the split, initialization, batch order and evaluation protocol fixed. Choose settings on validation data. Measure the test score after that choice. The optimizer test isolates one update, while this proposed comparison would measure the effect of decay over a training run.

The [Neural Network Playground](/visual-lab/neural-network-playground) shows fitting to displayed points and cannot diagnose overfitting because it has no held-out split. A beautiful decision surface is a representation to inspect, not a generalization score.

## Key ideas {#key-ideas}

- Generalization is useful behavior on examples not used to choose the model. Underfitting misses relevant structure even in the training data; overfitting fits details of the training sample that do not carry over to unseen examples.
- A generalization gap compares the same metric, preprocessing and fixed model on training and held-out data. If training loss keeps falling while validation loss worsens, overfitting is a useful hypothesis to check against evidence.
- An L2 penalty adds $\frac\lambda2\sum_k W_k^2$ to the loss, so each weight's gradient gains $\lambda W_k$, and plain SGD multiplies the weight by $1-\eta\lambda$: weight decay.
- This part's SGD adds the penalty gradient before its momentum recurrence and applies it to weight matrices, not to rank-1 biases. Adam here has no weight-decay setting.
- Early stopping records validation loss after each epoch, saves the parameters at each new strict minimum, stops after the configured patience without improvement, and restores the best epoch's parameters only.
- A fair comparison changes one setting, chooses settings on validation data, and measures the test score only after that choice.

## Common misconceptions

- **Overfitting means low training accuracy.** It can occur with excellent training performance and poor held-out performance.
- **Regularization guarantees better test scores.** It trades fitting freedom against assumptions and must be evaluated.
- **Our printed training loss includes weight decay.** The SGD optimizer adds the penalty gradient separately.
- **Restoring weights restores training state.** Optimizer and random state are separate.

## Knowledge check

**Conceptual.** Why is a validation-selected stopping epoch a model choice?

**Mathematical.** For weight $W=3$, data gradient $g=1$, learning rate $0.1$, decay $0.2$ and zero momentum, compute the update.

**Programming.** Why do immutable tensor snapshots remain valid after `set_value`? What must change before resumed training?

**Investigation.** Explain which quantity the SGD test isolates and why it cannot establish a change in validation loss. Outline the measurements for the separate classification comparison.

::: details Answers

Validation chooses how much fitting to retain and therefore changes the selected parameters. The added gradient is $0.2(3)=0.6$, so the new weight is $3-0.1(1.6)=2.84$. `set_value` replaces the leaf's tensor instead of mutating shared snapshot storage. Recreate optimizer state and clear gradients before ordinary resumed training, unless a complete historical training checkpoint was also restored. The SGD test isolates one update under a zero data gradient: the weight shrinks and the bias does not change. One update on fixed values involves no held-out data, so it cannot show a change in validation loss. For the classification comparison, use SGD in both runs and change only its decay; hold the split, initialization, batch order and evaluation protocol fixed; record training and validation loss, choose the setting on validation data, then measure the test score once. Greater decay can reduce fitting and sometimes improve validation, but can also underfit; the experiment must decide for its settings.
:::

## Completion criteria

- [ ] I can distinguish underfitting from an observed generalization gap.
- [ ] I can derive the SGD penalty update and identify excluded parameters.
- [ ] I can simulate patience and best-parameter restoration.
- [ ] I can explain what state early stopping does not restore.

## Next

[Weight Initialization](./09-weight-initialization) explains the model's starting point. [First Classification Model](../implementation/08-first-classification-model) puts splitting, fitting and selection together.

New terms from this lesson: [generalization](/glossary/g-m#generalization), [underfitting](/glossary/s-z#underfitting), [overfitting](/glossary/n-r#overfitting), [weight decay](/glossary/s-z#weight-decay), [early stopping](/glossary/d-f#early-stopping), [patience](/glossary/n-r#patience).

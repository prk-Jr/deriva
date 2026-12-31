---
track: theory
lesson: Part XII · Theory lesson 5
status: available
prerequisites:
  - text: Dropout and Training Modes
    link: /course/part-12/theory/04-dropout-and-training-modes
  - text: The Transformer Block
    link: /course/part-10/theory/06-the-transformer-block
  - text: Channels, Filters and Sharing
    link: /course/part-9/theory/03-channels-filters-and-sharing
companions:
  - text: Batch Normalization in Code
    link: /course/part-12/implementation/05-batch-normalization
---

# Batch Normalization

<LessonMeta />

Part X normalized each **row**: every example was rescaled by its own mean and variance. **Batch normalization** normalizes each **column** instead: every feature is rescaled by its mean and variance over the examples of the batch. That small change has large consequences:

- an example's output depends on the other examples in its batch;
- training and evaluation must behave differently;
- the layer must keep **running statistics**, state that is not a parameter.

## Learning objectives

- Contrast batch and layer normalization on the same matrix, and say which axis each reduces.
- Compute a batch-normalized batch by hand, with $\gamma$, $\beta$ and $\varepsilon$.
- Explain why gradients flow through the batch statistics, and what that implies for each example's gradient.
- Update running statistics by hand, with the momentum convention and Bessel's correction.
- Explain the train/eval asymmetry and its consequences, including batches of one.
- Apply batch normalization to the channels of Part IX's images.
- State what is and is not known about why batch normalization helps.

## 1. Columns, not rows {#t5-axes}

Take a batch $X$ of shape $[B, F]$: $B$ examples, $F$ features.

| | Layer normalization (Part X) | Batch normalization |
| --- | --- | --- |
| Statistics over | each **row**: the $F$ features of one example | each **column**: one feature over the $B$ examples |
| Depends on other examples? | no | yes |
| Train and evaluate the same way? | yes | no |
| Needs a minimum batch size? | no | at least 2 values per column in training |

Part X's theory already noted this difference ([layer versus batch normalization](/course/part-10/theory/06-the-transformer-block#layer-norm)). Here it is implemented.

## 2. The formula {#t5-formula}

For column $j$, over the $B$ rows of the batch:

$$\mu_j = \frac1B\sum_{i} X_{ij},\qquad \sigma^2_j = \frac1B\sum_i (X_{ij}-\mu_j)^2,\qquad
Y_{ij} = \gamma_j\,\frac{X_{ij}-\mu_j}{\sqrt{\sigma^2_j+\varepsilon}} + \beta_j .$$

- $\mu_j$ and $\sigma^2_j$ are the column's mean and variance. The variance divides by $B$: it describes this batch, and is not an estimate.
- $\varepsilon$, here $10^{-5}$, keeps the division finite when a column is constant.
- $\gamma_j$ (the gain) and $\beta_j$ (the shift) are learned parameters, one per column, starting at 1 and 0. They let training choose a different scale and offset for each feature.

**By hand.** $X = \begin{bmatrix}1&10\\2&20\\3&30\\4&40\end{bmatrix}$. Column 1 has mean 2.5, deviations $-1.5, -0.5, 0.5, 1.5$ and variance $(2.25+0.25+0.25+2.25)/4 = 1.25$. So $Y_{\cdot1} \approx [-1.3416, -0.4472, 0.4472, 1.3416]$. Column 2 is ten times column 1, so it normalizes to the same numbers.

The square root uses lesson 1's `Var::sqrt`. Part X used $\exp(-\tfrac12\ln(\cdot))$, and the two agree within $10^{-14}$ in the tests.

## 3. Gradients through the batch statistics {#t5-gradient}

In training, $\mu_j$ and $\sigma_j^2$ are computed from the batch, so they depend on every $X_{ij}$ in the column. The gradient with respect to one example's input has three paths: directly, through $\mu_j$, and through $\sigma_j^2$. Autograd follows all three, because the statistics are built from `sum_axis`, subtraction, multiplication and `sqrt`, each with its own rule. Nothing special is needed.

Two consequences follow:

- **Each example's gradient depends on the other examples in the batch.** Batch normalization couples examples in a way no other layer of this course does.
- **The gradients of a column add up to 0.** Adding the same constant to a whole column changes $\mu_j$ by that constant and changes nothing after normalization. So the loss cannot depend on such a shift, and the gradient components along it sum to 0. [Lesson 5](/course/part-12/implementation/05-batch-normalization#l5-milestone) prints this check.

## 4. Running statistics {#t5-running}

At evaluation there may be no batch, or a batch of one example, or a batch whose composition should not matter. Batch normalization therefore keeps **running statistics**, an average of the batch statistics seen in training, and uses those at evaluation.

After every training-mode batch, with **momentum** $m$ (0.1 here):

$$\hat\mu_j \leftarrow (1-m)\,\hat\mu_j + m\,\mu_j,\qquad \hat\sigma^2_j \leftarrow (1-m)\,\hat\sigma^2_j + m\,\frac{B}{B-1}\,\sigma^2_j .$$

They start at $\hat\mu = 0$ and $\hat\sigma^2 = 1$.

- **The momentum convention is the opposite of an optimizer's.** Here $m$ is the weight of the *new* batch. In SGD with [momentum](/glossary/g-m#momentum), the momentum is the weight of the *old* velocity. The name is the common one, and the opposite meaning is a frequent source of confusion.
- **Bessel's correction.** The batch's $\sigma^2_j$ divides by $B$. As an estimate of the variance of all the data it is biased low, by a factor $(B-1)/B$ on average. Multiplying by $B/(B-1)$ removes that bias. The normalization itself still uses the batch's own $\sigma_j^2$.
- **A batch of one row** has $\sigma^2_j = 0$ and $B - 1 = 0$. It has no variance to normalize by and no estimate to contribute. Deriva treats it as an error in training mode. In evaluation mode a single row is fine.
- **The update uses values, not graph nodes.** The running statistics are plain numbers. Keeping the computation graph of every past batch would make memory grow without bound.

**By hand,** one update from the start, with the batch above. $\hat\mu_1 = 0.9\cdot0 + 0.1\cdot2.5 = 0.25$, and $\hat\sigma^2_1 = 0.9\cdot1 + 0.1\cdot\frac43\cdot1.25 = 1.0667$. The statistics approach the batch's about 10% of the remaining way per batch, so a network needs many batches before its evaluation mode is useful.

## 5. Evaluation, and why it differs {#t5-eval}

In evaluation, $\hat\mu$ and $\hat\sigma^2$ replace the batch statistics, as constants:

$$Y_{ij} = \gamma_j\,\frac{X_{ij}-\hat\mu_j}{\sqrt{\hat\sigma^2_j+\varepsilon}} + \beta_j .$$

Now each example is processed independently, and its output is the same alone or in any batch.

Training mode is not. Lesson 6 measured a batch-normalized network's validation accuracy using batch statistics:

- batches of 2: 0.503;
- batches of 8: 0.627;
- batches of 32: 0.680;
- one batch of 300: 0.723.

With running statistics the accuracy was 0.720 at every size. Small batches give noisy estimates of $\mu$ and $\sigma$. That is the cost of training with batch statistics, and the reason evaluation does not use them.

## 6. Channels in a CNN {#t5-channels}

In an image network the natural "feature" is a **channel**. One filter's output should be normalized by statistics over every pixel of every image in the batch, not separately for each pixel. Part IX stores a batch of $C$-channel images of $P$ pixels as rows of $C\cdot P$ numbers, one channel after another ([channels-first rows](/course/part-9/theory/03-channels-filters-and-sharing)). To normalize per channel:

1. reshape `[B, C·P]` to `[B, C, P]`;
2. swap the last two axes, giving `[B, P, C]`;
3. reshape to `[B·P, C]`: one column per channel, with $B\cdot P$ values each;
4. normalize each column as in section 2;
5. undo the three steps.

For a feature layer, $P = 1$ and the reshapes do nothing. The minimum in training is now 2 values *per channel*, so one image with several pixels is enough.

## 7. Why does it help? {#t5-why}

Ioffe and Szegedy (2015) introduced batch normalization as a way of "reducing internal covariate shift": keeping the distribution of each layer's inputs stable while earlier layers change. Santurkar et al. (2018) argued that this "distributional stability ... has little to do with the success" of batch normalization, and that it instead makes the optimization landscape "significantly smoother". The question is still studied.

This course makes no claim about the mechanism. What lesson 6 measured on one deep spirals network is that batch normalization kept 65% validation accuracy at a learning rate (0.3) where the same network without it collapsed to predicting a single class. Layer normalization at the same places reached 43%. That was one seed. Over model seeds 1 to 10, batch normalization never collapsed to a single class at rate 0.3 (it reached 62–74%), while layer normalization collapsed in 7 of the 10 and the unnormalized network in all 10.

## 8. State that is not a parameter {#t5-state}

The running statistics are part of the model, since evaluation needs them, but they are not **parameters**:

- No gradient adjusts them, so they are not in `parameters()`. An optimizer given them would fail on their missing gradients.
- Restoring "the best epoch's parameters" (Part IV's early stopping) would not restore them. Deriva's `fit_with_mode` has no early stopping for this reason, and the statistics have their own `snapshot` and `restore`.
- Part XI's model files store parameters only, so a batch-normalized model cannot be saved in them. That is a stated limitation.

## 9. Rust: statistics behind `&self` {#t5-rust}

`forward(&self, …)` must update the running statistics in training mode. They live in a `RunningStats` handle: an `Rc<RefCell<(Tensor, Tensor)>>`.

- **`RefCell`** allows replacing the pair through a shared reference, checked at run time.
- **`Rc`** lets callers hold a second handle, for example to snapshot the statistics before an experiment that runs training-mode passes it must not keep.
- **`Tensor` values** share storage, so a snapshot is cheap.

The statistics are replaced inside the training-mode normalization, once the batch's normalized values have been computed. An error before that point leaves them as they were.

## Key ideas {#key-ideas}

- Batch normalization normalizes each column over the batch. Layer normalization normalizes each row over its features.
- In training the batch statistics are part of the graph, so each example's gradient depends on the others, and each column's gradient sums to 0.
- Running statistics update by $(1-m)\cdot$old $+\ m\cdot$new, with Bessel's correction on the variance. A one-row training batch is an error.
- Evaluation uses the running statistics and treats every example alone. Training mode depends on batch composition, and less so as batches grow.
- Running statistics are state, not parameters: never trained, not in `parameters()`, and not saved by Part XI's files.

## Common misconceptions

- **"Batch norm and layer norm are interchangeable."** They reduce different axes. In lesson 6 they behaved very differently in the same network.
- **"Evaluation mode is just training mode without updates."** Evaluation uses different statistics, the running ones.
- **"The running variance equals the last batch's variance."** It is a moving average of many batches, with Bessel's correction.
- **"Batch norm works because it removes internal covariate shift."** That was the original motivation. Later work disputes it, and the mechanism is not settled.

## Knowledge check

**Conceptual.** Why can a batch-normalized network classify a single example in evaluation mode, but not train on it?

**Mathematical.** A column $[2, 4, 6]$ with $\varepsilon$ neglected. Give $\mu$, $\sigma^2$ and the normalized column. Then give one running-statistic update from $\hat\mu = 0$, $\hat\sigma^2 = 1$ with $m = 0.1$.

**Programming.** Why does `BatchNorm` update its statistics after computing the batch's normalized values rather than before?

**Investigation.** With momentum 1, what are the running statistics after one training batch? What happens to evaluation if that last batch was unusual?

::: details Answers

**Conceptual.** Evaluation uses stored statistics, so one example suffices. Training needs a variance over at least two values per channel.

**Mathematical.** $\mu = 4$, $\sigma^2 = 8/3$, so the column is $\pm 2/\sqrt{8/3} = \pm1.2247$ and $0$. The update gives $\hat\mu = 0.4$ and $\hat\sigma^2 = 0.9 + 0.1\cdot\tfrac32\cdot\tfrac83 = 1.3$.

**Programming.** If computing the normalized values failed, updated statistics would remain from a batch that produced no output.

**Investigation.** They equal that batch's statistics (variance with Bessel's correction). An unusual last batch would shift every evaluation-mode output.
:::

## Completion criteria

- [ ] I can compute batch normalization of a small batch by hand.
- [ ] I can update running statistics by hand, and explain the momentum convention and Bessel's correction.
- [ ] I can explain why training mode depends on the batch and evaluation mode does not.
- [ ] I can reshape channels-first image rows for per-channel statistics.

## Next

Implementation: [Batch Normalization in Code](../implementation/05-batch-normalization), then [Measuring the Techniques](../implementation/06-measuring-the-techniques).

Sources: S. Ioffe and C. Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, arXiv:1502.03167 (2015). S. Santurkar, D. Tsipras, A. Ilyas and A. Madry, *How Does Batch Normalization Help Optimization?*, arXiv:1805.11604 (2018).

New terms from this lesson: [batch normalization](/glossary/a-c#batch-normalization), [running statistics](/glossary/n-r#running-statistics), [Bessel's correction](/glossary/a-c#bessel-s-correction).

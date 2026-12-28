---
track: theory
lesson: Part X · Theory lesson 7
status: available
prerequisites:
  - text: The Transformer Block
    link: /course/part-10/theory/06-the-transformer-block
  - text: Training and Evaluation
    link: /course/part-4/theory/07-training-and-evaluation
  - text: Overfitting and Regularization
    link: /course/part-4/theory/08-overfitting-and-regularization
companions:
  - text: The Transformer and the k-back Task
    link: /course/part-10/implementation/04-transformer-and-k-back-task
  - text: A Character Language Model
    link: /course/part-10/implementation/05-character-language-model
---

# Training Language Models

<LessonMeta />

The pieces are ready: embeddings and position codes, attention blocks, a final layer norm and a linear layer that scores every token of the vocabulary. This lesson turns them into a trained **language model**. It covers the loss at every position, perplexity, the baselines that say whether a number is good, a validation split that does not leak, generating text, and what attention costs as sequences grow.

## Learning objectives

- Write the next-token loss of a sequence and explain which positions are scored.
- Explain how per-sequence backward passes add up to the gradient of a batch mean.
- Define perplexity and relate it to uniform guessing and counting baselines.
- Choose a held-out split for text that does not leak, and recognize overfitting in a run.
- Describe greedy decoding, sampling and temperature, and why greedy text repeats.
- Count the cost of attention and explain the $O(T^2)$ term.

## 1. The model and its loss {#loss}

A **decoder-only transformer** (the kind used for language models) computes:

$$X_0=\text{select\_rows}(E,\ x)+P,\qquad X_\ell=\operatorname{Block}_\ell(X_{\ell-1}),\qquad Z=\operatorname{LN}(X_L)\,W+b.$$

$Z$ has shape $[T,V]$: row $t$ holds the logits for the token after position $t$. With targets $y_t=x_{t+1}$, the loss of one window is the [cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) averaged over positions:

$$L=-\frac1T\sum_{t=0}^{T-1}\ln p_t(y_t),\qquad p_t=\operatorname{softmax}(Z_t).$$

Part IV's `cross_entropy` computes exactly this from a $[T,V]$ matrix and $T$ labels. For a language model every position is scored. In the **k-back task** of [Implementation lesson 4](../implementation/04-transformer-and-k-back-task) the target at position $t$ is the token $k$ places back, so positions $t<k$ have no target. `Transformer::loss(tokens, targets, first)` scores positions `first..T` only, selecting those rows of $Z$ with the same [one-hot product](./02-embeddings#one-hot-product) used for embeddings.

## 2. Batches without a batch dimension {#batches}

Part III's matrix product is two-dimensional, so one forward pass handles one $[T,d]$ sequence. A batch of $B$ sequences is handled by running each one, scaling its loss by $1/B$ and calling `backward` on it. Gradients **accumulate**: `backward` adds into each parameter's stored gradient ([gradient accumulation](/course/part-2/theory/09-gradient-accumulation)). After $B$ passes each parameter holds

$$\sum_{b=1}^{B}\frac1B\,\frac{\partial L_b}{\partial\theta}=\frac{\partial}{\partial\theta}\Big(\frac1B\sum_bL_b\Big),$$

the gradient of the batch mean, because differentiation is linear. One optimizer step follows. `Transformer::train_step` does exactly this, after clearing old gradients, and the test `a_training_step_follows_the_gradient_of_the_mean_loss` compares it with one backward pass through the explicitly summed loss.

It is slower than a true batched product (more, smaller matrix products, and one graph per sequence), but needs no 3-D tensors. Part IV's `fit` is not used: it shuffles individual rows of one data matrix, while here an example is a whole sequence.

## 3. Perplexity and baselines {#perplexity}

A loss of 2.39 nats per character is hard to picture. **Perplexity** is its exponential:

$$\operatorname{PPL}=e^{L}.$$

If a model gave every one of $V$ tokens probability $1/V$, its loss would be $\ln V$ and its perplexity exactly $V$. So perplexity reads as an "effective number of equally likely choices": a perplexity of 10.9 over a 60-character vocabulary means the model is, on average, about as unsure as a uniform choice among 11 characters. Lower is better; it is only comparable between models evaluated on the same text with the same vocabulary.

A number needs a baseline. Three cheap predictors bracket what a model has learned:

| Predictor | What it knows | Validation loss on our text |
| --- | --- | --- |
| uniform | nothing | $\ln 60=4.0943$ |
| **unigram** | how often each character occurs | 3.0427 |
| **bigram** | how often each character follows each other one | 2.6357 |

Both counting models add one to every count ("add-one smoothing") so no probability is zero. The numbers are printed by [Implementation lesson 5](../implementation/05-character-language-model#lm-run), computed on exactly the validation targets the model is scored on. Add-one is a weak baseline for 60 characters: it gives every unseen pair as much weight as one observation. Adding a smaller $\alpha$ instead of 1 to every count does better on the same 18 validation windows: 2.5711 with $\alpha=0.5$, 2.5302 with $0.2$ and 2.5212 with $0.1$ (computed for this lesson; $\alpha$ was chosen by looking at the validation loss, so 2.5212 is slightly optimistic). A per-position MLP can at best learn a bigram table ([Theory lesson 1](./01-sequences-and-tokens#why-not-mlp)), so the bigram, not the add-one number, is the bar a model must clear by using more than the current character, which attention makes possible. The transformer still beats the tuned bigram: 2.4867 at step 200 and 2.3927 at step 400 in the lesson's run, and 2.4868 even without position codes ([experiment 9](../practice/experiments#lm-no-positions)).

## 4. Splitting a text honestly {#split}

The [three data roles](/course/part-4/theory/07-training-and-evaluation#data-splits) apply to text, with one trap. Windows that overlap share characters: if training windows are drawn from anywhere in the text and validation windows too, a validation window is mostly *inside* some training window, and its loss measures memorization. The implementation therefore holds out a **contiguous tail**: the first 90% of the characters for training, the last 10% (594 characters) for validation. No training window reaches into it. The cost is that the tail is not a random sample: here it is the last grievances of the Declaration, which repeat the training text's style ("He has …") but not its sentences.

**Overfitting** is easy to see with 5,338 training characters and 12,380 parameters. In the recorded run the validation loss falls to 2.3927 at step 400, then rises to 2.4545 by step 800, while the batch loss, noisy from batch to batch (1.8988, 1.9045, 1.9132, 1.6972, 1.6379 at steps 400 to 800), ends lower ([Overfitting and Regularization](/course/part-4/theory/08-overfitting-and-regularization#generalization)). The model is learning sentences of the training text by heart. Stopping at the best validation step is [early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping); choosing that step *by looking at validation* makes the validation number optimistic, so a third, untouched split would be needed to report it. The course reports the run as it is.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="lm-loss" viewBox="0 0 340 430" role="img" aria-labelledby="lm-loss-title lm-loss-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="lm-loss-title">Validation and batch loss of the character language model over 800 steps</title>
    <desc id="lm-loss-desc">Line chart of the character language model's recorded run, loss against training step from 100 to 800, y axis from 1.5 to 2.7. step 100: batch 2.4026, validation 2.5962; step 200: batch 2.2212, validation 2.4867; step 300: batch 2.1643, validation 2.4017; step 400: batch 1.8988, validation 2.3927; step 500: batch 1.9045, validation 2.399; step 600: batch 1.9132, validation 2.4365; step 700: batch 1.6972, validation 2.4611; step 800: batch 1.6379, validation 2.4545. A dotted horizontal line marks the bigram baseline at 2.6357. The validation loss is below the baseline from the first measurement at step 100, is lowest at step 400, 2.3927, then rises to 2.4545 at step 800, while the batch loss, noisy from batch to batch, ends lower at 1.6379.</desc>
    <path d="M52 236L326 236" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="42" y="240" text-anchor="end" font-size="12" fill="currentColor">1.5</text>
    <path d="M52 186L326 186" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="42" y="190" text-anchor="end" font-size="12" fill="currentColor">1.8</text>
    <path d="M52 136L326 136" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="42" y="140" text-anchor="end" font-size="12" fill="currentColor">2.1</text>
    <path d="M52 86L326 86" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="42" y="90" text-anchor="end" font-size="12" fill="currentColor">2.4</text>
    <path d="M52 36L326 36" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="42" y="40" text-anchor="end" font-size="12" fill="currentColor">2.7</text>
    <path d="M52 236L52 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="52" y="255" text-anchor="middle" font-size="12" fill="currentColor">100</text>
    <path d="M91.1 236L91.1 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="91.1" y="255" text-anchor="middle" font-size="12" fill="currentColor">200</text>
    <path d="M130.3 236L130.3 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="130.3" y="255" text-anchor="middle" font-size="12" fill="currentColor">300</text>
    <path d="M169.4 236L169.4 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="169.4" y="255" text-anchor="middle" font-size="12" fill="currentColor">400</text>
    <path d="M208.6 236L208.6 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="208.6" y="255" text-anchor="middle" font-size="12" fill="currentColor">500</text>
    <path d="M247.7 236L247.7 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="247.7" y="255" text-anchor="middle" font-size="12" fill="currentColor">600</text>
    <path d="M286.9 236L286.9 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="286.9" y="255" text-anchor="middle" font-size="12" fill="currentColor">700</text>
    <path d="M326 236L326 241" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="326" y="255" text-anchor="middle" font-size="12" fill="currentColor">800</text>
    <path d="M52 236L326 236" fill="none" stroke="currentColor" stroke-width="1.2" />
    <path d="M52 30L52 236" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="187" y="274" text-anchor="middle" font-size="12" fill="currentColor">training step</text>
    <text x="12" y="18" font-size="12" fill="currentColor">loss (nats per character; axis starts at 1.5)</text>
    <path d="M52 46.7L326 46.7" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="2 3" />
    <text x="326" y="41.7" text-anchor="end" font-size="12" fill="currentColor">bigram baseline 2.6357</text>
    <path d="M52 53.3L91.1 71.6L130.3 85.7L169.4 87.2L208.6 86.2L247.7 79.9L286.9 75.8L326 76.9" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" />
    <path d="M52 85.6L91.1 115.8L130.3 125.3L169.4 169.5L208.6 168.6L247.7 167.1L286.9 203.1L326 213" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 3" />
    <circle cx="52" cy="53.3" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="48.5" y="82.1" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="91.1" cy="71.6" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="87.6" y="112.3" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="130.3" cy="85.7" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="126.8" y="121.8" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="169.4" cy="87.2" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="165.9" y="166" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="208.6" cy="86.2" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="205.1" y="165.1" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="247.7" cy="79.9" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="244.2" y="163.6" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="286.9" cy="75.8" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="283.4" y="199.6" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="326" cy="76.9" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <rect x="322.5" y="209.5" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <text x="169.4" y="105.2" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">lowest 2.3927</text>
    <text x="326" y="231" text-anchor="end" font-size="12" fill="currentColor">1.6379</text>
    <path d="M12 294L36 294" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" />
    <circle cx="24" cy="294" r="4" fill="var(--vp-c-brand-1)" stroke="var(--vp-c-brand-1)" stroke-width="1.5" />
    <text x="42" y="298" font-size="12" fill="currentColor">validation loss</text>
    <path d="M160 294L184 294" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 3" />
    <rect x="168.5" y="290.5" width="7" height="7" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <text x="190" y="298" font-size="12" fill="currentColor">batch loss (one batch)</text>
    <text x="12" y="324" font-size="12" font-weight="600" fill="currentColor">step</text>
    <text x="12" y="342" font-size="12" fill="currentColor">validation</text>
    <text x="12" y="360" font-size="12" fill="currentColor">batch</text>
    <text x="128" y="324" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">100</text>
    <text x="128" y="342" text-anchor="end" font-size="12" fill="currentColor">2.5962</text>
    <text x="128" y="360" text-anchor="end" font-size="12" fill="currentColor">2.4026</text>
    <text x="186" y="324" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">200</text>
    <text x="186" y="342" text-anchor="end" font-size="12" fill="currentColor">2.4867</text>
    <text x="186" y="360" text-anchor="end" font-size="12" fill="currentColor">2.2212</text>
    <text x="244" y="324" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">300</text>
    <text x="244" y="342" text-anchor="end" font-size="12" fill="currentColor">2.4017</text>
    <text x="244" y="360" text-anchor="end" font-size="12" fill="currentColor">2.1643</text>
    <text x="302" y="324" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">400</text>
    <text x="302" y="342" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">2.3927</text>
    <text x="302" y="360" text-anchor="end" font-size="12" fill="currentColor">1.8988</text>
    <text x="12" y="386" font-size="12" font-weight="600" fill="currentColor">step</text>
    <text x="12" y="404" font-size="12" fill="currentColor">validation</text>
    <text x="12" y="422" font-size="12" fill="currentColor">batch</text>
    <text x="128" y="386" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">500</text>
    <text x="128" y="404" text-anchor="end" font-size="12" fill="currentColor">2.3990</text>
    <text x="128" y="422" text-anchor="end" font-size="12" fill="currentColor">1.9045</text>
    <text x="186" y="386" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">600</text>
    <text x="186" y="404" text-anchor="end" font-size="12" fill="currentColor">2.4365</text>
    <text x="186" y="422" text-anchor="end" font-size="12" fill="currentColor">1.9132</text>
    <text x="244" y="386" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">700</text>
    <text x="244" y="404" text-anchor="end" font-size="12" fill="currentColor">2.4611</text>
    <text x="244" y="422" text-anchor="end" font-size="12" fill="currentColor">1.6972</text>
    <text x="302" y="386" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">800</text>
    <text x="302" y="404" text-anchor="end" font-size="12" fill="currentColor">2.4545</text>
    <text x="302" y="422" text-anchor="end" font-size="12" fill="currentColor">1.6379</text>
  </svg>
  <figcaption>The run recorded in <a href="../implementation/05-character-language-model#lm-run">Implementation lesson 5</a> on Apple M3. The batch loss is measured on one training batch, so it is noisy. After step 400 the validation loss rises while the batch loss ends lower: the overfitting described above.</figcaption>
</figure>

## 5. Generating text {#generation}

A trained model gives $P(x_{t+1}\mid x_0,\dots,x_t)$. **Autoregressive generation** turns that into text: start from a **prompt**, compute the logits of the last position, choose a token, append it, repeat. Only the last $C$ tokens are fed in, the **context window**, because the model was trained on windows of $C=32$; position codes beyond 31 were never seen in training.

How to choose:

- **Greedy decoding** takes the most probable token every time. It is deterministic and often falls into a loop: once "of the powers" is the most likely continuation of "of the powers", it repeats forever. The recorded greedy output does exactly this.
- **Sampling** draws a token with the model's probabilities, using the seeded `Random` from Part IV so the text is reproducible. **Temperature** $\tau$ divides the logits first, $\operatorname{softmax}(z/\tau)$: $\tau<1$ sharpens the distribution towards greedy, $\tau>1$ flattens it towards uniform. Scores $[\ln1,\ln3]$ give probabilities $[0.25,0.75]$ at $\tau=1$ and $[0.1,0.9]$ at $\tau=0.5$, because halving $\tau$ squares the odds; the test `sampling_follows_the_softmax_probabilities` checks both shares within 0.02 over 8,000 draws.

Sampled text from a model this small has the shape of the training text (spaces between word-sized pieces, frequent short words such as "and" and "of", a newline after a full stop, fragments such as "legis" and "Govern") with many invented words.

## 6. The cost of attention {#cost}

Count multiply-adds for one block on one sequence of length $T$, width $d$, $h$ heads of width $d/h$ and MLP width $n$:

| Step | Multiply-adds |
| --- | --- |
| $Q$, $K$, $V$ projections | $3Td^2$ |
| scores $QK^{\mathsf T}$, all heads | $T^2d$ |
| weights times values, all heads | $T^2d$ |
| output projections | $Td^2$ |
| MLP | $2Tdn$ |

The projections and MLP grow like $T$; the two score steps grow like $T^2$. Memory behaves the same way: each head stores a $[T,T]$ weight matrix, and autograd keeps it for the backward pass. For the language model of Implementation lesson 5 ($T=32$, $d=32$, $n=64$) that is $98{,}304+32{,}768+32{,}768+32{,}768+131{,}072=327{,}680$ multiply-adds per block: the $T^2$ terms are a fifth. At $T=1024$ with the same widths they would be $2\times1024^2\times32\approx67$ million against about 8.4 million for everything else: attention's **quadratic cost** dominates. That is why long-context models need either a lot of memory or attention variants that avoid storing the full matrix.

Measured on an Apple M3 (macOS, Rust 1.99.1, other programs running), three runs of the whole Implementation lesson 5 example in release mode took 11.66, 12.23 and 11.85 seconds, and one run in the default debug build took 5 minutes 52 seconds with identical output. Your numbers will differ; the ratio is the reason the lesson runs it with `--release`.

## Key ideas {#key-ideas}

- A decoder-only transformer outputs $[T,V]$ logits; the loss is the mean cross-entropy over the scored positions, all of them for a language model.
- Scaling each sequence's loss by $1/B$ and calling `backward` per sequence accumulates exactly the gradient of the batch mean.
- Perplexity is $e^{L}$: uniform guessing over $V$ tokens gives $V$. On our text the unigram and bigram baselines reach 3.0427 and 2.6357.
- Hold out a contiguous tail so overlapping windows cannot leak. With 5,338 training characters the model overfits after about 400 steps.
- Generation appends one chosen token at a time. Greedy decoding repeats; seeded sampling with temperature trades certainty for variety.
- Attention costs $2T^2d$ multiply-adds and $T^2$ stored weights per head and layer, which dominates for long sequences.

## Common misconceptions

- **"Lower training loss means a better language model."** Only held-out loss says that, and here it rises while training loss falls.
- **"Perplexity 10 means ten words are possible."** It is an average uncertainty, as if choosing uniformly among ten tokens; the actual distribution can be very uneven.
- **"Greedy decoding gives the most likely text."** It gives the most likely *next token* each time; the most likely sequence can differ, and greedy text often loops.
- **"Random windows are a fine validation set."** Overlap with training windows leaks the answers.

## Knowledge check

**Conceptual.** Why must the language model's context during generation not exceed the training window length?

**Mathematical.** A validation loss of 2.3927 corresponds to which perplexity? What loss corresponds to perplexity 60 on a 60-token vocabulary?

**Programming.** In `train_step`, why is each sequence's loss multiplied by `1/B` *before* `backward`, rather than dividing the gradients afterwards?

**Investigation.** Change `STEPS` in the language model example to 400 and predict the final validation loss and the look of the greedy text before running.

::: details Answers

Position codes and attention patterns for positions beyond the training length were never trained, so the model's behaviour there is untested. $e^{2.3927}\approx10.94$, as printed at step 400; perplexity 60 means loss $\ln60\approx4.0943$, the uniform baseline. Scaling before `backward` lets the gradients accumulate directly into the mean, with no extra pass over the parameters; dividing afterwards would be equivalent mathematically but needs a second step, and the optimizer would have to be told. With 400 steps the run is identical up to step 400 (same seeds, same batches), so the final validation loss is 2.3927; the greedy text will differ, and checking that is the point of the experiment.
:::

## Completion criteria

- [ ] I can write the next-token loss and say which positions are scored in both tasks.
- [ ] I can explain why per-sequence backward passes give the batch-mean gradient.
- [ ] I can convert between loss and perplexity and compare with the baselines.
- [ ] I can explain the contiguous split and read overfitting from a training log.
- [ ] I can explain greedy decoding, sampling and temperature.
- [ ] I can count attention's cost and explain the $T^2$ term.

## Next

Implement and train the model in [The Transformer and the k-back Task](../implementation/04-transformer-and-k-back-task), then [A Character Language Model](../implementation/05-character-language-model).

New terms from this lesson: [decoder-only transformer](/glossary/d-f#decoder-only-transformer), [perplexity](/glossary/n-r#perplexity), [unigram model](/glossary/s-z#unigram-model), [autoregressive generation](/glossary/a-c#autoregressive-generation), [prompt](/glossary/n-r#prompt), [context window](/glossary/a-c#context-window), [greedy decoding](/glossary/g-m#greedy-decoding), [temperature](/glossary/s-z#temperature), [quadratic cost of attention](/glossary/n-r#quadratic-cost-of-attention).

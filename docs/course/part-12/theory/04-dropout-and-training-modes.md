---
track: theory
lesson: Part XII · Theory lesson 4
status: available
prerequisites:
  - text: Overfitting and Regularization
    link: /course/part-4/theory/08-overfitting-and-regularization
  - text: Weight Initialization
    link: /course/part-4/theory/09-weight-initialization
companions:
  - text: Training Modes and Dropout
    link: /course/part-12/implementation/04-training-modes-and-dropout
---

# Dropout and Training Modes

<LessonMeta />

[Part IV](/course/part-4/theory/08-overfitting-and-regularization#alternatives) named [dropout](/glossary/d-f#dropout) and left it out, because its `Layer` interface could not tell training from evaluation. This lesson covers three things:

- **Dropout itself:** random zeros during training, rescaled so that nothing changes on average.
- **Why it needs a mode.**
- **How Deriva gives layers a mode** without changing Part IV's interface, and what goes wrong when a training loop forgets to switch it.

## Learning objectives

- Define dropout, and derive the scale that keeps each element's expected value.
- Contrast inverted dropout with the original form, and say what each needs at evaluation.
- Explain why a layer with random training behaviour needs an explicit training or evaluation mode, and why evaluation is the safe default.
- Compare four ways to deliver the mode to layers, and justify the shared handle.
- Explain `Rc<Cell<_>>`, `RefCell` and drop guards as they are used here.

## 1. What dropout does {#t4-what}

During training, a dropout layer with rate $p$ sets each element of its input to 0 independently, with probability $p$. The next layer sees a different random subset of its inputs at every step. It cannot rely on any single unit being present, and must spread what it learns across many units. Srivastava et al. (2014) describe the goal as preventing units from "co-adapting too much", and report that it reduces overfitting on several benchmarks.

There is also an **ensemble view**. Each mask defines a "thinned" network, and training samples a different one at every step. Evaluating the full network approximates averaging the predictions of all of them. That is a heuristic, a way to think about dropout, not a theorem about any particular network.

## 2. Inverted dropout and the scale $1/(1-p)$ {#t4-inverted}

Write the mask as $m_i \in \{0, 1\}$, with $m_i = 1$ with probability $1-p$. Multiplying by the mask alone shrinks the expected value of every element:

$$\mathbb{E}[m_i x_i] = (1-p)\,x_i.$$

$\mathbb{E}$ is the expectation, the average over many masks. The next layer would see inputs about $(1-p)$ times smaller in training than in evaluation, where nothing is dropped. There are two fixes:

- **Original dropout** multiplies by the mask in training and scales the weights by $1-p$ at test time, as Srivastava et al. describe ("a single unthinned network that has smaller weights"). Evaluation then needs to know $p$.
- **Inverted dropout** scales the survivors in training instead: each kept element is multiplied by $1/(1-p)$, so

$$\mathbb{E}\Big[\frac{m_i}{1-p}\,x_i\Big] = x_i.$$

Evaluation is then the identity and needs to know nothing. Deriva uses inverted dropout.

With $p = ½$ every survivor is doubled. A $4\times6$ matrix of ones becomes 2s and 0s, and its mean is 1 only on average. [Lesson 4's milestone](/course/part-12/implementation/04-training-modes-and-dropout#l4-milestone) drew 11 survivors of 24, a mean of 0.92. A test averaging 20,000 elements finds the mean within 0.02 of 1.

**The gradient.** The mask is a constant, so $\partial(m_i x_i/(1-p))/\partial x_i = m_i/(1-p)$. Dropped elements pass back exactly 0, and survivors pass back $g/(1-p)$.

**Settings.** $p$ must be at least 0 and below 1. At $p = 1$ everything is dropped and $1/(1-p)$ divides by zero. At $p = 0$ the layer is the identity even in training.

## 3. Why a mode {#t4-mode}

An activation function computes the same thing every time. A dropout layer computes something random in training and the identity in evaluation. Something must tell it which. That something is the **mode**, with two **phases**:

- **Training mode:** dropout drops. Batch normalization (theory lesson 5) uses the statistics of the current batch and updates its running averages.
- **Evaluation mode:** dropout passes its input through. Batch normalization uses its stored averages and changes nothing.

Forgetting to switch is a classic bug, and it fails silently in either direction:

- **Training while in evaluation mode:** dropout never drops. Training runs, the numbers look plausible, and the regularization you asked for never happened.
- **Evaluating while in training mode:** predictions are random, so two evaluations of the same model on the same data disagree. Batch normalization would also change its averages while being evaluated.

Deriva's mode starts in **evaluation**. A model that is built and called therefore predicts the same way every time, and training code must explicitly ask for training mode. The opposite default would make every forgotten switch produce random predictions, which is a worse failure for a user who only wants to predict. [Lesson 4's tests](/course/part-12/implementation/04-training-modes-and-dropout#l4-tests) show both silent failures with Part IV's `fit`, which knows nothing about modes.

## 4. How the mode reaches the layers {#t4-design}

Part IV's `Layer` has one method that matters here: `forward(&self, input)`. `Sequential` keeps its layers private, and `train_epoch` and `evaluate` accept any `&dyn Layer`. The mode must reach a dropout layer buried inside a `Sequential`, through those unchanged functions. Four designs were considered:

| Design | How | Verdict |
| --- | --- | --- |
| **A shared handle** (chosen) | Create one `Mode` per network and give each mode-dependent layer a clone when it is built. The training loop switches the handle. | Works with every existing container and loop. The state is explicit: you can see which layers share it. |
| A method on layers, `set_training(&self, bool)` | The caller walks the network. | `Sequential` hides its layers, and a `Box<dyn Layer>` cannot be asked whether it is a dropout layer. It would need a new container and new loops. |
| A mode argument, `forward(&self, x, mode)` | A new trait. | Every layer, container and loop would be duplicated. |
| A thread-local mode, `with_mode(Eval, \|\| …)` | Global state per thread, like Part VII's [matmul kernel scope](/course/part-7/theory/01-execution-engines#kernel-scope). | Works, and has a precedent. But a model's output would depend on state nothing in its call shows. Two models on one thread could not be in different modes. Part VII accepted that for a choice that never changes results. A mode does change results. |

A fifth design builds two networks that share their weights, one for training and one for evaluation. It doubles the construction code, and the two can drift apart.

The shared handle has one hazard of its own. Two networks built with the *same* handle switch together. One handle per network is the rule, and lesson 4 suggests an experiment that shows the coupling.

## 5. Randomness as an explicit input {#t4-random}

A dropout layer needs random numbers. Deriva gives each dropout layer **its own** generator, seeded when the layer is built ([randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness)). The generator that initializes the weights and orders the batches is untouched. So adding a dropout layer with rate 0 changes nothing, number for number. That is how lesson 6's dropout experiment reproduces Part IX's MLP exactly in its rate-0 arm, then varies only the rate.

## 6. Rust: shared mutable state behind `&self` {#t4-rust}

**`Rc<Cell<Phase>>`.** Several layers must read the same phase, and the training loop must change it. `Rc` ([reference counting](/glossary/n-r#reference-counting)) lets several owners share one value. `Cell` lets them change it through a shared reference. A `Cell` hands values in and out by copying (`get`, `set`, `replace`), which suits a small `Copy` type like `Phase` and needs no borrow tracking. Cloning the `Mode` clones the `Rc`, not the phase, so every clone sees every change.

**`RefCell<Random>`.** Drawing a mask advances the generator, but `forward` takes `&self`. `Random` is not `Copy`, so a `Cell` will not do. A [`RefCell`](/glossary/g-m#interior-mutability) lends a mutable borrow and checks at run time that no other borrow is active. In a single-threaded `forward` the check always passes.

**A drop guard.** `mode.training(|| …)` sets the phase to `Train`, runs the closure, and must put the old phase back on *every* way out: a normal return, an early return through `?` inside the closure, or a panic. Code placed after the closure call would be skipped by a panic. A value's destructor (`Drop`) is not: Rust runs it when the value goes out of scope, including during unwinding. The `Restore` guard holds the old phase and resets it in `drop`. Part VII's `RestoreKernel` is the same pattern.

## Key ideas {#key-ideas}

- Dropout sets each element to 0 with probability $p$ during training. Inverted dropout scales survivors by $1/(1-p)$, so expected values are unchanged and evaluation is the identity.
- A layer that behaves differently in training needs an explicit mode. Forgetting to switch fails silently either way.
- Deriva's `Mode` is a handle shared by the layers of one network. It starts in evaluation and is switched by scopes that always restore the previous phase.
- Each dropout layer has its own seeded generator, so adding dropout does not change initialization or batch order.
- `Rc<Cell<_>>` shares the phase, `RefCell` lets `forward(&self)` advance a generator, and `Drop` makes restoring the phase unconditional.

## Common misconceptions

- **"Dropout is applied at test time too."** Inverted dropout is the identity at test time. Applying it there makes predictions random.
- **"Dropout always improves accuracy."** It regularizes. [Lesson 6](/course/part-12/implementation/06-measuring-the-techniques#l6-e1) found it lowered validation loss on Part IX's MLP without raising accuracy.
- **"The mean of one mask is exactly $1-p$."** Only on average. One $4\times6$ mask kept 11 of 24.
- **"If training ran without errors, dropout was on."** With the handle left in evaluation mode, Part IV's `fit` trains without dropout and reports nothing.

## Knowledge check

**Conceptual.** Why does inverted dropout make evaluation independent of $p$?

**Mathematical.** For $p = 0.2$, what does a surviving element get multiplied by? What is the variance of $m_i/(1-p)$ for an input of 1?

**Programming.** Why can `Mode` use a `Cell` while `Dropout` needs a `RefCell` for its generator?

**Investigation.** Build two networks with dropout and one shared `Mode`. Inside `mode.training(|| …)`, as a training loop would be, evaluate the *second* network twice with Part IV's `evaluate`. Predict what happens to its results.

::: details Answers

**Conceptual.** The scale is applied during training, so the expected input to the next layer equals the evaluation-time input without any correction.

**Mathematical.** It is multiplied by $1/0.8 = 1.25$. $\mathbb{E}[(m/0.8)^2] - 1 = 0.8\cdot1.5625 - 1 = 0.25$, which is $p/(1-p)$.

**Programming.** `Phase` is `Copy`, so it can be copied in and out. `Random` must be mutated in place, which needs a borrow.

**Investigation.** The second network sees the shared phase set to `Train`, so its evaluations draw dropout masks and vary from call to call.
:::

## Completion criteria

- [ ] I can derive the scale $1/(1-p)$.
- [ ] I can explain both silent failures of a forgotten mode switch.
- [ ] I can compare the four ways of delivering a mode, and justify the shared handle.
- [ ] I can explain why the phase is restored in `Drop`.

## Next

[Batch Normalization](./05-batch-normalization). Implementation: [Training Modes and Dropout](../implementation/04-training-modes-and-dropout).

Source: N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, Journal of Machine Learning Research 15(56):1929–1958, 2014, https://jmlr.org/papers/v15/srivastava14a.html.

New terms from this lesson: [inverted dropout](/glossary/g-m#inverted-dropout), [training mode](/glossary/s-z#training-mode), [evaluation mode](/glossary/d-f#evaluation-mode), [drop guard](/glossary/d-f#drop-guard).

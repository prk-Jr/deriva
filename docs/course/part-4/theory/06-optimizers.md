---
track: theory
lesson: Part IV · Theory lesson 6
status: available
prerequisites:
  - text: Loss Functions
    link: /course/part-4/theory/05-loss-functions
companions:
  - text: Optimizers
    link: /course/part-4/implementation/05-optimizers
---

# Optimizers

<LessonMeta />

Backpropagation reports how the loss changes near the current parameters. An optimizer decides how to use that report. Keeping these responsibilities separate lets us compare update rules without changing the model or the loss graph.

## Learning objectives

- Compute SGD, momentum and an Adam step with explicit state.
- Distinguish gradients from updates and gradient clearing from parameter changes.
- Explain Adam's moving averages and bias correction.
- Explain why optimizer state is plain tensors and why invalid parameters are rejected.

## 1. A downhill step {#sgd}

Let $\theta_t$ mean a parameter after $t$ completed updates, $g_t$ its current loss gradient, and $\eta>0$ the learning rate. **Gradient descent** takes

$$\theta_{t+1}=\theta_t-\eta g_t.$$

Each tensor element follows this scalar rule. The minus sign chooses the direction of locally decreasing loss. A finite step can still increase the loss if the surface curves sharply or the rate is too large; the gradient is a local description, not a global guarantee.

**Stochastic gradient descent**, SGD, uses a sampled example or mini-batch rather than the entire dataset for each update. "Stochastic" refers to that sampling. The same update code can process a full-dataset gradient; there is no need for a separate arithmetic algorithm.

For $\theta=2$, $g=3$ and $\eta=0.1$, the new parameter is $1.7$. `step` changes the parameter; `zero_grad` clears the derivative buffer. They are separate operations because accumulating gradients across several backward calls can be intentional.

## 2. Momentum carries a direction {#momentum}

A noisy batch gradient may change direction frequently. **Momentum** carries part of the previous update direction into the next. Our convention is

$$v_{t+1}=\mu v_t+g_t,\qquad
\theta_{t+1}=\theta_t-\eta v_{t+1},\qquad v_0=0.$$

$v$ is the velocity tensor and $0\leq\mu<1$ ("mu") is the momentum setting. This is a weighted sum of past gradients, not a physical simulation. Another convention averages with a factor $1-\mu$ multiplying $g_t$; its learning-rate interpretation differs. Read the exact formula when comparing implementations.

With $\eta=0.1$, $\mu=0.5$ and consecutive gradients 2 and 1, velocities are 2 then 2, so each step subtracts $0.2$. Plain SGD would subtract $0.2$ then $0.1$. Momentum can help follow a consistent direction, but can also overshoot. Compare on measured runs instead of assuming it is always better.

The SGD implementation optionally adds $\lambda\theta_t$ to the gradient **before** the momentum recurrence for weight tensors. $\lambda$ ("lambda") is weight decay; [the regularization lesson](./08-overfitting-and-regularization#weight-decay) derives its connection to a squared-weight penalty. Bias vectors are excluded by the rank convention used in these layers.

## 3. Adam uses two moving averages {#adam}

**Adam**, adaptive moment estimation, tracks an average gradient $m$ and an average squared gradient $v$ for each parameter element. This $v$ is Adam's squared-gradient state, not the momentum velocity above. Starting from $m_0=v_0=0$, and numbering Adam's updates $t=1,2,\ldots$,

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,$$

$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

$\beta_1$ and $\beta_2$ ("beta one", "beta two") are forgetting factors in $[0,1)$. Larger values retain older information longer. Squaring is element-wise. The second quantity is a **second moment**, an average of squares; it is not the variance unless the mean is zero.

Zero initialization makes these averages initially too small. **Bias correction** divides out the total weight accumulated so far:

$$\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.$$

A hat means "corrected estimate" here; it is not a predicted class. With positive $\varepsilon$ ("epsilon"), update

$$\theta_t=\theta_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}.$$

The denominator scales each element separately and epsilon avoids dividing by zero. This is the recurrence in [Kingma and Ba's Adam paper, Algorithm 1](https://arxiv.org/pdf/1412.6980). The lesson uses its basic form; it does not implement AdamW or a convergence guarantee for arbitrary neural-network objectives.

At the first step with gradient 2, $\beta_1=0.9$ and $\beta_2=0.999$, the uncorrected averages are $0.2$ and $0.004$. Their corrected values are 2 and 4. The step magnitude is therefore $\eta\,2/(2+\varepsilon)$, approximately $\eta$. Forgetting bias correction produces a different update, not merely a rounding error.

## 4. What state belongs to the optimizer? {#rust-state}

`Optimizer` is a trait with parameter handles, `step` and a default `zero_grad` method. A mutable optimizer reference, `&mut dyn Optimizer`, permits updating its running state while selecting SGD or Adam at runtime. A shared reference suffices for clearing gradients because `Var` implements the interior-mutability policy from Part III.

The parameter list is a `Vec<Var>`. Its entries must be distinct, trainable leaves; constructing new leaves from their values would disconnect updates from the model. Optimizer construction rejects nonleaf parameters rather than failing partway through a later update. Custom tied parameters need deduplication and are outside this part's contract.

Velocity, moving averages and replacement values are plain `Tensor` values. Making optimizer updates into `Var` graphs would retain a history of training and ask for derivatives through the update algorithm. That is useful in some research problems, but ordinary first-order training does not require it.

Iterators combine corresponding parameter, gradient and state entries with `zip`. This is position-based: a stable parameter order is essential. Rebuilding an optimizer with a shuffled parameter list while retaining old state would assign state to the wrong tensors. Constructors create state with each parameter's shape.

A simpler optimizer could recompute no running state at all: plain SGD with momentum 0 does that mathematically. Separate SGD and Adam types make the different state and settings explicit. A single type full of optional fields would obscure which fields an update actually uses.

## 5. Errors are part of the contract {#validation}

Learning rate and epsilon must be finite and positive. Momentum and Adam's betas must be finite and between zero inclusive and one exclusive. Weight decay must be finite and non-negative. NaN does not become an acceptable setting merely because a comparison returns false.

A missing gradient is not silently a zero gradient: it may mean a model parameter never reached the loss. The optimizer obtains all required gradients before updating so that this error is reported without applying only the early parameters' updates. An actual zero gradient is represented by a tensor of zeros.

The graph and loss must also expose non-finite arithmetic. A finite scalar loss does not prove every derivative is finite; intermediate multiplication, squared gradients and parameter updates can overflow. Do not infer numerical health from decreasing printed loss alone. The implementation documents which validation it performs; its tests make those boundaries observable.

## 6. Compare one variable at a time {#comparison}

Use [the optimizer example](../implementation/05-optimizers) to inspect one or two explicit steps before comparing training curves. Check the direction, state and bias correction against the hand calculations. Then keep model, seed, data order, loss reduction and update count fixed when comparing optimizers.

Adam and SGD learning rates have different practical interpretations because their update scales differ. Comparing both at the same numerical rate does not by itself establish which method is better. Record the settings, not just the optimizer name.

## Key ideas {#key-ideas}

- Gradient descent updates $\theta_{t+1}=\theta_t-\eta g_t$, and SGD uses a sampled example or mini-batch for each update. `step` changes the parameter and `zero_grad` clears the gradient buffer; they are separate operations.
- Momentum keeps a velocity, $v_{t+1}=\mu v_t+g_t$, and steps $\theta_{t+1}=\theta_t-\eta v_{t+1}$, carrying part of the previous direction. In SGD, optional weight decay adds $\lambda\theta_t$ to the gradient of weight tensors before the momentum recurrence.
- Adam tracks moving averages of the gradient and of the squared gradient, corrects their zero-initialization bias by dividing by $1-\beta_1^t$ and $1-\beta_2^t$, and divides each element's step by $\sqrt{\widehat v_t}+\varepsilon$.
- Optimizer state is plain `Tensor` values, matched to parameters by position. The parameters must be distinct, trainable leaves.
- Invalid settings are rejected, and a missing gradient is an error reported before any parameter is updated.
- To compare optimizers, keep the model, seed, data order, loss reduction and update count fixed, and record the settings.

## Common misconceptions

- **Backpropagation updates weights.** It computes gradients. `step` applies the chosen update rule.
- **Adam removes the need to choose a learning rate.** It rescales gradients but still uses a configured rate.
- **Adam's squared average is a variance.** It is an uncentered second moment.
- **Clearing gradients resets momentum.** Gradient buffers and optimizer state are separate.

## Knowledge check

**Conceptual.** Why should a missing gradient and an all-zero gradient be distinguishable?

**Mathematical.** Starting at parameter 1 with velocity 0, take two momentum steps with gradient 2 each, rate 0.1 and momentum 0.5.

**Programming.** Why must Adam's average tensors not retain `Var` graphs of the previous training steps?

**Investigation.** Disable bias correction in a scratch copy of the optimizer lesson. Predict the first-step change and run its regression test. Keep this deliberate defect out of your working model.

::: details Answers

A missing gradient can reveal a disconnected parameter; an explicit zero may be the correct derivative. Velocities are 2 then 3; parameters are 0.8 then 0.5. Plain tensor state prevents retaining a growing graph of updates and makes the first-order training boundary explicit. Without correction, a first gradient of 2 and betas 0.9 and 0.999 gives an approximate ratio $0.2/\sqrt{0.004}\approx3.162$ instead of approximately 1, before epsilon. The implementation's tests check the actual formula.
:::

## Completion criteria

- [ ] I can compute SGD, momentum and the first Adam step by hand.
- [ ] I can explain state initialization and bias correction.
- [ ] I can distinguish `step`, `zero_grad` and resetting the optimizer.
- [ ] I can state the leaf-identity, settings and gradient requirements.

## Next

[Training and Evaluation](./07-training-and-evaluation) arranges these operations into a full loop. [Optimizers in Rust](../implementation/05-optimizers) implements both stateful rules and their tests.

New terms from this lesson: [stochastic gradient descent](/glossary/s-z#stochastic-gradient-descent), [momentum](/glossary/g-m#momentum), [Adam](/glossary/a-c#adam), [moving average](/glossary/g-m#moving-average), [bias correction](/glossary/a-c#bias-correction).

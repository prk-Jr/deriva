---
track: theory
lesson: Part XII · Theory lesson 2
status: available
prerequisites:
  - text: Optimizers
    link: /course/part-4/theory/06-optimizers
  - text: Square Roots, Maxima and Gathers
    link: /course/part-12/theory/01-square-roots-maxima-and-gathers
companions:
  - text: Schedules and Clipping
    link: /course/part-12/implementation/03-schedules-and-clipping
---

# Learning-Rate Schedules

<LessonMeta />

Every optimizer so far took steps of one fixed size, set by its learning rate. A **learning-rate schedule** changes that rate during training, usually larger early and smaller late. This lesson defines three common schedules, says what each is meant to fix, and shows how Deriva applies them to Part IV's optimizers without changing those optimizers.

## Learning objectives

- Explain why one fixed learning rate is a compromise.
- Compute step decay, cosine annealing and linear warmup for any step, by hand.
- Explain why schedules count optimizer steps, not epochs, and why the first step is step 0.
- Show that rescaling a step of Part IV's SGD or Adam equals changing its rate, and say exactly where that is bit-exact and where only up to rounding.
- Explain the marker trait and the orphan rule that make the wrapper possible.

## 1. Why one rate is a compromise {#t2-why}

Gradient descent moves the parameters by $-\eta g$ ([Part I](/course/theory/05-gradients#learning-rate)). A large $\eta$ crosses a flat region quickly, but near a minimum it overshoots and bounces. A small $\eta$ settles precisely but crawls. Part IV chose one $\eta$ per run and lived with the trade-off.

A schedule makes $\eta$ a function of the step number $t$: $\eta_t = \eta_0\,f(t)$. Here $\eta_0$ is the **base rate** you give the optimizer, and $f(t)$ is a **multiplier**, usually between 0 and 1. Two observations motivate the common shapes:

- **Late in training**, the gradient of a mini-batch is noisy (it estimates the full gradient from a few examples). A smaller step averages that noise over more steps, which lets the parameters settle. Step decay and cosine annealing shrink $\eta$ for this reason.
- **Early in training**, an adaptive optimizer such as Adam divides by running averages that have seen only a few gradients. It can take large steps in poorly estimated directions. A **warmup** starts with a small rate and raises it over the first steps. Goyal et al. (2017) introduced a warmup scheme to overcome "optimization challenges early in training" with very large batches. Whether it helps a given model is an empirical question, and [lesson 6 measures it](/course/part-12/implementation/06-measuring-the-techniques#l6-e3) on the course's language model.

## 2. Three schedules {#t2-formulas}

$t$ counts updates from 0, and $f(t)$ is the multiplier.

**Step decay.** Multiply by $\gamma$ (for example ½) after every block of $s$ steps:

$$f(t) = \gamma^{\lfloor t/s \rfloor}.$$

$\lfloor\cdot\rfloor$ is the floor, the whole number below. With $s = 3$ and $\gamma = ½$: steps 0–2 get 1, steps 3–5 get ½, steps 6–8 get ¼.

**Cosine annealing.** Fall from 1 to a floor $f_{\min}$ along half a cosine wave over $T$ steps, then stay there:

$$f(t) = f_{\min} + \tfrac12(1 - f_{\min})\Big(1 + \cos\frac{\pi t}{T}\Big)\quad (t < T),\qquad f(t) = f_{\min}\quad (t \ge T).$$

At $t = 0$, $\cos 0 = 1$, so $f = 1$. At $t = T/2$, $\cos(\pi/2) = 0$, so $f$ is halfway. At $t = T$, $\cos\pi = -1$, so $f = f_{\min}$. The curve is flat at both ends and steepest in the middle. Loshchilov and Hutter (2016) used this shape, with periodic restarts, for SGD. Deriva implements one fall without restarts.

**Linear warmup** over $W$ steps comes before either:

$$f(t) = \frac{t+1}{W}\quad (t < W).$$

After the warmup the main schedule starts at its own step 0, so it is evaluated at $t - W$. The first step gets $1/W$, not 0, because a step with rate 0 changes nothing.

**By hand,** warmup $W = 3$ then cosine over $T = 8$:

| $t$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $f(t)$ | ⅓ | ⅔ | 1 | 1 | 0.9619 | 0.8536 | 0.6913 | 0.5 |

At $t = 3$ the cosine starts at its step 0, which gives 1. At $t = 7$ it is at its step 4, half of $T = 8$, which gives 0.5.

## 3. Steps, not epochs {#t2-steps}

The schedule's $t$ counts **optimizer updates**. The number of updates per epoch depends on the dataset and the batch size, so a schedule written in epochs would change meaning when either changes. Part X's language model has no epochs at all, only 800 updates of random windows. Counting updates also makes the warmup length a property of the optimizer, not of the data.

## 4. Applying a schedule to an optimizer that hides its rate {#t2-rescale}

Part IV's `Sgd` and `Adam` keep their learning rate in a private field with no setter. A schedule could replace their files (that is Part IV's code, published and verified). Deriva wraps them instead, and the wrapper relies on one property.

Write one step of each optimizer as $p \leftarrow p - \eta\,u$:

- **SGD with momentum and weight decay:** $v \leftarrow \mu v + g + \lambda p$, then $u = v$.
- **Adam:** $m \leftarrow \beta_1 m + (1-\beta_1) g$, $s \leftarrow \beta_2 s + (1-\beta_2) g^2$, then $u = \hat m/(\sqrt{\hat s} + \varepsilon)$, where the hats are the bias corrections.

In both, **$u$ is computed without $\eta$, and the stored state ($v$, or $m$ and $s$) never contains $\eta$**. So if the optimizer takes its step with the base rate $\eta_0$, the change is $\Delta = -\eta_0 u$. Moving instead to

$$p + f\cdot\Delta = p - (f\eta_0)\,u$$

is exactly a step with rate $f\eta_0$. The next step's state is the same either way, because the state never saw the rate. The wrapper `Scheduled` does just that: it remembers $p$, lets the inner optimizer step, and moves to $p + f\,(p_{\text{new}} - p)$.

**Exact up to rounding.** In floating point, $p_{\text{new}} - p$ cancels digits when the change is much smaller than $p$. A parameter near 1 that moves by $10^{-4}$ loses about 4 of its 16 significant digits in the difference. Multiplying by $f$ and adding $p$ back each round once more. The relative error of one rescaled step is therefore about $\epsilon\,|p|/|\Delta|$, where $\epsilon \approx 2.2\times10^{-16}$ is [machine epsilon](/glossary/g-m#machine-epsilon). The course's test compares 12 scheduled steps of SGD (with momentum and decay) and of Adam against the formulas written out with rate $f_t\eta_0$. The largest difference measured was $3.8\times10^{-16}$, relative to the parameter's size where that is above 1 and absolute below 1. The test allows $10^{-13}$. That is far above rounding, so it does not fail by chance, and far below the difference a wrong rate would make.

**The factor 1, by construction.** When the factor is exactly 1, the wrapper leaves the inner optimizer's result untouched. Would rescaling by 1 change anything? Usually not. **Fast2Sum** is a classical result about floating-point addition: if $|b| \le |a|$ and $s = \mathrm{fl}(a+b)$ is the rounded sum, then $s - a$ is computed exactly. Take $a = p$ and $b = -\eta_0 u$. When the step is no larger than the parameter, $p_{\text{new}} - p$ is exact, and adding it back to $p$ gives $p_{\text{new}}$ exactly. A difference needs a step larger than the parameter and an unlucky rounding. A reviewer's 2.2 million random trials found none, and the course's tests and experiments reproduce with or without the shortcut. So the shortcut is not an observable fix. It is a guarantee that costs one comparison: a constant schedule, a warmup's plateau and the first block of a step decay *are* the bare optimizer, by construction.

**When it would be wrong.** An optimizer whose state accumulated $\eta$, or whose step was not linear in $\eta$, would break the argument. That is why the wrapper accepts only optimizers that implement a marker trait (section 5), and each implementation is a promise checked against the formulas.

**Two tempting alternatives fail.**

- *Scaling the gradient by $f$.* That works for plain SGD, but Adam divides $\hat m$ by $\sqrt{\hat s}$, and the scale cancels.
- *Building a new optimizer with the new rate at every step.* That loses the velocity and the moments.

## 5. Rust: an enum, a marker trait and the orphan rule {#t2-rust}

**An enum for a closed set of shapes.** `Schedule` is an `enum` with variants `Constant`, `Step { every, gamma }` and `Cosine { total, floor }`. A `match` computes each multiplier, and the compiler checks that no variant is forgotten. A trait would let other crates add shapes, at the cost of trait objects or generics in the wrapper. For three shapes the enum is simpler. `LrSchedule` keeps its fields private so that the only way to build one is through `new`, which validates the settings.

**A marker trait** is a trait with no methods. Implementing it is a statement about the type, checked by people, not by the compiler:

```rust
pub trait RescalableRate: Optimizer {}
impl RescalableRate for Sgd {}
impl RescalableRate for Adam {}
```

`RescalableRate: Optimizer` means every `RescalableRate` is also an `Optimizer`. `Scheduled<O: RescalableRate>` accepts only optimizers that made the promise. Rust's own `Send` and `Copy` are marker traits of this kind.

**The orphan rule.** You may implement a trait for a type only if the trait or the type belongs to your crate. `deriva-train` owns `RescalableRate`, so it may implement it for `deriva_nn::Sgd`, which it does not own. It could not implement Part IV's `Optimizer` for a type from yet another crate. The rule guarantees that two crates can never give conflicting implementations of the same trait for the same type.

## Key ideas {#key-ideas}

- A schedule multiplies the base rate by $f(t)$, where $t$ counts optimizer updates from 0.
- Step decay is $\gamma^{\lfloor t/s\rfloor}$. Cosine falls from 1 to a floor along half a cosine. Warmup rises as $(t+1)/W$, and the main schedule then starts at its own step 0.
- For Part IV's SGD and Adam the rate multiplies an update that does not involve it, so rescaling a step by $f$ equals using rate $f\eta_0$.
- That is exact up to rounding (relative error about $\epsilon|p|/|\Delta|$). With $f = 1$ the wrapper does nothing at all, a guarantee by construction.
- A marker trait records the promise, and the orphan rule allows implementing it for Part IV's types without touching them.

## Common misconceptions

- **"A schedule is a different optimizer."** It is the same optimizer with a time-varying rate.
- **"Cosine annealing is always better than step decay."** It is a different shape. Which works better is measured, per model.
- **"Warmup is only for huge batches."** It was introduced for them. Lesson 6 found that on the small language model, warmup alone did as well as warmup plus cosine.
- **"Rescaling the step is an approximation."** It is mathematically exact for these optimizers. Only floating-point rounding separates the two.

## Knowledge check

**Conceptual.** Why does the warmup's first step use $1/W$ and not $0$?

**Mathematical.**

1. Step decay with $s = 4$ and $\gamma = 0.1$: give $f(3)$, $f(4)$ and $f(9)$.
2. Cosine with $T = 10$ and $f_{\min} = 0.2$: give $f(0)$, $f(5)$ and $f(12)$.

**Programming.** Why does `Scheduled` compare `factor != 1.0` exactly, instead of within a tolerance?

**Investigation.** Plain SGD without momentum: show that scaling the gradient by $f$ gives exactly the scheduled step. Then show why the same trick fails for Adam.

::: details Answers

**Conceptual.** A rate of 0 makes the first update change nothing, and wastes a step.

**Mathematical.**

1. $f(3) = 1$, $f(4) = 0.1$, $f(9) = 0.01$.
2. $f(0) = 1$, $f(5) = 0.2 + 0.4 = 0.6$, $f(12) = 0.2$.

**Programming.** Only an exact 1 makes skipping the rescale correct. A factor of $1 - 10^{-12}$ must still rescale, or the run would differ from the schedule it claims to follow.

**Investigation.** For plain SGD, $p - \eta_0 (f g) = p - (f\eta_0) g$. Adam's step is $\hat m/(\sqrt{\hat s}+\varepsilon)$. Scaling $g$ by $f$ scales $\hat m$ by $f$ and $\sqrt{\hat s}$ by $|f|$, so the ratio is unchanged apart from $\varepsilon$.
:::

## Completion criteria

- [ ] I can compute the three schedules by hand.
- [ ] I can prove that rescaling a step of SGD or Adam equals changing the rate.
- [ ] I can explain why the result is exact only up to rounding, and why rescaling by 1 almost never changes a value.
- [ ] I can explain the marker trait and the orphan rule.

## Next

[Exploding Gradients and Clipping](./03-exploding-gradients-and-clipping). Implementation: [Schedules and Clipping](../implementation/03-schedules-and-clipping).

Sources: P. Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*, arXiv:1706.02677 (2017). I. Loshchilov and F. Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, arXiv:1608.03983 (2016).

New terms from this lesson: [learning-rate schedule](/glossary/g-m#learning-rate-schedule), [step decay](/glossary/s-z#step-decay), [cosine annealing](/glossary/a-c#cosine-annealing), [learning-rate warmup](/glossary/g-m#learning-rate-warmup), [marker trait](/glossary/g-m#marker-trait), [orphan rule](/glossary/n-r#orphan-rule).

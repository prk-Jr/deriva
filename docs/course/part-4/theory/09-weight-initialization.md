---
track: theory
lesson: Part IV · Theory lesson 9
status: available
prerequisites:
  - text: Overfitting and Regularization
    link: /course/part-4/theory/08-overfitting-and-regularization
companions:
  - text: Linear Layer
    link: /course/part-4/implementation/01-linear-layer
---

# Weight Initialization

<LessonMeta />

Before the first gradient exists, the model needs parameter values. Initializing every weight to the same number looks tidy but can prevent hidden units from learning different features. Choosing wildly different scales can make activations and gradients unusably large or small.

## Learning objectives

- Explain hidden-unit symmetry and why biases can start at zero while hidden weights differ.
- Read mean, variance, standard deviation and expectation notation.
- State the assumptions behind Xavier and He scales.
- Explain seeded pseudorandom generation, normal samples and shuffling primitives.
- Distinguish deterministic reproducibility from distributional evidence.

## 1. Identical hidden units stay identical {#symmetry}

Imagine two hidden units with the same incoming weights, bias and outgoing connections. They produce the same activation on every example and receive the same gradient. A deterministic update preserves that equality. Two units then behave like copies instead of learning different features.

All-zero weights are a particularly strong form of this **symmetry**. In a multilayer network, zero downstream weights can also make the initial upstream weight gradients zero. A one-layer regression model can learn from zero initialization; the problem is not that every zero-initialized parameter is forbidden. It is the indistinguishable hidden structure and blocked signals in deeper models.

Random hidden weights break the exact equality. Biases may start at zero because different incoming weight vectors already distinguish the hidden units. `Init::Zeros` remains available as a controlled counterexample and testing tool, not the recommended hidden-network initialization.

## 2. Describe a spread with numbers {#variance}

For a collection $u_1,\ldots,u_N$, the mean is $\overline u=\frac1N\sum_ku_k$. The population variance is the mean squared deviation $\frac1N\sum_k(u_k-\overline u)^2$. The **standard deviation** is its non-negative square root, measured in the same units as $u$.

For a random variable $U$, $\mathbb E[U]$ ("expectation of U") is its probability-weighted average; $\operatorname{Var}(U)=\mathbb E[(U-\mathbb E[U])^2]$ is its variance. A **normal distribution**, also called Gaussian, is the symmetric bell-shaped family specified by a mean and variance. $U\sim\mathcal N(0,s^2)$ means "U is sampled from a normal distribution with mean 0 and standard deviation $s$"; $\sim$ here means "distributed as".

The **second moment** $\mathbb E[U^2]$ equals variance plus the square of the mean. For zero-mean variables it equals the variance. This distinction matters after ReLU: if the input is positive with nonzero probability and the positive part has finite mean, the output mean is positive.

Why should input width affect the initial weight scale? A pre-activation sums $I$ weighted inputs. Under independent, zero-mean weights with variance $s_w^2$, independent of inputs of second moment $q$, its variance is approximately $I s_w^2 q$ when cross terms vanish. Doubling the number of equally scaled inputs increases this spread. To keep scale from growing with width, reduce the weight variance as width grows.

These independence and distribution assumptions are approximations for network signals. They motivate an initial scale; they do not describe every trained network or guarantee unchanged variance at every layer.

## 3. Xavier and He choices {#xavier-he}

**Fan-in** $I$ is the number of inputs to an output unit; **fan-out** $O$ is the number of outputs connected to an input. The `Init::Xavier` normal sampler uses

$$s_w^2=\frac{2}{I+O},\qquad s_w=\sqrt{\frac{2}{I+O}}.$$

It balances forward and backward scale considerations for approximately linear, tanh-like behavior near initialization. Glorot and Bengio's [normalized initialization](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf), equation 16, uses a uniform distribution; our normal variant has the same variance. The name does not mean we copied the paper's sampling distribution exactly.

For a pre-activation distribution symmetric about zero, its positive and negative halves contribute equally to the second moment. ReLU keeps only the positive contribution, so its output second moment is half the pre-activation second moment. Any probability mass at zero contributes zero to both. **He initialization** compensates using

$$s_w^2=\frac{2}{I},\qquad s_w=\sqrt{\frac{2}{I}}.$$

This is the forward fan-in scale described by [He and colleagues, section 2.2](https://arxiv.org/pdf/1502.01852). It concerns an approximate signal-scale argument, not a guarantee that the centered variance of ReLU outputs is exactly preserved. For a nondegenerate symmetric pre-activation with finite second moment, the ReLU output has positive mean.

For $I=6$, $O=2$, Xavier standard deviation is $0.5$. For $I=8$, He standard deviation is also $0.5$. A value of $0.5$ is the standard deviation, not the variance, which is $0.25$.

`Init::Normal(s)` chooses a supplied finite non-negative standard deviation. It is useful for scale experiments: small values can weaken signals, large ones can saturate tanh or sigmoid and produce extreme logits. No initialization can repair an incorrect derivative or guarantee successful optimization. A single `mlp` call uses its chosen initializer for all affine layers; more specialized output-layer initialization would need constructing layers individually.

## 4. Randomness as an explicit input {#randomness}

A **pseudorandom generator** is a deterministic state machine whose output sequence is intended to behave usefully like random samples for its stated purpose. A **seed** sets its initial state. Same generator, same seed and same sequence of calls give the same integer sequence. It is not a source of unpredictable cryptographic secrets.

The small `Random` type implements the fixed-increment SplitMix64 transformation using an owned `u64` state. The constants and bit operations match [Vigna's reference implementation](https://prng.di.unimi.it/splitmix.c). Keeping the state in an explicit argument makes random choices visible in initialization and shuffling rather than hiding a process-global generator.

A uniform floating sample uses 53 random bits divided by $2^{53}$. It belongs to a discrete grid from 0 inclusive to 1 exclusive; it is not literally a sample from every real number in that interval. Normal samples use the **Box–Muller transform**: for independent continuous uniform inputs $u$ in $(0,1]$ and $v$ in $[0,1)$,

$$n=\sqrt{-2\ln u}\cos(2\pi v).$$

$\pi$ is the circle constant. In the ideal continuous construction $n$ has mean 0 and variance 1. The code uses $u=1-\text{uniform}()$, so logarithm input is never zero, and scales $n$ by the requested standard deviation. Actual finite samples do not have exactly zero empirical mean or exactly the requested variance.

The generator's `below(n)` scales a 64-bit integer using a 128-bit product. For a uniform 64-bit input, the multiply-high mapping gives each result either the floor or the ceiling of $2^{64}/n$ input words. The counts match only when $n$ divides $2^{64}$. Rejection sampling can remove this per-draw bias under the same uniform-input model. Exact uniformity over shuffle permutations would additionally require independent draws. Here explicit deterministic behavior and a small dependency-free teaching implementation are the priorities. This choice is not a statistical-quality guarantee for arbitrary research workloads.

## 5. Rust integer and slice primitives {#rust-random}

`u64` stores 64 bits of unsigned generator state. `wrapping_add` and `wrapping_mul` intentionally compute modulo $2^{64}$: bits beyond the width are discarded consistently in debug and release builds. Ordinary checked size arithmetic serves a different purpose. Matrix element counts must use `checked_mul`, and sums of dimensions must be checked, because wrapping an allocation size would create invalid shapes.

`^` is bitwise exclusive OR, not exponentiation. `>>` shifts bits right, discarding low positions. Hexadecimal literals such as `0x9E37_79B9_7F4A_7C15` express a fixed bit pattern; underscores only improve readability. `u128` holds the full product of two 64-bit values so `below` can take its high half. `as` converts numeric types; the choice of 53 bits ensures the sampled integer is exactly representable by `f64` before division.

`std::f64::consts::TAU` is the standard library constant for $2\pi$, used as the full-turn angle in the normal transform. The `ln`, `sqrt` and `cos` methods operate on floating-point numbers. Transcendental function rounding may vary across platforms, so identical integer PRNG sequences do not by themselves guarantee bit-identical normal samples or training trajectories on every machine.

`shuffle<T>` is generic over element type: it only rearranges a mutable slice and does not need numeric elements. It visits positions in reverse and swaps each with an index from the current prefix, a Fisher–Yates arrangement. `swap` exchanges elements without cloning them. `&mut Random` lets the caller retain ownership of generator state while allowing the method to advance it. A fresh generator per call would repeatedly restart the sequence instead.

A maintained random-number crate is a reasonable production alternative, especially for rigorously controlled distributions and sampling. This part chooses a small explicit generator to expose state, scaling and reproducibility without another dependency. Its limitations stay documented rather than hidden behind a randomness label.

## 6. Check behavior before training {#checks}

First test fixed-seed integer outputs and input validation. Then sample many values and measure mean, second moment and tails with declared tolerances. Such tests can detect a broken scale or a biased implementation error; they do not prove independence or statistical quality.

Test initialization formulas separately from sampling. A wrong factor of two could be hidden by loose distribution tolerances. Check dimensions and count overflow before allocating. Finite non-negative standard deviation is required, but a sufficiently enormous scale can still create non-finite generated values; validation must expose unusable data rather than pretend it is a normal training run.

Only after those checks compare training. Keep architecture, optimizer, split and random-call order fixed as much as possible while varying initialization. Record several seeds and failures, not just the best successful run. The [linear-layer tests](../implementation/01-linear-layer) check the sampler. The [XOR experiment](../practice/experiments#_2-does-zero-initialization-break-hidden-unit-symmetry) compares the same tanh model with Xavier and all-zero initialization.

## Key ideas {#key-ideas}

- Hidden units with identical incoming weights, bias and outgoing connections receive the same gradient and stay identical. Random hidden weights break this symmetry; biases may start at zero.
- A pre-activation sums $I$ weighted inputs, so its variance is approximately $I s_w^2 q$ under the stated assumptions. To keep the scale from growing with width, reduce the weight variance as width grows.
- Xavier initialization uses $s_w^2=\frac{2}{I+O}$, suited to tanh-like behavior near initialization. He initialization uses $s_w^2=\frac{2}{I}$, because ReLU keeps half the second moment of a symmetric pre-activation.
- A pseudorandom generator is a deterministic state machine: the same seed and the same sequence of calls give the same sequence. `Random` implements SplitMix64 with explicit state, and normal samples use the Box–Muller transform.
- The generator's arithmetic wraps modulo $2^{64}$ on purpose, while sizes use `checked_mul`. `shuffle` is a Fisher–Yates arrangement over a mutable slice.
- Test fixed-seed outputs, formulas and sample statistics before comparing training, then vary only the initialization and record several seeds, not just the best run.

## Common misconceptions

- **Every zero bias causes symmetry.** Random incoming weights can already distinguish units; zero biases are conventional here.
- **He scale preserves ReLU's centered variance exactly.** The argument concerns second moments and approximate assumptions.
- **A seed is enough to reproduce everything.** Generator, call order, arithmetic environment and settings also matter.
- **A distribution test proves randomness.** Finite tests check selected properties only.

## Knowledge check

**Conceptual.** Why can all-zero hidden weights be problematic while all-zero biases are useful?

**Mathematical.** Compute Xavier variance and standard deviation for $I=O=4$, and He variance and standard deviation for $I=8$.

**Programming.** Why use wrapping arithmetic in the generator and checked arithmetic for tensor counts? Why does the normal transform use `1.0 - uniform()`?

**Investigation.** Predict whether the first full XOR batch can update any parameter of the all-zero network. Then compare the initial and final losses from `cargo run --quiet --example nn_xor -- tanh` and `cargo run --quiet --example nn_xor -- zeros`.

::: details Answers

Equal hidden weights can preserve identical signals and gradients; different incoming weights already break that equality even with zero biases. Xavier variance is $2/8=0.25$ and standard deviation $0.5$; He variance is $2/8=0.25$ and standard deviation $0.5$. The PRNG intentionally computes modulo its word width, while an overflowed size would be a programming error. Since uniform excludes 1, subtracting it from 1 excludes zero and keeps the logarithm finite. In the all-zero XOR run, the hidden activations and output weights are zero and the two classes balance. Every gradient is zero, so the loss stays at $\ln 2$.
:::

## Completion criteria

- [ ] I can explain symmetry breaking without saying every parameter must be random.
- [ ] I can distinguish variance, standard deviation and second moment.
- [ ] I can compute both initialization scales and state their assumptions.
- [ ] I can explain the PRNG's state, bit operations and finite sampling limits.

## Next

Follow [Linear Layer](../implementation/01-linear-layer) to start the implementation track, or use [Neural Network Exercises](../practice/exercises) to check the theory before coding. Finish the part with the [Part IV Checkpoint](../practice/checkpoint).

New terms from this lesson: [initialization](/glossary/g-m#initialization), [fan-in](/glossary/d-f#fan-in), [variance](/glossary/s-z#variance), [standard deviation](/glossary/s-z#standard-deviation), [normal distribution](/glossary/n-r#normal-distribution), [pseudorandom generator](/glossary/n-r#pseudorandom-generator), [Xavier initialization](/glossary/s-z#xavier-initialization), [He initialization](/glossary/g-m#he-initialization).

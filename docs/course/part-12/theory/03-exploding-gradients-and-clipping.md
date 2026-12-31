---
track: theory
lesson: Part XII · Theory lesson 3
status: available
prerequisites:
  - text: Learning-Rate Schedules
    link: /course/part-12/theory/02-learning-rate-schedules
  - text: Optimizers
    link: /course/part-4/theory/06-optimizers
companions:
  - text: Schedules and Clipping
    link: /course/part-12/implementation/03-schedules-and-clipping
---

# Exploding Gradients and Clipping

<LessonMeta />

Sometimes one gradient is enormous. A single step along it can throw the parameters into a region the network never recovers from. **Gradient clipping** caps the length of the step's direction before the optimizer uses it. This lesson explains:

- where huge gradients come from;
- why the cap is on the norm of *all* gradients together;
- why it must come before the optimizer's update;
- how to compute the norm without overflowing;
- what clipping cannot fix.

## Learning objectives

- Explain how products of layer derivatives can make a gradient explode.
- Compute the global gradient norm, and clip a set of gradients to a limit, by hand.
- Contrast clipping by norm with clipping each value, and say which preserves the direction.
- Explain why clipping must happen before Adam's update, and why rescaling the step afterwards is not equivalent.
- Compute a norm of very large numbers without overflow, and explain why non-finite gradients must be errors.

## 1. Where huge gradients come from {#t3-why}

Backpropagation multiplies local derivatives along every path from the loss to a parameter ([Part II](/course/part-2/theory/07-backpropagation)). Through $L$ layers, a gradient is roughly a product of $L$ factors, one per layer. If those factors are typically larger than 1, the product grows exponentially with depth. That is an [exploding gradient](/glossary/d-f#exploding-gradient). It is most familiar in recurrent networks, where the same weights are multiplied once per time step. Pascanu, Mikolov and Bengio (2012) analysed it there and proposed clipping the gradient norm.

A high learning rate makes it worse. One large step moves the weights to where the derivatives are larger, the next gradient is larger still, and the loss can become infinite within a few steps. [Lesson 6](/course/part-12/implementation/06-measuring-the-techniques#l6-e4) measured a gradient norm of $1.1\times10^{16}$ in the first 100 steps of a six-layer network trained with SGD at rate 1.

## 2. The global norm, and clipping by it {#t3-global-norm}

Treat every gradient element of every parameter as one long vector $g$. Its Euclidean [norm](/glossary/n-r#norm) is the **global gradient norm**:

$$\lVert g\rVert = \sqrt{\sum_k g_k^2}.$$

**Clipping by norm** with limit $c > 0$ rescales the whole vector when it is too long:

$$g \leftarrow g\cdot\min\Big(1, \frac{c}{\lVert g\rVert}\Big).$$

Below the limit nothing changes. Above it every element is divided by the same number $\lVert g\rVert/c$, so the direction is kept and the length becomes $c$.

**By hand.** Two parameters with gradients $[3]$ and $[4]$ have global norm $\sqrt{9 + 16} = 5$. With $c = 1$, both are divided by 5, giving $[0.6]$ and $[0.8]$, a vector of length 1 pointing the same way.

"Global" matters. Clipping each parameter's gradient to its own norm would shrink some parameters' steps and not others, which changes the direction of the overall step.

## 3. Clipping each value changes the direction {#t3-by-value}

The simpler alternative clamps every element to $[-c, c]$. For $g = (3, 0.1)$ with $c = 1$ it gives $(1, 0.1)$. The original direction had the first component 30 times the second, and the clamped one has it only 10 times. The step no longer points where the gradient pointed. Clipping by norm gives $(0.9994, 0.0333)$, the same direction, shortened. Deriva implements clipping by norm.

## 4. Clip before the optimizer, not after {#t3-order}

For plain SGD without momentum, the step is $-\eta g$. Clipping the gradient or clipping the step gives the same result. For any optimizer with state the two differ:

- **SGD with momentum** adds the gradient to its velocity. An unclipped huge gradient stays in the velocity and keeps pushing for many steps, even if this one step were shortened afterwards.
- **Adam** adds $g$ to its first moment and $g^2$ to its second. One huge gradient inflates the second moment, which then *shrinks* later steps for hundreds of updates. Adam also normalizes the step, so shortening the step afterwards would not even limit what the gradient did to the state.

So clipping changes the gradients themselves, after `backward` and before the optimizer's step. That is why Deriva's `Scheduled` optimizer clips inside its own `step`, before calling the inner optimizer's. It is also why it does not reuse the step rescaling of [schedules](/course/part-12/theory/02-learning-rate-schedules#t2-rescale): rescaling works because the rate never touches the state, but the gradient does.

## 5. Computing the norm without overflow {#t3-overflow}

The largest `f64` is about $1.8\times10^{308}$. A gradient element of $10^{200}$ is representable, but its square is not: $10^{400}$ overflows to infinity, and the norm with it. A correct norm of $5\times10^{200}$ would be lost.

The cure is to scale first. Let $s = \max_k |g_k|$. Then

$$\lVert g\rVert = s\sqrt{\sum_k (g_k/s)^2}.$$

Every $(g_k/s)^2$ is at most 1, so the sum is at most the number of elements. Library functions such as `hypot` use the same idea. Even so, $s\sqrt{\cdot}$ can still exceed the largest `f64` when many elements are near it. Deriva checks the final norm too.

## 6. Non-finite gradients are errors {#t3-nan}

What would a naive clip, "if $\lVert g\rVert > c$, multiply by $c/\lVert g\rVert$", do with values that are not finite? It depends on which values:

- **A NaN element** makes the norm NaN. `NaN > c` is false, so nothing is clipped and the NaN passes through to the optimizer.
- **An infinite element** makes the norm infinite. Every finite element is multiplied by $c/\infty = 0$, and the infinite one becomes $\infty\cdot 0 = \text{NaN}$.
- **A huge but finite norm** that a careless formula overflows (for example squaring before scaling, or a precomputed $\lVert g\rVert/c$ that overflows) turns every gradient into 0. The step does nothing, and training continues as if all were well.

None of these is what anyone wants. Deriva returns an error for a non-finite element or norm, changes no gradient, and computes the clipped values as $x/\lVert g\rVert \cdot c$, so no intermediate value can overflow. This is the course's rule that [NaN stays visible](/course/part-3/theory/09-numerical-precision-in-tensor-computing): a problem should surface where it happens.

## 7. What clipping cannot fix {#t3-limits}

Clipping bounds the length of each step. It does not make a bad direction good. Lesson 6 trained a six-layer relu network with SGD at learning rates 0.3 and 1.0, over ten model seeds. At rate 1.0, four unclipped runs diverged to a non-finite loss within 30 updates; clipped, all ten stayed finite, but every one of them ended predicting a single class. At rate 0.3, every unclipped run ended predicting a single class; clipping partly rescued three seeds of ten (about 51–55% accuracy). Batch normalization at rate 0.3 reached 62–74% on all ten seeds. Why normalization did more was not measured; one possible reason is that a bounded step cannot repair a network whose layers have stopped passing a useful signal. Clipping is a guard against catastrophic steps, not a cure for an unstable network.

## 8. Rust: why `Var` needed `set_grad` {#t3-set-grad}

Part III's `Var` lets other crates read a gradient (`grad()`) and clear it (`zero_grad()`), but not write one. Clipping must write the scaled gradient back before the optimizer reads it. So lesson 1 added

```rust
pub fn set_grad(&self, grad: Tensor) -> Result<(), TensorError>
```

to `autograd.rs`. It checks that the new gradient has the variable's shape, because an optimizer pairs each gradient with its parameter by position and shape. It stores a contiguous copy, as `backward` does. Each element is computed as $x/\lVert g\rVert$ times $c$. The first factor is at most 1 in size, so nothing overflows. A precomputed $\lVert g\rVert/c$ can overflow, for example $5\cdot10^{300}/10^{-10}$, and dividing by the resulting infinity would give zeros. With $[3, 4]$ and $c = 1$ the order also gives exactly $0.6$ and $0.8$, where $3 \times 0.2$ is `0.6000000000000001`. The clipped norm is $c$ up to rounding, not always exactly.

## Key ideas {#key-ideas}

- Gradients are products of per-layer factors, and they can grow exponentially with depth or under a high learning rate.
- Clipping by global norm divides every gradient by the same number when $\lVert g\rVert > c$. It keeps the direction and caps the length.
- Clipping must change the gradients before the optimizer's step, because momentum and Adam store them.
- The norm is computed scaled by the largest magnitude, so huge finite gradients do not overflow. A non-finite gradient or norm is an error, never a silent zero.
- Clipping limits step size. It does not fix a network that has stopped learning.

## Common misconceptions

- **"Clipping by value and by norm are the same."** Clipping by value changes the direction.
- **"Clipping makes high learning rates safe."** It prevents catastrophic steps. In lesson 6 it kept every run finite at rate 1.0, but none of them learned.
- **"If the norm is not finite, clipping to $c$ fixes it."** A naive clip lets a NaN norm pass unclipped, turns an infinite element into NaN and the rest into zeros. The right response is an error.

## Knowledge check

**Conceptual.** Why is clipping each parameter's gradient separately not the same as clipping the global norm?

**Mathematical.** Gradients $[6, 0]$ and $[8]$, limit 5. Give the norm and the clipped gradients.

**Programming.** Why does `clip_gradient_norm` check every gradient for finiteness before it changes any of them?

**Investigation.** With Adam, one gradient of norm $10^6$ arrives among gradients of norm about 1. Describe what it does to the second moment and to the size of the next 100 steps, with and without clipping at 1.

::: details Answers

**Conceptual.** Separate clipping scales different parameters by different factors, so the overall step points in a new direction.

**Mathematical.** The norm is $\sqrt{36 + 64 + 0} = 10$. Each element is divided by 2: $[3, 0]$ and $[4]$.

**Programming.** If it stopped halfway, some gradients would be clipped and others not. A failed call must change nothing.

**Investigation.** Without clipping, $g^2 \approx 10^{12}$ enters $s$ with weight $1-\beta_2$, and $\sqrt{\hat s}$ stays huge for many steps, shrinking every following step by orders of magnitude until it decays. With clipping at 1, the gradient enters as norm 1 and the second moment is barely disturbed.
:::

## Completion criteria

- [ ] I can compute a global norm and a clipped set of gradients by hand.
- [ ] I can explain why clipping by norm keeps the direction and clipping by value does not.
- [ ] I can explain why clipping comes before the optimizer's update.
- [ ] I can compute a norm of huge numbers without overflow.

## Next

[Dropout and Training Modes](./04-dropout-and-training-modes). Implementation: [Schedules and Clipping](../implementation/03-schedules-and-clipping).

Source: R. Pascanu, T. Mikolov and Y. Bengio, *On the difficulty of training Recurrent Neural Networks*, arXiv:1211.5063 (2012).

New terms from this lesson: [gradient clipping](/glossary/g-m#gradient-clipping), [global gradient norm](/glossary/g-m#global-gradient-norm).

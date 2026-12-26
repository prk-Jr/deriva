---
track: theory
lesson: Part IV · Theory lesson 3
status: available
prerequisites:
  - text: Weights and Biases
    link: /course/part-4/theory/02-weights-and-biases
companions:
  - text: Activation Functions
    link: /course/part-4/implementation/02-activation-functions
---

# Activation Functions

<LessonMeta />

A stack of weighted sums can only draw an affine boundary. An activation changes how the signal behaves in different regions. Its forward shape matters, but its derivative matters just as much: that is the route by which early layers learn.

## Learning objectives

- Sketch identity, ReLU, leaky ReLU, tanh and sigmoid, and state their local derivatives.
- Explain saturation, dead ReLU units and the convention at a kink.
- Derive sigmoid from tanh and explain its backward-pass and tail-accuracy trade-off.
- Preserve NaN information in both forward values and gradients.

## 1. An element-wise operation {#element-wise}

An activation applies the same scalar function $\phi$ to each entry of a tensor. If the pre-activation is $Z$ and the output is $A$, then $A_{rj}=\phi(Z_{rj})$. Neither the shape nor the number of trainable parameters changes for the fixed activations in this part.

If the incoming derivative for an entry is $g$, backward contributes $g\phi'(z)$ to that entry. The chain rule from Part I remains the whole mechanism. Choosing an activation chooses both a forward transformation and a way of passing gradients.

## 2. Piecewise functions and their kinks {#relu}

**Identity** means $\phi(z)=z$, with derivative 1. It is useful when the last layer should return unrestricted real scores.

**ReLU**, rectified linear unit, is

$$\phi(z)=\begin{cases}z&z>0\\0&z\leq0.\end{cases}$$

Its derivative is 1 for positive inputs and 0 for negative inputs. At zero the left and right slopes differ, so no ordinary derivative exists. This engine chooses the backward value 0 at zero. That convention is an implementation choice, not a theorem that the function is differentiable there.

A unit that is negative for every training example passes zero gradients to its incoming weights. It can therefore stop learning from those examples: this is often called a **dead ReLU**. A zero derivative for one example does not mean the unit is permanently dead.

**Leaky ReLU** uses a small fixed non-negative slope $\alpha$ ("alpha") on the negative side:

$$\phi(z)=\begin{cases}z&z>0\\\alpha z&z<0.\end{cases}$$

Both branches meet at zero. Away from zero its derivative is 1 or $\alpha$. Our composition $\operatorname{ReLU}(z)-\alpha\operatorname{ReLU}(-z)$ reuses existing tensor graph operations. Since both ReLU nodes choose slope 0 at zero, this composition does too, even if $\alpha=1$. Finite-difference gradient checks should avoid the kink when checking these chosen derivatives.

A trainable negative slope would be a different layer with another parameter; this course uses a configured slope. It is a hyperparameter.

## 3. Smooth functions and saturation {#saturation}

**Hyperbolic tangent**, $a=\tanh(z)$, maps real inputs between $-1$ and 1. Its derivative is $1-a^2$. At $z=0$, output is 0 and slope is 1. Far from zero, the output approaches an endpoint and its slope approaches zero.

**Sigmoid**, written $\sigma$ ("sigma"), maps real inputs between 0 and 1:

$$a=\sigma(z)=\frac{1}{1+e^{-z}},\qquad \sigma'(z)=a(1-a).$$

Here $e$ is the exponential base from Part I. At $z=0$, output is $1/2$ and slope is $1/4$. The sigmoid's output can represent the probability of one binary outcome when paired with an appropriate training objective. Merely placing a number in $[0,1]$ does not guarantee that it is a reliable probability estimate.

**Saturation** means moving along a nearly flat region: a large change in input barely changes output. Repeated small slopes can create [vanishing gradients](/glossary/s-z#vanishing-gradient), making earlier layers hard to train. Tanh has the same issue in its tails, despite its steeper slope near zero.

## 4. Compute sigmoid with a bounded backward path {#stable-sigmoid}

In the direct formula $1/(1+e^{-z})$, the exponential can overflow when $z$ falls below about $-709.8$ in `f64`. The forward result still rounds to a sensible endpoint. At $z=-800$, dividing one by the infinite denominator gives zero. Autograd through that expression has a different problem. Backpropagation multiplies the reciprocal's slope of negative zero by the exponential's infinite slope, producing NaN.

The identity

$$\sigma(z)=\frac{1+\tanh(z/2)}{2}$$

lets this CPU implementation reuse the existing `Var::tanh` rule. Applying the chain rule gives $\tfrac14(1-\tanh^2(z/2))$, which equals $a(1-a)$ in exact arithmetic.

The bounded tanh path avoids that invalid product, at the cost of accuracy in the negative tail. On the course's `f64` test setup, at $z=-40$ the direct formula gives about $4.25\times10^{-18}$, while tanh rounds to $-1$ and the composed sigmoid returns zero. At $z=-20$, the tanh form already has roughly $10^{-8}$ relative error against the direct result. Tiny tail derivatives can also round to zero. A dedicated sigmoid operator could use $e^z/(1+e^z)$ for negative inputs and $1/(1+e^{-z})$ otherwise, with a separately implemented backward rule. The lesson reuses tanh so it can build on the existing autograd primitives.

The classifier's last layer will instead return **logits**, unrestricted class scores. Its cross-entropy computes stable log probabilities directly, without applying sigmoid or softmax as a separate last layer. [Loss Functions](./05-loss-functions#stability) explains why.

## 5. Non-finite numbers must remain visible {#non-finite}

NaN means the numeric result is invalid or unknown. Comparisons such as `z > 0.0` are false when `z` is NaN. A careless "positive, else zero" ReLU therefore turns an invalid input into a plausible zero. Part III explicitly preserves NaN in both its ReLU value and local slope.

Backward must multiply the upstream gradient by that slope, rather than unconditionally return zero for an inactive unit. An incoming NaN times 0 stays NaN; an incoming infinity times 0 also produces NaN. This keeps failures visible instead of silently declaring the derivative zero.

Leaky ReLU and sigmoid reuse those tested graph operations. Finite configuration validation is separate from data propagation: reject an invalid configured slope rather than treating NaN as a useful activation setting. Finite input does not guarantee finite intermediate values when matrix products overflow. Loss and optimizer validation remain necessary.

Signed zero is another boundary case: neither $+0$ nor $-0$ is positive, so both take our ReLU zero-slope convention. Tests should distinguish a declared convention from a numerical accident.

## 6. Inspect a network progressively {#visual-exploration}

Open the [Neural Network Playground](/visual-lab/neural-network-playground), which uses tanh hidden units and a sigmoid output. First leave training paused: identify the weighted inputs and hidden activations. Then observe how training changes the displayed connection weights and the decision surface. Its architecture is fixed in activation choice; it is not a ReLU comparison tool.

For an activation comparison, use the [Rust activation example](../implementation/02-activation-functions). Predict outputs for negative, zero and positive inputs, then inspect their gradients. Change one activation at a time while keeping the input tensor fixed. Do not compare gradient formulas only at zero.

## Key ideas {#key-ideas}

- An activation applies the same scalar function $\phi$ to each entry of a tensor. Backward contributes $g\phi'(z)$, so choosing an activation also chooses how gradients pass.
- ReLU has derivative 1 for positive inputs and 0 for negative inputs; at zero this engine chooses the backward value 0, as a convention. A unit that is negative for every training example passes zero gradients to its incoming weights.
- Leaky ReLU uses a small fixed slope $\alpha$ on the negative side. It is a hyperparameter, and the engine builds the function as $\operatorname{ReLU}(z)-\alpha\operatorname{ReLU}(-z)$.
- Tanh maps inputs between $-1$ and 1 with derivative $1-a^2$; sigmoid, $\sigma(z)=\frac{1}{1+e^{-z}}$, maps them between 0 and 1 with derivative $a(1-a)$. In their nearly flat regions they saturate, and repeated small slopes can make gradients vanish.
- Sigmoid is computed as $\sigma(z)=\frac{1+\tanh(z/2)}{2}$. This reuses the tanh rule and keeps the backward path bounded, at the cost of accuracy in the negative tail.
- NaN must stay visible: ReLU preserves NaN in its value and slope, and backward multiplies the upstream gradient by the slope instead of returning zero.

## Common misconceptions

- **ReLU's derivative at zero is mathematically 0.** It is undefined there; 0 is our backward convention.
- **A smooth function always trains better.** Smooth saturated functions can carry very small gradients.
- **Stable sigmoid is exact sigmoid.** Floating-point tails can round to endpoints.
- **A zero output implies a zero gradient everywhere.** Gradient depends on the local rule and the incoming gradient.

## Knowledge check

**Conceptual.** What is saturation, and why can it affect layers earlier in the graph?

**Mathematical.** Find the outputs and ordinary slopes at $z=-2$ for ReLU and leaky ReLU with $\alpha=0.1$.

**Programming.** Why should `if z > 0.0 { 1.0 } else { 0.0 }` not be the complete ReLU slope rule?

**Investigation.** Predict the sigmoid output and derivative near zero and far into each tail; then run the activation example at those values. Record endpoint rounding separately from mathematical limits.

::: details Answers

Saturation is a nearly flat region. The chain rule multiplies its small slope into gradients flowing toward earlier layers. At $-2$, ReLU returns 0 with slope 0; leaky ReLU returns $-0.2$ with slope $0.1$. The comparison-only slope returns 0 at NaN and hides failure. Sigmoid is $0.5$ with derivative $0.25$ at zero; in the tails it approaches 0 or 1 with derivative approaching zero. The computed function can round to those endpoints for finite inputs.
:::

## Completion criteria

- [ ] I can explain why the hidden layers need nonlinear functions.
- [ ] I can calculate the five activation rules and their slopes away from kinks.
- [ ] I can distinguish mathematical saturation from rounding to an endpoint.
- [ ] I can explain NaN propagation through an inactive ReLU.

## Next

[Layers and Networks](./04-layers-and-networks) composes these operations. [Activation Functions in Rust](../implementation/02-activation-functions) implements and tests them.

New terms from this lesson: [activation function](/glossary/a-c#activation-function), [leaky ReLU](/glossary/g-m#leaky-relu), [sigmoid](/glossary/s-z#sigmoid), [saturation](/glossary/s-z#saturation), [logit](/glossary/g-m#logit).

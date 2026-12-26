---
track: theory
lesson: Part VIII · Advanced theory 1
status: available
prerequisites:
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
companions:
  - text: Independent Research Projects
    link: /course/part-8/research-projects/independent-research-projects
---

# Higher-Order Differentiation

<LessonMeta />

A gradient tells you how a small parameter change affects the current loss. It also changes as the parameters move. Differentiating that gradient reveals which directions change the slope and how strongly coordinates interact.

## Learning objectives

- Distinguish a second derivative, a Hessian and a Hessian–vector product.
- Compute a directional change in a gradient without storing a full matrix.
- Explain what the current autograd engine would need to differentiate its own backward computation.

## 1. Differentiate the slope {#differentiate-slope}

A scalar function $f(x)$ has first derivative $f'(x)$. When that slope is itself differentiable, its derivative $f''(x)$ is the **second derivative**. Computing derivatives of order two or higher is **higher-order differentiation**. For $f(x)=x^3$, the first derivative is $3x^2$ and the second is $6x$. At $x=-1$ the slope is positive, while the second derivative is negative. Increasing $x$ locally decreases that positive slope.

For a scalar loss $f$ of a vector $x$ with $n$ coordinates, the gradient $g(x)=\nabla f(x)$ has one entry per coordinate. The **Hessian** $H(x)$ is the Jacobian of that gradient. Its entry $H_{ij}$ is the derivative of $g_i$ with respect to $x_j$. If the second partial derivatives are continuous in a neighborhood of $x$, the mixed partials agree and $H$ is symmetric. At a kink, the classical derivative or second derivative may be undefined. A first-order engine's chosen ReLU slope at zero does not establish second differentiability. [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation)

## 2. Follow one direction {#hessian-vector-product}

Let $v$ be a vector with the same shape as $x$. The **Hessian–vector product** $H(x)v$ is the derivative of $g(x+t v)$ with respect to the scalar step $t$ at $t=0$. It reports how each gradient component changes as you step in direction $v$. The result has $n$ entries. A dense Hessian would hold $n^2$ entries.

For a worked example, use $f(a,b)=a^2b+b^3$. Differentiating once gives $g(a,b)=(2ab,a^2+3b^2)$. Differentiating its first component with respect to $a$ and $b$ gives the row $(2b,2a)$. The second component gives $(2a,6b)$. At $(a,b)=(2,1)$ with direction $v=(1,-1)$,

$$
\begin{aligned}
H(2,1) &= \begin{bmatrix}2&4\\4&6\end{bmatrix}, \\
H(2,1)v &= \begin{bmatrix}-2\\-2\end{bmatrix}.
\end{aligned}
$$

A negative entry says the corresponding gradient component decreases initially along this direction. To ask about the loss's curvature along the same line, take the dot product $v^\top H v$. Here it is zero even though $H v$ is nonzero. The vector and scalar answer different questions.

## 3. Choose a differentiation strategy {#differentiate-the-backward-pass}

A differentiable program that returns $g(x)$ can itself be differentiated. One route applies a forward-mode directional derivative to that gradient program. A **Jacobian–vector product** applies a function's Jacobian to a direction without needing the Jacobian as an explicit matrix. Here its function is $g$, so the result is $Hv$. Another route takes the gradient of the scalar $g(x)^\top v$, treating $v$ as fixed. This computes $H^\top v$, which equals $Hv$ under the symmetry condition above. Either route can avoid allocating the dense Hessian. A full matrix remains useful when you need many individual curvature entries and the parameter count allows it. [JAX Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)

In Deriva, `Var::backward` stores gradients as ordinary `Tensor` values. The backward calculations do not build a `Var` history that connects those gradients to the original parameters. Creating a new `Var` from an extracted gradient therefore creates an independent leaf. A second call to `backward` on the original loss computes first-order derivatives again and accumulates them according to the existing API. A higher-order engine would need differentiable gradient operations or a separate derivative transformation, plus rules for retaining primal values and validating nondifferentiable cases. This course stops at first-order autograd. [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine)

## 4. Check the derivative product {#check-curvature}

On a smooth loss, compare the proposed $Hv$ with a centered difference of two first-order gradients. For step size $h>0$, use

$$
\frac{g(x+h v)-g(x-h v)}{2h}.
$$

Use separate gradient executions and avoid unintended accumulation. Sweep several $h$ values because large steps cross more of the function and very small steps lose meaningful digits in subtraction. A ReLU boundary between the two points changes the test's interpretation. Start with the polynomial above, then use a smooth model loss. Curvature products can supply directions for iterative optimization or help probe how sharply a loss bends. An accurate product on one fixture still says little about memory cost or training stability on a larger model.

## Common misconceptions

- Running `backward` twice computes a second derivative.
- A Hessian–vector product is the same as the directional second derivative.
- A convention for the gradient at a kink fixes the Hessian there.

## Knowledge check

**Conceptual.** Why does keeping the original forward graph alive alone leave Deriva without a differentiable gradient?

**Mathematical.** For the worked example at $(2,1)$, compute $Hv$ for $v=(0,1)$.

**Programming.** Why should the two finite-difference gradient evaluations use distinct gradient state?

**Investigation.** How would you separate a bad analytic rule from cancellation in a finite-difference oracle?

::: details Answers

The backward operations produce plain tensors and record no gradient-of-gradient history. The product is the second column $(4,6)$. Distinct gradient state prevents an earlier backward pass from contaminating a later gradient. Compare against the exact polynomial answer first, then look for a useful range of step sizes where approximate products stabilize before shrinking $h$ further.
:::

## Completion criteria

- [ ] I can compute a Hessian and apply it to a direction on paper.
- [ ] I can explain why first-order gradient accumulation does not provide higher-order differentiation.
- [ ] I can design a finite-difference check on a smooth fixture.

## Next

[Sparse Tensors](./sparse-tensors) examines how omitted values affect storage costs.

Experiment: [Hessian-Vector Products](/course/part-8/implementation-experiments/hessian-vector-products) approximates $Hv$ from two reverse-mode gradients, checks it against exact products and measures the step-size error.

New terms from this lesson: [Higher-order differentiation](/glossary/g-m#higher-order-differentiation), [Hessian](/glossary/g-m#hessian), [Hessian–vector product](/glossary/g-m#hessian-vector-product).

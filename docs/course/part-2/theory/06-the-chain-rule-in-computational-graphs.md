---
track: theory
lesson: Part II · Theory lesson 6
status: available
prerequisites:
  - text: "Reverse-Mode Differentiation"
    link: /course/part-2/theory/05-reverse-mode-differentiation
companions:
  - text: "Representing Operations as Nodes"
    link: /course/part-2/implementation/02-representing-operations-as-nodes
  - text: "Building the Scalar Autograd Engine"
    link: /course/part-2/implementation/06-building-the-scalar-autograd-engine
---

# The Chain Rule in Computational Graphs

<LessonMeta />

Everything the engine does reduces to one equation, applied at one node at a time. This lesson justifies the equation and derives the table of local derivatives the engine uses.

## Learning objectives

By the end of this lesson you should be able to:

- State the chain rule for a node with several users and explain the sum.
- Separate a local derivative from a gradient received from above.
- Derive the local derivatives of every operation in the engine.
- Compute gradients by adding over paths and by visiting nodes, and compare the work.

## 1. Local and global {#local-derivative}

A **local derivative** describes one operation in isolation: how its output reacts to one of its inputs, ignoring the rest of the graph. For $n = a \times b$ it is $\frac{\partial n}{\partial a} = b$.

The **upstream gradient** of a node is $\frac{\partial d}{\partial n}$, how the final output reacts to this node. It summarises everything between the node and the output.

$$
\underbrace{\frac{\partial d}{\partial n}}_{\text{upstream}} \times \underbrace{\frac{\partial n}{\partial a}}_{\text{local}} = \text{the contribution to } \frac{\partial d}{\partial a} \text{ along this edge}
$$

This split is why AD is modular: a multiply node needs no idea what network it sits in.

## 2. Several users: why contributions add {#why-add}

Let $x$ feed several nodes $u_1, \dots, u_k$, all of which influence $d$. Move $x$ by a tiny $\delta$ ("delta"). Each $u_i$ moves by about $\frac{\partial u_i}{\partial x}\delta$, and that moves $d$ by about $\frac{\partial d}{\partial u_i}\frac{\partial u_i}{\partial x}\delta$. For tiny changes the effects add, so dividing by $\delta$:

$$
\frac{\partial d}{\partial x} = \sum_{i=1}^{k} \frac{\partial d}{\partial u_i}\,\frac{\partial u_i}{\partial x}
$$

$\sum_{i=1}^{k}$ ("sum over i from 1 to k") means add the expression for $i = 1$, then $i = 2$, up to $k$. This is the **multivariable chain rule**.

**Why may small effects simply be added?** Interactions between them are products of two small quantities. If $\delta = 0.001$, a product such as $\delta \times \delta = 0.000001$ vanishes compared with $\delta$ as $\delta$ shrinks. Check it: $x \cdot x$ at $x = 3$ with one factor moved gives rate $3$, and with the other, $3$. Together $6 = 2x$, the known derivative.

## 3. Paths versus nodes {#paths}

Equivalently: **multiply along each path, add over all paths**. But the number of paths can be exponential. With 20 doublings ($x \leftarrow x + x$) there are $2^{20} = 1{,}048{,}576$ paths through 21 nodes.

Reverse mode never lists paths. By adding contributions at a node *before* passing them on, it handles all the paths through that node at once. This is the factoring $pq + pr = p(q + r)$ applied everywhere, and it is the reason backpropagation is efficient.

## 4. The table of local derivatives {#table}

$x$ and $y$ are the inputs and $z$ the output.

| Operation | $z$ | $\partial z / \partial x$ | $\partial z / \partial y$ | Intuition |
| --- | --- | --- | --- | --- |
| add | $x + y$ | $1$ | $1$ | Copies the gradient to both inputs |
| sub | $x - y$ | $1$ | $-1$ | Flips the sign for the second |
| mul | $x y$ | $y$ | $x$ | Each input is scaled by the *other* |
| div | $x / y$ | $1/y$ | $-x/y^2$ | A bigger divisor shrinks the result |
| neg | $-x$ | $-1$ | | Flips the sign |
| pow | $x^n$, $n$ constant | $n x^{n-1}$ | | The power rule |
| exp | $e^x$ | $e^x$ | | Its own derivative |
| log | $\ln x$ | $1/x$ | | Steep near zero, flat far away |
| tanh | $\tanh x$ | $1 - \tanh^2 x$ | | 1 at the centre, near 0 at the ends |
| relu | $\max(0, x)$ | $1$ if $x > 0$, else $0$ | | A switch: open or closed |

Functions not met before:

- **$\ln x$**, the **natural logarithm**, undoes $e^x$: $\ln(e^x) = x$. Rust calls it `ln`. The engine names the operation `log`, as deep-learning libraries do.
- **$\tanh x$**, the **hyperbolic tangent**, is $\frac{e^x - e^{-x}}{e^x + e^{-x}}$. It squashes any number into $(-1, 1)$.
- **relu**, the **rectified linear unit**, passes positive numbers and blocks the rest. *Rectified* is borrowed from electronics, where a rectifier passes current one way.

### Where the less obvious rows come from {#derivations}

**log.** Let $z = \ln x$, so $e^z = x$. Differentiate both sides with respect to $x$, using the chain rule on the left: $e^z \cdot z' = 1$. So $z' = 1/e^z = 1/x$. This holds for $x > 0$. For $x < 0$, $\ln x$ is undefined (NaN in `f64`) and so is its derivative, even though the formula $1/x$ would give a number; the engine returns NaN there so a broken value cannot come with an ordinary-looking gradient.

**div.** Write $x / y = x \cdot y^{-1}$. With $y$ fixed, the derivative in $x$ is $y^{-1}$. With $x$ fixed, the power rule gives $x \cdot (-1) y^{-2} = -x/y^2$.

**tanh.** Call the numerator $s = e^x - e^{-x}$ and the denominator $c = e^x + e^{-x}$. Then $s' = c$ and $c' = s$. By the product and division rules, $(s/c)' = \frac{s' c - s c'}{c^2} = \frac{c^2 - s^2}{c^2} = 1 - \tanh^2 x$.

**relu at NaN.** A NaN operand is unordered: both `x > 0.0` and `x <= 0.0` are false. The forward `x <= 0.0` test falls through and returns the original NaN. The local derivative checks for NaN explicitly and also returns NaN ([why this takes care](/course/part-2/implementation/06-building-the-scalar-autograd-engine#nan-visible)).

**relu at 0.** There is no derivative ([Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist)): the slope is 0 on the left and 1 on the right. Any value between is called a **subgradient**. We choose 0 by convention.

**pow with $n = 0$.** $x^0 = 1$ is constant, so the derivative is $0$. The formula at $x = 0$ would compute $0 \cdot 0^{-1} = 0 \cdot \infty$, which is NaN in floating point. The engine handles it as a special case.

## 5. Where it is used in deep learning

Every layer is made of these operations. Their local derivatives explain training behaviour. Where $\tanh$ is flat its factor is near 0, and gradients passing through shrink (*vanishing gradients*, Part IV). Where relu is off, nothing passes at all.

## Key ideas {#key-ideas}

- A local derivative describes one operation in isolation. The upstream gradient $\frac{\partial d}{\partial n}$ summarises everything between a node and the output. Upstream times local is the contribution along one edge.
- When a node has several users, their contributions add: $\frac{\partial d}{\partial x} = \sum_{i=1}^{k} \frac{\partial d}{\partial u_i}\,\frac{\partial u_i}{\partial x}$. Interactions between small effects are products of two small quantities, which vanish compared with $\delta$ as $\delta$ shrinks.
- The number of paths can be exponential. Reverse mode adds contributions at a node before passing them on, which handles all the paths through that node at once.
- Each engine operation has a table entry of local derivatives, such as $y$ and $x$ for $x y$, $1/x$ for $\ln x$, and $1 - \tanh^2 x$ for $\tanh x$. Most depend on forward values.
- Some cases need conventions or special handling: relu at 0 uses 0, a NaN operand to relu gives NaN, and pow with $n = 0$ is handled as a special case.

## Common misconceptions

- **"The gradient of a product is the product of the gradients."** For $z = xy$ each input receives upstream times *the other input*.
- **"Add is trivial, so it loses information."** It copies the full upstream gradient to both inputs.
- **"Local derivatives are constants."** Most depend on forward values.
- **"relu's derivative at 0 is 0."** It does not exist. 0 is a convention.

## Knowledge check

**Conceptual**

1. Why does a multiply node need no knowledge of the rest of the graph?
2. Why is adding at nodes better than enumerating paths?

::: details Answers
1. It receives everything relevant as one number, the upstream gradient.
2. The work is proportional to edges, while the number of paths can grow exponentially.
:::

**Mathematical**

3. Find $\frac{dy}{dx}$ for $y = \tanh(x^2)$ from the table.
4. For $f = x / (x + 1)$ at $x = 1$, add over both paths.

::: details Answers
3. $(1 - \tanh^2(x^2)) \cdot 2x$.
4. $y = 2$. Direct path: $1/y = 0.5$. Through $y$: $-x/y^2 \cdot 1 = -0.25$. Sum $0.25$. Check: $1/(x+1)^2 = 0.25$.
:::

**Programming**

5. Why might the engine compute `exp`'s local derivative from the output instead of the input?

::: details Answer
The output already *is* $e^x$, so no second call to `exp` is needed. Deriva recomputes from the inputs to keep the interface uniform, which costs some repeated work.
:::

**Investigation**

6. Derive the local derivative of the *sigmoid* $\sigma(x) = 1/(1 + e^{-x})$ from the table, and simplify it to an expression in $\sigma$ alone.

## Completion criteria

- [ ] I can explain why contributions add.
- [ ] I can reproduce the table, and derive log, div and tanh.
- [ ] I can separate local from upstream in any example.

## Next

Continue to [Backpropagation](/course/part-2/theory/07-backpropagation).

New terms from this lesson: [Local derivative](/glossary/g-m#local-derivative), [Upstream gradient](/glossary/s-z#upstream-gradient), [Multivariable chain rule](/glossary/g-m#multivariable-chain-rule), [Subgradient](/glossary/s-z#subgradient), [ReLU](/glossary/n-r#relu), [Hyperbolic tangent](/glossary/g-m#hyperbolic-tangent).

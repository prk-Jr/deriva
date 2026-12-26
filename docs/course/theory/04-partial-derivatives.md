---
track: theory
lesson: Part I · Theory lesson 4
status: available
prerequisites:
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
  - text: The Chain Rule
    link: /course/theory/03-the-chain-rule
companions:
  - text: Numerical Gradients
    link: /course/implementation/02-numerical-gradients
---

# Partial Derivatives

<LessonMeta />

Every function so far took one number. A model's error depends on thousands or millions of numbers at once. With several inputs, "what is the slope?" is no longer a complete question: you must say *which input you are nudging*. A **partial derivative** answers the question for one chosen input.

## Learning objectives

By the end of this lesson you should be able to:

- Read and evaluate a function of several inputs, and describe its surface and contour lines.
- Explain "holding the other inputs fixed" as slicing a surface.
- Read $\frac{\partial f}{\partial x}$ and state its limit definition.
- Compute partial derivatives using the one-input rules.
- Use partial derivatives to estimate the effect of several small changes together.
- State the chain rule for several inputs, and explain why contributions add.

## 1. Functions of several inputs

A function may take several numbers:

$$
f(x, y) = x^2 y + y^3
$$

Read it as "f of x and y". The output is still a single number: $f(1, 2) = 1 \cdot 2 + 8 = 10$. In type-signature style this is $f : \mathbb{R}^2 \to \mathbb{R}$, where $\mathbb{R}^2$ ("R two") is the set of all pairs of real numbers. A function of $n$ inputs is $f : \mathbb{R}^n \to \mathbb{R}$, and its inputs are usually numbered: $f(x_1, x_2, \dots, x_n)$. The small number is a **subscript**, a label rather than a multiplication. Mathematics usually counts from 1 and Rust counts from 0, so $x_1$ is `x[0]`.

**Pictures.** With one input, a graph is a curve. With two, it is a **surface**: think of $(x, y)$ as a position on a map and $f(x, y)$ as the altitude there. A **contour line** joins positions of equal altitude, as on a hiking map. The [Gradient Explorer](/visual-lab/gradient-explorer) draws contours and partial derivatives for several functions. With three or more inputs there is no direct picture, but the algebra does not change.

## 2. Holding the other inputs fixed {#holding-fixed}

Stand on the hillside at $(1, 2)$. Walk due east, so only $x$ changes, and the ground has a certain steepness. Walk due north, so only $y$ changes, and it has another. These are the two partial derivatives.

Walking due east means cutting the surface with a vertical plane. The cut edge is an ordinary curve. Freeze $y = 2$ in the example:

$$
g(x) = f(x, 2) = 2x^2 + 8
$$

$g$ is a function of **one** input, and lesson 2 applies in full: $g'(x) = 4x$, so $g'(1) = 4$. Freeze $x = 1$ instead:

$$
k(y) = f(1, y) = y + y^3 \qquad k'(y) = 1 + 3y^2 \qquad k'(2) = 13
$$

At $(1, 2)$, $f$ rises 4 per unit eastward and 13 per unit northward. No new calculus was needed.

## 3. Definition and notation {#definition}

::: info Definition — partial derivative
The **partial derivative** of $f$ with respect to $x$, at $(x, y)$, is

$$
\frac{\partial f}{\partial x}(x, y) = \lim_{h \to 0} \frac{f(x + h,\, y) - f(x,\, y)}{h}
$$

when the limit exists. Only $x$ moves; $y$ is the same in both terms.
:::

- $\partial$ is a rounded “d”, read “partial”. Read $\frac{\partial f}{\partial x}$ as “partial f, partial x”. The name *del* belongs to $\nabla$, the differential operator used in the [gradient lesson](/course/theory/05-gradients). [NIST DLMF, Del Operator](https://dlmf.nist.gov/1.6.E19)
- The new symbol is a warning label: *there are other inputs, and they are being held fixed*. Plain $\frac{df}{dx}$ is used when $x$ is the only input.
- It is called *partial* because it tells you only part of the story, one direction out of many.

| Notation | Meaning |
| --- | --- |
| $\frac{\partial f}{\partial x}$ | Partial derivative of $f$ with respect to $x$ |
| $\frac{\partial f}{\partial x_i}$ | …with respect to input number $i$ |
| $f_x$ | Short form of $\frac{\partial f}{\partial x}$ |
| $\frac{\partial f}{\partial x}(1, 2)$ | Its value at the point $(1, 2)$ |

A partial derivative is itself a function of *all* the inputs. Above, $\frac{\partial f}{\partial x}$ depends on $y$ too.

## 4. Computing them {#computing}

**Treat every other input as a constant, then use the one-input rules.** For $f(x, y) = x^2 y + y^3$:

- With respect to $x$: $y$ is a constant, so $x^2 y$ behaves like $5x^2$ would, and $y^3$ is a constant whose derivative is $0$. Hence $\frac{\partial f}{\partial x} = 2xy$.
- With respect to $y$: $x^2$ is a constant multiplier, so $\frac{\partial f}{\partial y} = x^2 + 3y^2$.

At $(1, 2)$: $4$ and $13$, matching §2.

| $f(x, y)$ | $\frac{\partial f}{\partial x}$ | $\frac{\partial f}{\partial y}$ | Rule used |
| --- | --- | --- | --- |
| $3x + 5y$ | $3$ | $5$ | Sum |
| $xy$ | $y$ | $x$ | Constant multiple |
| $x^2 + 10y^2$ | $2x$ | $20y$ | Sum, power |
| $\sin(xy)$ | $y\cos(xy)$ | $x\cos(xy)$ | Chain |
| $(ax + b - t)^2$ | see below | | Chain |

**A training example.** A tiny model predicts $ax + b$ for an input $x$; the desired answer is $t$. Its error is $L = (ax + b - t)^2$. During training, $x$ and $t$ are given data, and the adjustable numbers are the *parameters* $a$ and $b$. With $e = ax + b - t$, so that $L = e^2$, the chain rule gives

$$
\frac{\partial L}{\partial a} = 2e \cdot x \qquad\qquad \frac{\partial L}{\partial b} = 2e \cdot 1
$$

With $a = 2$, $b = 1$, $x = 3$, $t = 5$: $e = 2$, so $L = 4$, $\frac{\partial L}{\partial a} = 12$ and $\frac{\partial L}{\partial b} = 4$. Both are positive, so decreasing either parameter slightly reduces the error. Notice that the letter $x$ is *fixed* here. What counts as an input depends on the question you ask.

## 5. Combining small changes {#combining}

If $x$ changes by $\Delta x$ and $y$ by $\Delta y$, and both are small,

$$
\Delta f \approx \frac{\partial f}{\partial x}\,\Delta x + \frac{\partial f}{\partial y}\,\Delta y
$$

Each input contributes its slope times its own change, and the contributions add. Try it at $(1, 2)$ with $\Delta x = 0.01$ and $\Delta y = 0.02$. The estimate is $4(0.01) + 13(0.02) = 0.30$. The exact value is

$$
f(1.01, 2.02) - 10 = 10.303010 - 10 = 0.303010
$$

The $0.00301$ mismatch comes from quadratic and cubic terms. When both nudges are halved, the quadratic terms fall to one quarter and the cubic terms to one eighth. Here the quadratic terms dominate.

Having partial derivatives at a point is not quite enough to guarantee this approximation. If the partials exist near the point and are **continuous** there (they have no sudden jumps), it holds, and $f$ is called *differentiable* at that point. Every function in this lesson satisfies that.

## 6. The chain rule when paths meet {#many-paths}

Suppose $f(u, v)$ depends on two intermediates and both depend on the same $x$. A nudge $\Delta x$ changes both: $\Delta u \approx \frac{du}{dx}\Delta x$ and $\Delta v \approx \frac{dv}{dx}\Delta x$. Put those into §5 and divide by $\Delta x$:

$$
\frac{df}{dx} = \frac{\partial f}{\partial u}\frac{du}{dx} + \frac{\partial f}{\partial v}\frac{dv}{dx}
$$

This is the **multivariable chain rule**: one product per path from $x$ to $f$, added together. It makes the "multiply along, add across" slogan from [The Chain Rule §5](/course/theory/03-the-chain-rule#sums-and-products) precise.

```text
            ┌──▶ u = x²   ──┐
   x = 2 ───┤               ├──▶ f = u · v
            └──▶ v = x + 1 ─┘

   path through u:  ∂f/∂u · du/dx = v · 2x = 3 · 4 = 12
   path through v:  ∂f/∂v · dv/dx = u · 1  = 4 · 1 =  4
                                             total = 16
```

In a neural network one parameter often influences the error along many paths. Adding their contributions is called **gradient accumulation** in Part II. Forgetting to add, and overwriting instead, is a classic autograd bug.

**The product rule, again.** Take $f(u, v) = uv$: $\frac{\partial f}{\partial u} = v$ and $\frac{\partial f}{\partial v} = u$. The formula becomes $v\,u' + u\,v'$, which is the product rule.

## 7. Estimating a partial derivative with a computer {#numerical}

Because freezing the other inputs leaves a one-input function, any one-input method works. The central-difference estimate is

$$
\frac{\partial f}{\partial x_i} \approx \frac{f(x_1, \dots, x_i + h, \dots, x_n) - f(x_1, \dots, x_i - h, \dots, x_n)}{2h}
$$

At $(1, 2)$ with $h = 0.1$ on $x^2 y + y^3$, the central difference in $x$ gives $4$ in exact arithmetic because the slice is quadratic. In $y$ the slice is cubic, so it gives $13.01$, with truncation error $h^2 = 0.01$, as lesson 2 predicts.

**In Rust**, "freeze the others" is a closure:

```rust
// Illustration: f takes a slice; g takes one number
let g = |t: f64| f(&[t, y]);      // y is captured, and therefore held fixed
let df_dx = central_difference(g, x, 1e-5)?;
```

A captured variable *is* a held-fixed input, so mathematics and code line up exactly. [Gradients §8](/course/theory/05-gradients#rust) explains the types (`&[f64]`, `Vec<f64>`) needed for any number of inputs.

One warning carries over: the best $h$ depends on the size of the input ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)). With inputs of very different sizes, one $h$ cannot be ideal for all of them.

## 8. Where they are used in deep learning

- **Every parameter gets one partial derivative**, answering "which way should this one number move?".
- **Debugging.** If $\frac{\partial L}{\partial w}$ is $0$ for a weight $w$ throughout training, that weight is not learning.
- **Corners.** An operation such as $\max(x, y)$ passes slope $1$ to the larger input and $0$ to the other. At a tie the partial derivatives do not exist, and an engine must pick a convention.

## Key ideas {#key-ideas}

- A function of several inputs still returns a single number. With two inputs its graph is a surface.
- A partial derivative is the slope when only one input moves and the others keep their current values. Freezing the others leaves a one-input function, so lesson 2 applies in full.
- To compute $\frac{\partial f}{\partial x}$, treat every other input as a constant and use the one-input rules. The result is usually still a function of all the inputs.
- For small changes, $\Delta f \approx \frac{\partial f}{\partial x}\,\Delta x + \frac{\partial f}{\partial y}\,\Delta y$: each input contributes its slope times its own change, and the contributions add.
- The multivariable chain rule adds one product per path from $x$ to $f$. In a network, adding these contributions is called gradient accumulation.
- A partial derivative can be estimated with a central difference in one input. In Rust, a closure that captures the other inputs holds them fixed.

## Common misconceptions

- **"$\partial$ means something different from $d$."** The limit is the same. $\partial$ only announces that other inputs exist and are fixed.
- **"Holding $y$ fixed means $y = 0$."** It means $y$ keeps its current value.
- **"$\frac{\partial f}{\partial x}$ does not involve $y$."** It usually does: $\frac{\partial}{\partial x}(x^2 y) = 2xy$.
- **"Partial derivatives describe every direction completely."** For differentiable functions they do, by §5. In general, they only describe the axis directions.
- **"With several paths, take the largest contribution."** Add them all.

## Knowledge check

**Conceptual**

1. Why does a partial derivative need no new differentiation rules?
2. What does $\frac{\partial f}{\partial y}(3, 1) = 0$ tell you? Does it mean $f$ is flat at $(3, 1)$?

::: details Answers
1. Fixing the other inputs leaves a one-input function, to which the existing rules apply.
2. Moving only $y$ from there produces no first-order change. $f$ may still be steep in $x$.
:::

**Mathematical**

3. Find both partial derivatives of $f(x, y) = 3x^2 + xy - y^2$ and evaluate them at $(1, 2)$.
4. Find all three for $f(x, y, z) = x e^{y} + z^2$.
5. With $f(u, v) = u^2 + v$, $u = 3x$ and $v = x^2$, use the multivariable chain rule at $x = 1$. Check by substituting first.
6. Using §5, estimate $f(1.1, 1.9)$ for question 3's function, and compare with the exact value.

::: details Answers
3. $\frac{\partial f}{\partial x} = 6x + y = 8$; $\frac{\partial f}{\partial y} = x - 2y = -3$.
4. $e^y$, $x e^y$, $2z$.
5. $2u \cdot 3 + 1 \cdot 2x = 6 \cdot 3 + 2 = 20$. Substituting: $f = 9x^2 + x^2 = 10x^2$, whose derivative is $20x = 20$.
6. $f(1, 2) = 3 + 2 - 4 = 1$. The estimated change is $8(0.1) - 3(-0.1) = 1.1$, so about $2.1$. Exact: $3(1.21) + 2.09 - 3.61 = 2.11$.
:::

**Programming**

7. Using only `central_difference`, write code that estimates $\frac{\partial}{\partial y}\sin(xy)$ at $(0.5, 2)$. What is captured?

::: details Answer
```rust
let x = 0.5;
let estimate = central_difference(|y: f64| (x * y).sin(), 2.0, 1e-5)?;
```
`x` is captured, so it is held fixed. The exact answer is $x\cos(xy) = 0.5\cos 1 \approx 0.27015$.
:::

**Investigation**

8. Take $f(x, y) = \frac{xy}{x^2 + y^2}$ with $f(0, 0) = 0$. Show that both partial derivatives at the origin are $0$, then evaluate $f$ along the line $y = x$. What does this say about the condition at the end of §5?

## Completion criteria

You have finished this lesson when you can:

- [ ] Compute partial derivatives by treating other inputs as constants.
- [ ] Explain the slicing picture and connect it to a Rust closure capturing variables.
- [ ] Write the limit definition of $\frac{\partial f}{\partial x}$ from memory.
- [ ] Estimate a combined small change from two partial derivatives.
- [ ] Derive the multivariable chain rule, and recover the product rule from it.

## Next

Continue to [Gradients](/course/theory/05-gradients), which collects the partial derivatives into one object and follows it downhill.

New terms from this lesson: [partial derivative](/glossary/n-r#partial-derivative), [surface](/glossary/s-z#surface), [contour line](/glossary/a-c#contour-line), [subscript](/glossary/s-z#subscript), [multivariable chain rule](/glossary/g-m#multivariable-chain-rule), [parameter](/glossary/n-r#parameter).

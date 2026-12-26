---
track: theory
lesson: Part I · Theory lesson 2
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
---

# Understanding Derivatives

<LessonMeta />

Training a neural network comes down to one repeated question: *if I nudge this number, does the error go up or down, and by how much?* The derivative is the precise answer to that question. This lesson builds it from scratch, starting with the slope of a straight line.

## Learning objectives

By the end of this lesson you should be able to:

- Compute the slope of a line and the average rate of change of a function.
- Explain a secant line and a tangent line, and how one becomes the other.
- State the limit definition of the derivative and explain each symbol in it.
- Read the notations $f'(x)$, $\frac{df}{dx}$ and $\frac{dy}{dx}$.
- Differentiate $x^2$ directly from the definition.
- Explain why a computer approximates derivatives with a small step $h$, and why the smallest possible $h$ is not the best.
- Recognise a point where a function has no derivative.

## 1. Slope: how steep is a line?

For a straight line, steepness is the same everywhere. We measure it as **slope**: how much the output rises for each unit the input moves to the right.

$$
\text{slope} = \frac{\text{rise}}{\text{run}} = \frac{y_2 - y_1}{x_2 - x_1}
$$

Take $g(x) = 2x + 1$. Between $x = 1$ and $x = 4$ the output goes from $3$ to $9$:

$$
\frac{9 - 3}{4 - 1} = \frac{6}{3} = 2
$$

Pick any other two points on this line and you will get $2$ again. A slope of $2$ means "the output grows twice as fast as the input". A negative slope means the output falls as the input grows. A slope of $0$ means the output does not change.

## 2. Curves change steepness

A curve such as $f(x) = x^2$ is flat near $x = 0$ and steep further out. One number cannot describe the whole curve. What we can still do is measure the slope **between two points** on it.

::: info Definition — average rate of change
The **average rate of change** of $f$ between $x$ and $x + h$ is

$$
\frac{f(x + h) - f(x)}{h}
$$

It is the slope of the straight line through the two points $(x, f(x))$ and $(x + h, f(x + h))$. That line is called a **secant line**.
:::

Here $h$ (for "step") is how far apart the two inputs are. The numerator $f(x + h) - f(x)$ is how much the output changed.

Example: for $f(x) = x^2$ at $x = 1$ with $h = 1$:

$$
\frac{f(2) - f(1)}{1} = \frac{4 - 1}{1} = 3
$$

Try it. The second point sits a distance $h$ to the right of the first. The dashed line through both is the secant, and the readout shows its slope.

<DerivativeExplorer reveal="secant" initial-function="square">
Make h smaller and watch the second point slide toward the first. The secant slope settles toward a single value.
</DerivativeExplorer>

## 3. Shrinking the step: the tangent line

With $f(x) = x^2$ at $x = 1$, shrink $h$ and watch what the secant slope does:

| $h$ | $\dfrac{(1+h)^2 - 1^2}{h}$ |
| --- | --- |
| $1$ | $3$ |
| $0.1$ | $2.1$ |
| $0.01$ | $2.01$ |
| $0.001$ | $2.001$ |

The values approach $2$. The secant line pivots until it just touches the curve at $x = 1$ and runs in the same direction as the curve there. That limiting line is the **tangent line**, and its slope, $2$, is the steepness of the curve *at the single point* $x = 1$.

We cannot set $h = 0$ directly, because that gives $\frac{0}{0}$, which has no value. Instead we ask what the slope *approaches* as $h$ gets closer and closer to $0$. That idea is called a **limit**, written $\lim_{h \to 0}$. This course treats limits intuitively and does not define them formally.

## 4. The derivative

::: info Definition — derivative
The **derivative** of $f$ at $x$ is

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

when this limit exists. It is the slope of the tangent line at $x$: the instantaneous rate of change of $f$.
:::

Reading every symbol:

- $f'(x)$ reads "$f$ prime of $x$". It is a new function: give it an $x$ and it returns the slope there.
- $\lim_{h \to 0}$ means "the value approached as $h$ gets arbitrarily close to $0$, from either side".
- The fraction is the secant slope from section 2.

If the limit exists at $x$, $f$ is **differentiable** at $x$.

### Other notations

You will meet several notations for the same thing:

| Notation | Read as | Typical use |
| --- | --- | --- |
| $f'(x)$ | "f prime of x" | Short, when the function has a name |
| $\dfrac{df}{dx}$ | "d f d x" | Emphasises *which* input we change |
| $\dfrac{dy}{dx}$ | "d y d x" | When the output is called $y$ |
| $\dfrac{d}{dx}\,x^2$ | "the derivative of x squared" | Applying differentiation to an expression |

$\frac{df}{dx}$ looks like a fraction but is not one. Read it as one symbol meaning "the rate of change of $f$ with respect to $x$". The "with respect to" part becomes essential when a function has several inputs.

### Worked example: the derivative of $x^2$ {#worked-example}

Apply the definition to $f(x) = x^2$:

$$
\frac{f(x+h) - f(x)}{h} = \frac{(x+h)^2 - x^2}{h} = \frac{x^2 + 2xh + h^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h
$$

As $h \to 0$, the $h$ term disappears:

$$
f'(x) = \lim_{h \to 0} (2x + h) = 2x
$$

So the slope of $x^2$ at $x = 1$ is $2$, matching the table. At $x = 3$ it is $6$. At $x = 0$ it is $0$: the bottom of the parabola is flat.

Keep the intermediate result $2x + h$ in mind. It reappears in section 6.

### A few derivatives worth knowing

Working from the definition every time is slow. Rules make it fast; [The Chain Rule](/course/theory/03-the-chain-rule) covers the most important one. For now, here are the results the explorer uses, so you can check its numbers.

| $f(x)$ | $f'(x)$ |
| --- | --- |
| $c$ (a constant) | $0$ |
| $x$ | $1$ |
| $x^2$ | $2x$ |
| $x^3 - 2x$ | $3x^2 - 2$ |
| $\sin x$ | $\cos x$ |
| $e^x$ | $e^x$ |
| $\sqrt{x}$ | $\dfrac{1}{2\sqrt{x}}$ for $x > 0$ |

## 5. When the derivative does not exist

Not every function has a derivative everywhere. Take $|x|$, the absolute value. Its graph is a sharp V with its corner at $0$.

- Approaching from the right ($h > 0$): $\frac{|0 + h| - 0}{h} = 1$.
- Approaching from the left ($h < 0$): $\frac{|0 + h| - 0}{h} = -1$.

The two sides disagree, so the limit does not exist. $|x|$ is not differentiable at $0$; there is no single tangent line at a corner. Another example: $\sqrt{x}$ at $x = 0$, where the curve becomes vertical and the slope grows without bound.

This matters in deep learning. The popular activation function $\max(0, x)$ has a corner at $0$, and real systems have to decide what to do there.

## 6. Approximating derivatives with a computer

A computer cannot take a true limit; it can only evaluate the fraction for some particular $h$. Choosing a small, fixed $h$ gives a **finite-difference** approximation. This is the method you will implement in Rust.

**Forward difference.** Use the definition with a small fixed $h$:

$$
f'(x) \approx \frac{f(x + h) - f(x)}{h}
$$

**Central difference.** Use one point on each side of $x$:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

### Why the central difference is usually better

Return to $x^2$. From the worked example, the forward difference gives exactly $2x + h$. It is wrong by exactly $h$. Now try the central difference:

$$
\frac{(x+h)^2 - (x-h)^2}{2h} = \frac{4xh}{2h} = 2x
$$

That is exact, for every $h$. Try a cubic, $f(x) = x^3$, whose derivative is $3x^2$:

- Forward: $\dfrac{(x+h)^3 - x^3}{h} = 3x^2 + 3xh + h^2$. The error is $3xh + h^2$. It shrinks **in proportion to $h$**.
- Central: $\dfrac{(x+h)^3 - (x-h)^3}{2h} = 3x^2 + h^2$. The error is $h^2$. It shrinks **in proportion to $h^2$**.

By placing its points symmetrically, the central difference cancels the error term that is proportional to $h$. Halving $h$ roughly halves the forward-difference error, but roughly quarters the central-difference error. This error, which comes from using a finite $h$ instead of a limit, is called **truncation error**. The exponent of the leading power of $h$ in that error is the [order of accuracy](/glossary/n-r#order-of-accuracy). The forward difference is first order and the central difference is second order when their corresponding leading terms are nonzero.

### Why smaller is not always better

On paper, the error keeps shrinking as $h$ shrinks. On a computer it does not, because a computer stores numbers with limited precision. Rust's `f64` keeps about 16 significant decimal digits.

When $h$ is tiny, $f(x + h)$ and $f(x)$ agree in most of their digits. Subtracting them cancels those matching digits, leaving only the few uncertain digits at the end. Dividing by the tiny $h$ then magnifies that leftover noise. This loss of precision is called **catastrophic cancellation**, and the error it causes is **rounding error**.

So two errors pull in opposite directions:

- Truncation error **falls** as $h$ shrinks.
- Rounding error **grows** as $h$ shrinks.

The best $h$ balances the two. For values of $x$ near $1$, that is around $10^{-8}$ for the forward difference and around $10^{-5}$ for the central difference. [Floating-Point Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is) explains where those numbers come from, and you will measure them yourself in the implementation lesson.

<DerivativeExplorer reveal="full" initial-function="sin">
Drag h from 1e0 down to 1e-12 and watch the error columns. Both errors fall at first, reach a best value, then rise again.
</DerivativeExplorer>

## 7. Where derivatives are used in deep learning

- **Training uses derivatives to decide direction.** If the derivative of the loss with respect to a parameter is positive, increasing that parameter locally increases the loss. Part I’s *gradient descent* example steps in the opposite direction.
- **Models can have millions of parameters.** The central difference needs two evaluations per parameter. Part II’s *reverse-mode automatic differentiation* obtains the derivatives of one scalar loss in one backward sweep, using the local derivative rules and floating-point arithmetic.
- **Finite differences remain essential for testing.** They check automatic differentiation: if the two disagree, there is a bug. That is called *gradient checking*, and it is why we implement finite differences first.

## Key ideas {#key-ideas}

- The slope of a line is rise over run. For a curve, the average rate of change $\frac{f(x + h) - f(x)}{h}$ is the slope of the secant line through two points.
- As $h$ approaches $0$, the secant becomes the tangent line. The derivative $f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$ is its slope, when the limit exists.
- From the definition, the derivative of $x^2$ is $2x$.
- At a corner, such as $|x|$ at $0$, the two sides give different slopes and the derivative does not exist.
- A computer uses a fixed small $h$. The forward difference is first order (its truncation error shrinks in proportion to $h$) and the central difference $\frac{f(x + h) - f(x - h)}{2h}$ is second order (in proportion to $h^2$), which is why the central difference is usually better.
- Shrinking $h$ lowers truncation error but raises rounding error from catastrophic cancellation, so the best $h$ balances the two.

## 8. Common misconceptions

- **"The derivative is the function's value."** No. $f(1) = 1$ for $x^2$, but $f'(1) = 2$. One is a height, the other a slope.
- **"$\frac{dy}{dx}$ is a fraction you can cancel."** It is one symbol. Treating it as a fraction sometimes works, but only because of theorems you have not seen yet.
- **"Smaller $h$ always gives a better approximation."** True on paper, false in floating-point arithmetic.
- **"Every function has a derivative everywhere."** Corners such as $|x|$ at $0$ do not.
- **"A finite-difference estimate is the derivative."** It is an estimate with error, even when the printed digits look convincing.

## Knowledge check

**Conceptual**

1. Explain in one sentence the difference between a secant line and a tangent line.
2. What does $f'(3) = -2$ tell you about $f$ near $x = 3$?
3. Why can't a computer simply compute the limit by setting $h = 0$?

::: details Answers
1. A secant passes through two points of the curve; a tangent touches it at one point and has the curve's slope there.
2. Near $x = 3$, $f$ is decreasing. Increasing $x$ by a small amount $\delta$ changes $f$ by about $-2\delta$.
3. With $h = 0$ the fraction is $\frac{0}{0}$, which is undefined; the limit describes a trend, not a single evaluation.
:::

**Mathematical**

4. Use the limit definition to show that the derivative of $g(x) = 3x + 5$ is $3$.
5. Compute the forward-difference estimate for $f(x) = x^2$ at $x = 4$ with $h = 0.1$. What is its error?
6. Compute the central-difference estimate for the same function, point and step.

::: details Answers
4. $\frac{3(x+h) + 5 - (3x + 5)}{h} = \frac{3h}{h} = 3$, for every $h$, so the limit is $3$.
5. $\frac{4.1^2 - 16}{0.1} = \frac{0.81}{0.1} = 8.1$. The exact value is $8$, so the error is $0.1$, which equals $h$.
6. $\frac{4.1^2 - 3.9^2}{0.2} = \frac{16.81 - 15.21}{0.2} = 8$. Exact, as section 6 predicts for quadratics.
:::

**Programming**

7. Write pseudocode (any language) that takes a function `f`, a point `x` and a step `h` and returns the central-difference estimate. What should it do if `h` is `0`?

::: details Answer
```text
central(f, x, h):
    if h <= 0: report an error   // dividing by 2h = 0 is meaningless
    return (f(x + h) - f(x - h)) / (2 * h)
```
The implementation lesson adds more checks than this. Try to predict them before reading it.
:::

**Investigation**

8. In the last explorer, select $|x|$ and set $x = 0$. Compare the forward and central estimates with the "exact" row. Explain what you see using section 5.

## Completion criteria

You have finished this lesson when you can:

- [ ] Compute an average rate of change between two points.
- [ ] Write the limit definition of the derivative from memory and explain each symbol.
- [ ] Derive $\frac{d}{dx}x^2 = 2x$ from the definition.
- [ ] Explain why the central difference is usually more accurate than the forward difference.
- [ ] Explain why making $h$ extremely small eventually makes a numerical derivative worse.
- [ ] Give an example of a point where a function is not differentiable.

## Next

Continue to [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) to see how floating-point spacing affects derivative estimates.

New terms from this lesson: [slope](/glossary/s-z#slope), [rate of change](/glossary/n-r#rate-of-change), [secant line](/glossary/s-z#secant-line), [tangent line](/glossary/s-z#tangent-line), [limit](/glossary/g-m#limit), [derivative](/glossary/d-f#derivative), [differentiable](/glossary/d-f#differentiable), [finite difference](/glossary/d-f#finite-difference), [forward difference](/glossary/d-f#forward-difference), [central difference](/glossary/a-c#central-difference), [step size](/glossary/s-z#step-size), [truncation error](/glossary/s-z#truncation-error), [rounding error](/glossary/n-r#rounding-error), [catastrophic cancellation](/glossary/a-c#catastrophic-cancellation), [order of accuracy](/glossary/n-r#order-of-accuracy).

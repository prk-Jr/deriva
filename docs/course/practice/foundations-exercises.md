---
title: Foundations Exercises
---

# Foundations Exercises

Implementation lessons teach you to build something. **Practice** asks you to use what you understood, on your own. Work each exercise on paper or in your own code before opening its answer.

**Covers:** [Understanding Functions](/course/theory/01-functions), [Understanding Derivatives](/course/theory/02-derivatives), [The Chain Rule](/course/theory/03-the-chain-rule), [Partial Derivatives](/course/theory/04-partial-derivatives), [Gradients](/course/theory/05-gradients), [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer), [Floating-Point Precision](/course/theory/07-floating-point-precision), [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives), [Numerical Gradients](/course/implementation/02-numerical-gradients) and [Gradient Descent](/course/implementation/03-gradient-descent).

::: tip How to use these
Write your prediction or answer down first, even if you are unsure. Comparing a committed guess with the answer is what builds intuition; reading the answer first mostly builds recognition.
:::

## A. Derivatives by hand

Use the limit definition $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ ([Derivatives §4](/course/theory/02-derivatives#_4-the-derivative)).

1. Show that the derivative of $f(x) = 5x - 3$ is $5$.
2. Find the derivative of $f(x) = x^2 + x$.
3. Find the derivative of $f(x) = \dfrac{1}{x}$ for $x \ne 0$. *Hint:* combine the two fractions in the numerator first.
4. Using the [table of derivatives](/course/theory/02-derivatives#a-few-derivatives-worth-knowing), find the slope of $x^3 - 2x$ at $x = 1$.

::: details Answers
1. $\frac{5(x+h) - 3 - (5x - 3)}{h} = \frac{5h}{h} = 5$ for every nonzero $h$, so the limit is $5$.
2. $\frac{(x+h)^2 + (x+h) - x^2 - x}{h} = \frac{2xh + h^2 + h}{h} = 2x + h + 1 \to 2x + 1$.
3. $\frac{1}{x+h} - \frac{1}{x} = \frac{x - (x+h)}{x(x+h)} = \frac{-h}{x(x+h)}$. Dividing by $h$ gives $\frac{-1}{x(x+h)} \to -\frac{1}{x^2}$.
4. $f'(x) = 3x^2 - 2$, so $f'(1) = 1$.
:::

## B. Predict before you run

For each, write down a number, then check it with your `deriva-core` library or the [Derivative Explorer](/visual-lab/derivative-explorer).

5. `forward_difference(|x| x * x, 3.0, 0.5)` and `central_difference(|x| x * x, 3.0, 0.5)`.
6. The *sign* of the derivative of $\sin x$ at $x = 2$. Is $\sin$ rising or falling there?
7. The forward and central estimates of the derivative of $e^x$ at $x = 0$ with $h = 0.1$, to 4 decimal places. The exact answer is $1$.

::: details Answers
5. `6.5` and `6.0`, exactly. The forward difference of $x^2$ is $2x + h$, and the central difference has no truncation error on quadratics ([Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better)).
6. Negative: $\cos 2 \approx -0.4161$, so $\sin$ is falling at $x = 2$.
7. Forward: $\frac{e^{0.1} - 1}{0.1} \approx 1.0517$. Central: $\frac{e^{0.1} - e^{-0.1}}{0.2} \approx 1.0017$. The central error is about 30 times smaller at the same $h$.
:::

## C. Compare forward and central differences

Let $f(x) = x^3$, whose derivative is $3x^2$, so $f'(1) = 3$.

8. Compute both estimates at $x = 1$ with $h = 0.1$, by hand.
9. Repeat with $h = 0.05$. By what factor did each error shrink? What does that tell you about each method's order of accuracy?

::: details Answers
8. Forward: $3x^2 + 3xh + h^2 = 3 + 0.3 + 0.01 = 3.31$ (error $0.31$). Central: $3x^2 + h^2 = 3.01$ (error $0.01$).
9. Forward: $3 + 0.15 + 0.0025 = 3.1525$ (error $0.1525$, about $2.03$ times smaller). Central: $3.0025$ (error $0.0025$, exactly $4$ times smaller). Halving $h$ halves a first-order error and quarters a second-order one ([Glossary: order of accuracy](/glossary/n-r#order-of-accuracy)).
:::

## D. Investigate numerical error

10. Estimate the rounding error of the forward difference for $\sin$ at $x = 1$ with $h = 10^{-12}$ using $\varepsilon\,|f(x)|/h$ ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)). Compare with the error the example program prints for that row.
11. The central difference of $x^2$ is *exactly* $2x$ in algebra, yet at $x = 1$ and $h = 10^{-8}$ the computed error is about $6.6 \times 10^{-9}$. Where does that error come from?

::: details Answers
10. $2.2 \times 10^{-16} \times 0.84 / 10^{-12} \approx 1.9 \times 10^{-4}$. The program prints `4.32e-5`. The estimate is about four times too high, which is close enough: the formula is an order-of-magnitude estimate, neither a bound nor a prediction of exact digits.
11. Rounding. There is no truncation error left, so all of the error is from storing $(x \pm h)^2$ in `f64` and cancelling nearly equal numbers ([Precision §1](/course/theory/07-floating-point-precision#_1-catastrophic-cancellation)).
:::

## E. Explain it in your own words

12. Explain to a programmer who has never studied calculus why a smaller step size does not always give a better derivative estimate. Use no more than five sentences.
13. Give two situations where you would choose the forward difference over the central difference.

::: details Model answers
12. A numerical derivative divides the change in output by a small change in input. With a large step, the straight line between the two points does not follow the curve, which is truncation error. With a tiny step, the two outputs are so close that subtracting them leaves only the noisy last digits of each number, which is rounding error. Dividing by the tiny step then magnifies that noise. The best step balances the two effects.
13. (a) Near the edge of a domain, where $x - h$ is not allowed, such as $\sqrt{x}$ at $x = 0$. (b) When $f(x)$ is already known and many derivatives are needed. For a function of $n$ inputs, forward differences need $n + 1$ evaluations, but central differences need $2n$. This matters for [numerical gradients](/course/implementation/02-numerical-gradients#design-notes).
:::

## F. The chain rule

14. Name the inner and outer functions of $(2x + 1)^2$, differentiate it, and evaluate the slope at $x = 3$.
15. Predict `central_difference(|x| (2.0 * x + 1.0).powi(2), 3.0, 0.5)`, then run it.
16. Differentiate $(3x + 1)^4$ and evaluate it at $x = 1$.
17. A three-link chain: $u = x^2$, $v = u + 1$, $y = v^3$. Write all forward values and local derivatives at $x = 1$, then $\frac{dy}{dx}$.
18. A colleague differentiates $\sin(x^2)$ and gets $\cos(2x)$. Which mistake is that? Give the right answer.

::: details Answers
14. Inner $u = 2x + 1$, outer $u^2$. Derivative $2(2x + 1) \cdot 2 = 4(2x+1)$; at $x = 3$ it is $28$.
15. `28.0`, exactly. The composition is a quadratic, so the central difference has no truncation error, and every number involved is representable.
16. $4(3x+1)^3 \cdot 3 = 12(3x+1)^3$; at $x = 1$, $12 \cdot 64 = 768$. With $h = 10^{-5}$, `central_difference` returned `768.0000000462427`.
17. Values $u = 1$, $v = 2$, $y = 8$. Local derivatives $2x = 2$, $1$ and $3v^2 = 12$. The product is $24$.
18. They applied $f'(g'(x))$. The outer derivative belongs at the inner *value*, times the inner slope: $2x\cos(x^2)$.
:::

## G. Partial derivatives

19. Find both partial derivatives of $f(x, y) = x^2 + 4xy$, and evaluate them at $(2, 1)$.
20. Find all three partial derivatives of $f(x, y, z) = xyz + z^2$.
21. For the error $L = (ax + b - t)^2$ with $a = 1$, $b = 0$, $x = 2$, $t = 5$, find $\frac{\partial L}{\partial a}$ and $\frac{\partial L}{\partial b}$. Which way should each parameter move?
22. With $f = uv$, $u = 2x$ and $v = x^2$, use the multivariable chain rule at $x = 3$. Check by substitution.

::: details Answers
19. $2x + 4y = 8$ and $4x = 8$.
20. $yz$, $xz$ and $xy + 2z$.
21. $e = 2 + 0 - 5 = -3$. $\frac{\partial L}{\partial a} = 2e\,x = -12$ and $\frac{\partial L}{\partial b} = 2e = -6$. Both are negative, so increase both.
22. $v \cdot 2 + u \cdot 2x = 9 \cdot 2 + 6 \cdot 6 = 54$. Substituting: $f = 2x^3$, and $6x^2 = 54$.
:::

## H. Gradients

23. For $f(x, y) = x^2 + 4xy$ at $(2, 1)$, give the gradient, its length, and a unit vector along the steepest ascent.
24. At the same point, what is the slope in the direction $(0.6, 0.8)$? Along $(1, -1)/\sqrt{2}$? Explain the second.
25. Predict `forward_gradient` and `central_gradient` for $f(x, y) = x^2 + 3xy + 2y^2$ at $(1, 2)$ with $h = 0.5$.
26. How many evaluations of `f` does our `central_gradient` make for 100 inputs? How many would an optimised forward version need?

::: details Answers
23. $(8, 8)$; length $8\sqrt{2} \approx 11.31$; unit vector $(1, 1)/\sqrt{2} \approx (0.707, 0.707)$.
24. $8(0.6) + 8(0.8) = 11.2$. Along $(1, -1)/\sqrt 2$ it is $0$: that direction is at a right angle to the gradient, along a contour line.
25. Forward `[8.5, 12.0]`, central `[8.0, 11.0]`. The lesson's unit tests assert exactly these.
26. $2n = 200$, and $n + 1 = 101$.
:::

## I. Gradient descent

27. Take one step by hand on $x^2 + 10y^2$ from $(10, 1)$ with $\eta = 0.01$. Give the new point and value.
28. For $f(x) = 3x^2$, which learning rates converge? Which one lands on the minimum in one step?
29. For $x^2 + 10y^2$ with $\eta = 0.06$, describe how $x$ and $y$ each behave.
30. A run reports `Converged`. Give two ways in which the point could still be a bad answer.

::: details Answers
27. The gradient is $(20, 20)$, so the new point is $(9.8, 0.8)$ and the value is $96.04 + 6.4 = 102.44$.
28. $c = 6$, so $0 < \eta < 1/3$. One step for $\eta = 1/6$.
29. $x$ shrinks by $1 - 0.12 = 0.88$ per step. $y$ is multiplied by $1 - 1.2 = -0.2$: it overshoots, alternates in sign and shrinks quickly.
30. It could be a saddle point or a local minimum. It could also lie on a nearly flat floor where the gradient is tiny but the minimum is still some distance away, or the tolerance may simply be too loose.
:::

## Completion criteria

- [ ] You attempted every exercise before opening its answer.
- [ ] You can derive $\frac{d}{dx}\frac{1}{x}$ from the definition without notes.
- [ ] Your predictions in section B were within the right order of magnitude, or you can explain why they were not.
- [ ] You can explain both kinds of error to someone else.
- [ ] You can differentiate a three-link chain without notes.
- [ ] You can derive the stable range of learning rates for a quadratic.

## Next

Continue to [Numerical Accuracy Experiments](/course/practice/numerical-accuracy-experiments).

---
track: theory
lesson: Part II · Theory lesson 2
status: available
prerequisites:
  - text: "What Is Automatic Differentiation?"
    link: /course/part-2/theory/01-what-is-automatic-differentiation
  - text: "Understanding Derivatives"
    link: /course/theory/02-derivatives
  - text: "Floating-Point Precision"
    link: /course/theory/07-floating-point-precision
companions:
  - text: "Implementing Backward Propagation"
    link: /course/part-2/implementation/05-implementing-backward-propagation
  - text: "Building the Scalar Autograd Engine"
    link: /course/part-2/implementation/06-building-the-scalar-autograd-engine
---

# Numerical vs Symbolic vs Automatic Differentiation

<LessonMeta />

This lesson compares three ways to compute a derivative: numerical approximation, symbolic manipulation and automatic differentiation. Their different costs explain why automatic differentiation is used to compute gradients in deep learning.

## Learning objectives

By the end of this lesson you should be able to:

- Differentiate one function by all three methods and compare the results.
- Explain expression swell and count it in an example.
- Count function evaluations for a gradient with $n$ inputs.
- Explain how gradient checking compares two methods, and its limits.

## 1. One function, three methods

Use $f(x) = x^2 \cdot \sin x$ at some point $x$.

**Numerical differentiation** runs the function at nearby points: $\frac{f(x+h) - f(x-h)}{2h}$. Input: a runnable function. Output: an approximate *number*.

**Symbolic differentiation** rewrites the formula using the rules of calculus: $f'(x) = 2x \sin x + x^2 \cos x$. Input: a formula. Output: another *formula*, valid for every $x$.

**Automatic differentiation** runs the operations and applies the chain rule to the numbers as they appear. Input: a runnable function made of known primitives. Output: a *number*, exact up to rounding.

## 2. Numerical: simple, approximate, expensive {#numerical}

You built this in [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives). Its strengths: it treats the function as a black box, and it is hard to get wrong. It has two weaknesses.

**Accuracy.** Truncation and rounding errors pull in opposite directions, so precision is limited even at the best $h$.

**Cost.** Each input needs its own nudge. For $n$ inputs the central difference needs $2n$ evaluations of $f$ per gradient. The 17-parameter network you will build needs 34 evaluations; one with a million parameters would need two million, for a single training step.

## 3. Symbolic: exact, but the formula can explode {#expression-swell}

Symbolic differentiation is what you do on paper. Products cause trouble. Differentiating a product of $n$ functions gives a sum of $n$ terms, each a product of $n$ factors:

$$
(f_1 f_2 f_3)' = f_1' f_2 f_3 + f_1 f_2' f_3 + f_1 f_2 f_3'
$$

Three factors became nine. Ten become a hundred: $n$ factors become $n^2$. Functions nested inside functions repeat sub-expressions too. This growth is **expression swell**: the derivative formula can become far larger than the original.

Swell comes from writing shared pieces out again and again. A system that names shared pieces once, and reuses them, avoids much of it, and at that point it resembles AD. The other difficulty is that a program with loops, branches and mutation is not a formula to begin with.

## 4. Automatic: numbers, with sharing {#automatic}

In the reverse-mode implementation taught here, the forward pass evaluates each graph node once. It saves the values needed by the backward pass. The cost depends on the operations that run and the cost of their local rules.

For a scalar result and elementary operations with bounded local derivative costs, reverse mode visits each operation once on the way forward and once on the way back. The work of building the full gradient is then a constant multiple of the forward work, plus the cost of storing the input gradients. This course keeps the required intermediate values until the backward sweep reads them.

## 5. Side by side {#comparison}

| Aspect | Numerical | Symbolic | Automatic (reverse) |
| --- | --- | --- | --- |
| Produces | An approximate number | A formula | A number |
| Error | Truncation and rounding | None until evaluated | Rounding only |
| Needs | Any function you can call | A formula | Known primitives |
| Gradient of $n$ inputs | $2n$ evaluations | Depends on swell | Constant multiple of forward work for bounded-cost scalar primitives, plus writing the gradient |
| Loops and branches | Yes | Awkward | Yes (the path taken) |
| Extra memory | A few values per sampled direction, plus the gradient | The formula | Values needed by backward rules in this implementation |
| Used for | Checking, black boxes | Algebra systems, insight | Training networks |

*Alternatives not used in Deriva:* a symbolic engine would need a formula language, simplification rules and a compiler. Numerical gradients would work for tiny networks, and we use them as the referee.

## 6. Gradient checking {#gradient-checking}

Two independent methods rarely make the same mistake. **Gradient checking** computes a gradient by AD and by finite differences and requires them to agree within a tolerance. Because values vary in size, compare **relative** error:

$$
\text{error} = \frac{|g_\text{auto} - g_\text{num}|}{\max(|g_\text{auto}|, |g_\text{num}|, 1)}
$$

Every symbol: $g_\text{auto}$ is the AD result, $g_\text{num}$ the finite difference, $|\cdot|$ the absolute value, and $\max$ the largest of its arguments. (In Rust, `f64::max` ignores NaN. The check is still safe: a NaN gradient makes the error NaN, and `NaN < tolerance` is false, so it fails.) The $1$ stops tiny gradients from inflating the ratio, at a price: errors in gradients much smaller than the tolerance are invisible.

Limits to remember:

- It checks **one point** at a time. A bug in a branch you did not visit stays hidden.
- It is meaningless at corners such as ReLU at $0$, where the derivative does not exist ([Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist)).
- It is only as good as the test expressions. While writing this course, a wrong traversal order passed *every* test because the one test aimed at it used a lucky operand order. [The checkpoint](/course/part-2/practice/checkpoint) lets you find it.

## 7. Where this matters in deep learning

Training uses AD. Tests of new operations use gradient checking. Symbolic ideas reappear in compilers that simplify graphs before running them (Part VII).

## Key ideas {#key-ideas}

- Numerical differentiation runs the function at nearby points and gives an approximate number. Symbolic differentiation rewrites a formula into another formula. Automatic differentiation applies the chain rule to numbers as the operations run.
- Numerical gradients are limited in precision by truncation and rounding error, and cost $2n$ evaluations of $f$ for $n$ inputs with the central difference.
- Symbolic derivatives can suffer expression swell: differentiating a product of $n$ factors gives $n$ terms of $n$ factors each, so the derivative formula can become far larger than the original.
- For a scalar result and operations with bounded local derivative costs, reverse mode visits each operation once forward and once back, so the full gradient costs a constant multiple of the forward work, plus storing the input gradients. It keeps the intermediate values the backward sweep needs.
- Gradient checking compares an AD gradient with a finite difference using the relative error $\frac{|g_\text{auto} - g_\text{num}|}{\max(|g_\text{auto}|, |g_\text{num}|, 1)}$. It checks only the points and expressions tested, and is meaningless at corners.

## Common misconceptions

- **"AD is symbolic differentiation by a program."** No formula for the derivative is ever built.
- **"AD is always cheap."** Reverse mode is cheap in time for one output. It can be expensive in memory.
- **"If the gradient check passes, the code is right."** It is right at those points, for those expressions, within that tolerance.
- **"A smaller $h$ makes the check stricter."** Rounding can make the finite-difference estimate worse as $h$ shrinks. In the first [Gradient Checking Experiment](/course/part-2/practice/experiments), $10^{-6}$ gave the closest central-difference agreement among the steps tested. That step depends on the expression and input values.

## Knowledge check

**Conceptual**

1. Why does AD not suffer from expression swell?
2. Give a situation where numerical differentiation is the only option.

::: details Answers
1. It stores each intermediate number once and reuses it, instead of writing out the expression at each use.
2. A function whose internals you cannot see or instrument, such as a compiled library or a physical measurement.
:::

**Mathematical**

3. How many factors appear in the un-simplified derivative of a product of 5 functions?
4. With 1000 inputs, how many evaluations does a central-difference gradient take?

::: details Answers
3. 5 terms of 5 factors: 25.
4. 2000.
:::

**Programming**

5. Write pseudocode for a gradient check of one input.

::: details Answer
```text
run f and its backward pass; auto = gradient of the input
num = central_difference(f with only that input moving, x, 1e-5)
scale = max(|auto|, |num|, 1)
pass only if |auto - num| / scale < 1e-8
```
:::

**Investigation**

6. Differentiate $x(1-x)$, then substitute the result into itself once and differentiate again, without simplifying. How fast does the expression grow?

## Completion criteria

- [ ] I can state the input and output of each method.
- [ ] I can explain expression swell with an example.
- [ ] I can explain the cost row of the table.
- [ ] I can name three things gradient checking cannot catch.

## Next

Continue to [Computational Graphs](/course/part-2/theory/03-computational-graphs).

New terms from this lesson: [Numerical differentiation](/glossary/n-r#numerical-differentiation), [Symbolic differentiation](/glossary/s-z#symbolic-differentiation), [Expression swell](/glossary/d-f#expression-swell), [Gradient checking](/glossary/g-m#gradient-checking).

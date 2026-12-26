---
track: theory
lesson: Part I · Theory lesson 7
status: available
prerequisites:
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
  - text: Numbers Inside a Computer
    link: /course/theory/06-numbers-inside-a-computer
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
---

# Floating-Point Precision

<LessonMeta />

[Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) showed how an `f64` is stored: about 16 significant digits, with gaps between neighbouring values. This lesson follows the consequences. It explains how precision is lost, why there is a *best* step size for a numerical derivative, and why two computers can print different last digits.

## Learning objectives

By the end of this lesson you should be able to:

- Explain catastrophic cancellation with an example.
- Separate truncation error from rounding error, and say which way each moves as $h$ shrinks.
- Derive, roughly, why the best step is about $10^{-8}$ for the forward difference and $10^{-5}$ for the central difference.
- Explain why two computers can print slightly different digits for the same calculation.
- Say where precision matters in deep learning.

## 1. Catastrophic cancellation

Subtracting two nearly equal numbers loses precision. Suppose two values are each correct to 16 significant digits:

```text
  0.8414709853481989   sin(1.000000001)
- 0.8414709848078965   sin(1)
= 0.0000000005403024
```

They agree in their first eight significant digits. The subtraction gives a result around $5.4\times10^{-10}$. Input rounding errors around $10^{-16}$ can now matter after only about seven digits of the difference. The problem is that the inputs’ tiny errors are large relative to the small result. This is called **catastrophic cancellation**.

The forward difference does exactly this subtraction, and then divides by a tiny $h$, which magnifies the damage.

## 2. Why the best step is where it is

Now we can estimate the two errors from [Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

**Truncation error** (from using a finite $h$). For the forward difference it is roughly proportional to $h$. For the central difference it is roughly proportional to $h^2$.

**Rounding error** (from finite precision). For a rough estimate near a point where $f(x)$ is nonzero, assume that the absolute error of each function evaluation is at most on the scale of $\varepsilon |f(x)|$. Here $\varepsilon$ is [machine epsilon](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon). Subtracting the evaluated values and dividing by $h$ gives an error scale of

$$
\frac{\varepsilon\,|f(x)|}{h}
$$

This *grows* as $h$ shrinks.

The total error is smallest when the two are about equal. Ignoring constants (assume $f$ and its derivatives are around size 1):

| Method | Balance | Best $h$ | Best error |
| --- | --- | --- | --- |
| Forward | $h \approx \varepsilon / h$ | $h \approx \sqrt{\varepsilon} \approx 1.5 \times 10^{-8}$ | about $10^{-8}$ |
| Central | $h^2 \approx \varepsilon / h$ | $h \approx \sqrt[3]{\varepsilon} \approx 6 \times 10^{-6}$ | about $10^{-11}$ |

These rough predictions match what the Rust example measures: the forward error is smallest near $10^{-8}$, at about $1.4 \times 10^{-8}$, and the central error is smallest near $10^{-5}$, at about $1.1 \times 10^{-11}$. See the [step-size research note](/research-notes/0001-step-size).

The best forward step often grows with $|x|$, but the rate depends on the function. For $f(x)=x^2$, the function-value rounding scale grows like $\varepsilon x^2$ and the leading truncation error is $h$, giving a step proportional to $|x|$. For bounded $f$ such as sine, rounding the perturbed input $x+h$ can dominate instead. Its error scale grows with $|x|$, giving a square-root heuristic when the local derivative coefficients are comparable. The [sine experiment](/course/practice/numerical-accuracy-experiments#experiment-2) illustrates that case. Use $h = \sqrt{\varepsilon}\,\max(1, |x|)$ as a conservative starting guide, then check nearby steps.

## 3. Why different machines print different last digits

IEEE 754 requires correct rounding for addition, subtraction, multiplication, division and square root. With the same operands, destination format and rounding direction, these operations agree when the result is a number. NaN payload bits can differ. The standard recommends also providing correctly rounded functions such as sine, exponential and logarithm. Rust’s `f64::sin`, `exp` and `ln` have unspecified precision, so results can vary.

Normally a last-bit difference is invisible. But catastrophic cancellation magnifies it. While building this course, the same central difference for $\sin$ at $x = 1$, $h = 10^{-3}$ printed `0.540302215817745` in Rust on macOS and `0.540302215817690` in a browser. That is a difference in the 13th significant digit.

The practical rule: **compare numerical results across platforms with tolerances, never digit-for-digit.**

## 4. Where this matters in deep learning

- **Precision formats are a design choice.** Training often uses `f32`, `f16` or `bf16`, trading precision for speed and memory. "Mixed precision" is a later research topic in Deriva.
- **Non-finite values can disrupt training.** The log of zero produces negative infinity, and a large positive exponential can overflow to positive infinity. A later operation such as subtracting two infinities of the same sign produces NaN. NaN can then travel through the loss and into parameter gradients.
- **Gradient checking uses tolerances.** When finite differences are used to test automatic differentiation in Part II, the comparison must allow for the errors described in this lesson.

## Key ideas {#key-ideas}

- Subtracting two nearly equal numbers makes their tiny earlier rounding errors large relative to the small result. This is catastrophic cancellation, and the forward difference does exactly this subtraction before dividing by a tiny $h$.
- Truncation error is roughly proportional to $h$ for the forward difference and to $h^2$ for the central difference. Rounding error, estimated roughly, has a scale of $\frac{\varepsilon\,|f(x)|}{h}$ and grows as $h$ shrinks.
- Balancing the two gives a best step of $h \approx \sqrt{\varepsilon} \approx 1.5 \times 10^{-8}$ for the forward difference and $h \approx \sqrt[3]{\varepsilon} \approx 6 \times 10^{-6}$ for the central difference, when $f$ and its derivatives are around size 1.
- The best forward step often grows with $|x|$, at a rate that depends on the function. $h = \sqrt{\varepsilon}\,\max(1, |x|)$ is a conservative starting guide.
- Functions such as `f64::sin` have unspecified precision, and cancellation magnifies last-bit differences. Compare numerical results across platforms with tolerances, never digit-for-digit.

## 5. Common misconceptions

- **"A smaller step always means a better derivative."** True on paper; false once rounding error dominates.
- **"Subtraction is the inexact operation."** The subtraction is often exact. The damage comes from the inputs' earlier rounding errors becoming large relative to the small result.
- **"If two programs print different digits, one of them is wrong."** Both can be within their documented accuracy.

## Knowledge check

**Conceptual**

1. Explain in one sentence why the forward-difference error grows when $h$ becomes very small.
2. Which operations does IEEE 754 require to be correctly rounded, and which common ones does it not?

::: details Answers
1. $f(x+h)$ and $f(x)$ become so close that subtracting them cancels most of their digits, and dividing by the tiny $h$ magnifies the remaining rounding error.
2. Correct rounding is mandatory for basic operations such as `+`, `-`, `×`, `÷` and square root. IEEE 754 lists sine, exponential and logarithm as recommended additional operations.
:::

**Mathematical**

3. Using the balance argument from §2, roughly what is the best forward-difference step for `f32`, whose $\varepsilon \approx 1.2 \times 10^{-7}$?

::: details Answers
3. $\sqrt{1.2 \times 10^{-7}} \approx 3.5 \times 10^{-4}$. With `f32`, finite differences need much larger steps and give much less accurate results.
:::

**Investigation**

4. In the [Derivative Explorer](/visual-lab/derivative-explorer), choose $\sin(x)$ and find the $h$ with the smallest central-difference error. Does it match the $\sqrt[3]{\varepsilon}$ estimate?

## Completion criteria

You have finished this lesson when you can:

- [ ] Explain catastrophic cancellation with a numerical example.
- [ ] Explain why truncation error falls and rounding error rises as $h$ shrinks.
- [ ] Derive the rough best steps for the forward and central differences.
- [ ] Explain why the best forward step can grow at different rates with $|x|$.
- [ ] Explain why results can differ in the last digits between platforms, and what that means for tests.

## Next

Continue to [Rust Building Blocks](/course/theory/08-rust-building-blocks), which introduces the Rust language features used in the implementation.

New terms from this lesson: [catastrophic cancellation](/glossary/a-c#catastrophic-cancellation), [rounding error](/glossary/n-r#rounding-error), [truncation error](/glossary/s-z#truncation-error), [correctly rounded](/glossary/a-c#correctly-rounded).

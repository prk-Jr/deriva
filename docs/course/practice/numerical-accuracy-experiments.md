---
title: Numerical Accuracy Experiments
---

# Numerical Accuracy Experiments

Each experiment asks a question, has you predict the answer, run it with the code you built in the Part I implementation lessons, and record what you saw in your [research journal](/research-notes/).

**Before you start:** experiments 1–6 need [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives), experiments 7–9 need [Numerical Gradients](/course/implementation/02-numerical-gradients), and experiments 10–13 need [Gradient Descent](/course/implementation/03-gradient-descent). Experiments 1–6 edit `examples/01-foundations/numerical_derivative.rs`, except experiment 5, which edits the library. Run each of those from the repository root:

```bash
cargo run --example numerical_derivative
```

The example's first two printed lines are fixed text: they always read `Estimating d/dx sin(x) at x = …` and `Exact value cos(…) = …`, whatever function you choose. The number on the second line is `derivative(x)`, the exact derivative you supplied, and both error columns are measured against it. So after experiments 1, 3, 4 and 6 change the function, that line still says `cos` but shows your new derivative's value. Edit those two `println!` lines if you want the labels to match.

Each experiment has **reference results** in a collapsed block. They were measured on macOS (Apple Silicon) with Rust 1.99.1 using the lesson's code. Open them only after recording your own. Your last digits may differ ([Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits)).

## Experiment 1 — Does the best step depend on the function?

**Question.** For $x = 1$, is the best step the same for $\sin$ and $e^x$?

**Predict.** The theory ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)) ignores the function's details. What does that suggest?

**Change** the first two lines of `main`:

```rust
let function = f64::exp;
let derivative = f64::exp;
```

::: details Reference results
| Function at $x = 1$ | Best forward $h$ | Its error | Best central $h$ | Its error |
| --- | --- | --- | --- | --- |
| $\sin$ | `1e-8` | `1.41e-8` | `1e-5` | `1.11e-11` |
| $e^x$ | `1e-8` | `6.60e-9` | `1e-5` and `1e-7` | `5.86e-11` |

For $e^x$ the central error at `1e-7` is also `5.86e-11`, a tie with `1e-5` (with `1.63e-10` at `1e-6` between them), so it has no single best central step. Apart from that tie, the best steps were the same: `1e-8` forward and `1e-5` central for both. The error sizes differed, because they depend on the size of $f$ and its higher derivatives.
:::

## Experiment 2 — Does the best step depend on $x$? {#experiment-2}

**Question.** How does the best step change as $x$ grows?

**Predict.** Spacing between `f64` values grows with $|x|$ ([Numbers §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon)). What should happen to the best $h$?

**Change** `let x = 1.0;` to `100.0`, then to `10000.0`, keeping $\sin$.

::: details Reference results
| $x$ | Best forward $h$ | Its error | Best central $h$ | Its error |
| --- | --- | --- | --- | --- |
| $1$ | `1e-8` | `1.41e-8` | `1e-5` | `1.11e-11` |
| $100$ | `1e-7` | `2.60e-8` | `1e-5` | `2.59e-10` |
| $10000$ | `1e-6` | `1.70e-7` | `1e-4` | `8.32e-9` |

The best forward step grew by about $10\times$ for every $100\times$ increase in $x$, so it grows like $\sqrt{|x|}$, and the smallest achievable error grew too.

Why $\sqrt{|x|}$? Rounding `x + h` can change the step actually taken by about $\varepsilon |x|$, which adds an error of roughly $|f'(x)|\,\varepsilon |x| / h$. Balancing that against truncation error (proportional to $h$) gives $h \approx \sqrt{\varepsilon |x|}$: about $1.5 \times 10^{-7}$ at $x = 100$ and $1.5 \times 10^{-6}$ at $x = 10000$, the same order of magnitude as the measured best steps. The same argument for the central difference gives $h \approx \sqrt[3]{\varepsilon |x|}$: about $2.8 \times 10^{-5}$ and $1.3 \times 10^{-4}$, again the right order of magnitude. These are estimates, not exact optima or bounds. The common rule of thumb $h = \sqrt{\varepsilon}\max(1, |x|)$ is another such estimate; it grows faster with $|x|$.
:::

## Experiment 3 — What is left when truncation error is zero?

**Question.** The central difference of $x^2$ is exact in algebra. What does the computer report?

**Change:**

```rust
let function = |x: f64| x * x;
let derivative = |x: f64| 2.0 * x;
```

The second printed line becomes `Exact value cos(1) = 2.000000000000000`: the label is unchanged, the value is the derivative $2x$ at $x = 1$.

::: details Reference results
| $h$ | `1e-1` | `1e-2` | `1e-4` | `1e-6` | `1e-8` | `1e-10` | `1e-12` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Central error | `4.44e-16` | `1.78e-15` | `7.75e-13` | `2.00e-12` | `6.60e-9` | `1.65e-7` | `6.68e-5` |

With no truncation error, what remains is pure rounding error, and it grows steadily as $h$ shrinks. Large steps are best here.
:::

## Experiment 4 — A corner

**Question.** What do the methods report where no derivative exists?

**Change:** `let function = f64::abs;`, `let derivative = f64::signum;` and `let x = 0.0;`.

Note that `f64::signum(0.0)` returns `1.0`, so the "exact" line (still labelled `cos(0)`) prints `1.000000000000000`, and the error columns are measured against that. It is not a true derivative: $|x|$ has none at $0$.

::: details Reference results
For every $h$: forward `1`, central `0`. Neither is "the" derivative. Forward reports the slope to the right, and central averages the right slope ($+1$) with the left slope ($-1$). See [Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist).
:::

## Experiment 5 — Does dividing by the realised step help?

**Question.** `x + h` is rounded, so the step actually taken, `(x + h) - x`, differs slightly from `h`. Is the forward difference more accurate if it divides by the realised step?

**Change** the last line of `forward_difference` in `crates/deriva-core/src/differentiation.rs`:

```rust
// before
finite_result((f_right - f_here) / h)
// after (experiment only)
finite_result((f_right - f_here) / (right - x))
```

Run the example, compare the forward column with the original (for the `1e-14` row, temporarily extend the example's `for exponent in 1..=12` loop to `1..=14`), then **revert the change**. Run the example again and check that the forward error at `1e-8` is back to `1.41e-8`. `cargo test` passes either way, because no test pins this denominator.

::: details Reference results
Forward error for $\sin$ at $x = 1$:

| $h$ | Divide by `h` | Divide by `(x + h) - x` |
| --- | --- | --- |
| `1e-8` | `1.41e-8` | `1.08e-8` |
| `1e-10` | `5.85e-8` | `1.03e-7` |
| `1e-12` | `4.32e-5` | `4.79e-6` |
| `1e-14` | `3.71e-3` | `4.14e-3` |

Mixed results: better at some steps, worse at others. Correcting the denominator removes one source of error, but the cancellation in the numerator remains and dominates. It is not a substitute for choosing a sensible $h$. This supports the course's choice to keep the plain formula ([decision 0002](/architecture/decisions#_0002-numerical-differentiation-api)).
:::

## Experiment 6 — Check a prediction

**Question.** For $f(x) = x^3$ at $x = 2$ with $h = 0.1$, the theory predicts forward error $3xh + h^2 = 0.61$ and central error $h^2 = 0.01$. Does the code agree?

**Change** the function (`|x: f64| x * x * x`), derivative (`|x: f64| 3.0 * x * x`) and `x` (`2.0`), or write a small program of your own. The example prints `Exact value cos(2) = 12.000000000000000`: the label is unchanged, the value is $3x^2$ at $x = 2$. Read the `1e-1` row.

::: details Reference results
In the `1e-1` row the example prints forward error `6.10e-1` and central error `1.00e-2` (forward `12.610000000000010`, central `12.010000000000009`), matching the algebra to the digits shown.
:::

For experiments 7–13, write a short program in the matching example file (`numerical_gradient.rs` or `gradient_descent.rs`), and restore the lesson's version afterwards.

## Experiment 7 — Does the chain rule agree with the computer?

**Question.** The chain rule says the derivative of $e^{-x^2}$ is $-2x\,e^{-x^2}$, and that of $\sin(x^2)$ is $2x\cos(x^2)$. Does `central_difference` with $h = 10^{-5}$ agree at $x = 1$?

**Predict** how many digits will match, using the central errors you saw in experiment 1.

**Run** `central_difference(|x| (-x * x).exp(), 1.0, 1e-5)` and the same for $\sin(x^2)$, and print the exact formulas beside them.

::: details Reference results
| Function | Central difference | Chain rule |
| --- | --- | --- |
| $e^{-x^2}$ | `-0.7357588823198035` | `-0.7357588823428847` |
| $\sin(x^2)$ | `1.0806046114975043` | `1.0806046117362795` |

Agreement to about 9–10 digits. The differences, about `2.3e-11` and `2.4e-10`, are of the order of magnitude expected of a central difference at this step.
:::

## Experiment 8 — Count the evaluations {#experiment-8}

**Question.** How does the number of calls to `f` grow with the number of inputs?

**Run.** Capture a `Cell`, and count the calls made by each scheme for 1, 2, 10 and 100 inputs. Paste this at the top of `main` in `numerical_gradient.rs` and change the `10`s:

```rust
use std::cell::Cell;

let calls = Cell::new(0);
let counted = |p: &[f64]| {
    calls.set(calls.get() + 1);
    p.iter().sum::<f64>()
};
forward_gradient(counted, &[1.0; 10], 1e-5)?;
println!("forward: {}", calls.get());
calls.set(0);
central_gradient(counted, &[1.0; 10], 1e-5)?;
println!("central: {}", calls.get());
```

The `?` compiles there because that `main` returns `Result<(), GradientError>`. In a `main` that returns nothing, write `.unwrap()` instead of `?`. The closure is called `counted`, not `f`, so that it does not hide the example's own `f`, which the rest of `main` still uses.

::: details Reference results
| Inputs | Forward calls | Central calls |
| --- | --- | --- |
| 1 | 2 | 2 |
| 2 | 4 | 4 |
| 10 | 20 | 20 |
| 100 | 200 | 200 |

Both schemes need $2n$. For forward, half of those calls evaluate $f$ at the same unchanged point. A model with a million parameters would need two million evaluations per gradient, which is why training uses automatic differentiation instead.
:::

## Experiment 9 — One step for inputs of different sizes {#experiment-9}

**Question.** `central_gradient` uses one $h$ for every input. What happens when the inputs differ greatly in size?

**Predict** which component of the gradient of $\sin x + \sin y$ suffers at $(1, 10^8)$, and which of the three steps is best for it.

**Run** with $h = 10^{-4}$, $10^{-5}$ and $10^{-6}$ at $(1, 1)$, $(1, 10^4)$ and $(1, 10^8)$.

::: details Reference results
Absolute error of each component:

| Point | $h$ | Error in $x$ | Error in $y$ |
| --- | --- | --- | --- |
| $(1, 1)$ | `1e-4` | `9.00e-10` | `9.00e-10` |
| | `1e-5` | `5.59e-12` | `5.59e-12` |
| | `1e-6` | `8.33e-11` | `8.33e-11` |
| $(1, 10^4)$ | `1e-4` | `9.00e-10` | `8.32e-9` |
| | `1e-5` | `5.59e-12` | `2.41e-8` |
| | `1e-6` | `2.77e-11` | `3.22e-7` |
| $(1, 10^8)$ | `1e-4` | `9.00e-10` | `6.15e-6` |
| | `1e-5` | `5.59e-12` | `4.80e-5` |
| | `1e-6` | `2.77e-11` | `5.89e-4` |

Of these steps, `1e-5` is best for $x$ throughout, while $y$ prefers the largest step once it is big. No single $h$ serves both. A per-coordinate step scaled by the input's size is the usual remedy, and even that is an order-of-magnitude guide.
:::

## Experiment 10 — The condition number {#experiment-10}

**Question.** How does the number of steps grow as a bowl $x^2 + a y^2$ becomes more elongated?

**Predict** the step counts' ratio between $a = 10$, $100$ and $1000$, using [Gradients §7](/course/theory/05-gradients#two-curvatures).

**Run** from $(10, 1)$ with tolerance `1e-6`, `max_steps` 100000, the exact gradient $(2x, 2ay)$, and $\eta = 1/(1 + a)$, which makes the two factors equal in size.

::: details Reference results
| $a$ (the condition number) | $\eta$ | Steps |
| --- | --- | --- |
| 1 | 0.500000 | 1 |
| 10 | 0.090909 | 86 |
| 100 | 0.009901 | 956 |
| 1000 | 0.000999 | 10709 |

Roughly proportional: ten times the condition number costs about eleven times the steps. The shared factor is $\frac{a-1}{a+1}$, which approaches $1$ as $a$ grows.
:::

## Experiment 11 — Where does a biased gradient stop? {#experiment-11}

**Question.** The forward difference of $x^2$ is exactly $2x + h$. If you descend using it, where do you end up?

**Predict** by asking where $2x + h = 0$, and, for $10y^2$, where $20y + 10h = 0$.

**Run** on $x^2 + 10y^2$ from $(10, 1)$ with $\eta = 0.05$, tolerance `1e-6`, and both schemes.

::: details Reference results
| $h$ | Forward stops at | Central stops at |
| --- | --- | --- |
| `1e-1` | (−0.0499995, −0.0500000) | (0.0000005, 0.0000000) |
| `1e-2` | (−0.0049995, −0.0050000) | (0.0000005, 0.0000000) |
| `1e-3` | (−0.0004995, −0.0005000) | (0.0000005, 0.0000000) |

Every run reports `Converged`, after 160 steps. The forward runs converge to the wrong place, $-h/2$ in each coordinate. The optimizer finds where *its gradient* is zero, not where the true one is. (A `-0.0000000` from rounding is shown as `0.0000000`.)
:::

## Experiment 12 — Two valleys {#experiment-12}

**Question.** $f(x) = x^4 - 2x^2 + 0.3x$ has two minima. Which does descent find?

**Predict** the answer for starts $-2$, $-0.1$, $0$, $0.1$ and $2$.

**Run** with the exact gradient $4x^3 - 4x + 0.3$, $\eta = 0.05$, tolerance `1e-6`.

::: details Reference results
| Start | Steps | Stops at | $f$ there |
| --- | --- | --- | --- |
| $-2$ | 27 | $-1.0356$ | $-1.3054$ |
| $-0.1$ | 37 | $-1.0356$ | $-1.3054$ |
| $0$ | 41 | $-1.0356$ | $-1.3054$ |
| $0.1$ | 55 | $0.9601$ | $-0.7059$ |
| $2$ | 35 | $0.9601$ | $-0.7059$ |

All converged, and two of them to the worse minimum. The boundary between the valleys is the local maximum between them, just below $x = 0.1$.
:::

## Experiment 13 — How small can the tolerance be?

**Question.** On $x^2 + 10y^2$ with $\eta = 0.09$ and the exact gradient, what does a stricter tolerance cost?

**Run** from $(10, 1)$ with `max_steps` 20000 and tolerances `1e-6`, `1e-9`, `1e-12`, `1e-15` and `0.0`.

::: details Reference results
| Tolerance | Steps | Final $f$ |
| --- | --- | --- |
| `1e-6` | 85 | `2.23e-13` |
| `1e-9` | 120 | `2.07e-19` |
| `1e-12` | 155 | `1.92e-25` |
| `1e-15` | 190 | `1.78e-31` |
| `0` | 1893 | `0` |

Each factor of 1000 costs the same 35 steps, the signature of multiplying the error by a constant factor ($0.82$ here). Tolerance zero is reached only because this minimum is at the origin, where the squares in `norm` eventually underflow to zero. For a minimum elsewhere, rounding usually prevents an exactly zero gradient, so use a positive tolerance.
:::

## Recording your results

For each experiment, add an entry to your research journal: the question, your prediction, what you observed, and what you conclude. The [step-size entry](/research-notes/0001-step-size) is a worked example of the format.

## Completion criteria

- [ ] You ran at least four experiments and wrote a prediction before each.
- [ ] You can explain why the best forward step can grow with $|x|$ at different rates for different functions.
- [ ] You can explain why experiment 5 did not fix rounding error.
- [ ] You can explain why descending with a forward difference stops in the wrong place (experiment 11).
- [ ] You can explain what the condition number does to the step count (experiment 10).
- [ ] You reverted the library change from experiment 5, and the example again prints a forward error of `1.41e-8` at `1e-8`.

## Next

Continue to the [Part I Checkpoint](/course/practice/part-1-checkpoint).

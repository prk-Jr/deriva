# 0001 — Does a smaller step always give a better derivative estimate?

- **Date:** 2026-11-28
- **Release:** 0.1
- **Status:** Performed by the course author with the reference code from [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives). The data below was produced by the command shown, not estimated. Once you have built the example, rerun it and compare.

## Question

Does reducing the finite-difference step $h$ always improve the accuracy of a numerical derivative?

## Hypothesis

The theory ([Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer)) predicts:

1. While truncation error dominates, the forward-difference error falls in proportion to $h$ and the central-difference error in proportion to $h^2$.
2. Below some step size, rounding error dominates and the error *grows* as $h$ shrinks.
3. The central difference reaches a smaller minimum error, at a larger $h$, than the forward difference.

## Method

Estimate $\frac{d}{dx}\sin x$ at $x = 1$ with both methods for $h = 10^{-1}, 10^{-2}, \dots, 10^{-12}$, and compare each estimate with $\cos 1$.

```bash
cargo run --example numerical_derivative   # after building the example in step 6 of the lesson
```

**Environment:** macOS on Apple Silicon (arm64), Rust 1.99.1, debug build. Rust specifies no fixed precision for `f64::sin`, so its result can vary across platforms and Rust versions.

## Observations

Absolute errors, copied from the program output:

| $h$ | Forward error | Central error |
| --- | --- | --- |
| 1e-1 | 4.29e-2 | 9.00e-4 |
| 1e-2 | 4.22e-3 | 9.00e-6 |
| 1e-3 | 4.21e-4 | 9.01e-8 |
| 1e-4 | 4.21e-5 | 9.00e-10 |
| 1e-5 | 4.21e-6 | **1.11e-11** |
| 1e-6 | 4.21e-7 | 2.77e-11 |
| 1e-7 | 4.18e-8 | 1.94e-10 |
| 1e-8 | **1.41e-8** | 2.97e-9 |
| 1e-9 | 5.25e-8 | 2.97e-9 |
| 1e-10 | 5.85e-8 | 5.85e-8 |
| 1e-11 | 1.17e-6 | 1.17e-6 |
| 1e-12 | 4.32e-5 | 1.23e-5 |

1. From `1e-1` to `1e-7`, each tenfold reduction of $h$ reduced the forward error by a factor close to 10 (4.29e-2 → 4.22e-3 → 4.21e-4 …).
2. From `1e-1` to `1e-4`, each tenfold reduction reduced the central error by a factor close to 100 (9.00e-4 → 9.00e-6 → 9.01e-8 → 9.00e-10).
3. The forward error was smallest at $h = 10^{-8}$ (1.41e-8). The central error was smallest at $h = 10^{-5}$ (1.11e-11), about 1,270 times smaller.
4. All smaller sampled steps gave errors above each method’s minimum. The central error was the same at two successive steps at the displayed precision. At $h = 10^{-12}$ the forward error (4.32e-5) was about 3,000 times worse than its best value.
5. At $h = 10^{-10}$ and $10^{-11}$ the two methods printed *identical* estimates. At those steps rounding noise dominates both, and the method's mathematical advantage no longer shows.

A related check is covered by the integration tests: halving $h$ from `1e-2` to `5e-3` divides the forward error by a factor in `[1.8, 2.2]` and the central error by a factor in `[3.8, 4.2]` (`forward_difference_is_first_order_accurate`, `central_difference_is_second_order_accurate`).

### Unexpected observation: browser and Rust disagree in the last digits

While building the Visual Laboratory, the same central-difference formula at $x = 1$, $h = 10^{-3}$ gave:

- Rust (`f64::sin`): `0.540302215817745`
- Node.js / V8 (`Math.sin`): `0.540302215817690`

The formulas are identical and both languages use IEEE-754 doubles. The observed difference is consistent with differences in the sine implementations. Rust gives `f64::sin` unspecified precision, and ECMAScript allows implementations to approximate `Math.sin`. This run did not isolate the intermediate sine evaluations. Subtracting two nearly equal sine values and dividing by $2h = 0.002$ magnified a last-bit difference into the 13th significant digit. The Visual Laboratory test compares to a tolerance (`1e-11`) for this reason.

## Conclusion

No. Shrinking $h$ improves accuracy only until rounding error overtakes truncation error. All three parts of the hypothesis held in this experiment. Choosing a step is a trade-off: for $x \approx 1$, about $10^{-8}$ suits the forward difference and about $10^{-5}$ suits the central difference.

A second lesson: numerical results that depend on transcendental functions such as `sin` should be compared across platforms with tolerances, not bit-for-bit.

## Follow-up questions

- How does the best $h$ move for $x = 100$? The spacing of `f64` values grows with $|x|$, so the best step should grow too.
- Does dividing by the realised step `(x + h) - x` instead of `h` reduce the rounding error? (Experiment 6 in the implementation lesson.)
- Does a release build (`--release`) change any digit? Compare the results on the same toolchain and platform. Even a fixed expression order does not give a bitwise guarantee for `f64::sin`.

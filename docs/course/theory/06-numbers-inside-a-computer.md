---
track: theory
lesson: Part I · Theory lesson 6
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
---

# Numbers Inside a Computer

<LessonMeta />

The derivatives lesson ended with a surprise: on a computer, making $h$ smaller eventually makes a derivative estimate *worse*. To understand why, we first need to know how a computer actually stores a number. This lesson covers that representation. The next one, [Floating-Point Precision](/course/theory/07-floating-point-precision), uses it to explain the surprise. Most validation rules in the implementation lesson come from this lesson.

## Learning objectives

By the end of this lesson you should be able to:

- Explain what a floating-point number is and why it is called that.
- Describe what Rust's `f64` can and cannot represent.
- Explain why `0.1 + 0.2` is not exactly `0.3`.
- Explain *spacing* and *machine epsilon*, and why the spacing grows with the size of a number.
- Explain `NaN`, infinity and negative zero, and how they behave.

## 1. A computer cannot store every number

The real numbers ([Functions §2](/course/theory/01-functions#_2-reading-the-notation)) are infinite in two directions. They go on forever, and between any two of them there are infinitely many more. A fixed-size numeric format has room for only a finite set of values. Rounding to the nearest representable value is the usual default for floating-point calculations.

Rust’s `f64` and JavaScript’s `number` both use the IEEE 754 binary64 format, also called “double precision.” That common format helps the browser explorer and your Rust program agree. A Python `float` or C `double` often uses binary64 too. Its precision depends on the implementation.

## 2. Scientific notation, in binary

You already know scientific notation: $6.02 \times 10^{23}$. It has three parts:

- a **sign** (+ or −),
- a **significand** with a fixed number of digits ($6.02$),
- an **exponent** that says where the decimal point goes ($23$).

The point "floats" to wherever the exponent puts it, hence **floating point**. A floating-point number is the same idea in base 2:

$$
\text{value} = (-1)^{\text{sign}} \times 1.b_1 b_2 \dots b_{52} \times 2^{\text{exponent}}
$$

An `f64` uses 64 bits:

| Part | Bits | Meaning |
| --- | --- | --- |
| Sign | 1 | 0 for positive, 1 for negative |
| Exponent | 11 | The power of two, roughly from $-1022$ to $+1023$ |
| Fraction | 52 | The binary digits after the leading 1 |

Normal numbers always start with "1.", so that 1 is not stored. With the 52 stored bits, that gives 53 bits of precision, which is about **15–16 significant decimal digits**. That one fact explains most of what follows.

`f32` uses 32 bits: 24 bits of precision, about 7 decimal digits. Deep-learning frameworks often use `f32` or smaller formats for speed. We use `f64` while learning, because larger precision makes the effects in this lesson easier to see and harder to trip over.

## 3. Most decimals are not exact

$0.1$ has no finite binary representation, for the same reason $\frac{1}{3} = 0.333\ldots$ has no finite decimal one. So `0.1` in your code is stored as the nearest `f64`, which is

```text
0.1000000000000000055511151231257827…
```

Basic arithmetic on finite inputs rounds finite results to the nearest `f64`. The errors can accumulate even on short expressions:

```text
0.1 + 0.2 = 0.30000000000000004
```

For computed approximations, a test can compare with a **tolerance**, for example `(a - b).abs() < 1e-9`. Exact equality is appropriate when the expected value and all intermediate results are exactly representable. Some implementation tests deliberately use `h = 0.5` and choose functions and inputs that give exact arithmetic.

## 4. Spacing and machine epsilon

Because there are only 52 fraction bits, there is a gap between each `f64` and the next one. That gap is called the **spacing** (sometimes the *ulp*, "unit in the last place").

The spacing stays constant between consecutive powers of two in the normal range. It doubles at each boundary as the magnitude increases:

| Numbers between | Spacing between neighbouring `f64` values |
| --- | --- |
| 1 and 2 | $2^{-52} \approx 2.22 \times 10^{-16}$ |
| 2 and 4 | $2^{-51} \approx 4.44 \times 10^{-16}$ |
| 1024 and 2048 | $\approx 2.27 \times 10^{-13}$ |
| $2^{26}$ and $2^{27}$ (about $10^8$) | $\approx 1.49 \times 10^{-8}$ |

The spacing just above $1$ has a name: **machine epsilon**, written $\varepsilon$. For `f64`, $\varepsilon = 2^{-52} \approx 2.22 \times 10^{-16}$. In Rust it is `f64::EPSILON`.

With rounding to nearest, a single rounding changes a normal result by at most about $\varepsilon/2$ of its size. The bound covers results in the normal finite range.

### When adding a small number changes nothing

If you add something smaller than half the spacing, the result rounds straight back:

```text
1.0 + 1e-16 == 1.0      // true: 1e-16 is less than half of 2.2e-16
1.0 + 2e-16 == 1.0      // false: rounds up to the next f64
```

That is a problem for a finite difference. If `x + h == x`, then `f(x + h) - f(x)` is exactly $0$, and the "derivative" is $0$ for every function. The implementation therefore rejects such steps with an error called `StepTooSmall`.

### The spacing is lopsided at powers of two

At a power of two the spacing changes, so the gap on one side of the number is twice the gap on the other. Just above $2$ the spacing is $4.44 \times 10^{-16}$; just below $2$ it is $2.22 \times 10^{-16}$.

For negative numbers the picture is mirrored. At $x = -2$, the neighbour toward zero ($x + h$) is $2.22 \times 10^{-16}$ away, and the neighbour away from zero ($x - h$) is $4.44 \times 10^{-16}$ away. So with $h = 1.5 \times 10^{-16}$:

- $x + h$ rounds to the neighbour toward zero, because $h$ is more than half the small gap.
- $x - h$ rounds back to $-2$, because $h$ is less than half the large gap.

A central difference needs *both* points to move. So the implementation checks `x - h` as well as `x + h`, and a unit test uses exactly this case.

## 5. The special values

IEEE 754 reserves some bit patterns for values that are not ordinary numbers.

| Value | Produced by | Behaviour |
| --- | --- | --- |
| `inf`, `-inf` | Overflow (`1e308 * 10`), or division of a nonzero finite number by zero | Positive infinity exceeds every finite number. Negative infinity is below every finite number. |
| `NaN` ("not a number") | Undefined operations: `0.0 / 0.0`, `sqrt(-1.0)`, `inf - inf` | Equality and ordering comparisons are false. Inequality is true, including `NaN != NaN`. |
| `-0.0` | Rounding a tiny negative result, or `-1.0 * 0.0` | `-0.0 == 0.0` is true, but `1.0 / -0.0` is `-inf` |

Three consequences matter for us:

1. **NaN propagates through basic arithmetic.** Rust’s ordinary floating-point operators return NaN for arithmetic with a NaN operand, without panicking. A derivative computed from `sqrt(-0.0001)` comes out as NaN, and the program carries on. The implementation checks each function value it evaluates and returns an error for a non-finite result.
2. **NaN slips through comparisons.** `NaN <= 0.0` is false. Writing `if h <= 0.0 { reject }` would accept `h = NaN`. The implementation calls `is_finite()` first, which is false for NaN and both infinities.
3. **Overflow is silent too.** Adding a huge step to a huge `x` produces `inf`. The implementation rejects such steps with `StepTooLarge`.

The largest finite `f64` is about $1.8 \times 10^{308}$ (`f64::MAX`). The smallest positive normal value is about $2.2 \times 10^{-308}$. Below that, *subnormal* numbers fill the gap down to about $5 \times 10^{-324}$, with reduced precision.

## Key ideas {#key-ideas}

- A fixed-size format holds only a finite set of values. Rounding to the nearest representable value is the usual default.
- An `f64` stores a sign, an 11-bit exponent and a 52-bit fraction, which gives 53 bits of precision: about 15–16 significant decimal digits.
- Most decimals, such as $0.1$, have no exact binary form, so `0.1 + 0.2` is `0.30000000000000004`. Tests of computed approximations compare with a tolerance.
- In the normal range, the spacing between neighbouring `f64` values stays constant between consecutive powers of two and doubles at each boundary as the magnitude increases. Just above $1$ it is machine epsilon, $\varepsilon = 2^{-52} \approx 2.22 \times 10^{-16}$.
- Adding less than half the spacing changes nothing, so a step can leave `x + h == x`. A central difference must check `x - h` as well as `x + h`.
- `inf`, `-inf`, `NaN` and `-0.0` are special values. `NaN` spreads silently through basic arithmetic and makes equality and ordering comparisons false, so the implementation checks `is_finite()`.

## 6. Common misconceptions

- **"Computers do arithmetic exactly; errors are bugs."** Rounding is part of the design. The bugs come from ignoring it.
- **"`f64` has 16 digits after the decimal point."** It has about 16 *significant* digits, wherever the decimal point is. `1e8` has spacing `1.5e-8`, not `1e-16`.
- **"Smaller numbers are more precise."** Relative precision is the same everywhere, apart from subnormals. Absolute spacing shrinks with magnitude.
- **"NaN is a kind of error that stops the program."** It does not stop anything. It spreads silently.

## Knowledge check

**Conceptual**

1. Why is the format called "floating" point?
2. Why does `if h <= 0.0 { return Err(...) }` fail to reject `h = NaN`?

::: details Answers
1. The exponent moves (floats) the binary point to wherever it is needed, so the same number of significant bits can represent both very large and very small values.
2. NaN is unordered, so `NaN <= 0.0` is false and the rejection branch never runs.
:::

**Mathematical**

3. The spacing of `f64` near 1 is about $2.2 \times 10^{-16}$. Roughly what is it near $1000$? Near $10^{8}$?

::: details Answers
3. Spacing scales with magnitude: near 1000 it is about $1000 \times 2.2 \times 10^{-16} \approx 2 \times 10^{-13}$ (exactly $1.14 \times 10^{-13}$ below 1024). Near $10^8$ it is about $1.5 \times 10^{-8}$.
:::

**Programming**

4. Predict the output of each line, then check them in a Rust program (the first two lines also work in a browser console):

```text
0.1 + 0.2 == 0.3
1.0 + 1e-17 == 1.0
(0.0_f64 / 0.0).is_nan()
f64::NAN == f64::NAN
-0.0_f64 == 0.0
```

::: details Answers
`false`, `true`, `true`, `false`, `true`. The Rust compiler even warns about the fourth line ("incorrect NaN comparison") and suggests `is_nan()` instead.
:::

## Completion criteria

You have finished this lesson when you can:

- [ ] Explain what sign, exponent and fraction mean in an `f64`.
- [ ] Explain why `0.1 + 0.2 != 0.3` and what to do about it in tests.
- [ ] Define machine epsilon and explain why spacing grows with magnitude.
- [ ] Explain why a central difference must check both `x + h` and `x - h`.
- [ ] Explain how NaN behaves in comparisons, and why that matters for validation.

## Next

Continue to [Floating-Point Precision](/course/theory/07-floating-point-precision), which uses these facts to explain why tiny steps make derivative estimates worse.

New terms from this lesson: [floating-point number](/glossary/d-f#floating-point-number), [IEEE 754](/glossary/g-m#ieee-754), [significand](/glossary/s-z#significand), [spacing](/glossary/s-z#spacing), [machine epsilon](/glossary/g-m#machine-epsilon), [NaN](/glossary/n-r#nan), [overflow](/glossary/n-r#overflow).

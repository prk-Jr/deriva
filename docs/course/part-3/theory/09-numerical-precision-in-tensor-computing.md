---
track: theory
lesson: Part III · Theory lesson 9
status: available
prerequisites:
  - text: Floating-Point Precision
    link: /course/theory/07-floating-point-precision
  - text: Reductions
    link: /course/part-3/theory/07-reductions
companions:
  - text: Tensor Operations
    link: /course/part-3/implementation/03-tensor-operations
---

# Numerical Precision in Tensor Computing

<LessonMeta />

One rounding error of $10^{-16}$ is harmless. A tensor operation can make ten million of them. This lesson explains how they add up and how to keep them small.

## Learning objectives

By the end of this lesson you should be able to:

- Explain why a long sum loses accuracy, and why its order matters.
- Describe naive, pairwise and Kahan summation and compare their error bounds and costs.
- Explain why `f32` needs more care than `f64`.
- Recognise overflow in softmax and fix it.
- Explain why a tolerance is needed to compare tensors.

## 1. Every addition rounds

A floating-point addition returns the exact result rounded to a nearby representable number ([Numbers §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon)). With rounding to nearest, the relative error $\delta$ of one operation is at most $u = \varepsilon/2 \approx 1.1 \times 10^{-16}$ (barring overflow and underflow):

$$
\operatorname{fl}(a + b) = (a + b)(1 + \delta), \qquad |\delta| \le u
$$

$\operatorname{fl}$ means "as computed in floating point", and $u$ is called the **unit roundoff**.

**Non-associativity.** Different groupings round different intermediate values:

$$
(0.1 + 0.2) + 0.3 \to 0.6000000000000001 \qquad 0.1 + (0.2 + 0.3) \to 0.6
$$

**Absorption.** Near $10^{16}$ neighbouring `f64` values are 2 apart, so $10^{16} + 1$ is a tie and rounds back to $10^{16}$. The 1 vanishes completely.

## 2. Naive summation {#naive}

Adding from left to right makes $n - 1$ additions, and the first elements pass through almost all of them. The error is bounded by about

$$
(n - 1)\,u \sum_i |x_i|
$$

This is a worst-case estimate. Roundoff errors can partly cancel, but there is no general rule for their signs. Adding `0.1` repeatedly shows how errors can build up in the same direction for many steps.

## 3. Pairwise summation {#pairwise}

Split the list in half, sum each half the same way, and add the two results. Each element now passes through only about $\log_2 n$ additions instead of up to $n - 1$:

$$
\text{error} \lesssim u \,\log_2 n \sum_i |x_i|
$$

$\log_2 n$ is the base-2 logarithm. In the ideal split tree with one value per leaf, $n$ values take $n - 1$ additions. For a million elements, the deepest path has 20 additions. The symbol $\lesssim$ means "at most about". Deriva stops splitting at 32 elements and folds each short block from zero. That lengthens the longest path and adds one addition per block compared with summing its elements without the initial zero. NumPy also documents partial pairwise summation in some cases.

## 4. Kahan summation {#kahan}

In 1965, [William Kahan published a compensated summation method](https://convexoptimization.com/TOOLS/Kahan.pdf#page=1). The loop below estimates the rounding error and feeds the correction into the next addition:

```text
sum = 0, lost = 0
for each x:
    corrected = x - lost
    next      = sum + corrected          rounded
    lost      = (next - sum) - corrected   what rounding added
    sum       = next
```

In exact arithmetic `lost` is always 0. In floating point, `next - sum` estimates what was really added. Subtracting `corrected` estimates the error, which need not be exact. Under the standard floating-point model, the error bound is about

$$
2u\sum_i |x_i| + O(n u^2)\sum_i |x_i|
$$

practically independent of $n$. It costs four additions per element instead of one, and each depends on the one before it.

::: warning Compilers and Kahan
A compiler allowed to reassociate floating-point expressions could simplify `lost` to zero. Ordinary Rust floating-point operators retain their own rounding semantics. GCC’s `-ffast-math` permits transformations that can change those results.
:::

## 5. Measured errors

From the example in [Tensor Operations](/course/part-3/implementation/03-tensor-operations): the sum of $n$ copies of $0.1$.

| $n$ | Naive | Pairwise | Kahan |
| --- | --- | --- | --- |
| $10^3$ | `1.41e-12` | `4.26e-14` | `0` |
| $10^5$ | `1.88e-8` | `3.64e-12` | `0` |
| $10^7$ | `1.61e-4` | `2.33e-10` | `0` |

"0" means the result equals $n/10$ to the last bit. Tensor reductions in Deriva use **pairwise**: nearly the cost of the naive loop, with far smaller errors. Kahan is available for when accuracy matters more.

**None of them is perfect.** For $[10^{16}, 1, 1, -10^{16}]$ the exact sum is 2; naive and (block-limited) pairwise give 0, and Kahan gives 2. Harder cases defeat Kahan too. When large values cancel, a small *relative* error cannot be guaranteed by these bounds, because they scale with $\sum |x_i|$ and not with the result.

## 6. Matrix products and parallel sums

Each element of a matrix product is a sum of $k$ products, so it accumulates error in the same way. Our i, p, j loop adds naively; with $k$ in the hundreds and `f64`, the error is small.

Splitting a sum between threads changes its grouping, and so its last digits. Parts V and VI meet this directly: two correct backends may disagree in the last bits. **Compare with a tolerance**, not with `==`, unless all values are exactly representable. Our property tests use small whole numbers precisely so that `==` is valid.

## 7. `f32` and `f64` {#f32}

`f32` has 24 significant bits, about 7 decimal digits, and $\varepsilon = 2^{-23} \approx 1.2 \times 10^{-7}$. Each value occupies 4 bytes instead of 8 for `f64`. Adding `0.1` ten million times in `f32` gave `1087937` instead of a million, an error of almost 9%. The `f64` sum was `999999.9998389754`.

Deriva uses `f64` for the reference implementation and CPU training. Parts VI and VII introduce checked `f32` GPU execution for forward operations.

## 8. Overflow: softmax {#softmax}

**Softmax** turns scores into positive numbers that add to 1: $p_i = e^{z_i} / \sum_j e^{z_j}$. For scores $[1000, 1001]$, $e^{1000}$ overflows to infinity and $\infty / \infty$ is NaN. Subtracting the same number $m$ from all scores does not change the result, since $e^{z_i - m} = e^{z_i} e^{-m}$ and $e^{-m}$ cancels. With $m = \max z$ the largest exponent is 0:

```text
naive:    [NaN, NaN]
shifted:  [0.2689, 0.7311]
```

(Measured with Deriva's tensors.) The lesson generalises: rearrange a formula so its intermediate values stay moderate.

## Key ideas {#key-ideas}

- Every floating-point addition rounds; with rounding to nearest, its relative error is at most $u = \varepsilon/2 \approx 1.1 \times 10^{-16}$ (barring overflow and underflow). So floating-point addition is not associative, and a small value added to a large one can vanish completely.
- Naive left-to-right summation has an error bound of about $(n - 1)\,u \sum_i |x_i|$. Pairwise summation splits the list in half recursively, so each element passes through only about $\log_2 n$ additions; Deriva's tensor reductions use it.
- Kahan summation estimates the rounding error of each addition and feeds the correction into the next one. Its error bound is practically independent of $n$, at four additions per element instead of one.
- Splitting a sum differently changes its last digits, so compare tensors with a tolerance, not with `==`, unless all values are exactly representable.
- `f32` has about 7 decimal digits and needs more care than `f64`. Deriva uses `f64` for the reference implementation and CPU training.
- Softmax overflows for large scores. Subtracting $m = \max z$ from every score does not change the result and makes the largest exponent 0: rearrange a formula so its intermediate values stay moderate.

## Common misconceptions

- **"`f64` is accurate enough to ignore rounding."** Usually, until cancellation or a very long sum.
- **"The error bound is the error."** It is a worst case.
- **"Kahan summation is exact."** It is much more accurate, not exact.
- **"Different results on two machines mean a bug."** Different grouping is enough.

## Knowledge check

**Conceptual**

1. Why does pairwise summation have a smaller bound for the same number of additions?
2. In Kahan's algorithm, what does `lost` hold?

**Mathematical**

3. For $n = 2^{20}$, compare $n$ with $\log_2 n$.
4. Show that subtracting $m$ from every score leaves softmax unchanged.

**Programming**

5. Why is `assert_eq!(a.sum(), b.sum())` unsafe for two arrangements of the same arbitrary `f64` values?

**Investigation**

6. Add $1/k$ for $k = 1, \dots, 10^7$ in both orders. Which is more accurate, and why?

::: details Answers
1. Each element takes part in about $\log_2 n$ roundings instead of up to $n - 1$.
2. What rounding added too much in the previous step; it is subtracted from the next value.
3. $1{,}048{,}576$ against 20.
4. $\frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{e^{-m}e^{z_i}}{e^{-m}\sum_j e^{z_j}}$.
5. Different orders round differently.
6. Smallest terms first. Measured: `16.69531136585727182` from the largest term down, `16.69531136585996478` from the smallest up, and `16.69531136585985109` with both Kahan and pairwise. Small terms added together first are not absorbed by a large running sum.
:::

## Completion criteria

- [ ] You can explain why floating-point addition is not associative, with an example.
- [ ] You can describe three summation algorithms and their trade-offs.
- [ ] You can explain the softmax shift.
- [ ] You can say when `==` is acceptable for comparing tensors.

## Next

Continue to [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation).

New terms from this lesson: [unit roundoff](/glossary/s-z#unit-roundoff), [absorption](/glossary/a-c#absorption), [naive summation](/glossary/n-r#naive-summation), [pairwise summation](/glossary/n-r#pairwise-summation), [Kahan summation](/glossary/g-m#kahan-summation), [softmax](/glossary/s-z#softmax).

---
track: theory
lesson: Part III · Theory lesson 7
status: available
prerequisites:
  - text: Element-wise Operations
    link: /course/part-3/theory/06-element-wise-operations
companions:
  - text: Tensor Operations
    link: /course/part-3/implementation/03-tensor-operations
---

# Reductions

<LessonMeta />

A loss is one number computed from thousands. Something must shrink a tensor. That is a reduction.

## Learning objectives

By the end of this lesson you should be able to:

- Define a reduction and reduce a tensor by hand over any axis.
- Predict the result's shape, with and without the axis kept.
- Explain identity elements, and what a reduction of nothing should be.
- Explain the gradients of sum and mean.

## 1. What a reduction is {#reduction}

::: info Definition — reduction
A **reduction** combines many elements into fewer, either all of them into one, or all those along an axis.
:::

$$
\operatorname{sum}(A) = \sum_{i} A_i \qquad \operatorname{mean}(A) = \frac{1}{N}\sum_i A_i \qquad \max(A) = \text{the largest } A_i
$$

$\sum$ (capital Greek *sigma*, for "sum") means "add for every value of the index below". $N$ is the number of elements.

## 2. Reducing along an axis {#axis}

Reducing over axis $k$ makes index $k$ disappear. For a matrix:

$$
\left(\operatorname{sum}_0 A\right)_j = \sum_i A_{ij} \qquad \left(\operatorname{sum}_1 A\right)_i = \sum_j A_{ij}
$$

For $A = \begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5\end{bmatrix}$, reducing axis 0 gives $[3, 5, 7]$, and reducing axis 1 gives $[3, 12]$.

<figure style="margin: 1.5rem 0">
  <svg data-tensor-diagram="axis-reduction" viewBox="0 0 340 214" role="img" aria-labelledby="axis-reduction-title axis-reduction-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="axis-reduction-title">Summing a 2 by 3 matrix over axis 0 and over axis 1</title>
    <desc id="axis-reduction-desc">The matrix has rows 0, 1, 2 and 3, 4, 5. Summing over axis 0 walks down each column, a lane, and gives 3, 5 and 7: axis 0 disappears and shape 2 by 3 becomes 3. Summing over axis 1 walks along each row and gives 3 and 12: shape 2 by 3 becomes 2.</desc>
    <g font-size="14" font-weight="600" fill="currentColor" text-anchor="middle">
      <text x="71" y="18">sum over axis 0</text>
      <text x="246" y="18">sum over axis 1</text>
    </g>
    <rect x="20" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="37.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">0</text>
    <rect x="54" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="71.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">1</text>
    <rect x="88" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="105.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">2</text>
    <rect x="20" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="37.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">3</text>
    <rect x="54" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="71.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">4</text>
    <rect x="88" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="105.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">5</text>
    <rect x="23" y="33" width="28" height="62" rx="5" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" stroke-dasharray="5 3" />
    <path d="M37 104v18m-5-5 5 5 5-5 M71 104v18m-5-5 5 5 5-5 M105 104v18m-5-5 5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="20" y="128" width="34" height="34" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="37.0" y="150.0" text-anchor="middle" font-size="15" fill="currentColor">3</text>
    <rect x="54" y="128" width="34" height="34" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="71.0" y="150.0" text-anchor="middle" font-size="15" fill="currentColor">5</text>
    <rect x="88" y="128" width="34" height="34" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="105.0" y="150.0" text-anchor="middle" font-size="15" fill="currentColor">7</text>
    <text x="71" y="190" text-anchor="middle" font-size="14" fill="currentColor">[2, 3] → [3]</text>
    <rect x="178" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="195.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">0</text>
    <rect x="212" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="229.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">1</text>
    <rect x="246" y="30" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="263.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">2</text>
    <rect x="178" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="195.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">3</text>
    <rect x="212" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="229.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">4</text>
    <rect x="246" y="64" width="34" height="34" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="263.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">5</text>
    <rect x="181" y="33" width="96" height="28" rx="5" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" stroke-dasharray="5 3" />
    <path d="M284 47h14m-5-5 5 5-5 5 M284 81h14m-5-5 5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="303" y="30" width="34" height="34" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="320.0" y="52.0" text-anchor="middle" font-size="15" fill="currentColor">3</text>
    <rect x="303" y="64" width="34" height="34" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="320.0" y="86.0" text-anchor="middle" font-size="15" fill="currentColor">12</text>
    <text x="246" y="124" text-anchor="middle" font-size="14" fill="currentColor">[2, 3] → [2]</text>
    <text x="170" y="208" text-anchor="middle" font-size="13" fill="currentColor">dashed outline: one lane, combined into one output</text>
  </svg>
  <figcaption>The axis you name is the axis that disappears. With <code>keep_dim</code> the results keep it with size 1: <code>[1, 3]</code> and <code>[2, 1]</code>.</figcaption>
</figure>

**Memory aid:** the axis you name is the axis that disappears. Summing `[2, 3]` over axis 0 leaves `[3]`.

The elements combined into one output form a **lane**: you walk along the reduced axis while every other index stays fixed. In memory, a lane's elements are one stride apart, so a reduction works on any layout.

## 3. Keeping the axis {#keep-dim}

To divide each row by its sum, you need shape `[2, 1]`, not `[2]`, because `[2, 3]` and `[2]` do not [broadcast](/course/part-3/theory/05-broadcasting#rule). With **keep_dim** the reduced axis stays, with size 1:

| Reduction of `[2, 3]` | Without | With `keep_dim` |
| --- | --- | --- |
| Axis 0 | `[3]` | `[1, 3]` |
| Axis 1 | `[2]` | `[2, 1]` |

## 4. Reducing nothing {#empty}

What is the sum of no numbers? Splitting a list must not change its total: $\operatorname{sum}(a) = \operatorname{sum}(a) + \operatorname{sum}(\text{nothing})$. So the empty sum is $0$, the **identity element** of addition: the value that changes nothing.

| Reduction | Identity | Empty result in Deriva |
| --- | --- | --- |
| Sum | $0$ | `0` |
| Max | $-\infty$ | `Err(EmptyReduction)`: $-\infty$ is rarely what the caller expects |
| Mean | None ($0/0$) | `Err(EmptyReduction)` |

**Maximum and NaN.** Rust's `f64::max` *ignores* NaN, which would hide a broken computation. Deriva's maximum returns NaN if any element is NaN.

## 5. Order and associativity

Addition of real numbers is **associative**: $(a + b) + c = a + (b + c)$. Floating-point addition is not, so the order of a sum affects its last digits. [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing) covers this, and how to add more accurately. Max is associative even in floating point.

## 6. Gradients of reductions {#gradients}

**Sum.** Raising any one element by a little raises the sum by the same amount, so each partial derivative is $1$. The result's gradient is copied to every element: summing forward means **broadcasting backward**, the mirror image of [Broadcasting §5](/course/part-3/theory/05-broadcasting#gradient).

**Mean.** The same, divided by $N$.

**Max.** Only the largest element matters, so only it receives gradient. Ties need a convention. Deriva does not differentiate max in this part.

## 7. Where they are used in deep learning

The loss averages over a batch. Softmax divides by a sum over classes. Accuracy uses the position of a maximum. Normalisation layers use means. The gradient of every broadcast is a sum.

**Cost.** A reduction reads each element once: $N$ operations, written $O(N)$.

## Key ideas {#key-ideas}

- A reduction combines many elements into fewer: all of them into one, or all those along an axis. Sum, mean and max are the reductions used here.
- Reducing over axis $k$ makes index $k$ disappear: the axis you name is the axis that disappears. Summing `[2, 3]` over axis 0 leaves `[3]`.
- With `keep_dim` the reduced axis stays with size 1, so the result can broadcast against the original, as in dividing each row by its sum.
- The sum of nothing is $0$, the identity element of addition. In Deriva an empty max or mean returns `Err(EmptyReduction)`, and the maximum returns NaN if any element is NaN.
- Floating-point addition is not associative, so the order of a sum affects its last digits.
- Summing forward means broadcasting backward: the result's gradient is copied to every element. For the mean it is also divided by $N$.

## Common misconceptions

- **"Axis 0 means reduce each row."** Reducing axis 0 moves *down* the rows and leaves one value per column.
- **"The mean of an empty tensor is 0."** It is undefined.
- **"Averaging the averages gives the average."** Only when the groups have equal sizes.
- **"The order of a sum cannot matter."** In floating point it can.

## Knowledge check

**Conceptual**

1. What is a lane?
2. Why is the identity of max $-\infty$?

**Mathematical**

3. For shape `[2, 3, 4]`, give the result of reducing axis 1, with and without `keep_dim`.
4. The mean of $[1, 2, 3, 6]$ is $3$. What is the gradient of the mean with respect to each element?

**Programming**

5. Why must a maximum not start its `fold` at `0.0`?

**Investigation**

6. Average each of the groups $[1, 1, 1, 1]$ and $[5]$, then average the averages. Compare with the mean of all five. Where might this bug appear in training code?

::: details Answers
1. The elements met by moving along one axis with all other indices fixed.
2. $\max(x, -\infty) = x$ for every $x$, so it changes nothing.
3. `[2, 4]` and `[2, 1, 4]`.
4. $\frac14$ for each.
5. A list of negative numbers would report 0. Experiment 3 of [Tensor Operations](/course/part-3/implementation/03-tensor-operations#experiments) lets you watch it happen.
6. 3 against $9/5 = 1.8$. For example, averaging per-batch losses when the last batch is smaller.
:::

## Completion criteria

- [ ] You can reduce a matrix over either axis by hand.
- [ ] You can predict shapes with and without `keep_dim`.
- [ ] You can explain what an empty sum, mean and max should return.
- [ ] You can explain the gradient of sum and mean.

## Next

Continue to [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication), or build this in [Tensor Operations](/course/part-3/implementation/03-tensor-operations).

New terms from this lesson: [reduction](/glossary/n-r#reduction), [lane](/glossary/g-m#lane), [identity element](/glossary/g-m#identity-element), [associative](/glossary/a-c#associative).

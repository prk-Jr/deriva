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

---
title: Tensor Exercises
---

# Tensor Exercises

Work each exercise before opening its answer. Write your answer down first, even if you are unsure.

**Covers:** all ten theory lessons of Part III and implementation lessons [1](/course/part-3/implementation/01-building-a-tensor-type) to [6](/course/part-3/implementation/06-tensor-autograd).

## A. By hand: shapes, strides and views

1. Give the rank, element count and row-major strides of `[4, 3, 2]`.
2. At which position is element $(2, 1, 1)$ of that tensor?
3. Permute it with `[1, 2, 0]`. Give the shape and strides. Is it contiguous?
4. From the original, take `select(1, 2)`. Give shape, strides and offset. Is it contiguous?
5. A view has shape `[3, 2]`, strides `[1, 3]`, offset 0, over storage holding 0 to 5. Write it as a matrix.

::: details Answers
1. Rank 3, 24 elements, strides `[6, 2, 1]`.
2. $12 + 2 + 1 = 15$.
3. Shape `[3, 2, 4]`, strides `[2, 1, 6]`. Not contiguous: a fresh tensor would have `[8, 4, 1]`.
4. Shape `[4, 2]`, strides `[6, 1]`, offset 4. Not contiguous (expected `[2, 1]`).
5. $\begin{bmatrix} 0 & 3 \\ 1 & 4 \\ 2 & 5 \end{bmatrix}$, the transpose of the row-major `[2, 3]` matrix.
:::

## B. By hand: broadcasting, reductions, products

6. Give the result shape or say "error": `[3, 1, 5]` with `[4, 1]`; `[2]` with `[2, 1]`; `[2, 3]` with `[3, 2]`; `[]` with `[0]`.
7. $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$. Compute the sum over axis 0, the mean over axis 1 with `keep_dim`, $A \odot A$ and $AA$.
8. Divide each row of $A$ by its sum. Which call do you need, and why does it fail without `keep_dim`?

::: details Answers
6. `[3, 4, 5]`; `[2, 2]`; error; `[0]`.
7. $[4, 6]$; $\begin{bmatrix} 1.5 \\ 3.5\end{bmatrix}$; $\begin{bmatrix} 1 & 4 \\ 9 & 16\end{bmatrix}$; $\begin{bmatrix} 7 & 10 \\ 15 & 22\end{bmatrix}$.
8. `a.try_div(&a.sum_axis(1, true)?)`. Without it the sums have shape `[2]` and broadcast along the *last* axis. For this square matrix it does **not** fail: it silently divides each *column* by a row sum. For a `[2, 3]` matrix it would be an error.
:::

## C. Predict, then run

Write the result down, then check it in a test or scratch example.

9. `Tensor::arange(6).reshape(&[2, 3])?.transpose(0, 1)?.to_vec()`
10. `Tensor::vector(&[1.0]).broadcast_to(&[2, 2])?.strides()`
11. `Tensor::zeros(&[3, 0])?.sum_axis(1, false)?`
12. For `x = Var::new(Tensor::vector(&[1.0, 2.0]))`, the gradient of `x` after `x.try_mul(&x)?.sum().backward()?`.

::: details Answers
9. `[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]`.
10. `[0, 0]`.
11. `[0, 0, 0]`: three empty sums.
12. `[2, 4]`.
:::

## D. Gradients by hand

13. $L = \sum (A + b)$, where $A$ is `[3, 4]` and $b$ is `[4]`. Give $\bar A$ and $\bar b$.
14. $L = \sum (AB)$, where $A = \begin{bmatrix} 1 & 2 \end{bmatrix}$ and $B = \begin{bmatrix} 3 \\ 4 \end{bmatrix}$. Give $\bar A$ and $\bar B$.
15. $L = \operatorname{mean}(x \odot x)$ for $x = [1, 2, 3]$. Give $\bar x$.
16. Derive the rule for $y = x / c$ with $c$ a scalar tensor of shape `[]`, including its effect on $\bar c$.

::: details Answers
13. $\bar A$ is all ones; $\bar b = [3, 3, 3, 3]$: each element was used in three rows.
14. $\bar A = B^\top = \begin{bmatrix} 3 & 4\end{bmatrix}$ and $\bar B = A^\top = \begin{bmatrix} 1 \\ 2\end{bmatrix}$.
15. $\frac{2}{3}x = [\frac23, \frac43, 2]$.
16. $\bar x = \bar y / c$. At $y$'s shape the rule gives $-\bar y \odot x / c^2$; summed back to `[]`, $\bar c = -\frac{1}{c^2}\sum_i \bar y_i x_i$.
:::

## E. Investigate and explain

17. In `matmul.rs`, add a line that skips the inner loop when `a_ip == 0.0`. Which test fails? Is it right to fail?
18. Remove the zero check from `element_count`. Which test fails?
19. Remove the two `zero_grad` calls from `tensor_autograd.rs` and run it. Describe the loss.
20. Explain to a programmer who has never seen tensors why a transpose can take the same time for 10 elements and for 10 million, and when the cost appears later. At most five sentences.

::: details Answers
17. `nan_is_not_hidden_by_a_zero`. It is right: $0 \times \text{NaN}$ is NaN, and the shortcut would hide a broken value.
18. `a_zero_sized_axis_means_no_elements`: `[usize::MAX, 2, 0]` overflows before reaching the zero.
19. It does not converge. Measured: `4.333` at step 0, then `13.28`, `2.16`, `12.43`, `2.29` and `15.04` at steps 40 to 200. Each step uses the sum of all gradients so far, so the parameters keep overshooting.
20. Model answer: A tensor is a flat list of numbers plus a short description saying how far to move for one step along each axis. Transposing exchanges two entries in the description and leaves the numbers alone. The description has the same size whatever the number of elements. Later, reading the transposed tensor in order jumps around memory, and code that needs consecutive numbers must copy. So the cost is postponed, not always removed.
:::

## Completion criteria

- [ ] You attempted every exercise before opening its answer.
- [ ] You can compute strides and view descriptions without notes.
- [ ] Your gradients in section D have the same shapes as their variables.
- [ ] You reverted every change, and `scripts/check.sh` passes.

## Next {#next}

Continue to [Memory Layout Experiments](/course/part-3/practice/experiments).

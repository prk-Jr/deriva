---
track: theory
lesson: Part III · Theory lesson 5
status: available
prerequisites:
  - text: Contiguous vs Non-contiguous Memory
    link: /course/part-3/theory/04-contiguous-vs-non-contiguous-memory
companions:
  - text: Broadcasting Engine
    link: /course/part-3/implementation/04-broadcasting-engine
---

# Broadcasting

<LessonMeta />

Adding one bias vector to every row of a batch should not need a loop, nor a thousand copies of the vector. Broadcasting is the rule that makes the shapes fit.

## Learning objectives

By the end of this lesson you should be able to:

- State the broadcasting rule and apply it to any two shapes.
- Explain broadcasting as a view with stride 0.
- Recognise accidental broadcasting.
- Explain why the gradient of a broadcast is a sum.

## 1. What it is and why it exists

::: info Definition — broadcasting
**Broadcasting** combines tensors of different shapes by repeating the smaller one along the axes where it has size 1 or no axis at all.
:::

Think of a radio broadcast: one sender, many receivers. In a broadcasted calculation, several positions can use the same input value.

With shapes `[100, 3]` and `[3]`, a loop could add the same bias to each row. Broadcasting lets you write $X + \mathbf{b}$ and reuse the bias values without allocating a `[100, 3]` copy of them.

## 2. The rule {#rule}

1. **Align** the shapes at their *last* axes.
2. Treat a **missing** axis as size 1.
3. Two sizes agree if they are **equal**, or if **one of them is 1**. The result has the other size.
4. Otherwise it is an error.

| Left | Right | Result |
| --- | --- | --- |
| `[2, 3]` | `[3]` | `[2, 3]` |
| `[2, 3]` | `[2, 1]` | `[2, 3]` |
| `[2, 1]` | `[1, 3]` | `[2, 3]` (both stretch) |
| `[2, 3]` | `[]` | `[2, 3]` |
| `[8, 1, 6]` | `[7, 1]` | `[8, 7, 6]` |
| `[2, 3]` | `[2]` | Error: 3 meets 2 |
| `[0, 3]` | `[1, 3]` | `[0, 3]` |

The element rule: if operand $A$ has size 1 on an axis, use index 0 there; otherwise use the result's index. For shapes `[2, 1]` and `[1, 3]`, $C_{ij} = A_{i0} + B_{0j}$.

### Why only size 1 may stretch {#only-one}

Stretching 2 to 4 could mean `a a b b` or `a b a b`. With a single value there is only one possible meaning, so there is nothing to guess.

## 3. How it works: stride 0 {#stride-zero}

Moving along a stretched axis must keep reading the same element. So its stride is $0$. In the position formula, $i_k \cdot 0$ contributes nothing:

$$
\text{position} = o + i_0 \cdot 0 + i_1 \cdot 1
$$

`[3]` with strides `[1]` becomes a view of shape `[100, 3]` with strides `[0, 1]`. Three data values appear at 300 logical positions. Deriva shares the data storage and creates new shape and stride metadata.

The result is never contiguous when a stretched axis has more than one position (and there are elements), so a loop over it uses the general iterator. Explore it in the [Tensor Explorer](/visual-lab/tensor-explorer), whose broadcasting section is below the view controls:

<TensorExplorer />

## 4. Accidental broadcasting {#accidental}

Suppose predictions have shape `[4]` and targets `[4, 1]`. You intend four differences. The rule gives shape `[4, 4]`: every prediction minus every target. Nothing fails. The mean of the 16 squares is a plausible number, and training quietly fits the wrong thing. [The experiments](/course/part-3/practice/experiments#accidental-broadcasting) measure this.

Defences: check `shape()` after a subtraction, keep explicit axes, and use errors where shapes must be equal.

## 5. The gradient of a broadcast {#gradient}

When one input value is used in several outputs, each use affects the loss, and the effects add up. That is the chain rule for several paths (Part II calls it gradient accumulation).

Take a bias $b$ used in two rows: $y_0 = x_0 + b$ and $y_1 = x_1 + b$. Then

$$
\frac{\partial L}{\partial b} = \frac{\partial L}{\partial y_0}\cdot 1 + \frac{\partial L}{\partial y_1}\cdot 1
$$

The symbol $\partial$ marks a **partial derivative**: the rate of change when only one input changes. So **stretching forward means summing backward**, over exactly the stretched axes. A `[3]` bias broadcast to `[100, 3]` receives a `[100, 3]` gradient, which is summed over axis 0 back to `[3]`.

This mirror relationship can be stated exactly. Imagine a matrix $S$ with one 1 in each output row and zeros elsewhere. That row picks the input copied to that output. Its *transpose* $S^\top$ swaps rows and columns, so each input now receives the sum of the values at all positions that used it. Thus for every $x$ and $g$:

$$
\sum (S x) \odot g \;=\; \sum x \odot (S^\top g)
$$

where $\odot$ multiplies matching elements. The implementation tests this identity directly.

## 6. Where it is used in deep learning

Adding biases, scaling by a scalar, normalising each column by its mean, dividing each row by its sum in softmax, and applying masks.

## Key ideas {#key-ideas}

- Broadcasting combines tensors of different shapes by repeating the smaller one along the axes where it has size 1 or no axis at all, so $X + \mathbf{b}$ needs neither a loop nor a copy of $\mathbf{b}$.
- The rule: align the shapes at their last axes, treat a missing axis as size 1, and accept two sizes if they are equal or one of them is 1. Otherwise it is an error.
- Only size 1 may stretch, because repeating a single value has only one possible meaning.
- A stretched axis is a view with stride 0, so moving along it keeps reading the same element. Deriva shares the storage and creates new shape and stride metadata.
- Accidental broadcasting does not fail: predictions `[4]` minus targets `[4, 1]` give shape `[4, 4]`. Check `shape()` after a subtraction and keep explicit axes.
- Stretching forward means summing backward: the gradient of a broadcast input is the output gradient summed over exactly the stretched axes.

## Common misconceptions

- **"Shapes align at the first axis."** They align at the last. `[2, 3]` with `[2]` fails.
- **"Broadcasting copies data."** It can be a stride-0 view.
- **"If sizes divide evenly they broadcast."** Only equal sizes or a 1 are allowed.
- **"A successful broadcast means the shapes were right."** See section 4.

## Knowledge check

**Conceptual**

1. Why does a stretched axis have stride 0?
2. Why does the gradient need a sum and not a mean?

**Mathematical**

3. Give the result of `[5, 1, 4]` with `[3, 1]`, `[6]` with `[6, 1]`, and `[4, 3]` with `[4]`.
4. A `[2, 1]` operand is broadcast to `[2, 3]`. The result's gradient is $\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6\end{bmatrix}$. What gradient does the operand receive?

**Programming**

5. How would you add a vector of length 2 to each *column* of a `[2, 3]` matrix?

**Investigation**

6. Find a line in tensor code you have seen that depends on broadcasting. Write down the shapes before and after.

::: details Answers
1. Every step along it must read the same element.
2. Each use contributes its own full effect on the loss; the total effect of changing the value is their sum.
3. `[5, 3, 4]`; `[6, 6]`; an error (3 meets 4).
4. $\begin{bmatrix} 6 \\ 15 \end{bmatrix}$.
5. Reshape it to `[2, 1]` first.
6. Open-ended.
:::

## Completion criteria

- [ ] You can apply the rule without notes, including to missing axes.
- [ ] You can write the strides of a broadcast view.
- [ ] You can explain stretching forward, summing backward.
- [ ] You can describe one accidental broadcast and how to prevent it.

## Next

Continue to [Element-wise Operations](/course/part-3/theory/06-element-wise-operations).

New terms from this lesson: [broadcasting](/glossary/a-c#broadcasting), [zero stride](/glossary/s-z#zero-stride).

---
track: theory
lesson: Part III · Theory lesson 1
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
companions:
  - text: Building a Tensor Type
    link: /course/part-3/implementation/01-building-a-tensor-type
---

# Scalars, Vectors, Matrices and Tensors

<LessonMeta />

Part I introduced vectors, and Part II’s graph tracks one scalar forward value per node. Part III groups many values in a tensor so one operation can act on the whole array. This lesson gives scalars, vectors and matrices a common representation in Deriva.

## Learning objectives

By the end of this lesson you should be able to:

- Define scalar, vector, matrix and tensor, and say what each name means.
- Read $x \in \mathbb{R}$, $\mathbf{v} \in \mathbb{R}^n$, $A \in \mathbb{R}^{m \times n}$ and $A_{ij}$.
- Distinguish the rank of a tensor from the dimension of a vector and the rank of a matrix.
- Explain why deep learning groups numbers instead of handling them one by one.
- Give a tensor shape for a batch of images, sentences or measurements.

## 1. Why group numbers at all?

A small network layer with 100 inputs and 50 outputs has $100 \times 50 = 5000$ weights. As separate numbers, they need 5000 names and 5000 graph nodes. As one block, they need a single name and a single operation. Grouping helps in three ways:

- **Notation.** $Y = XW$ replaces thousands of sums.
- **Graph size.** Part III records a node for a tensor operation on many elements. Part II records separate nodes for scalar operations. In both parts, cloning an existing handle lets two later operations refer to the same node. Repeating the expression creates another node.
- **Hardware.** Storing neighbouring elements side by side can improve cache reuse and help processors load groups of numbers efficiently. Parts V and VI show where that layout helps.

## 2. Scalar: one number {#scalar}

::: info Definition — scalar
A **scalar** is a single number, such as a temperature or a loss.
:::

One use for a scalar is to scale a vector. Hamilton used the term *scalar* in [his work on quaternions](https://www.maths.tcd.ie/pub/HistMath/People/Hamilton/OnQuat/OnQuat.pdf#page=16) for quantities associated with a scale. We write scalars as plain letters: $x \in \mathbb{R}$, read "x is in the reals". The symbol $\in$ means "is a member of".

## 3. Vector: a list of numbers {#vector}

::: info Definition — vector
A **vector** is an ordered list of numbers. The list's length is the vector's **dimension**.
:::

A vector in geometry can describe a displacement from one point to another. Hamilton used the term [for directed lines](https://www.maths.tcd.ie/pub/HistMath/People/Hamilton/OnQuat/OnQuat.pdf#page=16). In deep learning a vector often collects features or measurements:

$$
\mathbf{v} = \begin{bmatrix} 2.0 \\ -1.0 \\ 0.5 \end{bmatrix} \in \mathbb{R}^3
$$

Bold letters mark vectors. $\mathbb{R}^3$, "R three", is the set of all lists of three real numbers. $v_i$ is one **element** (also called a *component* or *entry*).

::: warning Mathematics counts from 1, Rust counts from 0
A textbook's $v_1$ is usually the code's `v[0]`. From here on this part counts from 0 everywhere, including in formulas, so formulas and code match.
:::

## 4. Matrix: a table of numbers {#matrix}

::: info Definition — matrix
A **matrix** is a rectangular table of numbers. An $m \times n$ ("m by n") matrix has $m$ **rows** and $n$ **columns**.
:::

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 3}
$$

$A_{ij}$ is the element in row $i$, column $j$. With counting from 0, $A_{0,2} = 3$ and $A_{1,0} = 4$. In [his 1850 paper](https://doi.org/10.1080/14786445008646629), James Joseph Sylvester used *matrix* for a rectangular array from which several determinants could be formed by selecting rows and columns.

## 5. Tensor: any number of directions {#tensor}

A scalar has no direction to move in. A vector has one, a matrix two. Nothing stops us at two.

::: info Definition — tensor
In deep learning, a **tensor** is an $n$-dimensional array of numbers: a block in which each element is located by a fixed number of indices. Each direction is an **axis**, and the number of axes is the **rank**.
:::

| Name | Rank | Element | Example |
| --- | --- | --- | --- |
| Scalar | 0 | $x$ | The loss |
| Vector | 1 | $v_i$ | One example's features |
| Matrix | 2 | $A_{ij}$ | A batch of examples |
| Rank-3 tensor | 3 | $T_{ijk}$ | A colour image: channel, row, column |
| Rank-4 tensor | 4 | $T_{ijkl}$ | A batch of colour images |

The general notation is $T \in \mathbb{R}^{d_0 \times d_1 \times \dots \times d_{r-1}}$, where $r$ is the rank and $d_k$ the length of axis $k$.

In [his 1898 book on crystals](https://books.google.com/books?id=QhBDAAAAIAAJ), Woldemar Voigt used *Tensoren* for quantities associated with stress and strain. This was a different usage from Hamilton’s earlier quaternion terminology.

### Why not just "array"? {#why-not-array}

In mathematics and physics a tensor has components that transform in a specific way under a change of basis. Deep-learning libraries and Deriva use the word for a multidimensional array of values.

## 6. Three meanings of "dimension" and two of "rank"

| Phrase | Meaning | Example for a $2 \times 3$ matrix |
| --- | --- | --- |
| Rank of a *tensor* | Number of axes | 2 |
| Rank of a *matrix* (linear algebra) | Number of independent rows | At most 2; not used in this part |
| "A 2-dimensional tensor" | Rank 2 | Yes |
| "Dimension 1 has size 3" | Axis 1 has length 3 | Yes |
| "A 3-dimensional vector" | Rank 1, with 3 elements | Each row |

To avoid confusion this course says **axis** for a direction, **size** for an axis's length, and **rank** for the number of axes. Library names vary: NumPy says `ndim`, PyTorch says `dim`.

## 7. How this relates to functions and gradients

A function of many inputs, $f(x_0, x_1, \dots, x_{n-1})$, is a function of *one vector*: $f : \mathbb{R}^n \to \mathbb{R}$. Its partial derivatives form a list of the same length, the gradient. The same idea extends to every rank: a loss that depends on a weight matrix has a gradient that is a matrix of the same size. [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation) develops this.

## 8. Where tensors appear in deep learning

| Data | Typical axes |
| --- | --- |
| Table of measurements | [examples, features] |
| Colour images | [batch, channels, height, width] |
| Text, as numbers | [batch, position, features] |
| Weights of a linear layer | [inputs, outputs] |
| Bias of a linear layer | [outputs] |
| Loss | [] (a scalar) |

A **batch** is a group of examples processed together. Putting it on the first axis is a convention, not a law.

## Key ideas {#key-ideas}

- Deep learning groups numbers into blocks: one name and one operation replace thousands of separate numbers, which shortens notation, keeps graphs small and can help the hardware.
- A scalar is one number, $x \in \mathbb{R}$. A vector is an ordered list whose length is its dimension, $\mathbf{v} \in \mathbb{R}^n$. A matrix is a rectangular table with $m$ rows and $n$ columns, $A \in \mathbb{R}^{m \times n}$, with element $A_{ij}$.
- This part counts from 0 everywhere, including in formulas, so formulas and code match.
- In deep learning a tensor is an $n$-dimensional array. Each direction is an axis, and the number of axes is the rank: 0 for a scalar, 1 for a vector, 2 for a matrix.
- The course says axis for a direction, size for an axis's length and rank for the number of axes. The rank of a tensor is not the linear-algebra rank of a matrix.
- A loss that depends on a weight matrix has a gradient that is a matrix of the same size.

## Common misconceptions

- **"A tensor must have three or more axes."** Scalars, vectors and matrices are tensors of rank 0, 1 and 2.
- **"A vector of length 3 has rank 3."** It has rank 1; its size is 3.
- **"A vector is the same as a one-row matrix."** They hold the same numbers, but one needs one index and the other needs two. Operations treat them differently.
- **"The axes have built-in meanings."** An axis is only a position in a list. *Batch* or *height* is an agreement between programmers.

## Knowledge check

**Conceptual**

1. Why is a scalar a tensor of rank 0 and not rank 1?
2. Name one way a deep-learning tensor differs from a physics tensor.

**Mathematical**

3. For $A$ in section 4, find $A_{1,2}$ and the number of elements.
4. What is the rank and element count of a tensor in $\mathbb{R}^{32 \times 3 \times 28 \times 28}$?

**Programming**

5. Sketch a Rust type for a matrix using only `Vec`. What does `Vec<Vec<f64>>` allow that a matrix must not?

**Investigation**

6. Choose a photo, a song and a spreadsheet. Propose a shape for each and name every axis.

::: details Answers
1. Its element needs no index to be located, so it has zero axes.
2. A physics tensor must transform by fixed rules when coordinates change; a deep-learning tensor is only an array.
3. $A_{1,2} = 6$; six elements.
4. Rank 4; $32 \times 3 \times 28 \times 28 = 75264$ elements.
5. For example `struct Matrix { data: Vec<f64>, rows: usize, columns: usize }`. `Vec<Vec<f64>>` allows rows of different lengths, and puts each row in a separate memory block.
6. Possible answers: [channels, height, width]; [channels, samples]; [rows, columns].
:::

## Completion criteria

- [ ] You can define scalar, vector, matrix and tensor without notes.
- [ ] You can say "rank", "axis" and "size" precisely, and explain why "dimension" is ambiguous.
- [ ] You can read $A_{ij}$ and $T \in \mathbb{R}^{d_0 \times d_1 \times d_2}$ aloud.
- [ ] You can explain why grouping numbers helps notation, graph size and hardware.

## Next

Continue to [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions).

New terms from this lesson: [scalar](/glossary/s-z#scalar), [vector](/glossary/s-z#vector), [matrix](/glossary/g-m#matrix), [tensor](/glossary/s-z#tensor), [axis](/glossary/a-c#axis), [rank](/glossary/n-r#rank), [batch](/glossary/a-c#batch).

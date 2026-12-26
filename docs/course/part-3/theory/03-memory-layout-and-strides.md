---
track: theory
lesson: Part III · Theory lesson 3
status: available
prerequisites:
  - text: Tensor Shapes and Dimensions
    link: /course/part-3/theory/02-tensor-shapes-and-dimensions
companions:
  - text: Building a Tensor Type
    link: /course/part-3/implementation/01-building-a-tensor-type
  - text: Tensor Indexing
    link: /course/part-3/implementation/02-tensor-indexing
---

# Memory Layout and Strides

<LessonMeta />

Memory is a single line of numbered cells. A matrix is not. Something must translate "row 1, column 2" into one position on that line. That something is a list of strides.

## Learning objectives

By the end of this lesson you should be able to:

- Explain row-major and column-major order.
- Compute strides from a shape, and a position from an index.
- Derive the stride formula instead of memorising it.
- Explain why access order affects speed: cache lines and locality.
- Explain how an odometer walks through a tensor in order.

## 1. The problem: many axes, one line of memory

The matrix

$$
A = \begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5 \end{bmatrix}
$$

must be written into six consecutive cells. Two orders are natural.

## 2. Row-major and column-major {#row-major}

::: info Definition — memory layout
The **memory layout** is the rule that places a tensor's elements in memory. **Row-major** order stores whole rows one after another: the *last* index changes fastest. **Column-major** order stores whole columns: the *first* index changes fastest.
:::

| Cell | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Row-major | 0 | 1 | 2 | 3 | 4 | 5 |
| Column-major | 0 | 3 | 1 | 4 | 2 | 5 |

Row-major is used by C and by default in NumPy and PyTorch, so it is also called *C order*. Column-major is used by Fortran, MATLAB and Julia, and called *Fortran order*. Neither is better in general. Deriva creates tensors in row-major order.

## 3. Strides: how far is one step? {#strides}

::: info Definition — stride
The **stride** of an axis is the distance in memory, counted in elements, between neighbours along that axis.
:::

A stride is literally a long step. In row-major $A$, one step right moves 1 cell and one step down moves 3 cells (a whole row). Its strides are `[3, 1]`. Column-major strides would be `[1, 2]`.

Moving $i_k$ steps along each axis $k$ adds up, so the element at index $(i_0, \dots, i_{r-1})$ is at

$$
\text{position} = o + \sum_{k=0}^{r-1} i_k \, s_k
$$

where $s_k$ is the stride of axis $k$ and $o$ is the **offset**: the position of element $(0, \dots, 0)$. For $A_{1,2}$: $0 + 1 \cdot 3 + 2 \cdot 1 = 5$, and cell 5 holds 5.

::: info Elements or bytes?
NumPy reports strides in **bytes** (an `f64` is 8 bytes, so `[24, 8]`). PyTorch and Deriva count **elements**.
:::

Try it in the Tensor Explorer below: predict a position, then select the element. Broadcasting, which it also shows on its [own page](/visual-lab/tensor-explorer), comes two lessons later.

<TensorExplorer :broadcasting="false" />

## 4. Deriving the row-major strides {#deriving-strides}

Start from the last axis. Its neighbours are adjacent, so $s_{r-1} = 1$. One step along axis $k$ must skip everything that axis $k+1$ spans, which is $d_{k+1}$ positions of size $s_{k+1}$:

$$
s_{r-1} = 1, \qquad s_k = d_{k+1}\, s_{k+1}
$$

For `[2, 3, 4]`, from the right: $s_2 = 1$, $s_1 = 4 \cdot 1 = 4$, $s_0 = 3 \cdot 4 = 12$. So the strides are `[12, 4, 1]`.

Check with index $(1, 2, 3)$, the last element: $12 + 8 + 3 = 23$, the last of 24 cells.

## 5. Visiting every element: the odometer {#odometer}

To visit all elements in row-major order, count like a car's odometer: increase the last index; when it reaches its size, reset it to 0 and carry into the index to its left. For shape `[2, 3]`:

$$
(0,0)\ (0,1)\ (0,2)\ (1,0)\ (1,1)\ (1,2)
$$

This order is defined by the *shape* alone. It is the same whatever the strides are, which is what lets one loop work for every layout.

## 6. Why layout affects speed {#cache}

A processor can fetch recently used data from a cache faster than from main memory. Caches group bytes into blocks called **cache lines**. On the Apple M3 used for this course, `sysctl hw.cachelinesize` reports 128 bytes, enough room for 16 `f64` values.

Reading one element can bring its whole cache line into cache. Reading nearby elements can reuse that line. This is **spatial locality**. If a stride is large enough that every access lands on a different line, the loop can use only a small part of each line.

[Memory Layout Experiments](/course/part-3/practice/experiments) measures the effect. Part V explains caches in depth.

## 7. Rust: flat storage and bounds checks {#flat-storage}

A `Vec<f64>` or `[f64]` guarantees its elements are consecutive, so it is the natural flat storage. Reading `data[i]` checks `i` against the length and panics if it is too large. This **bounds check** means that a wrong stride can produce a wrong number or a panic, but never read memory that is not ours.

*Alternative not chosen:* `get_unchecked` skips the check but requires `unsafe`, which this workspace forbids. Iterators avoid most checks safely.

*Alternative not chosen:* `Vec<Vec<f64>>`. Each row is a separate heap block, rows may differ in length, and a column or transpose cannot be described by strides.

### Why not the `ndarray` crate? {#why-not-ndarray}

`ndarray` provides n-dimensional arrays with strides, views and broadcasting, and can use BLAS for matrix products. For an application it is usually the right choice: it is mature, tested and tuned. Here, the goal is to understand what it does, so we build the small subset we need. Choose `ndarray` when you need arrays rather than an understanding of arrays.

## Key ideas {#key-ideas}

- Memory is one line of cells. Row-major order stores whole rows, so the last index changes fastest; column-major order stores whole columns, so the first index changes fastest. Deriva creates tensors in row-major order.
- The stride of an axis is the distance in memory, counted in elements, between neighbours along that axis. The element at index $(i_0, \dots, i_{r-1})$ is at position $o + \sum_{k=0}^{r-1} i_k \, s_k$, where $o$ is the offset.
- Row-major strides are derived from the right: $s_{r-1} = 1$ and $s_k = d_{k+1}\, s_{k+1}$. For `[2, 3, 4]` they are `[12, 4, 1]`.
- The odometer visits every element in row-major order: increase the last index and carry into the index to its left. The order depends only on the shape, so one loop works for every layout.
- Layout affects speed because caches group bytes into cache lines: reading one element can bring its whole line into cache, and reading nearby elements can reuse that line (spatial locality).
- A `Vec<f64>` or `[f64]` keeps its elements consecutive, so it is the natural flat storage. Its bounds checks mean a wrong stride can produce a wrong number or a panic, but never read memory that is not ours.

## Common misconceptions

- **"A stride is the size of an axis."** It is the distance between neighbours. Shape `[2, 3]` has strides `[3, 1]`.
- **"Row-major means rows are more important."** It only says which index varies fastest in memory.
- **"The last stride is always 1."** The course’s row-major layout assigns stride 1 to the last axis. A transposed or stepped view can have a different last stride.
- **"Layout changes the results."** It changes where elements are, and the speed, not their values.

## Knowledge check

**Conceptual**

1. Why is the sum in the position formula correct for every layout?
2. Why does reading along a row of a large row-major matrix tend to be faster than along a column?

**Mathematical**

3. Compute the row-major strides of `[5, 2, 3]` and the position of $(3, 1, 2)$.
4. Derive a formula for column-major strides.

**Programming**

5. Turn a row-major position back into an index for shape `[5, 2, 3]`, using `/` and `%`.

**Investigation**

6. In the [Tensor Explorer](/visual-lab/tensor-explorer), transpose a tensor. Which numbers move in memory?

::: details Answers
1. Each step along axis $k$ moves the position by $s_k$ regardless of the other indices, so the moves add.
2. Consecutive elements share cache lines; a column uses only one element from each line it loads.
3. `[6, 3, 1]`; $18 + 3 + 2 = 23$.
4. $s_0 = 1$ and $s_k = d_{k-1}\, s_{k-1}$.
5. From the last axis: `k = p % 3; p /= 3; j = p % 2; p /= 2; i = p`.
6. None. Only the shape and strides change.
:::

## Completion criteria

- [ ] You can derive row-major strides for any shape.
- [ ] You can compute a position by hand from an index, strides and offset.
- [ ] You can explain cache line and spatial locality.
- [ ] You can explain when `ndarray` would be the better choice.

## Next

Continue to [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory).

New terms from this lesson: [memory layout](/glossary/g-m#memory-layout), [row-major order](/glossary/n-r#row-major-order), [column-major order](/glossary/a-c#column-major-order), [stride](/glossary/s-z#stride), [offset](/glossary/n-r#offset), [cache line](/glossary/a-c#cache-line), [spatial locality](/glossary/s-z#spatial-locality).

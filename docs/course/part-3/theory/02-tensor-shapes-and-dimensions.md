---
track: theory
lesson: Part III · Theory lesson 2
status: available
prerequisites:
  - text: Scalars, Vectors, Matrices and Tensors
    link: /course/part-3/theory/01-scalars-vectors-matrices-and-tensors
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
companions:
  - text: Building a Tensor Type
    link: /course/part-3/implementation/01-building-a-tensor-type
---

# Tensor Shapes and Dimensions

<LessonMeta />

A tensor's shape is the first thing every operation checks. Most tensor bugs are shape bugs. This lesson makes shapes precise, including the odd cases, and explains the Rust primitives that store and check them.

## Learning objectives

By the end of this lesson you should be able to:

- Write the shape of a tensor and compute its element count and rank.
- Explain why the empty shape has one element, and a zero size gives none.
- Explain what a reshape keeps and what it changes.
- Explain `usize`, `Vec`, slices and checked arithmetic in Rust.
- Explain why shape mistakes are returned as `Result` errors.

## 1. What a shape is {#shape}

::: info Definition — shape
The **shape** of a tensor is the ordered list of its axis sizes: $(d_0, d_1, \dots, d_{r-1})$, written `[d0, d1, …]` in code.
:::

A matrix with 2 rows and 3 columns has shape `[2, 3]`. The rank is the length of the list. Axis 0 is the first, so axis 1 of this matrix has size 3.

The shape exists because numbers alone are ambiguous. Six numbers might be a vector of 6, a `[2, 3]` matrix or a `[3, 2]` matrix. The shape says which.

## 2. Counting elements {#element-count}

Each index can be chosen independently, so the sizes multiply:

$$
N = \prod_{k=0}^{r-1} d_k = d_0 \cdot d_1 \cdots d_{r-1}
$$

$\prod$ (capital Greek *pi*) means "multiply these together", as $\sum$ means "add". For `[2, 3, 4]`, $N = 24$.

**Rank 0.** The shape `[]` has no sizes to multiply. An empty product is $1$, because $1$ is the number that leaves a product unchanged. So a scalar has one element, as it must.

**Zero sizes.** `[2, 0]` has $2 \cdot 0 = 0$ elements. That is legal and useful: a filter that keeps no rows should return an empty tensor, not crash.

## 3. Reshaping: same elements, new grouping {#reshape}

A **reshape** lists the same elements, in the same order, under another shape with the same count:

$$
\begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5 \end{bmatrix}
\;\longrightarrow\;
\begin{bmatrix} 0 & 1 \\ 2 & 3 \\ 4 & 5 \end{bmatrix}
$$

It is **not** a transpose. The transpose of the left matrix has first row $0, 3$; the reshape has first row $0, 1$.

## 4. Shapes as a checking tool

Shapes tell you whether an expression makes sense before you compute anything, much like units in physics.

| Operation | Shape rule |
| --- | --- |
| Element-wise $A + B$ | Equal shapes (or broadcastable) |
| Matrix product $AB$ | `[m, k]` with `[k, n]` gives `[m, n]` |
| Sum over axis $k$ | Remove $d_k$ |
| Reshape | Equal element counts |

Write the shape next to each variable when you read or write tensor code.

## 5. Rust: `usize`, and why sizes can overflow {#usize}

**What it is.** `usize` is Rust’s pointer-sized unsigned integer. Rust uses it for slice indexes and lengths. It is 64 bits on a 64-bit target and 32 bits on a 32-bit target.

**Why it needs care.** A product can exceed `usize::MAX`. With default development settings this panics. In the default release profile it wraps modulo one more than `usize::MAX`. The unchecked element count for `[usize::MAX, 2]` would be `usize::MAX - 1`, less than its actual count.

**What we use.** `checked_mul` returns `Option`: `Some(product)` or `None` on overflow. `try_fold` runs through a list, carrying a running value, and stops at the first `None`:

```rust
// Illustration
let count = shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d));
```

*Alternatives.* `wrapping_mul` (always wraps) and `saturating_mul` (stops at the maximum) both give a wrong count. Signed integers would permit negative sizes, which have no meaning.

## 6. Rust: `Vec`, slices and borrowing {#vec-and-slices}

**`Vec<T>`** is a growable list, called a vector in the standard library. It stores a pointer, a length and a capacity. When it owns an allocation, its elements are in a contiguous region of heap memory.

**`&[T]`**, a **slice**, is a borrowed view of consecutive values someone else owns: a pointer and a length. It is called a slice because it can be a piece of a larger list.

| Aspect | `Vec<usize>` | `&[usize]` | `[usize; 2]` |
| --- | --- | --- | --- |
| Owns the values | Yes | No | Yes |
| Length known | At run time | At run time | At compile time |
| Use here | A tensor stores its shape | Functions receive shapes | Literals such as `&[2, 3]` |

Functions take `&[usize]` because that accepts a literal, a `Vec` or a part of either, without copying.

*Alternative not chosen:* a **const generic** `Tensor<const R: usize>`, which fixes the rank at compile time. It catches rank mistakes early, but makes operations that change the rank harder to write and to read. Encoding the rank is a good choice when ranks are few and fixed.

## 7. Rust: errors for impossible shapes {#shape-errors}

Shape mistakes depend on data, so the compiler cannot find them all. Following [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and), each is a variant of an error `enum` carrying the shapes involved. Unlike `DerivativeError` from Part I:

- it holds no `f64`, so it can be `Eq` as well as `PartialEq`;
- it holds `Vec`s, so it can be `Clone` but not `Copy`.

## 8. Where shapes matter in deep learning

Layers are chosen so shapes connect: a layer of shape `[784, 128]` must be followed by one of shape `[128, …]`. The batch axis passes through unchanged. When a framework reports an error, it is most often two shapes that do not connect.

## Key ideas {#key-ideas}

- A shape is the ordered list of a tensor's axis sizes. Its length is the rank, and it says how to group numbers that would otherwise be ambiguous.
- The element count is the product of the sizes, $N = \prod_{k=0}^{r-1} d_k$. The empty shape `[]` has one element, because an empty product is $1$; a zero size gives zero elements.
- A reshape lists the same elements, in the same order, under another shape with the same count. It is not a transpose.
- Shapes tell you whether an expression makes sense before you compute anything: for example, a matrix product takes `[m, k]` and `[k, n]` to `[m, n]`.
- Sizes are `usize`, and the element count uses `checked_mul` with `try_fold`, so an overflow gives `None` instead of a wrong count.
- A tensor stores its shape as a `Vec<usize>`, functions receive shapes as `&[usize]` slices, and impossible shapes are returned as variants of an error `enum` carrying the shapes involved.

## Common misconceptions

- **"A scalar has shape `[1]`."** That is a vector of one element. A scalar has shape `[]`.
- **"Shape `[0]` is invalid."** It is a valid tensor with no elements.
- **"Reshape can transpose."** It never changes the order of the elements.
- **"The shape describes the memory."** It describes the indices. [Strides](/course/part-3/theory/03-memory-layout-and-strides) describe the memory.

## Knowledge check

**Conceptual**

1. Why is the element count of `[]` equal to 1?
2. Why is an overflowing element count dangerous rather than merely wrong?

**Mathematical**

3. Compute the count and rank of `[4, 1, 5]`, `[7]`, `[3, 0, 2]`.
4. List every rank-2 shape with 12 elements.

**Programming**

5. What does `[2_usize, 3].iter().try_fold(1_usize, |n, &d| n.checked_mul(d))` return?

**Investigation**

6. Find the shapes of the parameters of a published network you know. Check that neighbouring layers connect.

::: details Answers
1. It is an empty product, and 1 is the value that leaves products unchanged.
2. A wrapped count could allocate too little memory for the indices the shape allows. Safe Rust would panic on access rather than corrupt memory, but far from the cause.
3. 20 and 3; 7 and 1; 0 and 3.
4. `[1,12] [2,6] [3,4] [4,3] [6,2] [12,1]`.
5. `Some(6)`.
6. Open-ended.
:::

## Completion criteria

- [ ] You can compute the rank and element count of any shape, including `[]` and shapes with zeros.
- [ ] You can explain the difference between reshape and transpose.
- [ ] You can explain `Vec`, slice, `usize` and `checked_mul`.

## Next

Continue to [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides).

New terms from this lesson: [shape](/glossary/s-z#shape), [element count](/glossary/d-f#element-count), [reshape](/glossary/n-r#reshape), [slice](/glossary/s-z#slice), [checked arithmetic](/glossary/a-c#checked-arithmetic).

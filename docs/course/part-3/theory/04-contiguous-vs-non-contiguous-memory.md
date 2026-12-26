---
track: theory
lesson: Part III · Theory lesson 4
status: available
prerequisites:
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
companions:
  - text: Building a Tensor Type
    link: /course/part-3/implementation/01-building-a-tensor-type
  - text: Tensor Indexing
    link: /course/part-3/implementation/02-tensor-indexing
---

# Contiguous vs Non-contiguous Memory

<LessonMeta />

Once strides describe a layout, you can change the description and leave the numbers alone. That is how a transpose of a million elements can cost almost nothing. The price is that elements are no longer side by side.

## Learning objectives

By the end of this lesson you should be able to:

- Define view, contiguous and non-contiguous.
- Explain transpose, selection and narrowing as changes of shape, strides and offset.
- Test a layout for contiguity by hand.
- Explain why a reshape sometimes must copy.
- Explain shared ownership with `Rc` and `Arc`, and Deriva's choice.

## 1. Views {#view}

::: info Definition — view
A **view** is a tensor that uses another tensor's storage, with its own shape, strides and offset.
:::

The name fits: the same data seen another way. Start with a `[3, 4]` tensor, strides `[4, 1]`, offset 0, whose cells hold 0 to 11.

| View | Shape | Strides | Offset | Elements |
| --- | --- | --- | --- | --- |
| Original | `[3, 4]` | `[4, 1]` | 0 | 0…11 |
| Transpose | `[4, 3]` | `[1, 4]` | 0 | 0, 4, 8, 1, 5, 9, … |
| Select row 1 | `[4]` | `[1]` | 4 | 4, 5, 6, 7 |
| Select column 1 | `[3]` | `[4]` | 1 | 1, 5, 9 |
| Narrow columns 1–2 | `[3, 2]` | `[4, 1]` | 1 | 1, 2, 5, 6, 9, 10 |

- **Transpose** swaps two axes: swap their sizes and strides. More generally, a **permutation** reorders all axes.
- **Select** fixes an index on one axis: add $i \cdot s_k$ to the offset and drop the axis.
- **Narrow** keeps a range of an axis: add $\text{start} \cdot s_k$ to the offset and shorten the axis.

Each costs the same for ten elements or ten million.

## 2. Contiguous {#contiguous}

::: info Definition — contiguous
A tensor is **contiguous** if its elements, in row-major order, occupy consecutive cells.
:::

*Contiguous* means "touching". The test compares the strides with those a fresh row-major tensor of that shape would have. Row 1 above is contiguous although its offset is 4. Column 1 is not: its elements are 4 apart.

**Axes of size 1 are ignored**: no step is ever taken along them, so their stride does not matter. **Empty tensors** count as contiguous.

Some libraries also use "contiguous" for column-major tensors. Here it always means row-major.

## 3. Why contiguity matters

- A contiguous tensor is an ordinary slice `&[f64]`. Loops over slices are simple, and the compiler can often process several elements per instruction.
- Neighbours share cache lines ([Memory Layout §6](/course/part-3/theory/03-memory-layout-and-strides#cache)).
- Other code, such as a GPU upload, usually expects one block.

A non-contiguous tensor needs the position formula for every element, or a copy into a new block. Copying costs one pass but may make later passes faster.

## 4. Why reshape sometimes copies {#reshape-copy}

Take the transpose above, with elements `0 4 8 1 5 9 2 6 10 3 7 11`, and reshape it to `[2, 6]`. The new first row is `0 4 8 1 5 9`, found in cells 0, 4, 8, 1, 5, 9. The steps are $+4, +4, -7, +4, +4$. No single stride produces them. So the elements must first be copied into row-major order.

Deriva's rule is simple: contiguous tensors reshape as views; others are copied first. (Some non-contiguous reshapes could also be views. We give up that saving for a simpler rule.)

## 5. Sharing and changing: a hazard {#aliasing}

Two tensors reading the same storage are **aliases**. If one could modify it, the other would change too. This causes real bugs in libraries with in-place operations, and is especially dangerous for automatic differentiation, which relies on saved values.

Deriva avoids it: **tensors are immutable**. Every operation creates a new tensor. The cost is an allocation per operation.

## 6. Rust: who owns the storage? {#ownership}

A Rust value normally has exactly one owner, and is freed when the owner goes away. Views break that pattern: which tensor should free the storage? The last one left, whichever that is.

### `Rc`: counted sharing {#rc}

`Rc<T>`, a reference-counted pointer, stores a value with a strong reference count. `Rc::clone` copies the pointer and increments the count. Dropping a strong handle decrements it. The value is dropped after the last strong handle goes away. Deriva’s tensor views use the thread-safe `Arc` pointer explained next.

### `Arc`: the same, safe across threads {#arc}

If two threads update a plain counter together, an update can be lost. `Arc<T>`, "atomically reference counted", uses **atomic** instructions, which complete as one indivisible step. Rust tracks this in the type system: a type is `Send` if it may move to another thread and `Sync` if it may be shared between threads. `Arc<[f64]>` is both; `Rc<[f64]>` is neither, and the compiler rejects attempts to send it.

### `Arc<[f64]>`: a shared slice

`Arc<[f64]>` points directly at the numbers. Because `[f64]` has no fixed size, the pointer also carries the length; that is called a **fat pointer**. `vec.into()` converts a `Vec<f64>`, which copies the numbers once into a block with room for the counters. The block cannot grow, which suits an immutable tensor.

## 7. The design decision {#decision}

| Design | Transpose | Clone | Threads | Complexity |
| --- | --- | --- | --- | --- |
| Owned `Vec<f64>`, always contiguous | Copies | Copies | Yes | Lowest |
| Borrowed views `&'a [f64]` | View | View | Yes | A lifetime on every view; awkward to store in a graph · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Rc<[f64]>` + strides | View | Cheap | No | Moderate |
| **`Arc<[f64]>` + strides (chosen)** | View | Cheap | Yes | Moderate |
| `Arc<Mutex<Vec<f64>>>` | View | Cheap | Yes | Locks on every read; aliasing returns |

We choose shared storage with strided views because broadcasting becomes a view with stride 0 and automatic differentiation can save tensors without copying their data. `Arc` lets Part V share tensors between threads. In the two recorded [clone runs](/course/part-3/practice/experiments#sharing-cost), cloning and dropping took 1.7 ns for `Rc<[f64]>`, 3.6–3.7 ns for `Arc<[f64]>`, and 41.4–41.8 ns for the full `Tensor`, which also clones two small vectors. Copying a million values into a separate `Vec` took 130,692–140,310 ns. These are single-threaded observations on the Apple M3.

The owned design is the right one when tensors are small or never transposed.

## 8. Where this appears in deep learning

Swapping axes or taking a basic slice can produce a view. PyTorch exposes this distinction with `view`, `reshape`, `is_contiguous` and `contiguous`. Its `reshape` may return a view or a copy, depending on the layout.

## Key ideas {#key-ideas}

- A view uses another tensor's storage with its own shape, strides and offset. Transpose swaps two axes' sizes and strides, select adds $i \cdot s_k$ to the offset and drops the axis, and narrow adds $\text{start} \cdot s_k$ to the offset and shortens the axis. Each costs the same for ten elements or ten million.
- A tensor is contiguous if its elements, in row-major order, occupy consecutive cells. The test compares its strides with those of a fresh row-major tensor of that shape, ignoring axes of size 1; empty tensors count as contiguous.
- A contiguous tensor is an ordinary slice `&[f64]`, so loops are simple and neighbours share cache lines. A non-contiguous tensor needs the position formula for every element, or a copy.
- Deriva reshapes contiguous tensors as views and copies others first, because the elements of a non-contiguous tensor may need steps that no single stride produces.
- Tensors are immutable: every operation creates a new tensor, so aliases that share storage cannot change each other's data.
- Storage is shared through `Arc<[f64]>`. The reference count drops the data after the last handle goes away, atomic counting makes it safe across threads, and broadcasting and automatic differentiation can reuse the data without copying it.

## Common misconceptions

- **"A transpose rearranges memory."** A view only swaps two sizes and two strides.
- **"A non-zero offset makes a tensor non-contiguous."** Contiguity is about the spacing of its elements.
- **"A small view uses little memory."** It keeps the *entire* shared storage alive.
- **"`Arc` makes data mutable across threads."** It shares read-only access. Mutation needs something more, such as `Mutex`.

## Knowledge check

**Conceptual**

1. Why does Deriva make tensors immutable?
2. Why does a size-1 axis not affect contiguity?

**Mathematical**

3. A `[2, 3, 4]` row-major tensor is permuted with axes `[2, 0, 1]`. Give the new shape and strides.
4. Is the view with shape `[2, 4]`, strides `[4, 1]`, offset 4 contiguous? And shape `[3, 1]`, strides `[4, 1]`?

**Programming**

5. Write the contiguity test as pseudocode.

**Investigation**

6. In the [Tensor Explorer](/visual-lab/tensor-explorer), find a slice that stays contiguous and one that does not.

::: details Answers
1. Views share storage, so a change through one would appear in all; saved values for differentiation would silently change.
2. No step is ever taken along it.
3. Shape `[4, 2, 3]`; strides `[1, 12, 4]`.
4. Yes: the expected strides are `[4, 1]`. No: ignoring the size-1 axis, the remaining stride is 4 but 1 is expected.
5. `expected = 1; for each axis from last to first: if size != 1 { if stride != expected return false; expected *= size }; return true`, after returning true for an empty tensor.
6. A range of rows stays contiguous; a partial range of columns does not (when there is more than one row).
:::

## Completion criteria

- [ ] You can write the shape, strides and offset of a transpose, selection and narrowing.
- [ ] You can decide whether a layout is contiguous.
- [ ] You can explain with an example why a reshape may have to copy.
- [ ] You can defend the choice of `Arc<[f64]>` against two alternatives.

## Next

Build it in [Building a Tensor Type](/course/part-3/implementation/01-building-a-tensor-type) and [Tensor Indexing](/course/part-3/implementation/02-tensor-indexing), or continue to [Broadcasting](/course/part-3/theory/05-broadcasting).

New terms from this lesson: [view](/glossary/s-z#view), [contiguous](/glossary/a-c#contiguous), [permutation](/glossary/n-r#permutation), [aliasing](/glossary/a-c#aliasing), [reference counting](/glossary/n-r#reference-counting), [Arc](/glossary/a-c#arc), [fat pointer](/glossary/d-f#fat-pointer).

---
track: theory
lesson: Part III · Theory lesson 6
status: available
prerequisites:
  - text: Tensor Shapes and Dimensions
    link: /course/part-3/theory/02-tensor-shapes-and-dimensions
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
companions:
  - text: Tensor Operations
    link: /course/part-3/implementation/03-tensor-operations
---

# Element-wise Operations

<LessonMeta />

The simplest tensor operations treat every position separately. They are also where Rust's iterators and operator traits earn their keep.

## Learning objectives

By the end of this lesson you should be able to:

- Define unary and binary element-wise operations.
- Distinguish the Hadamard product from matrix multiplication.
- Describe `exp`, `ln`, `tanh` and `relu`.
- Explain Rust iterators, `map`, `zip` and `collect`.
- Explain operator traits, and why Deriva has both `try_add` and `+`.

## 1. What they are {#element-wise}

::: info Definition — element-wise operation
An **element-wise** operation computes each output element from the input elements at the same index, and from nothing else.
:::

A **unary** operation has one operand, a **binary** one has two:

$$
C_i = f(A_i) \qquad\qquad C_i = f(A_i, B_i)
$$

Here $i$ stands for a whole index, such as $(i_0, i_1)$. The output has the operands' shape (after [broadcasting](/course/part-3/theory/05-broadcasting), if they differ).

They exist because a network alternates between mixing values (matrix products) and transforming each value separately. They are easy to run in parallel, since no position depends on another.

## 2. The Hadamard product {#hadamard}

Multiplying matching matrix entries gives the **Hadamard product**, also called the **Schur product**. In this course we write it as $\odot$ and use the same rule for tensors:

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \odot \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}
$$

It is *not* the matrix product $AB$, which is $\begin{bmatrix} 19 & 22 \\ 43 & 50\end{bmatrix}$ for the same matrices. In Deriva `*` and `try_mul` are Hadamard; `matmul` is the matrix product.

## 3. The functions we need {#functions}

| Function | Meaning | Output range | Derivative |
| --- | --- | --- | --- |
| $e^x$ (`exp`) | Exponential | $(0, \infty)$ | $e^x$ |
| $\ln x$ (`ln`) | The power of $e$ that gives $x$; needs $x > 0$ | All reals | $1/x$ |
| $\tanh x$ | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$, "hyperbolic tangent" | $(-1, 1)$ | $1 - \tanh^2 x$ |
| $\operatorname{relu}(x)$ | $\max(0, x)$, "rectified linear unit" | $[0, \infty)$ | $1$ if $x > 0$, $0$ if $x < 0$ |

$\tanh$ and relu are **activation functions**: they let a network represent more than straight lines. Part IV explains why. Relu has a corner at 0 ([Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist)); by convention we use slope 0 there.

Floating-point results can reach the endpoints of the mathematical ranges. For example, $\tanh 20$ can round to 1, and $e^{1000}$ overflows to infinity in `f64`.

## 4. Invalid values

With IEEE 754 floating-point arithmetic ([Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)), `1.0 / 0.0` gives positive infinity and `0.0 / 0.0` gives NaN. Rust’s `f64::ln` returns NaN for a negative input. Deriva returns `Err` for shape errors and leaves NaN or infinity visible when an operation produces one. The caller can then decide how to handle it.

## 5. Rust: iterators {#iterators}

An **iterator** produces values one at a time. The trait is small:

```rust
// Illustration
trait Iterator {
    type Item;
    fn next(&mut self) -> Option<Self::Item>;
}
```

`type Item` is an **associated type**: a type that each implementation chooses. `next` returns `Some(value)` until it runs out, then `None`.

| Method | Meaning |
| --- | --- |
| `slice.iter()` | Iterates over references to the elements |
| `.map(f)` | Applies `f` to each value |
| `.zip(other)` | Pairs values from two iterators, stopping at the shorter |
| `.fold(start, f)` | Combines all values into one |
| `.collect()` | Builds a collection, such as a `Vec` |

They are **lazy**: nothing runs until something such as `collect` asks for values. After optimisation they usually compile to the same code as a hand-written loop, and need no index, hence no bounds checks.

**`zip` stops at the shorter input.** That hides length mistakes, which is why the shape check must come first.

**Our own iterator.** Deriva’s strided tensor iterator follows the [odometer](/course/part-3/theory/03-memory-layout-and-strides#odometer). Implementing `next` gives us default methods such as `map` and `zip`. If it can report the exact remaining length, it can implement `ExactSizeIterator`. Consumers can use that information to reserve storage. The lifetime `'a` in `Iter<'a>` ties the iterator to its borrow of the tensor.

## 6. Rust: operator traits {#operators}

`a + b` is shorthand for a method of the trait `std::ops::Add`:

```rust
// Illustration
trait Add<Rhs = Self> {
    type Output;
    fn add(self, rhs: Rhs) -> Self::Output;
}
```

Giving your type a meaning for `+` is called **operator overloading**. We implement it for `&Tensor`, so operands are borrowed: `&a + &b` leaves both usable. An `impl Add for Tensor` would consume them.

### Why both `try_add` and `+`? {#try-and-operators}

Shapes may not match, so an addition can fail.

| Option | Problem |
| --- | --- |
| `Output = Result<Tensor, TensorError>` | `&(&a + &b)? * &c` is unreadable, and defeats the purpose of operators |
| Only `try_add` | Safe, but formulas become hard to read |
| Only `+`, which panics | A library that cannot report errors |
| **Both (chosen)** | Two ways to write the same thing |

`try_add` returns a `Result` for code that receives unknown shapes. `+` panics with the same message, for code whose shapes are fixed by construction, such as tests. It is the same bargain Rust makes with `slice.get(i)` and `slice[i]`. The `try_` prefix is the standard library's convention for a fallible version.

## 7. Where they are used in deep learning

Activations, adding biases, errors in a loss, optimizer updates, masks and normalisation.

## Key ideas {#key-ideas}

- An element-wise operation computes each output element from the input elements at the same index, and from nothing else. A unary one has one operand, a binary one two, and the output has the operands' shape after broadcasting.
- The Hadamard product $\odot$ multiplies matching entries and is not the matrix product $AB$. In Deriva `*` and `try_mul` are Hadamard; `matmul` is the matrix product.
- The element-wise functions needed are `exp`, `ln`, `tanh` and `relu`. Relu, $\max(0, x)$, has a corner at 0, where by convention we use slope 0.
- Deriva returns `Err` for shape errors and leaves NaN or infinity visible when an operation produces one.
- A Rust iterator produces values one at a time through `next`. Adapters such as `map` and `zip` are lazy, and because `zip` stops at the shorter input, the shape check must come first.
- `try_add` returns a `Result` for code that receives unknown shapes; `+`, implemented for `&Tensor`, panics with the same message for code whose shapes are fixed by construction.

## Common misconceptions

- **"`*` multiplies matrices."** Here it is the Hadamard product.
- **"Iterators are slower than index loops."** In optimised builds they are often equal or faster. Measure before deciding.
- **"NaN raises an error."** It propagates silently until something checks.
- **"`map` runs immediately."** It is lazy until consumed.

## Knowledge check

**Conceptual**

1. Why are element-wise operations easy to run in parallel?
2. Why does `zip` make an explicit shape check essential?

**Mathematical**

3. Compute $\operatorname{relu}$ of $[-2, 0, 3]$, and its derivative at each non-zero element.
4. Show that $\tanh(0) = 0$ and its slope there is $1$.

**Programming**

5. Using iterators, write an expression for the sum of the products of two slices.

**Investigation**

6. In a scratch project, add two `Vec<f64>` of a million values with an index loop and with `zip`. Time both in a release build.

::: details Answers
1. Each output depends only on its own position, so the order of work is irrelevant.
2. Unequal lengths would silently drop the extra elements.
3. $[0, 0, 3]$; slope 0 at $-2$ and 1 at $3$.
4. $(1 - 1)/(1 + 1) = 0$, and $1 - 0^2 = 1$.
5. `a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>()`.
6. Open-ended.
:::

## Completion criteria

- [ ] You can compute a Hadamard product and say how it differs from a matrix product.
- [ ] You can explain `map`, `zip`, `fold` and `collect`.
- [ ] You can explain what `impl Add for &Tensor` does, and why a `try_add` exists too.

## Next

Continue to [Reductions](/course/part-3/theory/07-reductions).

New terms from this lesson: [element-wise operation](/glossary/d-f#element-wise-operation), [Hadamard product](/glossary/g-m#hadamard-product), [iterator](/glossary/g-m#iterator), [associated type](/glossary/a-c#associated-type), [operator overloading](/glossary/n-r#operator-overloading).

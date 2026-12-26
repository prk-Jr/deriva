---
track: theory
lesson: Part I · Theory lesson 5
status: available
prerequisites:
  - text: The Chain Rule
    link: /course/theory/03-the-chain-rule
  - text: Partial Derivatives
    link: /course/theory/04-partial-derivatives
companions:
  - text: Numerical Gradients
    link: /course/implementation/02-numerical-gradients
  - text: Gradient Descent
    link: /course/implementation/03-gradient-descent
---

# Gradients

<LessonMeta />

A function of a million inputs has a million partial derivatives. Collected in order, they form one object, the **gradient**. It tells you the direction in which the function climbs fastest, so its opposite tells you how to descend. Training a neural network means computing a gradient and stepping against it, again and again. This lesson explains both halves.

## Learning objectives

By the end of this lesson you should be able to:

- Explain vectors, their length, unit vectors and the dot product.
- Define the gradient, and read $\nabla f$.
- Explain why the gradient points in the direction of steepest ascent.
- State the gradient descent update, and explain the learning rate and the stopping criteria.
- Derive when gradient descent on a quadratic converges, oscillates or diverges.
- Explain how Rust represents a vector: arrays, `Vec`, slices, iterators and mutable borrows.

## 1. Just enough vectors {#vectors}

A **vector** is an ordered list of numbers, $\mathbf{v} = (v_1, v_2, \dots, v_n)$. Bold type distinguishes it from a single number, which is called a **scalar**. Each number is a **component**, and $n$ is the vector's **dimension**. A vector has two useful readings: a *point* (a position on the map) and an *arrow* (a movement: this much east, that much north).

| Operation | Formula | Example with $\mathbf{a} = (3, 4)$, $\mathbf{b} = (2, -1)$ |
| --- | --- | --- |
| Add | $\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots)$ | $(5, 3)$ |
| Scale by $c$ | $c\,\mathbf{a} = (c\,a_1, \dots)$ | $2\mathbf{a} = (6, 8)$ |
| Length (Euclidean **norm**) | $\lVert \mathbf{a} \rVert = \sqrt{a_1^2 + \dots + a_n^2}$ | $\sqrt{9 + 16} = 5$ |
| Dot product | $\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + \dots + a_n b_n$ | $6 - 4 = 2$ |

The length formula is Pythagoras's theorem. A **unit vector** has length 1. Dividing a non-zero vector by its length gives a unit vector in the same direction: $(3, 4)/5 = (0.6, 0.8)$.

The **dot product** turns two vectors into one scalar. Geometrically,

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta
$$

where $\theta$ ("theta") is the angle between them. It measures agreement in direction: positive when they point broadly the same way, $0$ at a right angle, negative when they oppose. That is all the vector mathematics this lesson needs. Matrices and tensors come in Part III.

## 2. The gradient {#the-gradient}

::: info Definition — gradient
The **gradient** of $f : \mathbb{R}^n \to \mathbb{R}$ at a point $\mathbf{x}$ is the vector of its partial derivatives there:

$$
\nabla f(\mathbf{x}) = \left( \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n} \right)
$$
:::

The symbol $\nabla$ is called **nabla**; read $\nabla f$ as "grad f". Component $i$ answers "how fast does $f$ change if I nudge only input $i$?". The gradient has **one component per input**, so it has the same dimension as the point. It is not a single number, and it is not a function value.

For $f(x, y) = x^2 y + y^3$, [lesson 4](/course/theory/04-partial-derivatives#computing) found the parts, so $\nabla f = (2xy,\; x^2 + 3y^2)$ and $\nabla f(1, 2) = (4, 13)$. At every other point there is another gradient: one arrow per position, called a **gradient field**.

With one input, the gradient is a one-component vector holding the ordinary derivative.

## 3. Slope in any direction {#directional}

Partial derivatives give the slope due east and due north. What about north-east? Move a small distance $s$ along a unit vector $\mathbf{u}$, so the input changes by $s\,\mathbf{u}$. The [combined-change formula](/course/theory/04-partial-derivatives#combining) gives

$$
\Delta f \approx s \left( \frac{\partial f}{\partial x_1} u_1 + \dots + \frac{\partial f}{\partial x_n} u_n \right) = s \; \nabla f \cdot \mathbf{u}
$$

So the slope in direction $\mathbf{u}$, called the **directional derivative**, is the dot product $\nabla f \cdot \mathbf{u}$. At $(1, 2)$ in the direction $(0.6, 0.8)$ it is $4(0.6) + 13(0.8) = 12.8$.

## 4. Steepest ascent {#steepest-ascent}

Which direction climbs fastest? Use the geometric form of the dot product, with $\lVert \mathbf{u} \rVert = 1$:

$$
\nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert \cos\theta
$$

The length $\lVert \nabla f \rVert$ is fixed by where you stand. You control only $\theta$, the angle between your direction and the gradient.

| Direction | $\cos\theta$ | Slope |
| --- | --- | --- |
| Along the gradient | $1$ | $\lVert \nabla f \rVert$, the steepest ascent |
| At a right angle to it | $0$ | $0$: you are walking along a contour line |
| Against it | $-1$ | $-\lVert \nabla f \rVert$, the steepest descent |

Three facts follow, for a differentiable $f$ with a non-zero gradient:

1. The gradient points in the direction of **steepest ascent**.
2. Its length is the slope in that direction. At $(1, 2)$ above: $\sqrt{16 + 169} \approx 13.6$.
3. It is at a right angle to the contour line through the point.

The implementation lesson measures all three by moving a distance of $0.01$ in each direction.

::: warning A local statement
"Steepest" is true for an infinitesimally small step from *this* point. The gradient does not point at the minimum or the maximum. In a narrow valley it points almost straight at the valley wall.
:::

## 5. Why training needs the gradient

Training has a **loss** function $L(w_1, \dots, w_n)$: one number measuring how wrong the model is, depending on all its parameters. The goal is to find parameters that make it small. Three things make the gradient the right tool:

- **It answers every parameter's question at once**: which way should each one move, and how strongly does it matter?
- **Trying directions blindly is hopeless.** In a million dimensions there is no sensible way to sample directions. The gradient computes the best local one.
- **It can be cheap.** Finite differences need about $2n$ evaluations of $f$ for $n$ inputs. Reverse-mode automatic differentiation (Part II) gets all $n$ components for a small constant multiple of the cost of one evaluation.

A point where $\nabla f = \mathbf{0}$ is a **critical point**. It may be a **minimum** (a valley floor), a **maximum** (a peak) or a **saddle point** (up one way, down another). For $x^2 - y^2$ the origin is a saddle: gradient $(2x, -2y) = (0, 0)$, yet moving along $y$ goes down. A **local** minimum is the lowest point in its neighbourhood; a **global** minimum is the lowest anywhere.

## 6. Gradient descent {#gradient-descent}

If the negative gradient is the steepest way down, take a small step that way, look again, repeat:

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)
$$

- $\mathbf{x}_k$ is the point after $k$ steps. Here the subscript counts steps, not components.
- $\eta$ ("eta") is the **learning rate**, a positive number that converts gradient into distance moved. Being chosen by you rather than learned, it is a **hyperparameter**.
- The minus sign turns ascent into descent.

This is **gradient descent**. One step on $x^2 + 10y^2$ from $(10, 1)$ with $\eta = 0.04$: the gradient is $(20, 20)$, the step is $(-0.8, -0.8)$, and the new point is $(9.2, 0.2)$. The value falls from $110$ to $84.64 + 0.4 = 85.04$.

Because the step is $\eta$ *times the gradient*, steps shrink by themselves as the slope flattens. Watch it happen, and watch it fail, in the [Gradient Explorer](/visual-lab/gradient-explorer), also embedded here:

<GradientExplorer />

### When to stop {#stopping}

| Criterion | Meaning | Weakness |
| --- | --- | --- |
| Gradient is small: $\lVert\nabla f\rVert \le$ tolerance | Nearly flat | Also true at saddles and on plateaus; depends on the function's scale |
| Step budget used up | Enough effort spent | Says nothing about quality |
| A value is not finite | It diverged | Detects disaster late |
| Change in $f$ is small | Progress has stalled | A tiny learning rate also causes it |
| Change in $\mathbf{x}$ is small | Steps have become tiny | The same |

The implementation uses the first three. The word **converged** means "met the stopping tolerance". It does not mean "found the best possible answer".

## 7. The learning rate, exactly {#learning-rate}

For a quadratic we can work out precisely what each learning rate does. Take $f(x) = \frac{c}{2}x^2$ with $c > 0$. Then $f'(x) = cx$, and $c$, the rate at which the slope itself changes, is called the **curvature**. One update is

$$
x_{k+1} = x_k - \eta\, c\, x_k = (1 - \eta c)\, x_k
$$

Every step multiplies $x$ by the same factor $1 - \eta c$, so $x_k = (1 - \eta c)^k x_0$. The whole story is in the size of that factor:

| Learning rate | Factor $1 - \eta c$ | Behaviour |
| --- | --- | --- |
| $0 < \eta < 1/c$ | Between $0$ and $1$ | Slides smoothly to $0$ |
| $\eta = 1/c$ | $0$ | Lands on the minimum in one step |
| $1/c < \eta < 2/c$ | Between $-1$ and $0$ | Overshoots each time, but still converges |
| $\eta = 2/c$ | $-1$ | Bounces between $x_0$ and $-x_0$ forever |
| $\eta > 2/c$ | Below $-1$ | **Diverges**: each overshoot is bigger than the last |

**Why a large rate makes things worse, intuitively.** The gradient is only locally accurate. A long step leaves the region where it was valid and lands higher up the opposite wall, where the gradient is larger, so the next step is longer still.

### Two curvatures at once {#two-curvatures}

For $x^2 + 10y^2$ the gradient is $(2x, 20y)$. The components do not interact, so each has its own factor: $1 - 2\eta$ for $x$ and $1 - 20\eta$ for $y$. **One learning rate must serve both.** Stability requires $\eta < 2/20 = 0.1$, dictated by the steepest direction. But at $\eta = 0.09$, $x$ only shrinks by a factor of $0.82$ per step.

The ratio of the largest to the smallest curvature, here $20/2 = 10$, is the **condition number**. The larger it is, the slower plain gradient descent becomes. Rescaling inputs (*normalization*), momentum and Adam, all in Part IV, are responses to this problem.

For functions that are not quadratic, curvature varies from place to place, and $2/c$ with the local largest curvature is a guide rather than a guarantee.

## 8. Vectors in Rust {#rust}

The implementation lessons use these primitives. The snippets are illustrations, not project files.

### Arrays, `Vec` and slices {#slices}

| Type | What it is | Length known | Where the numbers live |
| --- | --- | --- | --- |
| `[f64; 3]` | An **array** | At compile time; part of the type | Inline, for example on the stack |
| `Vec<f64>` | A growable, **owned** list. The name is short for "vector". | At run time | On the **heap** (memory requested while running) |
| `&[f64]` | A **slice**: a borrowed view of consecutive numbers | At run time | Wherever the owner keeps them · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `&mut [f64]` | A slice through which you may modify the elements | At run time | Wherever the owner keeps them · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

A slice is just two machine words: an address and a length. It is called a slice because it can view part of a longer sequence, as `&v[1..3]` does. A function that takes `&[f64]` accepts arrays and `Vec`s alike: `&vec` converts to `&[f64]` automatically (a **deref coercion**), and `&[1.0, 2.0]` converts too (an *unsized coercion*).

**Why not `&Vec<f64>`?** It would reject arrays and gain nothing: Clippy's `ptr_arg` lint flags it. **Why not `[f64; N]`?** With a *const generic* `N` the compiler would check the dimension, and no heap would be needed, but model sizes are usually known only at run time. **Why not a tensor library such as `ndarray`?** Nothing here needs more than a list, and we build tensors ourselves in Part III.

Indexing (`x[i]`) is bounds-checked: an index past the end **panics** rather than reading other memory.

### Borrowing: `&` and `&mut` {#borrowing}

[References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) explains shared and exclusive borrows. Here the choice determines whether the caller keeps the original point or updates it in place.

There are two ways to design a function that produces a vector:

```rust
// Illustration
fn stepped(point: &[f64], gradient: &[f64], rate: f64) -> Vec<f64> { /* new Vec */ }
fn step(point: &mut [f64], gradient: &[f64], rate: f64) { /* changes point */ }
```

| Aspect | Return a new `Vec` | Modify through `&mut` |
| --- | --- | --- |
| Old value afterwards | Still available | Overwritten |
| Allocation | One per call | None |
| Reading the call site | `let next = stepped(&p, …)` | `step(&mut p, …)`: the `&mut` announces the change |
| Good for | Computing a result (a gradient) | Updating large state (model parameters) |

We return a `Vec` for gradients and use `&mut` for the update step.

### Iterators {#iterators}

An **iterator** produces items one at a time when asked. Iterators are **lazy**: building one does nothing until something consumes it.

| Code | Produces | Used for |
| --- | --- | --- |
| `v.iter()` | `&f64` for each element | Reading · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `v.iter_mut()` | `&mut f64` for each element | Modifying in place · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `.enumerate()` | `(index, item)` | Knowing which input we are on |
| `.zip(other)` | Pairs; **stops at the shorter** | Walking point and gradient together |
| `.map(closure)` | Transformed items | `v * v` for a norm |
| `.sum::<f64>()` | One total (a *consumer*) | Norms and dot products · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `.all(closure)` | `bool` | Checking that all values are finite |
| `.collect()` | A collection such as `Vec` | Storing results |
| `.windows(2)` | Overlapping pairs of neighbours (a slice method) | Testing that values decrease |

```rust
// Illustration: a dot product
let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
```

`zip` silently ignores extra elements, so code must check lengths itself. [Explicit type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) explains the syntax in `sum::<f64>()`. An indexed loop can express the same dot product if you enforce the length and index bounds yourself.

### Errors inside errors {#error-source}

When a gradient fails, the caller wants both the coordinate and the original cause. `map_err` adds the coordinate as the error leaves the loop: `result.map_err(|source| MyError { index, source })?`. See [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) for the `Error::source` contract.

## Key ideas {#key-ideas}

- A vector is an ordered list of numbers. Its length is $\lVert \mathbf{a} \rVert = \sqrt{a_1^2 + \dots + a_n^2}$, and the dot product $\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta$ measures agreement in direction.
- The gradient $\nabla f(\mathbf{x})$ is the vector of all partial derivatives at a point, with one component per input.
- The slope in the direction of a unit vector $\mathbf{u}$ is $\nabla f \cdot \mathbf{u}$. It is largest along the gradient, so the gradient points in the direction of steepest ascent, and its length is the slope in that direction.
- Gradient descent repeats $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)$. "Converged" means the stopping tolerance was met, not that the best answer was found.
- On $f(x) = \frac{c}{2}x^2$ each step multiplies $x$ by $1 - \eta c$: the method converges for $0 < \eta < 2/c$ and diverges for $\eta > 2/c$. With several curvatures, the steepest direction limits the learning rate.
- In Rust, a function that takes `&[f64]` accepts arrays and `Vec`s alike. The course returns a new `Vec` for gradients and uses `&mut` for the update step.

## Common misconceptions

- **"The gradient points to the minimum."** It points uphill, and its opposite is the locally steepest way down, which need not aim at the minimum.
- **"The gradient is a number."** It is a vector with one component per input. Its *length* is a number.
- **"A zero gradient means a minimum."** It may be a maximum or a saddle.
- **"A larger learning rate always trains faster."** Beyond a limit set by the curvature it diverges.
- **"If the loss goes down, the rate is optimal."** A rate that is far too small also decreases the loss, very slowly.
- **"Gradient descent finds the global minimum."** It finds whatever its starting point leads to.

## Knowledge check

**Conceptual**

1. Why is the gradient at a right angle to the contour line?
2. Why does plain gradient descent struggle when curvatures differ greatly?
3. Give a point at which the gradient is zero but which is not a minimum.

::: details Answers
1. Along a contour the function does not change, so the directional derivative $\nabla f \cdot \mathbf{u}$ is $0$, which for non-zero vectors means a right angle.
2. The steepest direction limits the learning rate, and that rate is too small for rapid progress along the shallow direction.
3. The origin for $x^2 - y^2$ (a saddle), or for $-x^2 - y^2$ (a maximum).
:::

**Mathematical**

4. For $f(x, y) = x^2 + xy + y^2$ find $\nabla f(1, 2)$, its length, and the directional derivative along $(0.6, 0.8)$.
5. For $f(x) = 5x^2$, what is the curvature, and which learning rates converge?
6. Take one gradient-descent step on $f(x, y) = x^2 + xy + y^2$ from $(1, 2)$ with $\eta = 0.1$. Did $f$ fall?
7. For $x^2 + 100y^2$: what is the condition number, and what is the stability limit?

::: details Answers
4. $\nabla f = (2x + y,\; x + 2y) = (4, 5)$; length $\sqrt{41} \approx 6.403$; directional derivative $2.4 + 4 = 6.4$, just below the maximum possible.
5. $5x^2 = \frac{10}{2}x^2$, so $c = 10$. It converges for $0 < \eta < 0.2$.
6. $(1, 2) - 0.1(4, 5) = (0.6, 1.5)$. $f$ goes from $7$ to $0.36 + 0.9 + 2.25 = 3.51$. Yes.
7. Curvatures $2$ and $200$, so the condition number is $100$ and the limit is $2/200 = 0.01$.
:::

**Programming**

8. Write `dot(a: &[f64], b: &[f64]) -> f64` with iterators. What happens when the lengths differ, and what should it do?
9. Why does the update step take `&mut [f64]` rather than `&mut Vec<f64>`?

::: details Answers
8. ```rust
   fn dot(a: &[f64], b: &[f64]) -> f64 {
       assert_eq!(a.len(), b.len(), "vectors must have the same length");
       a.iter().zip(b).map(|(x, y)| x * y).sum()
   }
   ```
   Without the check, `zip` would silently drop the extra elements.
9. It changes the numbers, never how many there are. A slice accepts arrays and parts of vectors too.
:::

**Investigation**

10. Predict the behaviour of gradient descent on $x^2 + 10y^2$ with $\eta = 0.05$, for $x$ and $y$ separately. Check it in the [implementation lesson](/course/implementation/03-gradient-descent).

## Completion criteria

You have finished this lesson when you can:

- [ ] Compute a gradient, its length, and a directional derivative.
- [ ] Argue from $\lVert\nabla f\rVert\cos\theta$ that the gradient points along the steepest ascent.
- [ ] Write the gradient descent update and explain each symbol.
- [ ] Derive the factor $1 - \eta c$ and the limit $\eta < 2/c$.
- [ ] Explain slices, `Vec`, `&mut` and lazy iterators, and choose between them.

## Next

Continue to [Numerical Gradients](/course/implementation/02-numerical-gradients) to turn the finite-difference routine into a gradient estimator.

New terms from this lesson: [vector](/glossary/s-z#vector), [scalar](/glossary/s-z#scalar), [norm](/glossary/n-r#norm), [unit vector](/glossary/s-z#unit-vector), [dot product](/glossary/d-f#dot-product), [gradient](/glossary/g-m#gradient), [directional derivative](/glossary/d-f#directional-derivative), [steepest ascent](/glossary/s-z#steepest-ascent), [loss](/glossary/g-m#loss), [critical point](/glossary/a-c#critical-point), [saddle point](/glossary/s-z#saddle-point), [gradient descent](/glossary/g-m#gradient-descent), [learning rate](/glossary/g-m#learning-rate), [hyperparameter](/glossary/g-m#hyperparameter), [curvature](/glossary/a-c#curvature), [condition number](/glossary/a-c#condition-number), [convergence](/glossary/a-c#convergence), [divergence](/glossary/d-f#divergence), [slice](/glossary/s-z#slice), [Vec](/glossary/s-z#vec), [iterator](/glossary/g-m#iterator), [borrow](/glossary/a-c#borrow).

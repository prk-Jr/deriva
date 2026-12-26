---
track: theory
lesson: Part III · Theory lesson 8
status: available
prerequisites:
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
  - text: Reductions
    link: /course/part-3/theory/07-reductions
companions:
  - text: Matrix Multiplication
    link: /course/part-3/implementation/05-matrix-multiplication
---

# Matrix Multiplication

<LessonMeta />

Most of the arithmetic in a neural network is matrix multiplication. This lesson explains what it computes, why it is defined that way, what it costs, and why the order of three loops can change the running time several times over.

## Learning objectives

By the end of this lesson you should be able to:

- Compute a matrix product by hand and state its shape rule.
- Explain the product as many dot products, and as a linear layer.
- State which algebraic laws hold and which do not.
- Count its operations.
- Predict how each loop order moves through memory.
- Derive the gradients of a matrix product.

## 1. The dot product {#dot-product}

::: info Definition — dot product
The **dot product** of two vectors of equal length multiplies matching elements and adds the results: $\mathbf{u} \cdot \mathbf{v} = \sum_p u_p v_p$.
:::

$[1, 2, 3] \cdot [7, 9, 11] = 7 + 18 + 33 = 58$. It is a weighted sum: the second list says how much each element of the first counts. A neuron computes exactly that.

## 2. The matrix product {#definition}

::: info Definition — matrix multiplication
For $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$, the product $C = AB \in \mathbb{R}^{m \times n}$ has elements

$$
C_{ij} = \sum_{p=0}^{k-1} A_{ip} B_{pj}
$$
:::

$C_{ij}$ is the dot product of **row** $i$ of $A$ with **column** $j$ of $B$. The index $p$ runs over the shared, **inner** size and disappears.

$$
\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}
\begin{bmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{bmatrix}
=
\begin{bmatrix} 58 & 64 \\ 139 & 154 \end{bmatrix}
$$

<figure style="margin: 1.5rem 0">
  <svg data-tensor-diagram="matrix-product" viewBox="0 0 340 236" role="img" aria-labelledby="matrix-product-title matrix-product-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="matrix-product-title">One element of a matrix product: row 1 of A times column 0 of B</title>
    <desc id="matrix-product-desc">A is 2 by 3 with rows 1, 2, 3 and 4, 5, 6. B is 3 by 2 with rows 7, 8; 9, 10; 11, 12. C equals A times B is 2 by 2 with rows 58, 64 and 139, 154. Row 1 of A and column 0 of B are highlighted, and so is C row 1 column 0, which is 4 times 7 plus 5 times 9 plus 6 times 11, which is 139. The inner size 3 is summed over and disappears.</desc>
    <rect x="140" y="6" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="156.0" y="27.0" text-anchor="middle" font-size="15" fill="currentColor">7</text>
    <rect x="172" y="6" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="188.0" y="27.0" text-anchor="middle" font-size="15" fill="currentColor">8</text>
    <rect x="140" y="38" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="156.0" y="59.0" text-anchor="middle" font-size="15" fill="currentColor">9</text>
    <rect x="172" y="38" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="188.0" y="59.0" text-anchor="middle" font-size="15" fill="currentColor">10</text>
    <rect x="140" y="70" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="156.0" y="91.0" text-anchor="middle" font-size="15" fill="currentColor">11</text>
    <rect x="172" y="70" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="188.0" y="91.0" text-anchor="middle" font-size="15" fill="currentColor">12</text>
    <rect x="36" y="112" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="52.0" y="133.0" text-anchor="middle" font-size="15" fill="currentColor">1</text>
    <rect x="68" y="112" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="84.0" y="133.0" text-anchor="middle" font-size="15" fill="currentColor">2</text>
    <rect x="100" y="112" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116.0" y="133.0" text-anchor="middle" font-size="15" fill="currentColor">3</text>
    <rect x="36" y="144" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="52.0" y="165.0" text-anchor="middle" font-size="15" fill="currentColor">4</text>
    <rect x="68" y="144" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="84.0" y="165.0" text-anchor="middle" font-size="15" fill="currentColor">5</text>
    <rect x="100" y="144" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116.0" y="165.0" text-anchor="middle" font-size="15" fill="currentColor">6</text>
    <rect x="140" y="112" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="156.0" y="133.0" text-anchor="middle" font-size="15" fill="currentColor">58</text>
    <rect x="172" y="112" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="188.0" y="133.0" text-anchor="middle" font-size="15" fill="currentColor">64</text>
    <rect x="140" y="144" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="156.0" y="165.0" text-anchor="middle" font-size="15" fill="currentColor">139</text>
    <rect x="172" y="144" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="188.0" y="165.0" text-anchor="middle" font-size="15" fill="currentColor">154</text>
    <g font-size="14" fill="currentColor">
      <text x="212" y="40">B · [3, 2]</text>
      <text x="36" y="104">A · [2, 3]</text>
      <text x="212" y="134">C = AB · [2, 2]</text>
      <text x="212" y="166">highlighted: C₁₀</text>
      <text x="170" y="204" text-anchor="middle">C₁₀ = 4·7 + 5·9 + 6·11 = 139</text>
      <text x="170" y="226" text-anchor="middle" font-size="13">the inner 3 is summed away; 2 and 2 remain</text>
    </g>
  </svg>
  <figcaption>Place B above C and A to its left: each element of C sits where its row of A meets its column of B.</figcaption>
</figure>

**Shape rule:** `[m, k]` times `[k, n]` gives `[m, n]`. The inner sizes must match and vanish; the outer ones remain. They must be *equal*: size 1 does not stretch here.

### Why this definition? {#why-this-definition}

A matrix describes a linear function: $\mathbf{y} = B\mathbf{x}$ makes each output a weighted sum of the inputs. Applying $B$ and then $A$ is again such a function, and its matrix is exactly $AB$. The definition is *function composition* written with numbers.

## 3. Laws {#laws}

| Law | Holds? |
| --- | --- |
| Associative: $(AB)C = A(BC)$ | Yes (in exact arithmetic) |
| Distributive: $A(B + C) = AB + AC$ | Yes (in exact arithmetic) |
| Commutative: $AB = BA$ | **No**; the shapes may not even allow both |
| Identity: $AI = IA = A$ | Yes; $I$ has ones on its diagonal, zeros elsewhere |
| Transpose: $(AB)^\top = B^\top A^\top$ | Yes; note the reversed order |

$A^\top$, "A transpose", exchanges rows and columns: $(A^\top)_{ij} = A_{ji}$. The last law follows directly:

$$
(AB)_{ji} = \sum_p A_{jp}B_{pi} = \sum_p (B^\top)_{ip}(A^\top)_{pj}
$$

## 4. A linear layer {#linear-layer}

A batch of $N$ examples with $k$ features each is $X \in \mathbb{R}^{N \times k}$. With weights $W \in \mathbb{R}^{k \times n}$ and bias $\mathbf{b} \in \mathbb{R}^n$,

$$
Y = XW + \mathbf{b} \in \mathbb{R}^{N \times n}
$$

Each output is a dot product of an example with one column of weights, plus a bias that [broadcasts](/course/part-3/theory/05-broadcasting) over the batch.

## 5. Cost {#cost}

There are $mn$ outputs, each a sum of $k$ products: $mnk$ multiplications and about as many additions, so roughly $2mnk$ **floating-point operations** ("flops"). For square matrices that is $2n^3$, written $O(n^3)$, "order n cubed": doubling $n$ multiplies the work by 8. The data is only $3n^2$ numbers, so each number is used many times. That reuse is why caches matter so much here.

[Strassen’s 1969 algorithm](https://doi.org/10.1007/BF02165411) multiplies square matrices of size $n = 2^k$ using $7^k = n^{\log_2 7}$ scalar multiplications. The exponent is about 2.81. It performs additional additions, and its rounding-error bounds and practical speed depend on how it is implemented. Deriva uses the classical product.

## 6. Six loop orders {#loop-orders}

The definition is three nested loops over $i$, $j$, $p$. The additions into each $C_{ij}$ can happen in any of six loop orders with the same algebraic result. They differ in how the *innermost* loop moves through row-major memory:

| Order (outer to inner) | Inner loop over | Step in $A$ | Step in $B$ | Step in $C$ |
| --- | --- | --- | --- | --- |
| i, j, p | $p$ | 1 | **n** | 0 |
| i, p, j | $j$ | 0 | 1 | 1 |
| j, p, i | $i$ | **k** | 0 | **n** |

(Each remaining order has the same inner loop as one of these.)

- **i, j, p** is the definition: a dot product. It jumps a whole row of $B$ at every step, touching a new cache line each time when rows are long.
- **i, p, j** multiplies one number $A_{ip}$ by row $p$ of $B$ and adds it to row $i$ of $C$. Everything is consecutive. There is also no chain of dependent additions, so the compiler can process several elements per instruction.
- **j, p, i** jumps in both $A$ and $C$.

We measure all three in [Memory Layout Experiments](/course/part-3/practice/experiments#loop-order). Deriva uses **i, p, j**.

**What comes later.** For large matrices even i, p, j reloads $B$ from memory for every row of $A$. **Blocking** works on tiles that fit in the cache. Part V covers it, along with threads and BLAS (*Basic Linear Algebra Subprograms*, a standard interface with heavily tuned implementations). Adopting BLAS now would hide what we want to learn.

## 7. The gradients of a product {#gradients}

Let $L$ be a scalar loss depending on $C = AB$, and let $G$ hold its derivatives: $G_{ij} = \frac{\partial L}{\partial C_{ij}}$. What is $\frac{\partial L}{\partial A_{ip}}$?

$A_{ip}$ contributes to every element in row $i$ of $C$: $C_{ij}$ contains the term $A_{ip} B_{pj}$, so $\frac{\partial C_{ij}}{\partial A_{ip}} = B_{pj}$. Adding the effects of all paths:

$$
\frac{\partial L}{\partial A_{ip}} = \sum_j G_{ij} B_{pj} = \sum_j G_{ij} (B^\top)_{jp} = (G B^\top)_{ip}
$$

In the same way, $B_{pj}$ contributes to every element in column $j$ of $C$:

$$
\frac{\partial L}{\partial B_{pj}} = \sum_i A_{ip} G_{ij} = (A^\top G)_{pj}
$$

$$
\boxed{\;\frac{\partial L}{\partial A} = G B^\top \qquad \frac{\partial L}{\partial B} = A^\top G\;}
$$

**Shape check:** $G$ is `[m, n]`, $B^\top$ is `[n, k]`, so $GB^\top$ is `[m, k]`, the shape of $A$. $A^\top$ is `[k, m]`, so $A^\top G$ is `[k, n]`, the shape of $B$. When the sizes are all different, no other order of these factors fits. With square matrices the shapes cannot catch a mistake, which is why gradient checks use rectangular ones too.

## Rust: loops without indices {#chunks}

The implementation works on flat slices. `a.chunks_exact(k)` yields consecutive pieces of length `k`, one per row. `chunks_exact_mut` yields mutable pieces. The iterator leaves a shorter remainder out of the chunks so every chunk has the same length. A chunk size of zero panics, so zero sizes are handled first. Direct indexing with `a[i * k + p]` would also work, but would repeat the row-offset arithmetic in the source.

## Key ideas {#key-ideas}

- $C = AB$ has elements $C_{ij} = \sum_{p=0}^{k-1} A_{ip} B_{pj}$: the dot product, or weighted sum, of row $i$ of $A$ with column $j$ of $B$. `[m, k]` times `[k, n]` gives `[m, n]`, and the inner sizes must be equal.
- The definition is function composition written with numbers. In exact arithmetic the product is associative and distributive; it is not commutative, and $(AB)^\top = B^\top A^\top$.
- A linear layer computes $Y = XW + \mathbf{b}$: each output is a dot product of an example with one column of weights, plus a bias that broadcasts over the batch.
- The product costs roughly $2mnk$ flops, $O(n^3)$ for square matrices, while the data is only $3n^2$ numbers, so each number is reused many times.
- The six loop orders give the same algebraic result but move through memory differently. Deriva uses i, p, j, whose inner loop is consecutive in $B$ and $C$.
- The gradients are $\frac{\partial L}{\partial A} = G B^\top$ and $\frac{\partial L}{\partial B} = A^\top G$, and the shapes confirm the order of the factors.

## Common misconceptions

- **"Matrix multiplication multiplies matching elements."** That is the [Hadamard product](/course/part-3/theory/06-element-wise-operations#hadamard).
- **"$AB = BA$."** Almost never.
- **"Same number of operations means same time."** Memory access can dominate.
- **"The gradient of $A$ is $B$."** It is $GB^\top$.

## Knowledge check

**Conceptual**

1. Why do the inner sizes have to match?
2. Why can the order i, p, j be faster than i, j, p?

**Mathematical**

3. Compute $\begin{bmatrix} 1 & 2 \\ 0 & 1\end{bmatrix}\begin{bmatrix} 3 & 0 \\ 1 & 1\end{bmatrix}$ and the product in the other order.
4. How many flops does a `[64, 784]` by `[784, 128]` product need?
5. $A$ is `[1, 2]`, $B$ is `[2, 1]`, and $G = [[1]]$. Give both gradients in terms of $A$ and $B$.

**Programming**

6. Write the i, p, j loops over flat row-major slices.

**Investigation**

7. $A$ is `[10, 1000]`, $B$ is `[1000, 10]`, $C$ is `[10, 1000]`. Count multiplications for $(AB)C$ and $A(BC)$. What does that suggest about associativity?

::: details Answers
1. Each output is a dot product of a row of $A$ and a column of $B$, which must have equal lengths.
2. Its inner loop moves by one element in both $B$ and $C$, so it uses whole cache lines, and its additions are independent.
3. $\begin{bmatrix} 5 & 2 \\ 1 & 1\end{bmatrix}$ and $\begin{bmatrix} 3 & 6 \\ 1 & 3\end{bmatrix}$.
4. About $2 \cdot 64 \cdot 784 \cdot 128 = 12{,}845{,}056$.
5. $\partial L/\partial A = B^\top$ and $\partial L / \partial B = A^\top$.
6. `for i in 0..m { for p in 0..k { for j in 0..n { c[i*n + j] += a[i*k + p] * b[p*n + j]; } } }`
7. $(AB)C$: $100{,}000 + 100{,}000 = 200{,}000$. $A(BC)$: $10{,}000{,}000 + 10{,}000{,}000 = 20{,}000{,}000$. Equal results, a hundred times the work: the order of evaluation matters.
:::

## Completion criteria

- [ ] You can multiply two matrices by hand and state the shape rule.
- [ ] You can show that $(AB)^\top = B^\top A^\top$.
- [ ] You can describe the memory steps of three loop orders.
- [ ] You can derive both gradients from the definition.

## Next

Continue to [Numerical Precision in Tensor Computing](/course/part-3/theory/09-numerical-precision-in-tensor-computing).

New terms from this lesson: [dot product](/glossary/d-f#dot-product), [matrix multiplication](/glossary/g-m#matrix-multiplication), [transpose](/glossary/s-z#transpose), [flop](/glossary/d-f#flop), [loop order](/glossary/g-m#loop-order), [blocking](/glossary/a-c#blocking).

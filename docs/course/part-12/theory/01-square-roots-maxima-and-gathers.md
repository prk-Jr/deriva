---
track: theory
lesson: Part XII · Theory lesson 1
status: available
prerequisites:
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
  - text: Embeddings
    link: /course/part-10/theory/02-embeddings
  - text: Loss Functions
    link: /course/part-4/theory/05-loss-functions
companions:
  - text: New Autograd Operations
    link: /course/part-12/implementation/01-new-autograd-operations
  - text: Losses from the New Operations
    link: /course/part-12/implementation/02-losses-from-the-new-operations
---

# Square Roots, Maxima and Gathers

<LessonMeta />

Until now the course built a square root, a maximum and a row selection out of operations the engine already had. This lesson gives each of them its own derivative rule:

- a **square root**, `sqrt`;
- an element-wise **maximum** and a **maximum along an axis**;
- a **gather** that copies chosen slices.

Each derivative is easy where the function is smooth. Each function also has a **corner**: zero for the square root, a tie for the maximum, a repeated index for gather. At a corner a rule must be chosen, and this lesson says which, and why.

## Learning objectives

- Explain why Part XII adds operations to the engine instead of composing them, and what that costs.
- Derive the gradient of $\sqrt x$, and say what happens at $0$, at $-0.0$ and for negative $x$.
- Derive the gradients of $\max(a,b)$ and of a maximum along an axis, and justify the rule at a tie.
- Define gather and scatter-add, and compute a gather's gradient with repeated indices.
- Use gather for an embedding lookup and for the cross-entropy pick, and compare the costs with a one-hot product.
- Explain why log-sum-exp may treat its maximum as a constant.

## 1. Why new operations now {#t1-why}

Three earlier parts needed one of these functions and built it from what existed:

- **Part IV's** [`log_softmax`](/course/part-4/theory/05-loss-functions#cross-entropy) subtracts the row maximum as a *constant*.
- **Part IX** [selects patches](/course/part-9/theory/04-convolution-as-matrix-multiplication) with constant 0/1 matrices, and its theory builds max pooling from an argmax mask.
- **Part X** [selects rows](/course/part-10/theory/02-embeddings#one-hot-product) with one-hot products and computes $1/\sqrt{v+\varepsilon}$ as $\exp(-\tfrac12\ln(v+\varepsilon))$.

Those constructions are exact and their gradients were verified. But each has a price:

- **Wasted work.** A one-hot embedding lookup multiplies a $[T, V]$ matrix of mostly zeros by the $[V, d]$ table, $TVd$ multiply-adds, to copy $Td$ numbers.
- **Spreading NaN.** In that product, a NaN in table row $r$ reaches *every* output row through $0\cdot\text{NaN} = \text{NaN}$, in the columns where row $r$ holds it, even for tokens that never chose row $r$.
- **Two transcendental functions** (`exp` and `ln`) where one correctly rounded square root would do.

So Part XII adds the operations. The engine records every operation in an enum, `Op`, that is private to the tensor crate. Its `match` in the backward pass lists one rule per variant. No other crate can add a variant, so the lesson prints complete new versions of `ops.rs`, `autograd.rs` and `backward.rs`, exactly as [Part VII](/course/part-7/implementation/06-integrated-training-engine#training-replacements) reprinted the last two. Every existing line stays. Earlier parts keep the versions they print, and only lessons from Part XII on see the new ones.

A different design would make the engine open: a public trait for "an operation with a backward rule" that any crate could implement. That would end the reprints, but it would add dynamic dispatch, a public contract every future operation must follow, and rules that no longer sit in one `match`. The course keeps the closed enum.

## 2. The square root {#t1-sqrt}

For $x > 0$, $y = \sqrt x$ has the derivative

$$\frac{dy}{dx} = \frac{1}{2\sqrt x} = \frac{1}{2y}.$$

Saving the *result* $y$ makes the backward pass one division: the gradient sent back is $g/(2y)$. `Exp` and `Tanh` already save their results for the same reason.

**The corners.**

- **At $x = 0$** the slope is infinite. The tangent to $\sqrt x$ at 0 is vertical. The rule gives $g/0 = \pm\infty$, with the sign of $g$.
- **At $x = 0$ with $g = 0$** the rule gives $0/0 = \text{NaN}$. That happens, for example, when the square root feeds a branch that the loss ignores. A library could special-case it and return 0. The course does not, for the same reason Part III let $\infty\cdot0$ be NaN in relu: a singularity that is hidden is harder to find than one that shows.
- **At $x = -0.0$**: IEEE 754 defines $\sqrt{-0.0} = -0.0$, so $2y$ is $-0.0$ and $g/(2y)$ would be $-\infty$, a slope pointing the wrong way. The rule uses $|y|$ instead, so $-0.0$ is treated as the same point as $+0$. Part III's `ln_domain` does the same for `ln`.
- **For $x < 0$** the value is NaN, and so is the gradient, because $g/(2\cdot\text{NaN})$ is NaN.

Batch normalization (theory lesson 5) takes $\sqrt{\sigma^2+\varepsilon}$ with $\varepsilon > 0$, so it never meets these corners. The rules still have to be right for everyone else.

## 3. The element-wise maximum {#t1-maximum}

$m = \max(a, b)$, element by element and with broadcasting. Away from ties, the larger operand passes the gradient on and the smaller gets nothing:

$$\frac{\partial m}{\partial a} = \begin{cases}1 & a > b\\ 0 & a < b\end{cases},\qquad \frac{\partial m}{\partial b} = 1 - \frac{\partial m}{\partial a}.$$

**At a tie**, $a = b$, the function has a corner: increasing $a$ raises $m$, decreasing it does not. Any slope between 0 and 1 is a [subgradient](/glossary/s-z#subgradient). The course gives **half to each side**, for three reasons:

1. It is symmetric: $\max(a, b)$ and $\max(b, a)$ differentiate the same way.
2. The two halves add up to $g$, as away from ties.
3. It is exactly what a central finite difference measures at a tie: $\big(\max(a+h, a) - \max(a-h, a)\big)/2h = (a + h - a)/2h = \tfrac12$.

**NaN.** If either operand is NaN, the value is NaN and *both* operands receive a NaN gradient. `f64::max(NaN, 1.0)` returns `1.0`, so the forward pass must test for NaN first. The same trap appeared in [Part VI's Metal shaders](/course/part-6/theory/06-gpu-kernels), where `max(NaN, 0.0)` returned 0.

`maximum(x, 0)` is relu with a different slope at 0: ½ instead of relu's 0. Neither is wrong. Each is a convention at a point where the derivative does not exist, and the tests state the convention so that nobody relies on a different one by accident.

## 4. The maximum along an axis {#t1-max-axis}

`max_axis` reduces each **lane**, the elements met by moving along one axis while all other indices stay fixed, to its largest element. The gradient of a lane's maximum goes to the position that holds it.

**$k$ tied maxima** share the gradient equally, $g/k$ each. Two other rules are common:

- **All of $g$ to the first maximum**, which is what a maximum that returns an index does. It depends on the order of the elements.
- **All of $g$ to every tied maximum.** Then the lane's gradients add up to $kg$.

The even split is symmetric and keeps the sum equal to $g$. Raising every tied element by the same small $h$ raises the maximum by exactly $h$, and the split gives that change.

Be honest about finite differences here: raising *one* of $k$ tied elements by $h$ changes the maximum by $h$, and lowering it changes nothing. So the central difference for that one element is ½, whatever $k$ is. For $k = 2$ that agrees with $g/k$. For $k = 3$ it gives ½ against the rule's ⅓. No single number is "the" derivative at a corner. The course picks the rule that keeps the sum, and its finite-difference tests stay away from ties.

**Other corners:**

- **A NaN anywhere in a lane** makes the maximum NaN, as in Part III's reduction, and every element of that lane gets a NaN gradient.
- **A lane of all $-\infty$** is a $k$-way tie, and each element gets $g/k$.
- **An empty axis** has no maximum and is an error.

## 5. Gather and scatter-add {#t1-gather}

`gather(axis, indices)` returns the slices of a tensor at the given positions along one axis, in the given order. Slice $k$ of the result is slice $\text{indices}[k]$ of the input. An index may appear several times, or not at all. On a $[4, 2]$ table, `gather(0, [2, 0, 2])` returns rows 2, 0, 2: a $[3, 2]$ matrix.

The name has more than one meaning in libraries. This is NumPy's `take` with an axis, or PyTorch's `index_select`. PyTorch's own `gather` is different: it takes a whole tensor of indices, one per output element.

**The gradient.** Each output slice is a copy of one input slice, so the gradient flows back along the same copies. Input slice $r$ receives the sum of the output gradients of every position that chose $r$:

$$\frac{\partial L}{\partial X_r} = \sum_{k\,:\,\text{indices}[k] = r} G_k.$$

That operation is called **scatter-add**. Start from zeros of the input's shape, and for each $k$ *add* $G_k$ into slice $\text{indices}[k]$.

- **Repeated indices accumulate.** Writing instead of adding would keep only the last contribution. This is the same accumulation as at a node with several consumers in [Part II](/course/part-2/theory/09-gradient-accumulation).
- **Unchosen slices get exactly 0.**
- **A NaN in an unchosen slice stays there**, unlike the one-hot product.

| | One-hot product | Gather |
| --- | --- | --- |
| Forward, embedding of $T$ tokens from a $[V, d]$ table | $TVd$ multiply-adds | $Td$ copies |
| Backward | two matrix products, $O(TVd)$ | a zero $[V, d]$ tensor plus $Td$ additions, $O(Vd + Td)$ |
| NaN in table row $r$ | reaches every output row (in its columns) | reaches only outputs that chose $r$ |

**Bit for bit.** For finite values the two give the same numbers. $0\cdot x$ is $\pm0$ and adding zeros is exact. The one exception is a chosen $-0.0$: a sum that starts at $+0.0$ turns it into $+0.0$, while gather copies it. With repeated indices the gradients may differ in the last bits, because the two methods add in different orders.

### The cross-entropy pick {#t1-pick}

Softmax cross-entropy needs one entry per row of the $[B, C]$ log-probabilities: entry $(i, y_i)$, where $y_i$ is row $i$'s label. Part IV multiplied by a one-hot matrix and summed $BC$ numbers. Gather selects whole slices, so view the matrix as one axis of $BC$ entries. In row-major order, entry $(i, c)$ sits at position $i\cdot C + c$. Gathering positions $i\cdot C + y_i$ picks exactly the $B$ entries needed:

$$\text{rows } [0.5, -1.25, 2.0],\ [3.0, 0.0, -0.5],\ \text{labels } [2, 0] \;\Rightarrow\; \text{positions } [2, 3] \;\Rightarrow\; [2.0, 3.0].$$

The gradient is $-1/B$ at those $B$ positions and 0 elsewhere. That is exactly what the one-hot product gives, so the two losses have **bit-identical gradients**. Their values may differ in the last bits: Part IV sums $BC$ terms, most of them $0\cdot x$, and the pick sums $B$, so pairwise summation groups them differently.

## 6. Log-sum-exp with a differentiable max {#t1-logsumexp}

$\log\sum_j e^{x_j}$ overflows for large $x_j$. The stable form subtracts the row maximum $m$:

$$\log\sum_j e^{x_j} = m + \log\sum_j e^{x_j - m}.$$

Part IV treated $m$ as a constant. With `max_axis`, $m$ can now be part of the graph. Does that change the gradient? In exact arithmetic, no. The derivative of the right-hand side with respect to $m$ is

$$1 - \frac{\sum_j e^{x_j - m}}{\sum_j e^{x_j - m}} = 0,$$

so whatever flows through $m$ cancels. In floating point the cancellation leaves a few units in the last place. The test in [Losses from the New Operations](/course/part-12/implementation/02-losses-from-the-new-operations#l2-tests) measured less than $10^{-15}$ on its example. Keeping $m$ in the graph therefore buys nothing and costs extra nodes and a mask. The loss the course ships keeps Part IV's constant. That is a good use of a differentiable max: knowing when you do not need one.

## 7. Rust: an exhaustive match is a safety net {#t1-rust}

Each new operation needs a **variant** of `Op` that stores what its rule needs:

- `Sqrt(Tensor)`, the result;
- `Maximum(Tensor, Tensor)`, both operands;
- `MaxAxis(Tensor, Tensor, usize)`, the input, the maximum per lane and the axis;
- `Gather(usize, Vec<usize>)`, the axis and the indices.

`Gather` owns its indices (`indices.to_vec()`), because the caller's slice may be gone long before `backward` runs.

The backward pass is one `match` over `Op` with no wildcard arm. The compiler therefore refuses to build a variant without a rule, and no new operation can exist without a derivative. That is also why the implementation lesson must paste `autograd.rs` and `backward.rs` together.

## Key ideas {#key-ideas}

- Part XII adds operations to the engine by reprinting three tensor files. Every existing line stays, and earlier parts keep their own versions.
- $d\sqrt x/dx = 1/(2\sqrt x)$. The rule uses $|y|$ so that $-0.0$ behaves like $0$, and $0\cdot\infty$ stays NaN.
- A maximum passes the gradient to its winner. Ties share it: half each for two operands, $1/k$ each for $k$ tied maxima in a lane. NaN reaches both operands, or the whole lane.
- Gather copies slices, and its gradient is a scatter-add in which repeated indices accumulate. It costs $O(Td)$ forward, where a one-hot product costs $O(TVd)$, and it does not spread NaN from unchosen rows.
- The cross-entropy pick is a gather on the flat log-probabilities, at positions $iC + y_i$. Its gradient equals the one-hot version's bit for bit.

## Common misconceptions

- **"At a tie the derivative is undefined, so any answer is a bug."** The derivative is undefined, so every implementation *chooses*. The bug is choosing silently or inconsistently.
- **"Gather and the one-hot product are different functions."** They are the same function, with different costs and different NaN behaviour.
- **"A differentiable max makes log-sum-exp more correct."** The gradient through the max cancels exactly. Detaching it is correct and cheaper.
- **"Replacing an earlier file breaks the earlier parts."** Each part is built from the lessons up to that part, so earlier parts never see the new file.

## Knowledge check

**Conceptual.** Why does the course keep `f64::max` out of `Tensor::maximum`?

**Mathematical.**

1. Give the gradients of $\sum\sqrt x$ at $x = [4, 0.25, 0]$.
2. Give the gradient of $\sum_i \max_j X_{ij}$ for $X = \begin{bmatrix}2&5&5\\1&0&-1\end{bmatrix}$.
3. Give the gradient of the table when $G = \begin{bmatrix}1&1\\2&2\\3&3\end{bmatrix}$ arrives at `gather(0, [1, 1, 0])` of a $[3, 2]$ table.

**Programming.** Why does `Op::Gather` store a `Vec<usize>` rather than a `&[usize]`?

**Investigation.** Compute the central difference of $\max(x_0, x_1, x_2)$ with respect to $x_0$ at $x = (1, 1, 1)$. Compare it with the rule's ⅓, and explain why both are defensible.

::: details Answers

**Conceptual.** `f64::max` returns the number when the other operand is NaN, which would hide the NaN in both the value and the gradient.

**Mathematical.**

1. $[0.25, 1, \infty]$.
2. $\begin{bmatrix}0&\tfrac12&\tfrac12\\1&0&0\end{bmatrix}$.
3. Row 0 gets $[3, 3]$, row 1 gets $[1, 1] + [2, 2] = [3, 3]$, and row 2 gets $[0, 0]$.

**Programming.** The graph lives until `backward`, long after the caller's slice may have been freed. A reference would need a lifetime tying the graph to the caller.

**Investigation.** Raising $x_0$ by $h$ raises the maximum by $h$, and lowering it changes nothing, so the central difference is $\tfrac12$. The rule's ⅓ keeps the three gradients adding up to 1, which is the change when all three rise together. The function has a corner, and both numbers are subgradients.
:::

## Completion criteria

- [ ] I can explain why the tensor files are reprinted, and why that is safe for earlier parts.
- [ ] I can state and justify the rule of each operation at its corner.
- [ ] I can compute a scatter-add with repeated indices by hand.
- [ ] I can turn a cross-entropy pick into gather positions.

## Next

[Learning-Rate Schedules](./02-learning-rate-schedules). Implementation: [New Autograd Operations](../implementation/01-new-autograd-operations).

New terms from this lesson: [scatter-add](/glossary/s-z#scatter-add), [corner](/glossary/a-c#corner).

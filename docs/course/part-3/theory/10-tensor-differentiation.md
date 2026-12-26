---
track: theory
lesson: Part III · Theory lesson 10
status: available
prerequisites:
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
  - text: Broadcasting
    link: /course/part-3/theory/05-broadcasting
  - text: Matrix Multiplication
    link: /course/part-3/theory/08-matrix-multiplication
companions:
  - text: Tensor Autograd
    link: /course/part-3/implementation/06-tensor-autograd
---

# Tensor Differentiation

<LessonMeta />

Part II, Automatic Differentiation, computes gradients one number at a time. This lesson lifts the same idea to whole tensors: one graph node per operation, one gradient tensor per value.

## Learning objectives

By the end of this lesson you should be able to:

- Explain why a gradient has the same shape as its variable.
- Explain why reverse mode never builds a full Jacobian.
- Derive the backward rule of every operation Deriva supports.
- Explain accumulation, leaves, constants and saved tensors.
- Explain the Rust primitives behind a graph: `Rc`, `RefCell`, pointer identity.
- Check a gradient against finite differences.

## 1. The gradient of a scalar with respect to a tensor {#gradient-shape}

Training asks how a scalar **loss** $L$ changes when each element of a tensor $X$ changes. There is one answer per element, so the answers form a tensor of the **same shape**:

$$
\left(\frac{\partial L}{\partial X}\right)_{i} = \frac{\partial L}{\partial X_{i}}
$$

We write $\bar X$ ("X bar") for it. For example, if $L = \sum_i X_i^2$, then $\bar X_i = 2X_i$.

This same-shape rule is the most useful check in this lesson. If a gradient has another shape, something is wrong.

## 2. The chain rule, for tensors {#chain-rule}

Let $Y = f(X)$ be one step of a longer computation ending in $L$. Each $X_i$ may influence many $Y_j$, and the effects add:

$$
\bar X_i = \sum_j \bar Y_j \,\frac{\partial Y_j}{\partial X_i}
$$

**Reverse mode** starts with $\bar L = 1$ and works backward through the computation, turning each output's gradient into its inputs' gradients.

## 3. Why we never build the Jacobian {#vjp}

All the $\frac{\partial Y_j}{\partial X_i}$ together form the **Jacobian** matrix. An element-wise function from a million inputs to a million outputs has a diagonal Jacobian. Storing all $10^{12}$ entries densely takes 8 terabytes with `f64`. [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation) introduces the Jacobian.

We only need the sum in section 2, the product of $\bar Y$ with the Jacobian. This is a **vector–Jacobian product**. For each operation there is a formula that computes it directly, usually at about the cost of the operation itself.

## 4. The backward rules {#rules}

$\bar Y$ is the gradient arriving at the result.

| Operation | Backward rule | Reason |
| --- | --- | --- |
| $Y = A + B$ | $\bar A = \bar Y$, $\bar B = \bar Y$ | Slope 1 in each |
| $Y = A - B$ | $\bar A = \bar Y$, $\bar B = -\bar Y$ | Slope $-1$ in $B$ |
| $Y = A \odot B$ | $\bar A = \bar Y \odot B$, $\bar B = \bar Y \odot A$ | Slope of a product in one factor is the other |
| $Y = A / B$ | $\bar A = \bar Y / B$, $\bar B = -\bar Y \odot A / B^2$ | $\frac{d}{db}\frac{a}{b} = -\frac{a}{b^2}$ |
| $Y = A + c$ | $\bar A = \bar Y$ | Constants do not matter |
| $Y = cA$ | $\bar A = c\bar Y$ | Slope $c$ |
| $Y = e^A$ | $\bar A = \bar Y \odot Y$ | $e^x$ is its own derivative |
| $Y = \ln A$ | $\bar A = \bar Y / A$, with NaN where $A < 0$ | [Derivative $1/x$; NaN where $\ln$ is NaN](#relu-nan) |
| $Y = \tanh A$ | $\bar A = \bar Y \odot (1 - Y^2)$ | Derivative $1 - \tanh^2 x$ |
| $Y = \operatorname{relu} A$ | $\bar A = \bar Y \odot s$, where $s$ is 1 where $A > 0$, NaN where $A$ is NaN, else 0 | [Slope 1 or 0; NaN stays visible](#relu-nan) |
| $Y = AB$ (matrix) | $\bar A = \bar Y B^\top$, $\bar B = A^\top \bar Y$ | [Derived here](/course/part-3/theory/08-matrix-multiplication#gradients) |
| Sum over all axes | Broadcast scalar $\bar Y$ to $A$’s shape | [Every element has slope 1](/course/part-3/theory/07-reductions#gradients) |
| Sum over axis $k$ | Reshape $\bar Y$ to restore a size-one axis at position $k$, then broadcast to $A$’s shape | Each element along that input axis contributed to the same output and receives the same gradient. Restoring the axis also works when it was in the middle. |
| Reshape | Reshape $\bar Y$ back | Same elements, moved |
| Transpose | Transpose $\bar Y$ back | Same elements, moved |
| Broadcast | Sum $\bar Y$ over the stretched axes | [Many uses add](/course/part-3/theory/05-broadcasting#gradient) |

Element-wise rules work per element because $Y_j$ depends only on $X_j$: the sum in section 2 has one term.

### Relu must not hide NaN {#relu-nan}

The comparison `x > 0.0` is false for NaN, so a rule written as "1 if positive, else 0" gives gradient 0. The forward pass would show NaN, while the backward pass would look like a merely inactive unit. No number is right, so the slope is NaN. For the same reason the rule *multiplies* by the slope instead of writing 0 outright: $\text{NaN} \times 0$ is NaN, so a NaN arriving from later operations is not hidden either. (An infinite gradient times 0 is also NaN: again a visible failure.)

The same principle applies to $\ln$ in the other direction. For a negative element the value is NaN, but $\bar Y / A$ would be an ordinary number ($-1$ at $-1$ for $\bar Y = 1$), so the gradient would hide the failure. The rule replaces each negative $A$ by NaN before dividing, which leaves every positive element's result unchanged. It also replaces $-0$ by $0$: they are the same point, so both get the slope $+\infty$.

### Rules under broadcasting {#broadcast-rule}

For a **binary operation that broadcasts**, apply the plain rule at the result's shape, then sum each operand's gradient back to that operand's shape. One line handles every combination. Forgetting it is the classic tensor-autograd bug.

## 5. A worked example {#worked-example}

One example, two inputs, one output: $X = [[1, 2]]$, $W = \begin{bmatrix} 3 \\ 4 \end{bmatrix}$, $b = [5]$, target $T = [[10]]$, and $L = \sum (XW + b - T)^2$.

**Forward:** $P = XW = [[11]]$, $Q = P + b = [[16]]$, $E = Q - T = [[6]]$, $L = 36$.

**Backward:**

1. $\bar L = 1$.
2. $L = \sum E \odot E$. Both factors are $E$, so it receives two contributions: $\bar E = E + E = [[12]]$.
3. $E = Q - T$: $\bar Q = [[12]]$.
4. $Q = P + b$: $\bar P = [[12]]$. $b$ was stretched from `[1]` to `[1, 1]`, so sum over axis 0: $\bar b = [12]$.
5. $P = XW$: $\bar W = X^\top \bar P = \begin{bmatrix} 1 \\ 2 \end{bmatrix}[[12]] = \begin{bmatrix} 12 \\ 24 \end{bmatrix}$.

$\bar W$ has $W$'s shape, as it must.

<figure style="margin: 1.5rem 0">
  <svg data-tensor-diagram="worked-example-graph" viewBox="0 0 340 558" role="img" aria-labelledby="worked-graph-title worked-graph-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="worked-graph-title">The graph of the worked example, with forward values and gradients</title>
    <desc id="worked-graph-desc">Leaves X equal to 1, 2 (data, no gradient), W equal to 3 and 4 (gradient 12 and 24), b equal to 5 (gradient 12, summed over the stretched axis) and T equal to 10 (no gradient). P equals X times W is 11, gradient 12. Q equals P plus b is 16, gradient 12. E equals Q minus T is 6, gradient 12, the sum of two contributions of 6. S equals E times E element-wise is 36, gradient 1. L equals the sum of S is 36, with seed gradient 1. Arrows point from inputs to results; gradients flow back against them.</desc>
    <rect x="8" y="8" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="83.0" y="27" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">X · data</text>
    <text x="83.0" y="46" text-anchor="middle" font-size="13" fill="currentColor">value [[1, 2]]</text>
    <text x="83.0" y="64" text-anchor="middle" font-size="13" fill="currentColor">constant: no gradient</text>
    <rect x="182" y="8" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="257.0" y="27" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">W · parameter</text>
    <text x="257.0" y="46" text-anchor="middle" font-size="13" fill="currentColor">value [[3], [4]]</text>
    <text x="257.0" y="64" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [[12], [24]]</text>
    <rect x="8" y="104" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="83.0" y="123" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">P = X W · matmul</text>
    <text x="83.0" y="142" text-anchor="middle" font-size="13" fill="currentColor">value [[11]]</text>
    <text x="83.0" y="160" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [[12]]</text>
    <rect x="182" y="104" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="257.0" y="123" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">b · parameter, [1]</text>
    <text x="257.0" y="142" text-anchor="middle" font-size="13" fill="currentColor">value [5]</text>
    <text x="257.0" y="160" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [12], summed</text>
    <rect x="8" y="200" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="83.0" y="219" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">Q = P + b · add</text>
    <text x="83.0" y="238" text-anchor="middle" font-size="13" fill="currentColor">value [[16]]</text>
    <text x="83.0" y="256" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [[12]]</text>
    <rect x="182" y="200" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="257.0" y="219" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">T · target</text>
    <text x="257.0" y="238" text-anchor="middle" font-size="13" fill="currentColor">value [[10]]</text>
    <text x="257.0" y="256" text-anchor="middle" font-size="13" fill="currentColor">constant: no gradient</text>
    <rect x="95" y="296" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170.0" y="315" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">E = Q − T · sub</text>
    <text x="170.0" y="334" text-anchor="middle" font-size="13" fill="currentColor">value [[6]]</text>
    <text x="170.0" y="352" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [[12]] = 6 + 6</text>
    <rect x="95" y="392" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170.0" y="411" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">S = E ⊙ E · mul</text>
    <text x="170.0" y="430" text-anchor="middle" font-size="13" fill="currentColor">value [[36]]</text>
    <text x="170.0" y="448" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad [[1]]</text>
    <rect x="95" y="488" width="150" height="62" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170.0" y="507" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">L = sum(S)</text>
    <text x="170.0" y="526" text-anchor="middle" font-size="13" fill="currentColor">value 36</text>
    <text x="170.0" y="544" text-anchor="middle" font-size="13" font-weight="600" fill="var(--vp-c-brand-1)">grad 1 (the seed)</text>
    <path d="M83 70v33m-5-5 5 5 5-5 M257 70L120 103m1-7-1 7 7 1 M83 166v33m-5-5 5 5 5-5 M257 166L130 199m1-7-1 7 7 1 M83 262L150 295m-7 1 7-1-1-7 M257 262L210 295m-7 0 7 0 0-7 M150 358v33m-5-5 5 5 5-5 M190 358v33m-5-5 5 5 5-5 M170 454v33m-5-5 5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <g font-size="12" font-weight="600" fill="var(--vp-c-brand-1)">
      <text x="128" y="380" text-anchor="end">+6</text>
      <text x="212" y="380">+6</text>
    </g>
  </svg>
  <figcaption>Arrows run forward, from inputs to results; the backward pass walks them in reverse. Gradients (the last line of each node) have the shape of their value, the two arrows from E to S each bring back 6, and b's gradient is summed over the axis it was stretched along.</figcaption>
</figure>

## 6. The graph {#graph}

Each operation records a **node**: the result, the operation, and its **parents** (inputs). The terms are those of Part II:

- A **leaf** was created directly rather than computed. Parameters are leaves.
- A **constant** is a leaf whose gradient nobody needs, such as the data. Results that depend only on constants need no history.
- A **saved tensor** is a value a backward rule will need, such as $B$ for $\bar A = \bar Y \odot B$. Saving must capture the value *as it was*. Since tensors are immutable and cheap to clone, the node simply keeps a clone.
- **Topological order** lists each node after its parents. Backward goes through it in reverse, so that a node's gradient is complete before it is passed on.
- **Gradient accumulation.** A value used twice receives two contributions, which are added.

**Two accumulations.** Each tensor backward pass collects fresh contributions for the chain rule. As it visits each reachable variable that needs a gradient, it adds that variable’s completed pass gradient to its stored gradient, including at intermediates. Calling `Var::zero_grad()` clears only that variable. In Part II, `Value::zero_grad()` walks the whole reachable graph. In Part III training, clearing the retained parameters and building a fresh loss graph gives fresh intermediates. If you keep the same tensor graph and want independent stored gradients, clear each retained variable you plan to inspect.

**Seeing it in the Visual Lab.** The [Computational Graph Inspector](/visual-lab/computational-graph-inspector) and the [Backpropagation Animator](/visual-lab/backpropagation-animator) show Part II's *scalar* graphs, and the ideas carry over unchanged: topological order, a gradient completed before it is passed on, and two contributions added where a value is used twice. Three things differ for tensors. Each node holds a whole tensor, and its gradient has that tensor's shape. A broadcast operand's gradient is summed back to its own shape, as $b$'s is in the figure above. And a product's rule multiplies by a transposed operand ($\bar W = X^\top \bar P$) instead of by a single number. The instruments load scalar snapshots only, so use them for the graph mechanics and this page's figure for shapes.

**Why $L$ must be a scalar.** Starting with $\bar L = 1$ assumes one output. For a matrix output there would be no single question to answer.

## 7. Rust: building the graph {#rust-graph}

### `Rc`: nodes with several owners

A parameter feeds several operations, each of which must keep it alive. `Rc` ([theory 4](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#rc)) provides that. Parents are owned by children and never the reverse, so there are no reference cycles, and nothing leaks. Were we to store child pointers too, we would need `Weak`, a pointer that does not keep its target alive.

We use `Rc` and not `Arc` because a graph is built and walked by one thread. The compiler enforces that, as you will see.

### `RefCell`: changing what is shared {#refcell}

An `Rc` gives read-only access, but gradients must be written. `RefCell<T>` allows changing its contents through a shared reference. It moves Rust's borrowing rule, *either many readers or one writer*, from compile time to run time:

- `borrow()` gives read access, `borrow_mut()` write access, `replace(v)` swaps in a new value;
- breaking the rule **panics**.

We keep every borrow to a single expression, so none can overlap.

*Alternative:* a **tape**, also called an **arena**: all nodes live in one `Vec`, and variables are indices into it. That avoids `Rc` and `RefCell` in nodes and makes topological order automatic, since nodes are created in order. The cost is that every operation needs access to the tape, and its lifetime must be managed. It is a good design; we prefer variables that behave like ordinary values.

### `enum` for operations {#op-enum}

The operation is an `enum` whose variants hold their saved tensors. A `match` over it must cover every variant, so adding an operation without a backward rule does not compile. *Alternative:* storing a closure `Box<dyn Fn(&Tensor) -> Vec<Tensor>>` in each node. That lets outside code add operations, but closures cannot be inspected or printed.

### Node identity {#identity}

Two nodes can hold equal values and still be different nodes. `Rc::as_ptr` gives a node's address as a **raw pointer**, `*const Node`. Comparing or hashing a raw pointer is safe; only reading through one needs `unsafe`, and we never do. The address is unique while the node is alive, which it is throughout a pass.

`HashSet` (a set) records visited nodes, and `HashMap` (a lookup table) holds the gradients of the current pass. Both find an entry in roughly constant time.

### An explicit stack

A depth-first walk is naturally recursive, but each call uses stack memory, and deep graphs would overflow it. We keep our own stack in a `Vec`. (Dropping a very deep graph still recurses, because each node drops its parents. We measure that limit in the [experiments](/course/part-3/practice/experiments#deep-graphs).)

## 8. Gradient checking {#gradient-checking}

Is a rule right? Compare it with finite differences ([Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer)), element by element:

$$
\bar X_i \approx \frac{L(X_i + h) - L(X_i - h)}{2h}
$$

This needs two evaluations per element, which is too slow for training but ideal for tests. Three details matter:

- **Weight the outputs.** If $L$ is a plain sum, $\bar Y$ is all ones, and mistakes such as a missing transpose can cancel. Give each output a different weight.
- **Avoid kinks** such as relu at 0.
- **Choose $h$** by balancing truncation and rounding; we use $10^{-5}$ with central differences.

## Key ideas {#key-ideas}

- The gradient of a scalar loss $L$ with respect to a tensor $X$, written $\bar X$, has the same shape as $X$. If a gradient has another shape, something is wrong.
- Reverse mode starts with $\bar L = 1$ and works backward with $\bar X_i = \sum_j \bar Y_j \,\frac{\partial Y_j}{\partial X_i}$. Each operation computes this vector–Jacobian product directly, so the Jacobian is never built.
- Every operation has a backward rule. For a binary operation that broadcasts, apply the plain rule at the result's shape, then sum each operand's gradient back to that operand's shape. The relu and $\ln$ rules keep NaN visible.
- Each operation records a node with its parents and any saved tensors. Backward goes through the topological order in reverse, and a value used twice receives two contributions, which are added.
- In Rust, nodes are shared with `Rc`, gradients are written through `RefCell`, operations are an `enum` so each variant must have a backward rule, and nodes are identified by address with `Rc::as_ptr`.
- Gradient checking compares each rule, element by element, with central differences: weight the outputs, avoid kinks, and use $h = 10^{-5}$.

## Common misconceptions

- **"The gradient of a matrix is a Jacobian."** The gradient of a *scalar* with respect to a matrix is a matrix of that shape.
- **"Backward recomputes the forward pass."** It uses saved tensors.
- **"Gradients are replaced on each backward."** They accumulate until cleared.
- **"A passing gradient check proves the rule."** It supports it at the tested points and shapes.

## Knowledge check

**Conceptual**

1. Why must backward visit nodes in reverse topological order?
2. Why does a constant need no gradient, but an intermediate result does?

**Mathematical**

3. $L = \sum (A \odot A)$. Use the product rule and accumulation to find $\bar A$.
4. $Y = \operatorname{mean}(X)$ for $X$ of shape `[2, 3]`. Find $\bar X$ when $\bar Y = 1$.
5. $A$ is `[2, 3]` and $b$ is `[2, 1]`. In $Y = A + b$, what is done to $\bar Y$ to obtain $\bar b$?

**Programming**

6. Why would storing only references to parents, and reading their values during backward, be wrong once parameters can be updated?

**Investigation**

7. Write the backward rule for $Y = \sqrt{A}$ and test it by hand at $A = 4$.

::: details Answers
1. A node must have received contributions from everything that uses it before it passes its own gradient on.
2. Nobody needs the gradient of the data, but an intermediate result's gradient is needed to reach the parameters behind it.
3. Each factor contributes $A$; together $\bar A = 2A$.
4. $\frac16$ in every position.
5. Sum over axis 1, keeping it: `[2, 3]` becomes `[2, 1]`.
6. The values might have changed since the forward pass; the rule needs the old ones.
7. $\bar A = \bar Y / (2Y)$. At $A = 4$, $Y = 2$, slope $\frac14$. Compare $\frac{\sqrt{4.01} - \sqrt{3.99}}{0.02} \approx 0.25$.
:::

## Completion criteria

- [ ] You can derive the backward rule of any operation in the table.
- [ ] You can work the example in section 5 without notes.
- [ ] You can explain the two kinds of accumulation.
- [ ] You can explain why nodes use `Rc` and `RefCell`, and name an alternative.

## Next

Continue to [Building a Tensor Type](/course/part-3/implementation/01-building-a-tensor-type).

The final implementation in this part, [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd), builds on that tensor type.

New terms from this lesson: [Jacobian](/glossary/g-m#jacobian), [vector–Jacobian product](/glossary/s-z#vector-jacobian-product), [saved tensor](/glossary/s-z#saved-tensor), [gradient checking](/glossary/g-m#gradient-checking), [tape](/glossary/s-z#tape), [raw pointer](/glossary/n-r#raw-pointer).

---
track: theory
lesson: Part II · Theory lesson 4
status: available
prerequisites:
  - text: "What Is Automatic Differentiation?"
    link: /course/part-2/theory/01-what-is-automatic-differentiation
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
companions:
  - text: "Part II Checkpoint"
    link: /course/part-2/practice/checkpoint
---

# Forward-Mode Differentiation

<LessonMeta />

Forward mode is the more intuitive of the two directions. We do not use it in the engine, but it is the simplest complete example of AD, it fits in a few lines of Rust, and it shows exactly what problem reverse mode solves.

## Learning objectives

By the end of this lesson you should be able to:

- Propagate tangents through a trace by hand.
- Do arithmetic with dual numbers and say why they differentiate.
- State forward mode's cost in terms of the number of inputs.
- Explain when forward mode is the better choice.

## 1. Carry the derivative along

Pick one input, say $a$. Beside each value, carry one extra number: its derivative with respect to $a$. Call it the **tangent** and mark it with a dot: $\dot v = \frac{\partial v}{\partial a}$ ("v dot"). In this scalar example, it is the slope of the tangent line to $v$ as a function of $a$.

Start by stating what we are asking: $\dot a = 1$ ("a moves at unit rate") and $\dot b = 0$ ("b stays still"). These starting tangents are the **seed**.

| Step | Value | Tangent rule | Tangent |
| --- | --- | --- | --- |
| $a$ | $2$ | seed | $1$ |
| $b$ | $3$ | seed | $0$ |
| $n = a \times b$ | $6$ | $\dot n = \dot a\, b + a\, \dot b$ | $1 \cdot 3 + 2 \cdot 0 = 3$ |
| $d = n + a$ | $8$ | $\dot d = \dot n + \dot a$ | $3 + 1 = 4$ |

One pass gave $\frac{\partial d}{\partial a} = 4$. For $b$ we must **start again** with $\dot a = 0$, $\dot b = 1$, which gives $\dot n = 2$, $\dot d = 2$.

## 2. Dual numbers {#dual-numbers}

Package the pair as one number:

$$
v + \dot v\,\epsilon \qquad \text{where } \epsilon^2 = 0 \text{ but } \epsilon \neq 0
$$

This is a **dual number**: *dual* because it has two parts. The symbol $\epsilon$ ("epsilon", unrelated to machine epsilon) is not a real number, just as $i$ in complex numbers is not. Its one rule, $\epsilon^2 = 0$, says "an infinitesimal nudge squared is negligible". Multiply two duals:

$$
(x + \dot x\,\epsilon)(y + \dot y\,\epsilon) = xy + (\dot x\, y + x\, \dot y)\,\epsilon + \underbrace{\dot x\, \dot y\,\epsilon^2}_{0}
$$

The coefficient of $\epsilon$ is the product rule. Nobody put it there; it falls out of ordinary multiplication. For any differentiable function, $f(x + \dot x\,\epsilon) = f(x) + f'(x)\,\dot x\,\epsilon$.

In Rust, this is operator overloading on a pair ([§6 of the previous lesson](/course/part-2/theory/03-computational-graphs#operators)):

```rust
// Illustration: compiled and run
#[derive(Debug, Clone, Copy)]
struct Dual { value: f64, tangent: f64 }

impl Add for Dual {
    type Output = Dual;
    fn add(self, o: Dual) -> Dual {
        Dual { value: self.value + o.value, tangent: self.tangent + o.tangent }
    }
}

impl Mul for Dual {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual { value: self.value * o.value, tangent: self.tangent * o.value + self.value * o.tangent }
    }
}
```

Evaluating `a * b + a` with seeds $(1, 0)$ and then $(0, 1)$ printed:

```text
Dual { value: 8.0, tangent: 4.0 }
Dual { value: 8.0, tangent: 2.0 }
```

Notice what is missing: no graph, no `Rc`, no stored history. A dual number is two `f64`s and is `Copy`.

## 3. Cost {#cost}

Each operation does a little extra work for the tangent, so one pass costs a small constant multiple of the plain program, with almost no extra memory. But one pass answers for **one** input. A full gradient of $n$ inputs takes $n$ passes.

## 4. The general statement

With $n$ inputs and $m$ outputs, all the partial derivatives form a table with $m$ rows and $n$ columns called the **Jacobian**. The related determinant for a square table appears in [Carl Jacobi’s 1841 paper on functional determinants](https://www.degruyterbrill.com/document/doi/10.1515/crll.1841.22.319/html). Forward mode seeded with an input basis vector computes one **column**. Reverse mode seeded with an output basis vector computes one **row**. A scalar training loss has $m = 1$.

## 5. When forward mode wins

- Few inputs, many outputs.
- Memory is tight: it stores no history.
- Directional questions: "what if I move all the inputs together in this direction?" takes one pass, by seeding every input with its part of the direction.

It also combines with reverse mode to compute second derivatives efficiently (Part VIII).

## 6. Relation to other lessons

Forward mode applies the chain rule from the input end, while the program runs. [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation) applies it from the output end. Deriva records the graph to recover the dependencies and values its backward rules need. The forward example carries tangents alongside the values.

## Key ideas {#key-ideas}

- Forward mode carries a tangent $\dot v = \frac{\partial v}{\partial a}$ beside each value. The seed sets the chosen input's tangent to $1$ and the others to $0$.
- A dual number $v + \dot v\,\epsilon$ with $\epsilon^2 = 0$ packages a value and its tangent. Ordinary multiplication of duals produces the product rule in the coefficient of $\epsilon$.
- Forward mode needs no graph and no stored history: in Rust, a dual number is two `f64`s with overloaded operators.
- One pass costs a small constant multiple of the plain program but answers for one input, so a gradient of $n$ inputs takes $n$ passes.
- Forward mode computes one column of the Jacobian per pass; reverse mode computes one row. Forward mode wins with few inputs and many outputs, when memory is tight, and for directional questions.

## Common misconceptions

- **"Forward mode is the forward pass."** The forward pass computes values. Forward *mode* computes derivatives during it.
- **"$\epsilon$ is a small number like `1e-8`."** It is a formal symbol. Nothing is approximated.
- **"Forward mode is obsolete."** It is the better choice for few inputs.

## Knowledge check

**Conceptual**

1. Why does forward mode need no graph?
2. What does the seed express?

::: details Answers
1. Derivatives flow in the same direction as evaluation, so each can be computed at once and older values forgotten.
2. Which input (or direction) we are asking about.
:::

**Mathematical**

3. Multiply $(3 + \epsilon)(3 + \epsilon)$. What does the $\epsilon$ part tell you?
4. Derive the dual-number rule for $1/(x + \dot x\,\epsilon)$ by multiplying top and bottom by $x - \dot x\,\epsilon$.

::: details Answers
3. $9 + 6\epsilon$: the derivative of $x^2$ at $3$ is $6$.
4. $\frac{x - \dot x\,\epsilon}{x^2 - \dot x^2\epsilon^2} = \frac{x - \dot x\,\epsilon}{x^2} = \frac1x - \frac{\dot x}{x^2}\epsilon$.
:::

**Programming**

5. Write `tanh` for `Dual`.

::: details Answer
With `t = self.value.tanh()`: value `t`, tangent `(1.0 - t * t) * self.tangent`. [Part II Checkpoint](/course/part-2/practice/checkpoint) asks for a complete program and gives a verified solution.
:::

**Investigation**

6. For a function with $n$ inputs and one output, tabulate passes needed by forward and reverse mode for $n = 1, 2, 10, 1000$.

## Completion criteria

- [ ] I can propagate tangents by hand.
- [ ] I can derive the product rule from $\epsilon^2 = 0$.
- [ ] I can say how many passes a gradient costs and why.

## Next

Continue to [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation).

New terms from this lesson: [Tangent](/glossary/s-z#tangent), [Seed](/glossary/s-z#seed), [Dual number](/glossary/d-f#dual-number), [Jacobian](/glossary/g-m#jacobian).

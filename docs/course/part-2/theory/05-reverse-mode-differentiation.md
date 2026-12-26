---
track: theory
lesson: Part II · Theory lesson 5
status: available
prerequisites:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
  - text: "Forward-Mode Differentiation"
    link: /course/part-2/theory/04-forward-mode-differentiation
companions:
  - text: "Implementing Backward Propagation"
    link: /course/part-2/implementation/05-implementing-backward-propagation
---

# Reverse-Mode Differentiation

<LessonMeta />

Forward mode asks "if this input moves, what happens to everything?" Reverse mode asks the opposite: **"what would make this output move?"** One sweep answers for every input at once, which is why it trains neural networks.

## Learning objectives

By the end of this lesson you should be able to:

- Define the adjoint of a node and interpret its value.
- Run reverse mode by hand, in two sweeps.
- Explain why reverse mode must store values.
- Compare the costs of the two modes.

## 1. The adjoint {#adjoint}

Fix one output, $d$. For each node $v$ define its **adjoint**, written with a bar:

$$
\bar v = \frac{\partial d}{\partial v} \qquad \text{("v bar")}
$$

It says how much $d$ changes per unit change in $v$. In deep learning it is simply called the node's **gradient** (`grad` in code). "Adjoint" comes from linear algebra, where it names the operation that reverses the direction of a map.

Contrast with the tangent: $\dot v = \frac{\partial v}{\partial a}$ has $v$ on **top**. The adjoint has $v$ on the **bottom**.

## 2. Two sweeps

**Forward sweep.** Compute and **store** every value: $a = 2$, $b = 3$, $n = 6$, $d = 8$.

**Backward sweep.** Start from the output. Its adjoint is $\bar d = \frac{\partial d}{\partial d} = 1$: the **seed**. Then visit nodes from output to inputs. Each node hands every input a contribution: its own adjoint times the derivative of the node with respect to that input.

| Visit | Edge | Local derivative | Contribution | Result |
| --- | --- | --- | --- | --- |
| seed | | | | $\bar d = 1$ |
| $d = n + a$ | to $n$ | $1$ | $1 \times 1$ | $\bar n = 1$ |
| | to $a$ | $1$ | $1 \times 1$ | $\bar a = 1$ so far |
| $n = a \times b$ | to $a$ | $b = 3$ | $1 \times 3$ | $\bar a = 1 + 3 = 4$ |
| | to $b$ | $a = 2$ | $1 \times 2$ | $\bar b = 2$ |

Both partial derivatives, $4$ and $2$, came from **one** backward sweep.

Use the $d = ab + a$ example and advance one step at a time. Check how each contribution maps to a row in the table.

<BackpropagationAnimator />

## 3. Why values must be stored {#why-store}

The local derivatives of $\times$ are $b$ and $a$. Backward rules need those forward values. This implementation saves them in the graph. An implementation can also recompute some values during the backward pass to save memory.

That is the fundamental trade: reverse mode **spends memory to save time**.

## 4. Cost compared {#cost}

| Aspect | Forward mode | Reverse mode |
| --- | --- | --- |
| One sweep gives | All outputs, for one input | All inputs, for one output |
| Sweeps for a gradient of $n$ inputs | $n$ | $1$ (plus the forward sweep) |
| Memory in the implementation shown | One extra tangent per value in use | The graph and the forward values its derivative rules need |
| Order | Same as the program | Reverse of the program |

For the 17-parameter network of [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments): forward mode takes 17 passes, central differences take 34 evaluations, reverse mode takes one forward and one backward sweep.

Techniques such as *checkpointing* trade some time back for memory by recomputing values instead of storing them (Part VII).

## 5. The order matters

A node may hand out its adjoint only when the adjoint is **complete**, after every node that uses it has contributed. In the table, $n$ could not act before $d$ had. With larger graphs "process users first" needs an algorithm, the subject of [Topological Sorting](/course/part-2/theory/08-topological-sorting).

## 6. Relation to forward mode

The chain rule multiplies a row of factors. Multiplication may be grouped from either end: $(p \cdot q) \cdot r = p \cdot (q \cdot r)$. Forward mode groups from the input end and reverse mode from the output end. Both give the same answer, and the work differs because of what each must carry: one number per *input direction*, or one per *output*.

## 7. Where it is used

Reverse mode applied to a neural network's loss is called **backpropagation** ([Backpropagation](/course/part-2/theory/07-backpropagation)).

## Key ideas {#key-ideas}

- The adjoint of a node is $\bar v = \frac{\partial d}{\partial v}$: how much the output changes per unit change in $v$. In deep learning it is called the node's gradient.
- Reverse mode runs in two sweeps. The forward sweep computes and stores every value; the backward sweep starts from the seed $\bar d = 1$ and each node hands every input its own adjoint times the local derivative.
- Contributions to the same node add, and one backward sweep gives the partial derivatives for every input.
- Backward rules need forward values, so reverse mode spends memory to save time.
- A gradient of $n$ inputs takes $n$ sweeps in forward mode, but one forward and one backward sweep in reverse mode.
- A node may hand out its adjoint only when it is complete, after every node that uses it has contributed.

## Common misconceptions

- **"Reverse mode runs the program backwards."** It runs derivative rules backwards. Nothing is un-computed.
- **"Reverse mode is always better."** Only with few outputs and many inputs.
- **"A gradient of 4 means the output is 4."** It means the output changes 4 times as fast as that node.
- **"The seed is always 1."** It is 1 to get plain derivatives. Other seeds scale them.

## Knowledge check

**Conceptual**

1. Why must reverse mode remember values when forward mode need not?
2. What does $\bar v = 0$ mean?

::: details Answers
1. Local derivatives use forward values, but are applied in the opposite order, after the program ends.
2. To first order, small changes in $v$ do not change the output.
:::

**Mathematical**

3. Run both sweeps for $y = (a + b) \times b$ at $a = 1$, $b = 4$.

::: details Answer
$s = 5$, $y = 20$. $\bar y = 1$. From $y$: $\bar s = 4$, $\bar b = 5$. From $s$: $\bar a = 4$, $\bar b = 5 + 4 = 9$.
:::

**Programming**

4. What must each node store so that the backward sweep can run?

::: details Answer
Its value, its operation, handles to its inputs, and a slot for its adjoint.
:::

**Investigation**

5. Take the trace in §2 and try to run the backward sweep visiting $n$ before $d$. What goes wrong?

## Completion criteria

- [ ] I can define the adjoint and contrast it with the tangent.
- [ ] I can run both sweeps by hand.
- [ ] I can explain the memory-for-time trade.

## Next

Continue to [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs).

New terms from this lesson: [Adjoint](/glossary/a-c#adjoint), [Seed](/glossary/s-z#seed), [Backward pass](/glossary/a-c#backward-pass), [Reverse mode](/glossary/n-r#reverse-mode).

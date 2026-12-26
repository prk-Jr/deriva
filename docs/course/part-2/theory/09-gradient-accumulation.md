---
track: theory
lesson: Part II · Theory lesson 9
status: available
prerequisites:
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
  - text: "Topological Sorting"
    link: /course/part-2/theory/08-topological-sorting
companions:
  - text: "Implementing Backward Propagation"
    link: /course/part-2/implementation/05-implementing-backward-propagation
  - text: "Micrograd-Style Experiments"
    link: /course/part-2/implementation/07-micrograd-style-experiments
---

# Gradient Accumulation

<LessonMeta />

The small `+=` in backpropagation does two different jobs. One is required by calculus. The other is a convention that causes one of the most common bugs in training code. This lesson separates them and follows a graph from creation to destruction.

## Learning objectives

By the end of this lesson you should be able to:

- Distinguish accumulation within a pass from accumulation across passes.
- Explain why computed nodes are reset on every pass and leaves are not.
- Explain `zero_grad`, and why forgetting it may not be visible in the loss.
- Describe when graph memory is allocated and freed.

## 1. Within one pass: required by the chain rule {#within}

A node with several users receives one contribution from each, and they add ([why](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#why-add)). In $d = ab + a$, node $a$ receives $1$ from the addition and then $3$ from the multiplication:

$$
\bar a: \quad 0 \;\to\; 1 \;\to\; 1 + 3 = 4
$$

Overwriting instead of adding would leave $3$. This is **gradient accumulation** in its first sense.

In the $d = ab + a$ example, select node $a$ and watch its two contributions arrive during the same sweep.

<BackpropagationAnimator />

## 2. Across passes: a convention {#across}

What happens if you call `backward` twice? Deriva, like PyTorch, **adds** to the gradients already stored in leaves. Two passes give $\bar a = 8$.

The rule also covers a **root that is a leaf**. Calling `a.backward()` twice on a lone leaf leaves $\bar a = 2$, so the seed must be added, not assigned. For a computed root the two are indistinguishable, because it was just reset to 0.

It is useful. If a dataset is too large for one graph, run it in pieces and call `backward` on each. Derivatives of a sum are sums of derivatives, so the leaves end up with the gradient of the total. That is gradient accumulation in its second sense.

The cost is that you must clear gradients yourself when you do *not* want it: `zero_grad`.

## 3. Why computed nodes are reset {#reset}

Suppose nothing were reset and `backward` ran twice on the example. After pass one $\bar d = 1$ and $\bar n = 1$. In pass two the seed adds $1$, so $\bar d = 2$, and $d$ sends $2$ to $n$, giving $\bar n = 1 + 2 = 3$. Then $n$ propagates the **whole** $3$. Old contributions are sent again (measured by removing the reset):

| Aspect | $\bar d$ | $\bar n$ | $\bar a$ | $\bar b$ |
| --- | --- | --- | --- | --- |
| After pass 1 | $1$ | $1$ | $4$ | $2$ |
| After pass 2, no reset | $2$ | $3$ | $4 + 2 + 9 = 15$ | $2 + 6 = 8$ |
| After pass 2, computed nodes reset | $1$ | $1$ | $8$ | $4$ |

A computed node's gradient is a message in transit, belonging to one pass. A leaf's gradient is a result being collected. So `backward` resets the first kind and adds to the second.

## 4. Forgetting `zero_grad` {#zero-grad}

In training, forgetting it means each update uses the sum of *all* past gradients. Does that break training? Measured, with the code of [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments):

| Training task | With `zero_grad` | Without |
| --- | --- | --- |
| One neuron, target $-0.5$, loss after 20 steps | `0.000000` | `0.250000` (stuck at output $-1$) |
| XOR network, seed 7, loss after 200 steps | `1.89e-3` | `0` (rounded), largest parameter `94.9` instead of `2.3` |

The neuron overshot into the flat end of $\tanh$, where gradients vanish, and stayed there. The XOR network reached a *lower* loss: accumulated gradients kept pushing in the same direction, which happened to suit this problem, and the weights grew about forty-fold.

**The lesson.** A falling loss does not prove your gradients are right. The only reliable statement is about the gradient itself: without clearing, it is not the gradient of the current loss. A gradient check catches that. A loss curve may not.

## 5. The life of a graph {#lifecycle}

Memory in one training step:

1. **Forward pass.** Each operation allocates a node holding handles to its inputs. Memory grows with every operation.
2. **Backward pass.** Uses the stored values. A temporary list of handles (the order) is allocated and dropped.
3. **Update.** Parameters, which are leaves, get new numbers.
4. **The loss handle is dropped.** Its count reaches 0 and it is freed, which drops its inputs' handles, and so on through the graph. Anything still held elsewhere **survives**: parameters live on because the network holds handles to them.

Nothing has to be freed by hand, and nothing leaks, because the graph has no cycles. [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments) tests that a parameter's handle count returns to its starting value after a step.

**Ways memory can grow anyway:**

- Keeping loss *handles* in a list (to plot them) keeps every graph alive. Keep `loss.data()`, a plain number.
- Keeping a backward trace keeps its nodes alive, because its steps hold handles.
- Accumulating a running total as a `Value` links every step's graph to the next.

## 6. Stale values {#stale}

Changing a leaf does **not** recompute nodes already built from it. Take $c = a \times b$ with $a = 2$, $b = 3$, set $a$ to $10$, and only then call `c.backward()`. Measured: `c` still reports `6`, but $\bar b$ is `10`, because local derivatives read the *current* input. Value and gradient now describe different points.

The rule: **after an update, rebuild the graph.** The training loop does so naturally, since every step runs the forward pass again.

## 7. Where this is used in deep learning

Every training loop clears gradients, runs forward and backward, and updates. Weight sharing, where one parameter is used in many places (as in convolutional and recurrent networks), depends on within-pass accumulation.

## Key ideas {#key-ideas}

- Within one pass, a node with several users adds one contribution from each. This is required by the chain rule: in $d = ab + a$, $\bar a$ goes $0 \to 1 \to 4$.
- Across passes, Deriva, like PyTorch, adds to the gradients already stored in leaves. This is a convention, useful for running a large dataset in pieces, and the seed is added too.
- A computed node's gradient is a message in transit and is reset on every pass; a leaf's gradient is a result being collected.
- Without `zero_grad`, each update uses the sum of all past gradients. A falling loss does not prove the gradients are right: without clearing, the gradient is not that of the current loss, which a gradient check catches and a loss curve may not.
- A graph is allocated during the forward pass and freed when the loss handle is dropped. Parameters survive because the network holds handles to them, and nothing leaks because the graph has no cycles.
- Changing a leaf does not recompute nodes built from it, so after an update, rebuild the graph.

## Common misconceptions

- **"`+=` is an optimisation."** Within a pass, it *is* the chain rule.
- **"`zero_grad` undoes the update."** It clears gradients and leaves values alone.
- **"Forgetting `zero_grad` always makes training fail."** See §4. It may even look better.
- **"Dropping the loss deletes the parameters."** Handles elsewhere keep them.

## Knowledge check

**Conceptual**

1. Which kind of accumulation could an engine drop without breaking calculus?
2. Why store losses as `f64` rather than `Value`?

::: details Answers
1. Across passes. It is a convention; within a pass it is required.
2. A `Value` keeps its entire graph in memory.
:::

**Mathematical**

3. For $y = x \cdot x \cdot x$ at $x = 2$, list every contribution $x$ receives.

::: details Answer
With $u = x \cdot x = 4$ and $y = u \cdot x$: from $y$ directly, $u = 4$. From $u$, upstream $2$ times local $2$, twice: $4 + 4$. Total $12 = 3x^2$.
:::

**Programming**

4. In what order must `zero_grad`, `backward` and the update run?

::: details Answer
Clear, backward, update. Clearing anywhere between one update and the next backward also works. Clearing between backward and update loses the gradients.
:::

**Investigation**

5. Repeat §3's table by hand for three passes without resetting. Check yourself: the third pass gives $\bar n = 6$, $\bar a = 36$, $\bar b = 20$ (measured).

## Completion criteria

- [ ] I can tell the two kinds of accumulation apart.
- [ ] I can explain 15 versus 8.
- [ ] I can trace when each node of a training step is freed.
- [ ] I can explain why a falling loss does not validate gradients.

## Next

You have all the theory. Build it: [Building a Scalar Value](/course/part-2/implementation/01-building-a-scalar-value).

New terms from this lesson: [Gradient accumulation](/glossary/g-m#gradient-accumulation), [Zero grad](/glossary/s-z#zero-grad), [Stale value](/glossary/s-z#stale-value), [Memory leak](/glossary/g-m#memory-leak).

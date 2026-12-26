---
title: Autograd Exercises
---

# Autograd Exercises

Work each exercise on paper first. Write your answer down before opening the details block.

**Covers:** all nine theory lessons of Part II and [Building a Scalar Value](/course/part-2/implementation/01-building-a-scalar-value) to [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments).

## A. By hand

1. Draw the graph of $y = (a + b) \times b$ at $a = 1$, $b = 4$. Count nodes and edges, and run both sweeps.
2. Find the gradient of $f = x / (x + 1)$ at $x = 1$ by adding over paths.
3. For $y = x \cdot x \cdot x$ at $x = 2$, list every contribution $x$ receives.
4. Differentiate $x \cdot x$ at $x = 3$ with dual numbers.
5. List every topological order of $n = a b$, $m = n + b$, $d = m n$.

::: details Answers
1. 4 nodes, 4 edges. $s = 5$, $y = 20$, $\bar a = 4$, $\bar b = 5 + 4 = 9$. The engine agrees.
2. $0.5 - 0.25 = 0.25$. The engine gives `0.25`.
3. $4 + 4 + 4 = 12$. The engine gives `12`.
4. $(3 + \epsilon)^2 = 9 + 6\epsilon$.
5. Two: $a, b, n, m, d$ and $b, a, n, m, d$.
:::

## B. Predict, then run

Write the number down, then check it in a scratch example.

6. `x = 5`; the gradient of `&x - &x`.
7. `x = -2`; `(x.relu() + &x * 3.0).pow(2.0)`: the value and the gradient.
8. `x = 3`, `z = &x * &x`: `x.handle_count()` before and after `drop(z)`.
9. `a = 2`, `b = 3`, `n = &a * &b`, `d = &n + &a` (so $d = ab + a$): the gradients of `n`, `a` and `b` after **three** calls to `d.backward()`.
10. `a = 2`, `b = 3`, `c = &a * &b`, then `a.set_data(10.0)` and `c.backward()`: `c.data()`, `a.grad()`, `b.grad()`.

::: details Answers (measured)
6. `0`: contributions $1$ and $-1$ cancel.
7. Value `36`, gradient `-36`. relu is off, so the inside is $-6$, and $2 \times (-6) \times 3 = -36$.
8. `3`, then `1`. Both inputs of the product are handles to `x`.
9. `n = 1`, `a = 12`, `b = 6`. Leaves accumulate and computed nodes do not.
10. `6`, `3`, `10`. The value is stale, and the local derivative for `b` uses the new `a` ([Gradient Accumulation §6](/course/part-2/theory/09-gradient-accumulation#stale)).
:::

## C. Explain

11. Why does reverse mode need a graph while forward mode does not?
12. Why can Deriva's graph never contain a reference cycle?
13. Why is `grad` a `Cell` and `name` a `RefCell`?
14. Why does `10.0 * &a` need its own implementation?
15. Why are a node's operation and inputs not stored in cells?

::: details Answers
11. Reverse mode uses forward values in reverse order, after the program has run, so it must remember them.
12. Inputs exist before the node and cannot change, so links only point to older nodes.
13. `f64` is `Copy`, so `Cell` needs no run-time check. A `String` must be read through a guard.
14. `10.0 * &a` calls `Mul` for `f64`. The implementations on `Value` only apply when a `Value` is on the left.
15. A fixed history is what guarantees the graph is acyclic.
:::

## D. Write

16. Add `pub fn sigmoid(&self) -> Value` to the existing `impl Value` in `crates/deriva-autograd/src/ops.rs`, using existing operations only: $\sigma(x) = 1/(1 + e^{-x})$. Define the method in the crate that owns `Value`. In a separate example or test crate, write a free function taking `&Value` instead.
17. Write a function that returns the number of leaves of a graph.

::: details Answers
16. `1.0 / (1.0 + (-self).exp())`, where `self` is a `&Value`.
17. `reachable(root).iter().filter(|v| v.op() == Op::Input).count()`
:::

## Completion criteria

- [ ] I answered A and B before opening the answers.
- [ ] I can explain every answer in C aloud.

## Next {#next}

Continue to [Gradient Checking Experiments](/course/part-2/practice/experiments).

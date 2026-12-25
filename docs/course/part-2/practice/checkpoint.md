---
title: Part II Checkpoint
---

# Part II Checkpoint

Work from memory first, with the course closed. Then use the answers to find gaps.

## 1. Explain without the documentation

1. What is automatic differentiation, and how does it differ from the other two methods?
2. What is an adjoint, and how does it differ from a tangent?
3. Why do contributions add?
4. Why does backpropagation need a reversed topological order?
5. When is graph memory freed?
6. What are `Rc`, `Weak`, `Cell` and `RefCell` for?

::: details What a good answer includes
1. It applies the chain rule to the operations that ran, on numbers. Numerical approximates with a step. Symbolic produces a formula, which can swell.
2. The derivative of the output with respect to a node; a tangent is the derivative of a node with respect to an input.
3. Small effects through different routes add, because their interactions vanish faster.
4. A node's gradient must be complete before it is passed on, so all its users must go first.
5. When the last handle goes. Parameters survive because something else holds them.
6. Shared ownership; a handle that does not own; unchecked changes of `Copy` data through shared access; run-time-checked borrowing of anything.
:::

## 2. Implement independently

Each task comes with an **acceptance test file**: a complete integration test that checks the behaviour the task asks for through the interface stated in the task. Write your solution first, save the test file under `crates/deriva-autograd/tests/`, and run the command under it. The tests compare your code with the engine or with the lesson's recursive search, so they pass for any correct solution and do not reveal the reference one.

**Task A.** Rewrite `topological_order` in `graph.rs` without recursion, keeping its signature, `pub fn topological_order(root: &Value) -> Vec<Value>`. It must pass every test in `graph.rs`, produce the same order (and so the same trace) as the recursive version, and handle a chain of a million additions.

::: details Hint
Keep a stack of (node, index of the next input to visit). A node is finished when it has no next input.
:::

::: code-group

```rust [crates/deriva-autograd/tests/checkpoint_topological_order.rs]
//! Acceptance tests for the Part II checkpoint, task A: a topological order
//! without recursion.
//!
//! They call `deriva_autograd::graph::topological_order(&Value) -> Vec<Value>`
//! and compare it with the recursive depth-first search of the lesson.

use std::collections::HashSet;

use deriva_autograd::Value;
use deriva_autograd::graph::topological_order;

/// The lesson's recursive version: the order the new one must reproduce.
fn recursive_order(root: &Value) -> Vec<usize> {
    fn visit(value: &Value, visited: &mut HashSet<usize>, order: &mut Vec<usize>) {
        if visited.insert(value.id()) {
            for input in value.inputs() {
                visit(input, visited, order);
            }
            order.push(value.id());
        }
    }
    let mut order = Vec::new();
    visit(root, &mut HashSet::new(), &mut order);
    order
}

fn ids(order: &[Value]) -> Vec<usize> {
    order.iter().map(Value::id).collect()
}

fn graphs() -> Vec<Value> {
    let a = Value::new(2.0);
    let b = Value::new(3.0);
    let c = Value::new(-1.0);
    let running = &a * &b + &a;
    let long = (&a + 1.0) * 3.0 + 4.0;
    let paths = &a * &long + &long;
    let square = &b * &b;
    let mixed = (&running * &c).tanh() + (&paths - &square) / (&c * &c + 2.0);
    vec![a, running, paths, square, mixed]
}

#[test]
fn the_order_is_the_same_as_the_recursive_search() {
    for root in graphs() {
        assert_eq!(ids(&topological_order(&root)), recursive_order(&root));
    }
}

#[test]
fn every_node_appears_once_after_its_inputs_and_the_root_is_last() {
    for root in graphs() {
        let order = topological_order(&root);
        let mut seen = HashSet::new();
        for value in &order {
            for input in value.inputs() {
                assert!(seen.contains(&input.id()), "an input came after its user");
            }
            assert!(seen.insert(value.id()), "a node was listed twice");
        }
        assert_eq!(order.last().map(Value::id), Some(root.id()));
    }
}

#[test]
fn a_chain_of_a_million_additions_is_ordered() {
    let mut x = Value::new(0.0);
    for _ in 0..1_000_000 {
        x = &x + 1.0;
    }
    let order = topological_order(&x);
    let (length, last) = (order.len(), order.last().map(Value::id));
    let root = x.id();
    // Dropping a chain this deep recurses once per node and overflows the
    // stack, so the test deliberately leaks it before checking anything.
    std::mem::forget(order);
    std::mem::forget(x);
    assert_eq!(length, 2_000_001);
    assert_eq!(last, Some(root));
}
```

:::

```bash
cargo test -p deriva-autograd --test checkpoint_topological_order
```

With the recursive version, the million-node test overflows the stack (`has overflowed its stack`) and aborts the whole test program before it prints a summary. The test builds about two million nodes: in a debug build on an Apple M3 it took 3.5 seconds on an idle machine and used about 350 MB.

:::: details Reference solution
The complete `graph.rs`, with `topological_order` rewritten and the recursive helper `visit` removed:

::: code-group

```rust [crates/deriva-autograd/src/graph.rs]
//! Walking a computational graph.
//!
//! Course: `docs/course/part-2/implementation/04-implementing-topological-traversal.md`.

use std::collections::HashSet;

use crate::value::Value;

/// Every node reachable from `root`, each listed once, root first.
pub fn reachable(root: &Value) -> Vec<Value> {
    let mut visited = HashSet::new();
    let mut found = Vec::new();
    let mut pending = vec![root.clone()];
    while let Some(value) = pending.pop() {
        if visited.insert(value.id()) {
            pending.extend(value.inputs().iter().cloned());
            found.push(value);
        }
    }
    found
}

/// The number of edges: one for every input of every reachable node.
pub fn edge_count(root: &Value) -> usize {
    reachable(root).iter().map(|v| v.inputs().len()).sum()
}

/// The size the graph would have if shared nodes were copied at each use.
///
/// This takes time proportional to its answer, which can grow exponentially
/// with the number of nodes. It exists to show why sharing matters.
pub fn tree_size(root: &Value) -> usize {
    1 + root.inputs().iter().map(tree_size).sum::<usize>()
}

/// Every node reachable from `root`, with inputs always before the nodes that
/// use them. The root comes last.
///
/// The algorithm is a depth-first search that lists a node after all its
/// inputs (post-order). Instead of calling itself, it keeps its own stack of
/// `(node, index of the next input to visit)` on the heap, so the depth of the
/// graph is limited by memory, not by the call stack. It lists the nodes in
/// the same order as the recursive version.
pub fn topological_order(root: &Value) -> Vec<Value> {
    let mut visited = HashSet::from([root.id()]);
    let mut order = Vec::new();
    let mut pending = vec![(root.clone(), 0)];
    while let Some((value, next_input)) = pending.pop() {
        match value.inputs().get(next_input).cloned() {
            Some(input) => {
                pending.push((value, next_input + 1));
                if visited.insert(input.id()) {
                    pending.push((input, 0));
                }
            }
            None => order.push(value),
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_input_is_listed_once() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a * &b + &a;
        assert_eq!(reachable(&d).len(), 4);
        assert_eq!(edge_count(&d), 4);
        assert_eq!(tree_size(&d), 5);
    }

    #[test]
    fn both_edges_of_a_square_are_counted() {
        let a = Value::new(2.0);
        let square = &a * &a;
        assert_eq!(reachable(&square).len(), 2);
        assert_eq!(edge_count(&square), 2);
    }

    #[test]
    fn doubling_grows_the_tree_exponentially_and_the_graph_linearly() {
        let mut x = Value::new(1.0);
        for _ in 0..10 {
            x = &x + &x;
        }
        assert_eq!(reachable(&x).len(), 11);
        assert_eq!(tree_size(&x), 2047); // 2^11 - 1
    }

    /// Checks the defining property on every edge, not one particular order.
    fn assert_inputs_come_first(order: &[Value]) {
        for (position, value) in order.iter().enumerate() {
            for input in value.inputs() {
                let before = order[..position].iter().any(|v| v.id() == input.id());
                assert!(before, "{input:?} must come before {value:?}");
            }
        }
    }

    #[test]
    fn inputs_come_before_their_users() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a * &b + &a;
        let order = topological_order(&d);
        assert_eq!(order.len(), 4);
        assert_eq!(order[3].id(), d.id());
        assert_inputs_come_first(&order);
    }

    #[test]
    fn a_node_reached_by_short_and_long_paths_comes_after_its_inputs() {
        let a = Value::new(2.0);
        let long = (&a + 1.0) * 3.0 + 4.0;
        let d = &a * &long + &long;
        assert_inputs_come_first(&topological_order(&d));
    }

    #[test]
    fn a_leaf_is_its_own_order() {
        let a = Value::new(2.0);
        assert_eq!(topological_order(&a).len(), 1);
    }

    #[test]
    fn it_visits_the_same_nodes_as_reachable() {
        let a = Value::new(2.0);
        let d = (&a + &a) * (&a * 3.0);
        let mut left: Vec<usize> = topological_order(&d).iter().map(Value::id).collect();
        let mut right: Vec<usize> = reachable(&d).iter().map(Value::id).collect();
        left.sort();
        right.sort();
        assert_eq!(left, right);
    }

    #[test]
    fn operand_order_does_not_break_the_order() {
        let a = Value::new(2.0);
        let n = &a * 3.0;
        let m = &n * 5.0;
        assert_inputs_come_first(&topological_order(&(&n + &m)));
        assert_inputs_come_first(&topological_order(&(&m + &n)));
    }
}
```

:::

The running example still prints the trace of [Implementing Backward Propagation](/course/part-2/implementation/05-implementing-backward-propagation):

::: code-group

```text [Output of: cargo run --quiet --example backward_pass]
seed   d: grad = 1
d -> n: 1 * 1 = 1,  grad 0 -> 1
d -> a: 1 * 1 = 1,  grad 0 -> 1
n -> a: 1 * 3 = 3,  grad 1 -> 4
n -> b: 1 * 2 = 2,  grad 0 -> 2

a(data = 2, grad = 4)
b(data = 3, grad = 2)
n(data = 6, grad = 1)
d(data = 8, grad = 1)

after a second backward: a(data = 2, grad = 8)
after zero_grad:         a(data = 2, grad = 0)
```

:::

Verified in CI with the Part II code: the `graph.rs` tests, the acceptance tests and `scripts/check.sh` (rustfmt, clippy with `-D warnings`) pass, and the trace above is compared exactly. **Dropping** a chain of a million additions still overflows the stack, because each node's `Drop` releases its inputs recursively, which is why the test leaks the chain ([Topological Sorting §6](/course/part-2/theory/08-topological-sorting#recursion-limit)).
::::

**Task B.** Write a forward-mode program using dual numbers with `+`, `*` and `tanh`. Differentiate $\tanh(ab + a)$ at $a = 0.2$, $b = 0.3$ with respect to both inputs, and compare with the engine.

Put it in `crates/deriva-autograd/examples/dual_numbers.rs`. The acceptance tests include that file as a module, so it must provide:

- `pub(crate) struct Dual` with two `pub(crate)` fields, `value: f64` and `tangent: f64`;
- `impl Add for Dual` and `impl Mul for Dual`, both with `Output = Dual`;
- `pub(crate) fn tanh(self) -> Dual`.

(`pub(crate)` makes the items visible to the test that includes the file. In the example alone it changes nothing.)

::: code-group

```rust [crates/deriva-autograd/tests/checkpoint_dual_numbers.rs]
//! Acceptance tests for the Part II checkpoint, task B: dual numbers.
//!
//! They include your `examples/dual_numbers.rs` as a module, so it must define
//! `pub(crate) struct Dual` with `pub(crate)` fields `value` and `tangent`
//! (both `f64`), `Add` and `Mul` for `Dual`, and `pub(crate) fn tanh(self) -> Dual`.
//! Every derivative is compared with the engine's backward pass.

#[allow(dead_code)] // the example's `main` is not called here
#[path = "../examples/dual_numbers.rs"]
mod dual_numbers;

use deriva_autograd::Value;
use dual_numbers::Dual;

const PAIRS: [(f64, f64); 4] = [(0.2, 0.3), (-1.5, 2.0), (3.0, -0.25), (0.0, 0.7)];

/// Differentiates a two-input function in forward mode, once per input.
fn forward(f: impl Fn(Dual, Dual) -> Dual, a: f64, b: f64) -> (f64, [f64; 2]) {
    let seed = |value, tangent| Dual { value, tangent };
    let along_a = f(seed(a, 1.0), seed(b, 0.0));
    let along_b = f(seed(a, 0.0), seed(b, 1.0));
    assert_eq!(
        along_a.value, along_b.value,
        "seeding must not change the value"
    );
    (along_a.value, [along_a.tangent, along_b.tangent])
}

/// The same function in reverse mode, with the engine.
fn reverse(f: impl Fn(&Value, &Value) -> Value, a: f64, b: f64) -> (f64, [f64; 2]) {
    let (a, b) = (Value::new(a), Value::new(b));
    let out = f(&a, &b);
    out.backward();
    (out.data(), [a.grad(), b.grad()])
}

fn assert_agree(name: &str, forward: (f64, [f64; 2]), reverse: (f64, [f64; 2])) {
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-12 * y.abs().max(1.0);
    assert!(
        close(forward.0, reverse.0),
        "{name}: values {forward:?} vs {reverse:?}"
    );
    for i in 0..2 {
        assert!(
            close(forward.1[i], reverse.1[i]),
            "{name}: derivative {i}, forward {forward:?} vs reverse {reverse:?}"
        );
    }
}

#[test]
fn addition_agrees_with_the_engine() {
    for (a, b) in PAIRS {
        assert_agree(
            "a + b",
            forward(|a, b| a + b, a, b),
            reverse(|a, b| a + b, a, b),
        );
    }
}

#[test]
fn multiplication_agrees_with_the_engine() {
    for (a, b) in PAIRS {
        assert_agree(
            "a * b",
            forward(|a, b| a * b, a, b),
            reverse(|a, b| a * b, a, b),
        );
        assert_agree(
            "a * a",
            forward(|a, _| a * a, a, b),
            reverse(|a, _| a * a, a, b),
        );
    }
}

#[test]
fn tanh_agrees_with_the_engine() {
    for (a, b) in PAIRS {
        assert_agree(
            "tanh(a * b)",
            forward(|a, b| (a * b).tanh(), a, b),
            reverse(|a, b| (a * b).tanh(), a, b),
        );
    }
}

#[test]
fn the_task_function_agrees_with_the_engine() {
    for (a, b) in PAIRS {
        assert_agree(
            "tanh(ab + a)",
            forward(|a, b| (a * b + a).tanh(), a, b),
            reverse(|a, b| (a * b + a).tanh(), a, b),
        );
    }
}
```

:::

```bash
cargo test -p deriva-autograd --test checkpoint_dual_numbers
cargo run --example dual_numbers
```

:::: details Reference solution
::: code-group

```rust [crates/deriva-autograd/examples/dual_numbers.rs]
//! Forward-mode differentiation with dual numbers, checked against backward.

use deriva_autograd::Value;
use std::ops::{Add, Mul};

/// A value together with its rate of change along one chosen input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dual {
    pub(crate) value: f64,
    pub(crate) tangent: f64,
}

impl Add for Dual {
    type Output = Dual;

    fn add(self, other: Dual) -> Dual {
        Dual {
            value: self.value + other.value,
            tangent: self.tangent + other.tangent,
        }
    }
}

impl Mul for Dual {
    type Output = Dual;

    fn mul(self, other: Dual) -> Dual {
        Dual {
            value: self.value * other.value,
            tangent: self.tangent * other.value + self.value * other.tangent,
        }
    }
}

impl Dual {
    pub(crate) fn tanh(self) -> Dual {
        let value = self.value.tanh();
        Dual {
            value,
            tangent: (1.0 - value.powi(2)) * self.tangent,
        }
    }
}

fn main() {
    let seed = |value, tangent| Dual { value, tangent };
    let f = |a: Dual, b: Dual| (a * b + a).tanh();
    let with_respect_to_a = f(seed(0.2, 1.0), seed(0.3, 0.0)).tangent;
    let with_respect_to_b = f(seed(0.2, 0.0), seed(0.3, 1.0)).tangent;

    let (a, b) = (Value::new(0.2), Value::new(0.3));
    (&a * &b + &a).tanh().backward();
    println!("forward mode: {with_respect_to_a:.12} {with_respect_to_b:.12}");
    println!("reverse mode: {:.12} {:.12}", a.grad(), b.grad());
}
```

:::

Its output:

::: code-group

```text [Output of (macOS): cargo run --quiet --example dual_numbers]
forward mode: 1.215933916712 0.187066756417
reverse mode: 1.215933916712 0.187066756417
```

:::

Forward mode needed two evaluations, one per input. Reverse mode needed one sweep. The last digits depend on the platform's `tanh`, so this output is compared exactly only on macOS; the acceptance tests compare with a tolerance of $10^{-12}$ everywhere.
::::

## 3. Debug an incorrect implementation

Each change introduces one bug into the finished engine. Predict which tests fail, make the change, run `cargo test -p deriva-autograd --no-fail-fast`, compare, and revert. The answers count the lesson's tests only: move your section 2 files aside first, or expect extra failures in them.

**Bug A**, in `op.rs`: `(Op::Mul, [x, y]) => vec![*x, *y]`

**Bug B**, in `backward.rs`: `let grad_after = contribution;`

**Bug C**, in `backward.rs`: remove `value.set_grad(0.0);` from the first loop in `run_backward` (write `let _ = value;` in its place).

**Bug D**, in `backward.rs`: `for node in order.iter()`

**Bug E**, in `op.rs`: `(Op::Tanh, [x]) => vec![1.0 - x.tanh()]`

**Bug F**, in `op.rs`: `(Op::Div, [x, y]) => vec![1.0 / y, (x / y) / y]`

**Bug G**, in `op.rs`: delete the line `(Op::Pow(0.0), [_]) => vec![0.0],`

**Bug H**, in `backward.rs`, replace the first line of `run_backward` with:

```rust
let mut order = crate::graph::reachable(self);
order.reverse();
```

**Bug I**, in `backward.rs`: `self.set_grad(1.0);` in place of `self.set_grad(self.grad() + 1.0);`

**Bug J**, in `op.rs`: the relu value written as `(Op::Relu, [x]) => x.max(0.0),`

::: details Answers (observed)
- **A. Local derivatives swapped.** 12 tests fail, including `local_derivatives_match_hand_calculations`.
- **B. Overwriting.** 10 fail, including `a_node_used_twice_by_one_operation_receives_both_contributions`. Graphs where every node has one user still work.
- **C. Old gradients re-sent.** Exactly 1 fails: `calling_backward_twice_doubles_leaf_gradients`.
- **D. Wrong direction.** 11 fail, including the doc test.
- **E. Missing square.** 5 fail, including `exponential_logarithm_and_tanh`.
- **F. Wrong sign.** 3 fail: `local_derivatives_match_hand_calculations`, `subtraction_division_and_negation` and `every_operation_in_one_expression`.
- **G. NaN at zero.** Exactly 1 fails: `the_zero_power_is_constant_even_at_zero`. Every gradient check passes, because none visits $x = 0$.
- **H. Not a topological order.** Exactly 1 fails: `contributions_arrive_before_a_shared_node_sends_its_own`. An earlier draft of that test built only `&n + &m`, and **every** test passed with this bug. The order of two operands decided whether it was caught.
- **I. Seed assigned.** Exactly 1 fails: `a_leaf_root_accumulates_its_seed_across_calls`. A computed root was just reset to 0, so only a root that is a leaf shows the difference. This bug survived the first version of the tests.
- **J. NaN hidden.** Exactly 1 fails: `a_nan_input_is_never_hidden_by_the_value`. `f64::max` ignores NaN, so relu of NaN becomes 0. Every gradient check passes, because none visits NaN.
:::

## 4. Explain the architectural decisions

7. Why `Rc` nodes rather than an arena? What would make you change your mind?
8. Why an `enum` of operations rather than closures?
9. Why `Cell` rather than `RefCell` for gradients?
10. Why does a wrong input count panic, while a bad snapshot returns `Result`?
11. Why is JSON written by hand?
12. Why is the exponent of `pow` a constant?

::: details What a good answer includes
7. Persistent parameters, no lifetimes in user code, and an ordering you can see. Measured cost, deep graphs or multithreading could change it.
8. Operations can be inspected, exported and tested directly. The price is a closed set.
9. `f64` is `Copy`, so no run-time checks and no panics.
10. The first is a programming mistake, the second a fact about the data.
11. One small format, write only. Reading would justify `serde`.
12. The derivative with respect to the exponent is NaN for negative bases, which would break squared errors.
:::

## Completion criteria

- [ ] I answered sections 1 and 4 before opening the answers.
- [ ] My iterative sort and my dual numbers pass every test, including the acceptance tests.
- [ ] I predicted most failing tests in section 3.

## Next {#next}

Continue to [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors).

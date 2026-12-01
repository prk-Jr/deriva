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

**Task A.** Rewrite `topological_order` without recursion. It must pass every test in `graph.rs`, produce the same trace for the running example, and handle a chain of a million additions.

::: details Hint
Keep a stack of (node, index of the next input to visit). A node is finished when it has no next input.
:::

::: details Reference solution
Replace `topological_order` and `visit` with:

```rust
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
```

Verified: all 64 tests passed, `cargo fmt --check` and `cargo clippy -D warnings` were clean, the `backward_pass` output was identical, and a chain of 1,000,000 additions (2,000,001 nodes) was ordered. That run used `std::mem::forget` on the graph and exited, because **dropping** such a chain still overflows the stack ([Topological Sorting §6](/course/part-2/theory/08-topological-sorting#recursion-limit)).
:::

**Task B.** Write a forward-mode program using dual numbers with `+`, `*` and `tanh`. Differentiate $\tanh(ab + a)$ at $a = 0.2$, $b = 0.3$ with respect to both inputs, and compare with the engine.

::: details Reference solution
A complete file, for example `crates/deriva-autograd/examples/dual_numbers.rs`:

```rust
//! Forward-mode differentiation with dual numbers, checked against backward.

use deriva_autograd::Value;
use std::ops::{Add, Mul};

#[derive(Debug, Clone, Copy)]
struct Dual {
    value: f64,
    tangent: f64,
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
    fn tanh(self) -> Dual {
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

Its output:

```text
forward mode: 1.215933916712 0.187066756417
reverse mode: 1.215933916712 0.187066756417
```

Forward mode needed two evaluations, one per input. Reverse mode needed one sweep.
:::

## 3. Debug an incorrect implementation

Each change introduces one bug into the finished engine. Predict which tests fail, make the change, run `cargo test -p deriva-autograd --no-fail-fast`, compare, and revert.

**Bug A**, in `op.rs`: `(Op::Mul, [x, y]) => vec![*x, *y]`

**Bug B**, in `backward.rs`: `let grad_after = contribution;`

**Bug C**, in `backward.rs`: remove `value.set_grad(0.0);` from the first loop in `run_backward` (write `let _ = value;` in its place).

**Bug D**, in `backward.rs`: `for node in order.iter()`

**Bug E**, in `op.rs`: `(Op::Tanh, [x]) => vec![1.0 - x.tanh()]`

**Bug F**, in `op.rs`: `(Op::Div, [x, y]) => vec![1.0 / y, x / (y * y)]`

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
- [ ] My iterative sort passes every test.
- [ ] I predicted most failing tests in section 3.

## Next {#next}

Continue to [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors).

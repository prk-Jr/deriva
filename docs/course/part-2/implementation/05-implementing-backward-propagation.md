---
track: implementation
lesson: Part II · Implementation lesson 5
status: available
prerequisites:
  - text: "Reverse-Mode Differentiation"
    link: /course/part-2/theory/05-reverse-mode-differentiation
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
  - text: "Gradient Accumulation"
    link: /course/part-2/theory/09-gradient-accumulation
  - text: "Numerical vs Symbolic vs Automatic Differentiation"
    link: /course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation
companions:
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
---

# Implementing Backward Propagation

<LessonMeta />

This is the moment the engine becomes an engine: one call fills in every gradient. You also connect it to Part I, so that finite differences check the result.

## Learning objective

Implement the backward pass with correct accumulation, record its steps, and verify it numerically.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The algorithm | [Backpropagation §1](/course/part-2/theory/07-backpropagation#algorithm) |
| Both kinds of accumulation | [Gradient Accumulation §1–3](/course/part-2/theory/09-gradient-accumulation#within) |
| Why contributions add | [Chain Rule §2](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#why-add) |
| Gradient checking | [Three Methods §6](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |
| `central_difference` | [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives) |

Finish [Implementing Topological Traversal](/course/part-2/implementation/04-implementing-topological-traversal) first.

## What you will build

```text
crates/deriva-autograd/
├── Cargo.toml                  ← step 1 (new version)
├── src/
│   ├── lib.rs                  ← step 3 (new version)
│   └── backward.rs             ← step 2
├── tests/
│   └── gradient_check.rs       ← step 4
└── examples/
    └── backward_pass.rs        ← step 5
```

```rust
// Overview only
value.backward();
value.backward_with_trace();   // Vec<BackwardStep>
value.zero_grad();
```

## Step 1 — A development dependency

**Why.** The tests need `central_difference`.

| Part | Why here |
| --- | --- |
| `[dev-dependencies]` | Compiled for tests and examples only; users of the engine never build it |
| `path = "../deriva-core"` | A crate in the same workspace, with no download |

*Alternative not chosen:* a copy of the finite-difference code. A referee should be independent and already tested.

::: code-group

```toml [crates/deriva-autograd/Cargo.toml]
[package]
name = "deriva-autograd"
description = "Scalar computational graphs and reverse-mode automatic differentiation."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

# The engine itself uses only the standard library.
[dependencies]

# Finite differences from Part I check our gradients. Tests only: users of the
# engine never build this dependency.
[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

## Step 2 — The backward pass

**Why.** It implements the algorithm line by line, and reports each event so that tests and visualizations can see it.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `impl Value` in a second file | Methods of a type may be split across modules of its crate | Below |
| `enum BackwardStep` with fields | A seed and a propagation carry different data | [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `impl FnMut(BackwardStep)` | The recorder *modifies* a list, so `Fn` would be too strict | [Rust Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do) |
| `.iter().rev()` | Users before inputs | [Topological Sorting §1](/course/part-2/theory/08-topological-sorting#definition) |
| `.zip(derivatives)` | Pairs each input with its local derivative | [Chain Rule §1](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#local-derivative) |
| `target.set_grad(grad_before + contribution)` | Accumulates | [Accumulation §1](/course/part-2/theory/09-gradient-accumulation#within) |

Splitting `impl Value` keeps reverse mode in one place, instead of growing `value.rs` forever.

*Alternatives not chosen:*

- **Overwriting gradients:** wrong whenever a node has several users.
- **Resetting everything**, leaves included: simple, but prevents accumulation across passes.
- **Resetting nothing:** a second pass sends old contributions again ([Accumulation §3](/course/part-2/theory/09-gradient-accumulation#reset)).
- **Always recording:** ordinary training would pay for lists nobody reads. Here `backward` passes a recorder that does nothing.

::: code-group

```rust [crates/deriva-autograd/src/backward.rs]
//! Reverse-mode differentiation: filling in every gradient in one sweep.
//!
//! Course: `docs/course/part-2/implementation/05-implementing-backward-propagation.md`.

use crate::graph::topological_order;
use crate::op::Op;
use crate::value::Value;

/// One event of a backward pass, in the order it happened.
#[derive(Debug, Clone)]
pub enum BackwardStep {
    /// The root received its starting gradient.
    Seed {
        /// The root of the backward pass.
        node: Value,
        /// The root's gradient after seeding.
        grad_after: f64,
    },
    /// A node sent a contribution along the edge to one of its inputs.
    Propagate {
        /// The node whose gradient is being distributed.
        node: Value,
        /// The input receiving the contribution.
        target: Value,
        /// The derivative of `node` with respect to this input.
        local_derivative: f64,
        /// What was added: the node's gradient times the local derivative.
        contribution: f64,
        /// The target's gradient before the contribution.
        grad_before: f64,
        /// The target's gradient after the contribution.
        grad_after: f64,
    },
}

impl Value {
    /// Computes the derivative of this value with respect to every node it
    /// depends on.
    ///
    /// Gradients of computed nodes are reset first. Gradients of **leaves
    /// accumulate** across calls; use [`Value::zero_grad`] to clear them.
    pub fn backward(&self) {
        self.run_backward(|_| {});
    }

    /// Like [`Value::backward`], and returns every step taken.
    pub fn backward_with_trace(&self) -> Vec<BackwardStep> {
        let mut steps = Vec::new();
        self.run_backward(|step| steps.push(step));
        steps
    }

    /// Sets the gradient of this node, and of every node it depends on, to zero.
    pub fn zero_grad(&self) {
        for value in topological_order(self) {
            value.set_grad(0.0);
        }
    }

    fn run_backward(&self, mut record: impl FnMut(BackwardStep)) {
        let order = topological_order(self);

        // A computed node's gradient belongs to one backward pass. Leaving an
        // old one in place would propagate it a second time.
        for value in order.iter().filter(|value| value.op() != Op::Input) {
            value.set_grad(0.0);
        }

        self.set_grad(self.grad() + 1.0);
        record(BackwardStep::Seed {
            node: self.clone(),
            grad_after: self.grad(),
        });

        for node in order.iter().rev() {
            let numbers: Vec<f64> = node.inputs().iter().map(Value::data).collect();
            let derivatives = node.op().local_derivatives(&numbers);
            for (target, local_derivative) in node.inputs().iter().zip(derivatives) {
                let contribution = node.grad() * local_derivative;
                let grad_before = target.grad();
                let grad_after = grad_before + contribution;
                target.set_grad(grad_after);
                record(BackwardStep::Propagate {
                    node: node.clone(),
                    target: target.clone(),
                    local_derivative,
                    contribution,
                    grad_before,
                    grad_after,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_running_example_has_the_gradients_worked_out_by_hand() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let n = &a * &b;
        let d = &n + &a;
        d.backward();
        assert_eq!(d.grad(), 1.0);
        assert_eq!(n.grad(), 1.0);
        assert_eq!(a.grad(), 4.0);
        assert_eq!(b.grad(), 2.0);
    }

    #[test]
    fn a_node_used_twice_by_one_operation_receives_both_contributions() {
        let a = Value::new(3.0);
        (&a * &a).backward();
        assert_eq!(a.grad(), 6.0); // d(a*a)/da = 2a
    }

    #[test]
    fn contributions_arrive_before_a_shared_node_sends_its_own() {
        // n feeds d directly and through m, so n must wait for m. Both operand
        // orders are tested: a wrong traversal can get one of them right by luck.
        for swap in [false, true] {
            let a = Value::new(2.0);
            let n = &a * 3.0;
            let m = &n * 5.0;
            let d = if swap { &m + &n } else { &n + &m };
            d.backward();
            assert_eq!(n.grad(), 6.0); // 1 + 5
            assert_eq!(a.grad(), 18.0); // 3 * 6
        }
    }

    #[test]
    fn calling_backward_twice_doubles_leaf_gradients() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let n = &a * &b;
        let d = &n + &a;
        d.backward();
        d.backward();
        assert_eq!(a.grad(), 8.0);
        assert_eq!(b.grad(), 4.0);
        assert_eq!(n.grad(), 1.0);
    }

    #[test]
    fn zero_grad_clears_the_whole_graph() {
        let a = Value::new(2.0);
        let d = &a * &a;
        d.backward();
        d.zero_grad();
        assert_eq!(a.grad(), 0.0);
        assert_eq!(d.grad(), 0.0);
        d.backward();
        assert_eq!(a.grad(), 4.0);
    }

    #[test]
    fn a_leaf_is_its_own_derivative() {
        let a = Value::new(7.0);
        a.backward();
        assert_eq!(a.grad(), 1.0);
    }

    #[test]
    fn a_leaf_root_accumulates_its_seed_across_calls() {
        // The root is also a leaf, so the second seed must add to the first.
        let a = Value::new(7.0);
        a.backward();
        a.backward();
        assert_eq!(a.grad(), 2.0);
    }

    #[test]
    fn nodes_the_root_does_not_depend_on_are_untouched() {
        let a = Value::new(2.0);
        let unrelated = &a * 10.0;
        (&a + 1.0).backward();
        assert_eq!(a.grad(), 1.0);
        assert_eq!(unrelated.grad(), 0.0);
    }

    #[test]
    fn the_trace_has_one_seed_and_one_step_per_edge() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let steps = (&a * &b + &a).backward_with_trace();
        assert_eq!(steps.len(), 5);
        assert!(matches!(steps[0], BackwardStep::Seed { grad_after, .. } if grad_after == 1.0));
    }
}
```

:::

A node used twice by one operation (`&a * &a`) appears twice in `inputs()`, so it receives both contributions with no special case.

## Step 3 — The crate root

**Why.** It declares the module, and the doc test becomes the running example.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub use backward::BackwardStep` | Callers match on it | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

*Alternative not chosen:* a free function `backward(&value)`. A method reads naturally at the end of an expression.

::: code-group

```rust [crates/deriva-autograd/src/lib.rs]
//! # deriva-autograd
//!
//! A scalar automatic-differentiation engine, built one lesson at a time.
//!
//! ```
//! use deriva_autograd::Value;
//!
//! let a = Value::new(2.0);
//! let b = Value::new(3.0);
//! let d = &a * &b + &a;
//! d.backward();
//! assert_eq!(a.grad(), 4.0); // b + 1
//! assert_eq!(b.grad(), 2.0); // a
//! ```

pub mod backward;
pub mod graph;
pub mod op;
pub mod ops;
pub mod value;

pub use backward::BackwardStep;
pub use op::Op;
pub use value::Value;
```

:::

```bash
cargo test -p deriva-autograd --lib
```

34 unit tests pass. One of them, `a_leaf_root_accumulates_its_seed_across_calls`, checks that the seed is *added*: writing `self.set_grad(1.0)` would pass every other test, because a computed root was just reset to 0. The test `contributions_arrive_before_a_shared_node_sends_its_own` tries **both operand orders**. An earlier draft of this lesson tried only one, and a deliberately wrong traversal passed every test.

## Step 4 — Gradient checks

**Why.** Hand-computed answers cover a few cases. A second, independent method covers any expression.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `impl Fn(&[Value]) -> Value` | The expression under test, rebuilt for every evaluation | [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `central_difference(…, 1e-5)` | Close to its best step | [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is) |
| Relative error with a floor of 1 | Works for large and small gradients | [Three Methods §6](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |

*Alternatives not chosen:* the forward difference (less accurate), and property-based testing with `proptest` (a dependency; fixed cases are enough for two operations).

::: code-group

```rust [crates/deriva-autograd/tests/gradient_check.rs]
//! Compares backward-pass gradients with Part I's finite differences.
//!
//! Theory: docs/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation.md

use deriva_autograd::Value;
use deriva_core::central_difference;

/// Differentiates `f` with respect to each input by both methods and compares.
fn check(name: &str, f: impl Fn(&[Value]) -> Value, point: &[f64]) {
    let leaves: Vec<Value> = point.iter().map(|&x| Value::new(x)).collect();
    f(&leaves).backward();

    for (index, leaf) in leaves.iter().enumerate() {
        let along_one_input = |x: f64| {
            let moved: Vec<Value> = point
                .iter()
                .enumerate()
                .map(|(i, &p)| Value::new(if i == index { x } else { p }))
                .collect();
            f(&moved).data()
        };
        let numerical = central_difference(along_one_input, point[index], 1e-5).unwrap();
        let automatic = leaf.grad();
        // f64::max ignores NaN, but a NaN gradient still fails: it makes `error`
        // NaN, and `NaN < 1e-8` is false.
        let scale = automatic.abs().max(numerical.abs()).max(1.0);
        let error = (automatic - numerical).abs() / scale;
        assert!(
            error < 1e-8,
            "{name}, input {index}: automatic {automatic}, numerical {numerical}"
        );
    }
}

#[test]
fn addition_and_multiplication() {
    check("a + b", |v| &v[0] + &v[1], &[2.0, 3.0]);
    check("a * b", |v| &v[0] * &v[1], &[2.0, 3.0]);
}

#[test]
fn shared_inputs_accumulate() {
    check("(a * b) + a", |v| &v[0] * &v[1] + &v[0], &[2.0, 3.0]);
    check("a * a * a", |v| &v[0] * &v[0] * &v[0], &[-1.5]);
}

#[test]
fn several_paths_of_different_lengths() {
    let f = |v: &[Value]| {
        let n = &v[0] * &v[1];
        let m = &n + &v[2];
        &n * &m + &v[0]
    };
    check("n = a*b, n * (n + c) + a", f, &[0.5, -2.0, 1.25]);
}
```

:::

```bash
cargo test -p deriva-autograd --test gradient_check
```

3 tests pass, each comparing every input.

## Step 5 — The example

**Why.** It prints the whole backward pass, including accumulation. *Alternative not chosen:* printing only final gradients, which hides the mechanism.

| Primitive | Why here |
| --- | --- |
| `match` on `BackwardStep` | Each kind of step prints differently |
| `unwrap_or_else` | Falls back to the id for unnamed nodes |

::: code-group

```rust [crates/deriva-autograd/examples/backward_pass.rs]
//! # Example: a backward pass, step by step
//!
//! **Demonstrates:** seeding, propagation and accumulation in `d = (a * b) + a`.
//!
//! **Theory:** `docs/course/part-2/theory/07-backpropagation.md`
//!
//! **Run:** `cargo run --example backward_pass`
//!
//! **Experiment:** change `d` to `&n * &a`. Work out every line before running.

use deriva_autograd::{BackwardStep, Value};

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let n = (&a * &b).with_name("n");
    let d = (&n + &a).with_name("d");

    for step in d.backward_with_trace() {
        match step {
            BackwardStep::Seed { node, grad_after } => {
                println!("seed   {}: grad = {grad_after}", name(&node));
            }
            BackwardStep::Propagate {
                node,
                target,
                local_derivative,
                contribution,
                grad_before,
                grad_after,
            } => println!(
                "{} -> {}: {} * {local_derivative} = {contribution},  grad {grad_before} -> {grad_after}",
                name(&node),
                name(&target),
                node.grad(),
            ),
        }
    }

    println!();
    for value in [&a, &b, &n, &d] {
        println!("{value:?}");
    }

    d.backward();
    println!();
    println!("after a second backward: {a:?}");
    d.zero_grad();
    println!("after zero_grad:         {a:?}");
}

fn name(value: &Value) -> String {
    value.name().unwrap_or_else(|| format!("#{}", value.id()))
}
```

:::

```bash
cargo run --example backward_pass
```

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

Line by line, this is the table from [Reverse-Mode Differentiation §2](/course/part-2/theory/05-reverse-mode-differentiation). The fourth line shows accumulation: `a` goes from 1 to 4. A second pass doubles the leaf to 8, and `zero_grad` clears it. Watch the same steps in the [Backpropagation Animator](/visual-lab/backpropagation-animator).

## Experiments

1. Change `d` to `&n * &a`. Work out every line first.
2. Remove the loop that resets computed nodes. Which test fails, and what is `a` after the second pass?
3. Replace `.rev()` with nothing and run the tests.
4. Seed with `self.set_grad(1.0)` and run the tests. Which one notices, and why only that one?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| Gradients too small for shared nodes | `=` instead of `+=` | Accumulate |
| Second pass gives 15 instead of 8 | Computed nodes not reset | Reset them |
| Only the root and its inputs have gradients | Order not reversed | `.rev()` |
| Gradient check fails near a corner | No derivative exists there | Move the test point |

## Completion criteria

- [ ] All 38 tests pass (34 unit, 3 integration, 1 doc) and the output matches.
- [ ] I can justify every line of `run_backward`.
- [ ] I can explain why a test with one operand order was not enough.

## Next

[Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine).

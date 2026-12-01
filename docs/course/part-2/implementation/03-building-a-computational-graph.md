---
track: implementation
lesson: Part II · Implementation lesson 3
status: available
prerequisites:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
companions:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
---

# Building a Computational Graph

<LessonMeta />

`Value::from_op(Op::Add, &[&n, &a])` works, but nobody wants to write mathematics like that. Now ordinary expressions build graphs, and you get tools to walk them.

## Learning objective

Overload `+` and `*` so expressions build nodes, traverse the graph visiting each node once, and measure why sharing matters.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Operator traits, `From`, `Into` | [Computational Graphs §6](/course/part-2/theory/03-computational-graphs#operators) |
| Graph versus tree | [§1](/course/part-2/theory/03-computational-graphs#graph) |
| `HashSet` | [Topological Sorting §4](/course/part-2/theory/08-topological-sorting#hash-set) |
| Generics and trait bounds | [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics) |

Finish [Representing Operations as Nodes](/course/part-2/implementation/02-representing-operations-as-nodes) first.

## What you will build

```text
crates/deriva-autograd/
├── src/
│   ├── lib.rs                    ← step 3 (new version)
│   ├── ops.rs                    ← step 1
│   └── graph.rs                  ← step 2
└── examples/
    └── computational_graph.rs    ← step 4
```

```rust
// Overview only
let d = &a * &b + &a;
graph::reachable(&d);      // every node, once
graph::edge_count(&d);
graph::tree_size(&d);      // if nothing were shared
```

## Step 1 — Operators

**Why.** Operators turn the formula you would write on paper into graph construction.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `impl Add<R> for &Value` | Makes `&a + …` work without consuming `a` | [Graphs §6](/course/part-2/theory/03-computational-graphs#operators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `type Output = Value` | The result is another node | [§6](/course/part-2/theory/03-computational-graphs#operators) |
| `R: Into<Value>` | One implementation accepts `Value`, `&Value` and `f64` on the right | [§6](/course/part-2/theory/03-computational-graphs#operators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `impl From<f64> for Value` | Constants become leaves | [§6](/course/part-2/theory/03-computational-graphs#operators) |

`impl Add<R> for Value` (an owned left operand) is needed too, because the result of `&a * &b` is an owned `Value` that can then be added to something. It forwards to the borrowed version.

*Alternatives not chosen:* one implementation per pair of types (four per operator, all alike); a macro (shorter, but hides what is generated); no `f64` conversion (then `&a * 10.0` needs an explicit leaf).

::: code-group

```rust [crates/deriva-autograd/src/ops.rs]
//! Operators: ordinary expressions that build graph nodes.
//!
//! Course: `docs/course/part-2/implementation/03-building-a-computational-graph.md`.

use std::ops::{Add, Mul};

use crate::op::Op;
use crate::value::Value;

/// A plain number in an expression becomes an unnamed leaf.
impl From<f64> for Value {
    fn from(number: f64) -> Self {
        Value::new(number)
    }
}

/// A borrowed handle becomes another handle to the same node.
impl From<&Value> for Value {
    fn from(value: &Value) -> Self {
        value.clone()
    }
}

impl<R: Into<Value>> Add<R> for &Value {
    type Output = Value;

    fn add(self, right: R) -> Value {
        Value::from_op(Op::Add, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Add<R> for Value {
    type Output = Value;

    fn add(self, right: R) -> Value {
        &self + right
    }
}

impl<R: Into<Value>> Mul<R> for &Value {
    type Output = Value;

    fn mul(self, right: R) -> Value {
        Value::from_op(Op::Mul, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Mul<R> for Value {
    type Output = Value;

    fn mul(self, right: R) -> Value {
        &self * right
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operators_accept_handles_references_and_numbers() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        assert_eq!((&a + &b).data(), 5.0);
        assert_eq!((&a + b.clone()).data(), 5.0);
        assert_eq!((a.clone() * &b).data(), 6.0);
        assert_eq!((a.clone() * b.clone()).data(), 6.0);
        assert_eq!((&a * 10.0).data(), 20.0);
    }

    #[test]
    fn precedence_is_the_usual_one() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a + &a * &b;
        assert_eq!(d.data(), 8.0);
        assert_eq!(d.op(), Op::Add);
    }

    #[test]
    fn borrowing_an_operand_shares_its_node() {
        let a = Value::new(2.0);
        let square = &a * &a;
        assert_eq!(square.inputs()[0].id(), a.id());
        assert_eq!(square.inputs()[1].id(), a.id());
    }
}
```

:::

## Step 2 — Walking the graph

**Why.** Every later algorithm must visit each node once, even when many paths lead to it.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `HashSet<usize>` of ids | Remembers visited nodes; `insert` returns `false` for repeats | [Topological Sorting §4](/course/part-2/theory/08-topological-sorting#hash-set) |
| A `Vec` used as a stack | Nodes still to visit; `pop` takes the latest | [§3](/course/part-2/theory/08-topological-sorting#dfs) |
| Recursion in `tree_size` | Deliberately ignores sharing, to show its cost | [Chain Rule §3](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#paths) |

*Alternatives not chosen:* comparing nodes by number (different nodes can hold equal numbers), and a visited flag inside the node (hidden state that must be reset).

::: code-group

```rust [crates/deriva-autograd/src/graph.rs]
//! Walking a computational graph.
//!
//! Course: `docs/course/part-2/implementation/03-building-a-computational-graph.md`.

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
}
```

:::

## Step 3 — The crate root

**Why.** It declares both modules. `ops` has no names to re-export: trait implementations apply wherever the type is used.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Makes the modules part of the crate | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

*Alternative not chosen:* re-exporting the graph functions at the root. `graph::reachable` says where it belongs.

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
//! assert_eq!(d.data(), 8.0);
//! ```

pub mod graph;
pub mod op;
pub mod ops;
pub mod value;

pub use op::Op;
pub use value::Value;
```

:::

```bash
cargo test -p deriva-autograd
```

20 unit tests and 1 doc test pass.

## Step 4 — The example

**Why.** It measures sharing and watches graph memory being released. *Alternative not chosen:* a timing comparison. Node counts are exact and the same on every machine.

::: code-group

```rust [crates/deriva-autograd/examples/computational_graph.rs]
//! # Example: expressions that build graphs
//!
//! **Demonstrates:** nodes, edges, sharing, and when graph memory is freed.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example computational_graph`
//!
//! **Experiment:** double `x` 24 times instead of 20. Predict all three columns.

use deriva_autograd::Value;
use deriva_autograd::graph::{edge_count, reachable, tree_size};

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let d = (&a * &b + &a).with_name("d");
    println!("d = (a * b) + a = {}", d.data());
    println!(
        "nodes = {}, edges = {}, as a tree = {}",
        reachable(&d).len(),
        edge_count(&d),
        tree_size(&d)
    );

    println!();
    println!("doublings  nodes  as a tree");
    let mut x = Value::new(1.0);
    for step in 1..=20 {
        x = &x + &x;
        if step % 5 == 0 {
            println!(
                "{step:>9}  {:>5}  {:>9}",
                reachable(&x).len(),
                tree_size(&x)
            );
        }
    }

    println!();
    println!("handles to a while d exists: {}", a.handle_count());
    drop(d);
    println!("handles to a after d is dropped: {}", a.handle_count());
    println!("a is still usable: {a:?}");
}
```

:::

```bash
cargo run --example computational_graph
```

::: code-group

```text [Output of: cargo run --quiet --example computational_graph]
d = (a * b) + a = 8
nodes = 4, edges = 4, as a tree = 5

doublings  nodes  as a tree
        5      6         63
       10     11       2047
       15     16      65535
       20     21    2097151

handles to a while d exists: 3
handles to a after d is dropped: 1
a is still usable: a(data = 2, grad = 0)
```

:::

- The graph of $d$ has 4 nodes, but as a tree it would have 5, because `a` would be copied.
- After 20 doublings the graph has 21 nodes and the tree over two million.
- Dropping `d` also freed the unnamed product, which held the third handle to `a`. The leaf survived, because `main` still holds it ([Accumulation §5](/course/part-2/theory/09-gradient-accumulation#lifecycle)).

The same structure can be explored in the [Computational Graph Inspector](/visual-lab/computational-graph-inspector).

## Experiments

1. Change the loop to 24 doublings. Predict all three columns.
2. Replace `&x + &x` with `&x + 1.0`. How do nodes and tree size grow now?
3. Remove the `if visited.insert(…)` test. Which tests fail?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0382]: borrow of moved value: `a` `` | `a * b` consumed the handles | `&a * &b` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| ``error[E0277]: the trait bound `Value: From<{integer}>` is not satisfied`` | `&a + 1` | `&a + 1.0` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `10.0 * &a` does not compile yet | A number on the left needs its own implementation | Comes in [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `tree_size` never seems to finish | Exponential by design | Use `reachable` |

## Completion criteria

- [ ] All 21 tests pass and the output matches.
- [ ] I can explain why both `&Value` and `Value` implement `Add`.
- [ ] I can explain the difference between 21 and 2,097,151.

## Next

[Implementing Topological Traversal](/course/part-2/implementation/04-implementing-topological-traversal).

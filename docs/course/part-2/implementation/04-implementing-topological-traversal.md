---
track: implementation
lesson: Part II · Implementation lesson 4
status: available
prerequisites:
  - text: "Topological Sorting"
    link: /course/part-2/theory/08-topological-sorting
companions:
  - text: "Topological Sorting"
    link: /course/part-2/theory/08-topological-sorting
---

# Implementing Topological Traversal

<LessonMeta />

`reachable` finds every node, but not in an order that backpropagation can use. This lesson adds one that it can.

## Learning objective

Implement depth-first post-order and test the *defining property* of a topological order, not one particular answer.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Definition of topological order | [Topological Sorting §1](/course/part-2/theory/08-topological-sorting#definition) |
| Why root-first is not enough | [§2](/course/part-2/theory/08-topological-sorting#why-not-simpler) |
| Depth-first post-order | [§3](/course/part-2/theory/08-topological-sorting#dfs) |
| The recursion limit | [§6](/course/part-2/theory/08-topological-sorting#recursion-limit) |

Finish [Building a Computational Graph](/course/part-2/implementation/03-building-a-computational-graph) first.

## What you will build

```text
crates/deriva-autograd/
├── src/
│   └── graph.rs                  ← step 1 (new version)
└── examples/
    └── topological_order.rs      ← step 2
```

```rust
// Overview only
pub fn topological_order(root: &Value) -> Vec<Value>;   // inputs first, root last
```

## Step 1 — The sort

**Why.** A node may propagate its gradient only when every user has contributed. The reverse of this order guarantees it.

| Primitive | Why here | Theory |
| --- | --- | --- |
| Recursive `visit` | Follows the definition directly | [§3](/course/part-2/theory/08-topological-sorting#dfs) |
| `&mut HashSet`, `&mut Vec` | One visited set and one result, shared by all the calls | [§4](/course/part-2/theory/08-topological-sorting#hash-set) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `push` after the loop | That is what makes it post-order | [§3](/course/part-2/theory/08-topological-sorting#dfs) |
| `assert_inputs_come_first` | Checks every edge, so any valid order passes | [§1](/course/part-2/theory/08-topological-sorting#definition) |

*Alternatives not chosen:*

- **Kahn's algorithm** needs links to users, which we do not store ([§5](/course/part-2/theory/08-topological-sorting#kahn)).
- **An explicit stack** avoids the recursion limit but obscures the idea. You write it in [Part II Checkpoint](/course/part-2/practice/checkpoint).
- **Sorting by id** happens to work, because inputs are created first. It would break silently if that ever changed.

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
/// inputs (post-order). It calls itself once per level of the graph, so an
/// extremely deep graph can exhaust the call stack.
pub fn topological_order(root: &Value) -> Vec<Value> {
    let mut visited = HashSet::new();
    let mut order = Vec::new();
    visit(root, &mut visited, &mut order);
    order
}

fn visit(value: &Value, visited: &mut HashSet<usize>, order: &mut Vec<Value>) {
    if !visited.insert(value.id()) {
        return;
    }
    for input in value.inputs() {
        visit(input, visited, order);
    }
    order.push(value.clone());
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

Note `operand_order_does_not_break_the_order`. It builds the same shape with its operands in both orders, because a wrong traversal can get one of them right by luck.

```bash
cargo test -p deriva-autograd
```

25 unit tests and 1 doc test pass.

## Step 2 — The example

**Why.** To compare the valid order with the tempting wrong one. *Alternative not chosen:* a larger graph. Five nodes are the fewest that make the failure easy to see.

| Primitive | Why here |
| --- | --- |
| `reverse` on a `Vec` | Turns inputs-first into users-first |
| `join` | Puts spaces between the names |

::: code-group

```rust [crates/deriva-autograd/examples/topological_order.rs]
//! # Example: an order in which inputs always come first
//!
//! **Demonstrates:** root-first traversal is not a valid backward order;
//! reversed topological order is.
//!
//! **Theory:** `docs/course/part-2/theory/08-topological-sorting.md`
//!
//! **Run:** `cargo run --example topological_order`
//!
//! **Experiment:** write `&c + &e` instead of `&e + &c`. Is the root-first
//! listing now a usable backward order? Was that skill or luck?

use deriva_autograd::Value;
use deriva_autograd::graph::{reachable, topological_order};

fn names(values: &[Value]) -> String {
    let names: Vec<String> = values.iter().filter_map(Value::name).collect();
    names.join(" ")
}

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let c = (&a * &b).with_name("c");
    let e = (&c + &b).with_name("e");
    let d = (&e + &c).with_name("d");

    let order = topological_order(&d);
    let mut backward = order.clone();
    backward.reverse();
    println!("topological order:  {}", names(&order));
    println!("backward order:     {}", names(&backward));
    println!("reachable (root first): {}", names(&reachable(&d)));
}
```

:::

```bash
cargo run --example topological_order
```

::: code-group

```text [Output of: cargo run --quiet --example topological_order]
topological order:  a b c e d
backward order:     d e c b a
reachable (root first): d c b a e
```

:::

In the last line `c` comes before `e`. But `e` uses `c`, so `c` would propagate before receiving the contribution from `e`. The backward order puts `e` first.

## Experiments

1. Write `&c + &e` for `d`. The root-first line becomes `d e b c a`, which happens to be usable. Explain why that is dangerous.
2. Move `order.push` before the loop and run the tests. Which fail?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `inputs_come_before_their_users` fails | `push` before visiting the inputs | Push last |
| `it_visits_the_same_nodes_as_reachable` fails | Visited check missing or inverted | Return when `insert` gives `false` |
| `thread 'main' (…) has overflowed its stack` (the number is a thread id) | A graph about 100,000 nodes deep, or about 20,000 when it is dropped in a debug build | [Topological Sorting §6](/course/part-2/theory/08-topological-sorting#recursion-limit) |

## Completion criteria

- [ ] All 26 tests pass and the output matches.
- [ ] I can argue why post-order is correct.
- [ ] I can construct a graph where root-first order fails.

## Next

[Implementing Backward Propagation](/course/part-2/implementation/05-implementing-backward-propagation).

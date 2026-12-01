---
track: implementation
lesson: Part II · Implementation lesson 2
status: available
prerequisites:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
  - text: "The Chain Rule in Computational Graphs"
    link: /course/part-2/theory/06-the-chain-rule-in-computational-graphs
companions:
  - text: "The Chain Rule in Computational Graphs"
    link: /course/part-2/theory/06-the-chain-rule-in-computational-graphs
---

# Representing Operations as Nodes

<LessonMeta />

A value now learns how it was made. After this lesson, a number carries its operation and handles to its inputs: one node of a graph.

## Learning objective

Represent each operation as data, with a forward rule and local derivatives that can be tested on plain numbers.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Node, leaf, edge | [Computational Graphs §1](/course/part-2/theory/03-computational-graphs#graph) |
| Local derivatives | [Chain Rule §1](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#local-derivative) and [§4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table) |
| Enum or closure? | [Backpropagation §4](/course/part-2/theory/07-backpropagation#enum-or-closure) |
| `enum` with data, `match` | [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

Finish [Building a Scalar Value](/course/part-2/implementation/01-building-a-scalar-value) first.

## What you will build

```text
crates/deriva-autograd/
├── src/
│   ├── lib.rs                  ← step 3 (new version)
│   ├── op.rs                   ← step 1
│   └── value.rs                ← step 2 (new version)
└── examples/
    └── operation_nodes.rs      ← step 4
```

```rust
// Overview only
pub enum Op { Input, Add, Mul }
Op::Mul.forward(&[2.0, 3.0]);             // 6.0
Op::Mul.local_derivatives(&[2.0, 3.0]);   // [3.0, 2.0]
Value::from_op(Op::Mul, &[&a, &b]);       // a node
```

## Step 1 — Operations

**Why.** The mathematics of an operation has nothing to do with graphs. Keeping it separate lets us test it with ordinary numbers.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `enum Op` | A closed list of operations, which `match` checks | [Backpropagation §4](/course/part-2/theory/07-backpropagation#enum-or-closure) |
| `#[derive(Clone, Copy, PartialEq)]` | Cheap to pass by value, comparable | [Rust Building Blocks §6](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq) |
| Slice patterns, `(Op::Mul, [x, y])` | Match the operation and the operand count. `vec![*y, *x]` copies the matched values into the two product derivatives. | [Patterns and binding modes](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `panic!` | A wrong input count is a bug in the calling code | Below |
| `#[should_panic(expected = …)]` | A test that passes only if the code panics and the panic message contains the expected substring. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |

If an operation has the wrong number of inputs, its operand pattern fails to match and the final `_` arm runs.

**Why panic here, when Part I returned `Result`?** A call to the internal multiplication rule with one operand indicates a bug in the graph-building code. We use a panic to expose that bug. Rust can return a `Result` from `a * b`. Choosing that output here would make callers unwrap or propagate intermediate errors when composing expressions.

*Alternatives not chosen:* a trait object per operation (open to extension, but opaque); fixed arrays instead of `Vec` for derivatives (no allocation, but less uniform); one function returning value and derivatives together (the forward pass would compute derivatives nobody asked for).

::: code-group

```rust [crates/deriva-autograd/src/op.rs]
//! Operations: how a node's value follows from its inputs, and how sensitive
//! it is to each of them.
//!
//! Course: `docs/course/part-2/implementation/02-representing-operations-as-nodes.md`.

/// The operation that produced a node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// A leaf: a number supplied from outside, not computed.
    Input,
    /// `x + y`
    Add,
    /// `x * y`
    Mul,
}

impl Op {
    /// How many inputs the operation takes.
    pub fn arity(self) -> usize {
        match self {
            Op::Input => 0,
            Op::Add | Op::Mul => 2,
        }
    }

    /// The operation's name in lowercase, such as `"mul"`.
    pub fn name(self) -> &'static str {
        match self {
            Op::Input => "input",
            Op::Add => "add",
            Op::Mul => "mul",
        }
    }

    /// Computes the output from the inputs.
    ///
    /// # Panics
    ///
    /// Panics if the number of inputs does not match the operation.
    pub fn forward(self, inputs: &[f64]) -> f64 {
        match (self, inputs) {
            (Op::Add, [x, y]) => x + y,
            (Op::Mul, [x, y]) => x * y,
            _ => panic!("{} cannot take {} input(s)", self.name(), inputs.len()),
        }
    }

    /// The derivative of the output with respect to each input, in order.
    ///
    /// # Panics
    ///
    /// Panics if the number of inputs does not match the operation.
    pub fn local_derivatives(self, inputs: &[f64]) -> Vec<f64> {
        match (self, inputs) {
            (Op::Input, []) => vec![],
            (Op::Add, [_, _]) => vec![1.0, 1.0],
            (Op::Mul, [x, y]) => vec![*y, *x],
            _ => panic!("{} cannot take {} input(s)", self.name(), inputs.len()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_computes_each_operation() {
        assert_eq!(Op::Add.forward(&[2.0, 3.0]), 5.0);
        assert_eq!(Op::Mul.forward(&[2.0, 3.0]), 6.0);
    }

    #[test]
    fn addition_passes_changes_straight_through() {
        assert_eq!(Op::Add.local_derivatives(&[2.0, 3.0]), [1.0, 1.0]);
    }

    #[test]
    fn each_factor_scales_changes_in_the_other() {
        assert_eq!(Op::Mul.local_derivatives(&[2.0, 3.0]), [3.0, 2.0]);
    }

    #[test]
    fn an_input_has_no_local_derivatives() {
        assert!(Op::Input.local_derivatives(&[]).is_empty());
    }

    #[test]
    #[should_panic(expected = "mul cannot take 1 input(s)")]
    fn wrong_number_of_inputs_panics() {
        Op::Mul.forward(&[2.0]);
    }
}
```

:::

## Step 2 — Values that remember

**Why.** The node gains `op` and `inputs`. They are plain fields with no `Cell`, so **a node's history cannot change**. That is what makes the graph acyclic ([Graphs §3](/course/part-2/theory/03-computational-graphs#weak)).

| Primitive | Why here | Theory |
| --- | --- | --- |
| `inputs: Vec<Value>` | Handles keep the inputs alive | [Graphs §3](/course/part-2/theory/03-computational-graphs#rc) |
| `&[&Value]` parameter | Borrows handles; the node makes its own clones | [§6](/course/part-2/theory/03-computational-graphs#operators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `assert!` in `set_data` | A computed number must come from its inputs | [Accumulation §6](/course/part-2/theory/09-gradient-accumulation#stale) |
| Private `fn build` | One place constructs nodes | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

*Alternatives not chosen:* a fixed `[Option<Value>; 2]` for inputs (avoids a `Vec` but complicates every loop), and separate types for leaves and computed nodes (they could not mix in one expression).

This is the complete new version of the file:

::: code-group

```rust [crates/deriva-autograd/src/value.rs]
//! The scalar value: a node holding a number, its gradient, and how the number
//! was computed.
//!
//! Course: `docs/course/part-2/implementation/02-representing-operations-as-nodes.md`.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::op::Op;

thread_local! {
    /// The serial number the next node on this thread will receive.
    static NEXT_ID: Cell<usize> = const { Cell::new(0) };
}

/// Returns a serial number that no other node on this thread has.
fn next_id() -> usize {
    NEXT_ID.with(|next| {
        let id = next.get();
        next.set(id + 1);
        id
    })
}

/// The shared contents behind one or more [`Value`] handles.
struct Node {
    id: usize,
    data: Cell<f64>,
    grad: Cell<f64>,
    op: Op,
    inputs: Vec<Value>,
    name: RefCell<Option<String>>,
}

/// A handle to one number and its gradient.
///
/// Cloning a `Value` copies the *handle*, not the number: every clone refers
/// to the same node and sees the same data and gradient.
#[derive(Clone)]
pub struct Value(Rc<Node>);

impl Value {
    /// Creates a leaf holding `data`, with gradient `0.0` and no name.
    pub fn new(data: f64) -> Self {
        Self::build(data, Op::Input, Vec::new())
    }

    /// Applies `op` to `inputs` and records the result as a new node.
    ///
    /// The new node keeps a handle to each input, so the inputs stay alive as
    /// long as the result does.
    ///
    /// # Panics
    ///
    /// Panics if `op` is [`Op::Input`] or the number of inputs is wrong. Both
    /// are programming mistakes, not conditions a caller can recover from.
    pub fn from_op(op: Op, inputs: &[&Value]) -> Self {
        assert!(op != Op::Input, "inputs are created with Value::new");
        let numbers: Vec<f64> = inputs.iter().map(|input| input.data()).collect();
        let data = op.forward(&numbers);
        let inputs = inputs.iter().map(|&input| input.clone()).collect();
        Self::build(data, op, inputs)
    }

    fn build(data: f64, op: Op, inputs: Vec<Value>) -> Self {
        Self(Rc::new(Node {
            id: next_id(),
            data: Cell::new(data),
            grad: Cell::new(0.0),
            op,
            inputs,
            name: RefCell::new(None),
        }))
    }

    /// Names the node and returns the handle, so calls can be chained.
    pub fn with_name(self, name: &str) -> Self {
        *self.0.name.borrow_mut() = Some(name.to_string());
        self
    }

    /// The node's serial number, unique on the thread that created it.
    pub fn id(&self) -> usize {
        self.0.id
    }

    /// The number stored in the node.
    pub fn data(&self) -> f64 {
        self.0.data.get()
    }

    /// The operation that produced this node.
    pub fn op(&self) -> Op {
        self.0.op
    }

    /// The nodes this one was computed from, in order.
    pub fn inputs(&self) -> &[Value] {
        &self.0.inputs
    }

    /// Replaces the number stored in a leaf.
    ///
    /// Nodes already computed from this leaf are **not** recomputed.
    ///
    /// # Panics
    ///
    /// Panics if the node is the result of an operation.
    pub fn set_data(&self, data: f64) {
        assert!(
            self.op() == Op::Input,
            "only an input's data can be replaced"
        );
        self.0.data.set(data);
    }

    /// The gradient stored in the node.
    pub fn grad(&self) -> f64 {
        self.0.grad.get()
    }

    /// Replaces the gradient stored in the node.
    pub fn set_grad(&self, grad: f64) {
        self.0.grad.set(grad);
    }

    /// The node's name, if it has one.
    pub fn name(&self) -> Option<String> {
        self.0.name.borrow().clone()
    }

    /// How many handles currently share this node.
    pub fn handle_count(&self) -> usize {
        Rc::strong_count(&self.0)
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.name().unwrap_or_else(|| "unnamed".to_string());
        write!(f, "{name}(data = {}, grad = {})", self.data(), self.grad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_value_has_zero_gradient_and_no_name() {
        let a = Value::new(2.0);
        assert_eq!(a.data(), 2.0);
        assert_eq!(a.grad(), 0.0);
        assert_eq!(a.name(), None);
    }

    #[test]
    fn clones_share_one_node() {
        let a = Value::new(2.0);
        let b = a.clone();
        b.set_data(5.0);
        b.set_grad(1.5);
        assert_eq!(a.data(), 5.0);
        assert_eq!(a.grad(), 1.5);
        assert_eq!(a.id(), b.id());
    }

    #[test]
    fn equal_numbers_are_still_different_nodes() {
        let a = Value::new(2.0);
        let b = Value::new(2.0);
        assert_ne!(a.id(), b.id());
        b.set_data(9.0);
        assert_eq!(a.data(), 2.0);
    }

    #[test]
    fn handle_count_follows_clones_and_drops() {
        let a = Value::new(2.0);
        assert_eq!(a.handle_count(), 1);
        let b = a.clone();
        assert_eq!(a.handle_count(), 2);
        drop(b);
        assert_eq!(a.handle_count(), 1);
    }

    #[test]
    fn debug_shows_name_data_and_gradient() {
        let a = Value::new(2.0).with_name("a");
        assert_eq!(format!("{a:?}"), "a(data = 2, grad = 0)");
        assert_eq!(
            format!("{:?}", Value::new(0.5)),
            "unnamed(data = 0.5, grad = 0)"
        );
    }

    #[test]
    fn from_op_records_the_operation_and_its_inputs() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let product = Value::from_op(Op::Mul, &[&a, &b]);
        assert_eq!(product.data(), 6.0);
        assert_eq!(product.op(), Op::Mul);
        assert_eq!(product.inputs()[0].id(), a.id());
        assert_eq!(product.inputs()[1].id(), b.id());
    }

    #[test]
    fn a_result_keeps_its_inputs_alive() {
        let a = Value::new(2.0);
        let square = Value::from_op(Op::Mul, &[&a, &a]);
        assert_eq!(a.handle_count(), 3);
        drop(square);
        assert_eq!(a.handle_count(), 1);
    }

    #[test]
    #[should_panic(expected = "inputs are created with Value::new")]
    fn input_is_not_an_operation() {
        Value::from_op(Op::Input, &[]);
    }

    #[test]
    #[should_panic(expected = "only an input's data can be replaced")]
    fn computed_data_cannot_be_replaced() {
        let a = Value::new(2.0);
        Value::from_op(Op::Add, &[&a, &a]).set_data(1.0);
    }
}
```

:::

## Step 3 — The crate root

**Why.** It declares the new module.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub use op::Op` | Short public path | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

*Alternative not chosen:* a private `op` module. Examples and snapshots need to name operations.

::: code-group

```rust [crates/deriva-autograd/src/lib.rs]
//! # deriva-autograd
//!
//! A scalar automatic-differentiation engine, built one lesson at a time.
//!
//! ```
//! use deriva_autograd::{Op, Value};
//!
//! let a = Value::new(2.0);
//! let b = Value::new(3.0);
//! let product = Value::from_op(Op::Mul, &[&a, &b]);
//! assert_eq!(product.data(), 6.0);
//! ```

pub mod op;
pub mod value;

pub use op::Op;
pub use value::Value;
```

:::

```bash
cargo test -p deriva-autograd
```

14 unit tests and 1 doc test pass: 5 for operations and 9 for values.

## Step 4 — The example

**Why.** It builds $d = (a \times b) + a$ one node at a time and prints each node's local derivatives. It uses `filter_map`, which keeps only the inputs that have names. *Alternative not chosen:* printing with `{:?}`, which hides the inputs.

::: code-group

```rust [crates/deriva-autograd/examples/operation_nodes.rs]
//! # Example: one node per operation
//!
//! **Demonstrates:** `d = (a * b) + a`, built one operation at a time.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example operation_nodes`
//!
//! **Experiment:** swap the inputs of `Op::Mul`. Which printed numbers change?

use deriva_autograd::{Op, Value};

fn describe(value: &Value) {
    let inputs: Vec<String> = value.inputs().iter().filter_map(Value::name).collect();
    let numbers: Vec<f64> = value.inputs().iter().map(Value::data).collect();
    println!(
        "{:<2} {:<6} data = {}  inputs = {:?}  local derivatives = {:?}",
        value.name().unwrap_or_default(),
        value.op().name(),
        value.data(),
        inputs,
        value.op().local_derivatives(&numbers),
    );
}

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let n = Value::from_op(Op::Mul, &[&a, &b]).with_name("n");
    let d = Value::from_op(Op::Add, &[&n, &a]).with_name("d");

    for value in [&a, &b, &n, &d] {
        describe(value);
    }

    println!("handles to a: {}", a.handle_count());
    drop(d);
    println!("handles to a after dropping d: {}", a.handle_count());
}
```

:::

```bash
cargo run --example operation_nodes
```

::: code-group

```text [Output of: cargo run --quiet --example operation_nodes]
a  input  data = 2  inputs = []  local derivatives = []
b  input  data = 3  inputs = []  local derivatives = []
n  mul    data = 6  inputs = ["a", "b"]  local derivatives = [3.0, 2.0]
d  add    data = 8  inputs = ["n", "a"]  local derivatives = [1.0, 1.0]
handles to a: 3
handles to a after dropping d: 2
```

:::

Compare the local derivatives with the table in [Chain Rule §4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table). There are 3 handles to `a`: the variable, `n` and `d`. Dropping `d` releases one, and `n` is still held by its variable.

## Experiments

1. Swap the inputs of `Op::Mul`. What changes, and what does not?
2. Build $(a + b) \times b$ and predict every line.
3. Pass the same node twice: `&[&a, &a]`. How many handles does it add?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| Panic: `mul cannot take 1 input(s)` | Wrong number of inputs | Check the slice |
| Panic: `only an input's data can be replaced` | `set_data` on a computed node | Change a leaf and rebuild |
| ``error[E0072]: recursive type `Node` has infinite size`` | Storing `Node` inside `Node` | Store handles |

## Completion criteria

- [ ] All 15 tests pass and the output matches.
- [ ] I can explain why `op` and `inputs` are not in a `Cell`.
- [ ] I can explain when to panic and when to return `Result`.

## Next

[Building a Computational Graph](/course/part-2/implementation/03-building-a-computational-graph).

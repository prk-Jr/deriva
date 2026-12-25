---
track: implementation
lesson: Part II · Implementation lesson 1
status: available
prerequisites:
  - text: "What Is Automatic Differentiation?"
    link: /course/part-2/theory/01-what-is-automatic-differentiation
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
  - text: "Rust Building Blocks"
    link: /course/theory/08-rust-building-blocks
  - text: "Numerical Derivatives in Rust"
    link: /course/implementation/01-numerical-derivatives
companions:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
---

# Building a Scalar Value

<LessonMeta />

You start the `deriva-autograd` crate with its smallest piece: one number that knows its gradient and can be shared.

## Learning objective

Build a `Value` handle so that several parts of a program can refer to **the same** number and update its gradient.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Why a graph needs shared ownership; `Rc` | [Computational Graphs §3](/course/part-2/theory/03-computational-graphs#rc) |
| `Cell`, `RefCell` | [§4](/course/part-2/theory/03-computational-graphs#interior-mutability) |
| Node identity, `thread_local!` | [§5](/course/part-2/theory/03-computational-graphs#identity) · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| The design decision | [§7](/course/part-2/theory/03-computational-graphs#design-decision) |
| Crates, traits, tests | [Rust Building Blocks](/course/theory/08-rust-building-blocks) |

You also need the workspace from [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives). The root `Cargo.toml` lists `crates/*`, so a new folder there joins the workspace by itself. **Tools:** the commands were run with Rust 1.99.1.

## What you will build

```text
crates/deriva-autograd/
├── Cargo.toml                  ← step 1
├── src/
│   ├── lib.rs                  ← step 2
│   └── value.rs                ← step 3
└── examples/
    └── scalar_value.rs         ← step 4
```

```rust
// Overview only
pub struct Value;                      // a cheap handle to a shared node
Value::new(2.0).with_name("a");
value.data(); value.set_data(5.0);
value.grad(); value.set_grad(1.5);
```

## Step 1 — The manifest

**Why.** A folder becomes a package when it has a `Cargo.toml`. Autograd is a crate of its own so it can be used and tested without the rest. [Decision 0001](/architecture/decisions#_0001-workspace-layout-and-initial-crate-set)

| Part | Why here |
| --- | --- |
| `version.workspace = true` and similar | One place for shared settings ([Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)) |
| Empty `[dependencies]` | `Rc`, `Cell` and `RefCell` are in the standard library |
| `[lints] workspace = true` | The same checks as `deriva-core` |

*Alternatives not chosen:* a module inside `deriva-core` (nothing would separate numerical tools from the engine), or an existing autograd crate (building it is the point).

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

[lints]
workspace = true
```

:::

## Step 2 — The crate root

**Why.** `lib.rs` declares the modules and chooses the public names.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub mod`, `pub use` | Users write `deriva_autograd::Value` | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| Doc test | Keeps the first example true | [§8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

*Alternative not chosen:* everything in `lib.rs`. Each lesson adds a file, and separate modules keep them small.

::: code-group

```rust [crates/deriva-autograd/src/lib.rs]
//! # deriva-autograd
//!
//! A scalar automatic-differentiation engine, built one lesson at a time.
//!
//! ```
//! use deriva_autograd::Value;
//!
//! let a = Value::new(2.0).with_name("a");
//! assert_eq!(a.data(), 2.0);
//! assert_eq!(a.grad(), 0.0);
//! ```

pub mod value;

pub use value::Value;
```

:::

## Step 3 — The value

**Why.** This is the node of the graph, without operations yet.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `Rc<Node>` | Several users share one node | [Graphs §3](/course/part-2/theory/03-computational-graphs#rc) |
| `struct Value(Rc<Node>)` | A *tuple struct* with one private field hides `Rc`, so it can change later | [§3](/course/part-2/theory/03-computational-graphs#rc) |
| `#[derive(Clone)]` | Clones the `Rc`: copies the handle, adds 1 to the count | [§3](/course/part-2/theory/03-computational-graphs#rc) |
| `Cell<f64>` | Changes `data` and `grad` through shared handles with no run-time check | [§4](/course/part-2/theory/03-computational-graphs#cell) |
| `RefCell<Option<String>>` | A `String` is not `Copy`, so `Cell` cannot read it | [§4](/course/part-2/theory/03-computational-graphs#refcell) |
| `thread_local!` with `Cell<usize>` | Hands out serial numbers independently on each thread. The `const { … }` expression permits TLS initialization without a lazy initializer. | [§5](/course/part-2/theory/03-computational-graphs#identity) · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| `impl fmt::Debug` by hand | A derived one would later print the entire graph | [Rust Building Blocks §6](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq) |

*Alternatives not chosen:*

- **`Rc<RefCell<Node>>`**: the common choice, but every read becomes a run-time-checked borrow that can panic.
- **`#[derive(Copy)]` on `Value`**: impossible, since copying must update a counter.
- **`PartialEq` on `Value`**: ambiguous (same node or same number?). We compare `id()` or `data()` explicitly.
- **Returning `&str` from `name()`**: a reference into a `RefCell` must not outlive its guard, so we return an owned copy.

::: code-group

```rust [crates/deriva-autograd/src/value.rs]
//! The scalar value: one number, its gradient, and an optional name.
//!
//! Course: `docs/course/part-2/implementation/01-building-a-scalar-value.md`.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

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
    name: RefCell<Option<String>>,
}

/// A handle to one number and its gradient.
///
/// Cloning a `Value` copies the *handle*, not the number: every clone refers
/// to the same node and sees the same data and gradient.
#[derive(Clone)]
pub struct Value(Rc<Node>);

impl Value {
    /// Creates a new node holding `data`, with gradient `0.0` and no name.
    pub fn new(data: f64) -> Self {
        Self(Rc::new(Node {
            id: next_id(),
            data: Cell::new(data),
            grad: Cell::new(0.0),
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

    /// Replaces the number stored in the node.
    pub fn set_data(&self, data: f64) {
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
}
```

:::

In `with_name`, `*self.0.name.borrow_mut() = …` takes a write guard, replaces the content, and drops the guard at the end of the statement. It takes `self` by value and returns it, so you can write `Value::new(2.0).with_name("a")`.

Run the tests:

```bash
cargo test -p deriva-autograd
```

Five unit tests and one doc test pass. `clones_share_one_node` is the important one: it changes a number through one handle and reads it through another.

## Step 4 — The example

**Why.** To see sharing happen. It uses only the public API, plus `drop`, which ends a handle's life early. *Alternative not chosen:* putting it in the Part I `examples/` package, which would tie that package to every crate.

::: code-group

```rust [crates/deriva-autograd/examples/scalar_value.rs]
//! # Example: handles that share one node
//!
//! **Demonstrates:** cloning a `Value` copies the handle, not the number.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example scalar_value`
//!
//! **Experiment:** replace `a.clone()` with `Value::new(a.data())` and predict
//! which lines change.

use deriva_autograd::Value;

fn main() {
    let a = Value::new(2.0).with_name("a");
    println!("created        {a:?}, handles = {}", a.handle_count());

    let same = a.clone();
    println!("after clone    {a:?}, handles = {}", a.handle_count());

    same.set_data(5.0);
    same.set_grad(1.5);
    println!("edit via clone {a:?}");

    drop(same);
    println!("clone dropped  {a:?}, handles = {}", a.handle_count());

    let other = Value::new(5.0).with_name("other");
    println!("same number?   {}", a.data() == other.data());
    println!("same node?     {}", a.id() == other.id());
}
```

:::

```bash
cargo run --example scalar_value
```

::: code-group

```text [Output of: cargo run --quiet --example scalar_value]
created        a(data = 2, grad = 0), handles = 1
after clone    a(data = 2, grad = 0), handles = 2
edit via clone a(data = 5, grad = 1.5)
clone dropped  a(data = 5, grad = 1.5), handles = 1
same number?   true
same node?     false
```

:::

Cloning raised the handle count, and an edit through one handle was visible through the other. Two values holding 5 are still different nodes.

## Experiments

1. Replace `a.clone()` with `Value::new(a.data())`. Predict the output first.
2. Add a third clone inside an inner block `{ … }`. What is the count after the block?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `error[E0594]: cannot assign to data in an 'Rc'` | Assigning to a plain field behind an `Rc` | Put the field in a `Cell` |
| `error[E0599]: the method 'get' exists for struct 'Cell<String>', but its trait bounds were not satisfied` | `Cell::get` needs `Copy` | Use `RefCell` |
| Panic: `RefCell already borrowed` | A `borrow()` guard is alive when `borrow_mut()` runs | Shorten the first guard's life · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| ``error[E0277]: `Rc<value::Node>` cannot be sent between threads safely`` | Moving a `Value` into a thread | Build the graph inside the thread |

Gradients are not validated here: `f64` special values pass through. Numerical checks begin in [Implementing Backward Propagation](/course/part-2/implementation/05-implementing-backward-propagation).

## Completion criteria

- [ ] All six tests pass and the output matches.
- [ ] I can say what `clone` copies.
- [ ] I can justify `Cell` for numbers and `RefCell` for the name.

## Next

[Representing Operations as Nodes](/course/part-2/implementation/02-representing-operations-as-nodes).

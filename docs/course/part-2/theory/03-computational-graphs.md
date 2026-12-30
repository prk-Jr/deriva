---
track: theory
lesson: Part II · Theory lesson 3
status: available
prerequisites:
  - text: "What Is Automatic Differentiation?"
    link: /course/part-2/theory/01-what-is-automatic-differentiation
  - text: "Rust Building Blocks"
    link: /course/theory/08-rust-building-blocks
companions:
  - text: "Building a Scalar Value"
    link: /course/part-2/implementation/01-building-a-scalar-value
  - text: "Representing Operations as Nodes"
    link: /course/part-2/implementation/02-representing-operations-as-nodes
  - text: "Building a Computational Graph"
    link: /course/part-2/implementation/03-building-a-computational-graph
---

# Computational Graphs

<LessonMeta />

An evaluation trace is a list. Drawing arrows between its steps turns it into a **graph**, and the graph is the data structure our engine stores. The first half of this lesson is about graphs. The second half is about holding one in Rust, which is harder than it sounds and leads to the most important design decision of Part II.

## Learning objectives

By the end of this lesson you should be able to:

- Use the words node, edge, leaf, root, fan-out, path and DAG correctly.
- Draw the graph of an expression and evaluate it.
- Explain `Box`, `Rc`, `Weak`, `Cell`, `RefCell` and operator traits, and when each applies.
- Compare `Rc` nodes with an arena or tape, and defend Deriva's choice.

## 1. The graph of a computation {#graph}

Here is $d = (a \times b) + a$ at $a = 2$, $b = 3$:

```text
a = 2 ──┬────────────┐
        │            │
        └─► [×] ─────┴─► [+] ─► d = 8
b = 3 ────►  n = 6
```

| Term | Meaning | Here |
| --- | --- | --- |
| **Node** | One stored value and its origin: an input or the operation that produced it | `a`, `b`, `n`, `d` |
| **Edge** | A link from an input to the operation that uses it | 4 edges |
| **Leaf** | A node with no inputs: a supplied number | `a`, `b` |
| **Root** | The node we start the backward pass from, usually the loss | `d` |
| **Fan-out** | How many edges leave a node | `a` has fan-out 2 |
| **Path** | A route along edges | `a → d` and `a → n → d` |

The edges have a direction (inputs to results) and never loop back, because a value must exist before it can be used. Such a graph is a **directed acyclic graph**, or **DAG**. *Acyclic* means "without cycles".

::: warning Two meanings of "graph"
Part I used [graph](/glossary/g-m#graph) for the curve of a function. A **computational graph** is unrelated: nodes joined by edges.
:::

**A graph is not a tree.** In a tree each node is used once. Here `a` is used twice. Copying shared nodes to make a tree can be ruinous: doubling a number 20 times (`x = x + x`) makes a graph of 21 nodes, but a tree of 2,097,151. You will measure this in [Building a Computational Graph](/course/part-2/implementation/03-building-a-computational-graph).

## 2. Forward pass {#forward-pass}

Computing values from leaves to root is the **forward pass**. Our engine builds the graph *while* computing: running `&a * &b` multiplies and records. This is **define-by-run**, also called a *dynamic graph*. The alternative, *define-then-run* (a *static graph*), describes the whole graph first and runs it later. Dynamic graphs let ordinary `if`s and loops decide the shape. Static graphs can be analysed and optimised before running. We choose dynamic, because the program you read is the program that runs.

In stage A, follow the arrows into the multiplication and addition nodes. Compare their displayed values with the forward pass above.

<ComputationalGraphInspector :stages="['A']" />

## 3. Ownership: the problem a graph poses {#ownership}

Rust gives every value exactly one **owner**, and frees the value when its owner goes away. In our graph, who owns `a`? Both `n` and `d` need it, and so does the variable in `main`. And a node cannot contain its inputs directly, because then its size would be infinite:

```text
error[E0072]: recursive type `Node` has infinite size
```

A **smart pointer** is a type that points to a value and also manages its memory. We need to pick one.

### `Box`: one owner, on the heap {#box}

`Box<T>` stores a value on the **heap** (memory for data whose lifetime is not tied to one function call) and owns it alone. It solves infinite size, because a pointer has a fixed size. It is right for trees. It cannot express two owners, so it cannot express our graph.

### `Rc`: shared ownership by counting {#rc}

`Rc<T>` means **reference counted**. Beside the value it keeps a count of handles:

- `Rc::clone(&a)` copies the *pointer* and adds 1 to the count. The value is not copied.
- Dropping a handle subtracts 1. When the count reaches 0 the value is freed.
- `Rc::strong_count(&a)` reads the count. `Rc::ptr_eq(&a, &b)` asks whether two handles point to the same value.

**Why here.** Every user of a node holds a handle, so a node lives exactly as long as something needs it.

**Costs.** One heap allocation per node, two counters beside each value, and an increment or decrement per clone or drop. `Rc` is also confined to **one thread**, because its counter is not safe to update from two threads at once. The compiler enforces that:

```text
error[E0277]: `Rc<value::Node>` cannot be sent between threads safely
```

*Alternatives:* `Arc` (atomic counting, usable across threads, Part V) costs more per clone for an ability we do not need. Plain references `&Node` cost nothing, but every value would need a lifetime and something else to own the nodes.

### Cycles and `Weak` {#weak}

Counting has one blind spot. If A holds B and B holds A, both counts stay above zero after everyone else leaves, and the memory is never freed. That is a **reference cycle**, and the lost memory is a **leak**.

```rust
// Illustration: neither value is ever freed
let a = Rc::new(Leaky { other: RefCell::new(None) });
let b = Rc::new(Leaky { other: RefCell::new(Some(a.clone())) });
*a.other.borrow_mut() = Some(b.clone());      // counts are now 2 and 2
```

`Weak<T>` is a handle that does **not** keep the value alive. `Rc::downgrade(&a)` creates one. To use it you call `upgrade()`, which returns `Some(Rc)` if the value still exists and `None` if not. Making one direction of a mutual link weak breaks the cycle. I compiled both versions: the first freed nothing, the second freed both values.

**Does Deriva need `Weak`? No.** A node's inputs are fixed when it is created, so they always existed first. Links run only from newer nodes to older ones, and a chain that always goes to something older can never return to its start. Our graph is **acyclic by construction**. `Weak` would be needed if nodes also pointed at their *users*.

## 4. Interior mutability: changing a shared node {#interior-mutability}

`Rc` gives only shared access, and shared means read-only:

```text
error[E0594]: cannot assign to data in an `Rc`
```

Yet the backward pass must write gradients into shared nodes. **Interior mutability** allows changing data through a shared reference, with a type that keeps it safe some other way.

### `Cell`: move values in and out {#cell}

`Cell<T>` never hands out a reference to its contents. You `set` a whole new value or `get` a copy. Nobody can hold a reference that becomes invalid, so no checks are needed:

```rust
// Illustration: prints 4
let grad = Cell::new(1.0);
grad.set(grad.get() + 3.0);
```

`get` needs the type to be `Copy`. A `Cell<f64>` is 8 bytes, the same as a plain `f64`, with no run-time check and no possible panic.

### `RefCell`: borrow rules checked while running {#refcell}

A `String` is not `Copy`, so `Cell<String>` has no usable `get`. `RefCell<T>` hands out references through `borrow()` and `borrow_mut()` guards. It checks the [shared and exclusive borrowing rules](/course/theory/08-rust-building-blocks#references-and-lifetimes) at run time. Breaking them panics:

```text
RefCell already borrowed
```

A guard is active until it is dropped, so keep guards short. The runtime borrow check uses extra state. For example, a `RefCell<f64>` occupied 16 bytes on the course machine.

| Aspect | `Cell` | `RefCell` | `Mutex` (Part V) |
| --- | --- | --- | --- |
| Access | Copies in and out | References through guards | References through guards |
| Rule enforced by | No references exist | Run-time counter, panics | Lock, waits |
| Threads | One | One | Many |
| Used in Deriva for | data, gradient, id counter | the optional name | not used |

**A gradient is an `f64`, so `Cell` is enough**, and it removes a whole class of panics. Many Rust autograd tutorials wrap the entire node as `Rc<RefCell<Node>>`. That works, but then every read of `data` is a borrow that can collide with a write elsewhere.

## 5. Identity, and a thread-local counter {#identity}

Two nodes can hold the same number and still be different nodes. Algorithms need an identity, so each node gets a serial number. Since `Rc` confines a graph to one thread, per-thread uniqueness is enough. A `Cell<usize>` in [thread-local storage](/course/theory/08-rust-building-blocks#rust-thread-local) holds the next number.

*Alternatives:* the node's memory address works while the node lives, but can be reused afterwards and changes from run to run. An atomic global counter would work across threads, which we cannot use anyway.

## 6. Operator overloading: expressions that build graphs {#operators}

Writing `&a * &b + &a` should build nodes. In Rust `x * y` means `Mul::mul(x, y)`, where `Mul` is a trait in `std::ops`. Implementing it for our type is **operator overloading**:

```rust
// Illustration
impl Mul<Value> for &Value {          // left operand: &Value, right operand: Value
    type Output = Value;              // an associated type: what the operator returns
    fn mul(self, right: Value) -> Value { /* build a node */ }
}
```

`Add`, `Sub`, `Div` and `Neg` (unary minus) work alike. Precedence is the language's own, so `&a + &a * &b` multiplies first.

**Why the `&`?** An operator consumes its operands. `Value` is not `Copy` (copying a handle must update a count), so `a * b` gives both handles away. `&a * &b` only borrows them.

**`From` and `Into`** are conversion traits. `From<f64> for Value` gives `f64` an `into()` that produces a `Value`. The implementation also defines `From<&Value> for Value` to clone the shared handle. Together with the identity conversion for an owned `Value`, these conversions let one `R: Into<Value>` bound accept all three operand types.

*Alternatives:* named methods (`a.mul(&b)`) avoid the traits but read poorly. A macro could generate the repetitive implementations, at the cost of hiding them while you are learning.

## 7. The design decision: shared nodes or an arena {#design-decision}

Two designs can hold a graph.

**Design A, shared nodes.** Each node is its own `Rc` allocation and holds handles to its inputs:

```rust
// Illustration
struct Node { data: Cell<f64>, grad: Cell<f64>, op: Op, inputs: Vec<Value> }
struct Value(Rc<Node>);
```

**Design B, an arena.** All nodes live in one growable array, and a handle is an **index** into it. An **arena** is a region whose contents are freed together. For AD the array is called a **tape**, because it records operations in order:

```rust
// Illustration: compiled; d = a*b + a gives 8, 4, 2
struct Tape { entries: RefCell<Vec<Entry>> }
struct Entry { inputs: [usize; 2], local: [f64; 2] }

#[derive(Clone, Copy)]
struct Var<'t> { tape: &'t Tape, index: usize, value: f64 }

impl<'t> Mul for Var<'t> {
    type Output = Var<'t>;
    fn mul(self, o: Var<'t>) -> Var<'t> {
        let index = self.tape.push([self.index, o.index], [o.value, self.value]);
        Var { tape: self.tape, index, value: self.value * o.value }
    }
}
```

| Question | A: `Rc` nodes | B: arena / tape |
| --- | --- | --- |
| Writing expressions | `&a * &b + &a` | `a * b + a` (handles are `Copy`) |
| Types in user code | `Value` | `Var<'t>`: a lifetime everywhere |
| Memory | One allocation per node, scattered | One array, contiguous |
| Freeing | Node by node, automatically | All at once, explicitly |
| Parameters that outlive a step | Natural: keep the handle | Must be copied onto a fresh tape, or kept in a protected region |
| Backward order | Must be computed (topological sort) | Free: recording order is already valid |
| Mixing two graphs | Works | Wrong indices unless guarded |
| Dropping a deep graph | Recursive: can overflow the stack | No recursion |

**Deriva chooses A for Part II**, for three reasons. Parameters persist across training steps with no extra machinery. User code has no lifetimes. And nothing is hidden: ownership, ordering and lifetime are each something you build and can inspect, including the topological sort that B gets for free.

**What we give up.** B's contiguous memory and lack of counting are structural advantages, and B has no recursion limits. We have **not** benchmarked the two, so we claim nothing about how much faster either is. Part III builds tensor autograd independently and may choose differently.

## 8. Where graphs appear in deep learning

Every framework holds a computational graph in some form. Graph size sets memory use, graph shape limits parallelism, and graph rewriting is how compilers optimise models.

## Key ideas {#key-ideas}

- A computational graph has a node for each value and an edge from each input to the operation that uses it. Its edges never loop back, so it is a directed acyclic graph (DAG), and a node can be used more than once, so it is not a tree.
- The engine builds the graph while computing the forward pass. This is define-by-run, or a dynamic graph.
- Shared nodes need shared ownership. `Rc` counts handles and frees a node when the count reaches 0; Deriva's graph is acyclic by construction, so it does not need `Weak`.
- The backward pass writes gradients into shared nodes through interior mutability. A gradient is an `f64`, so `Cell` is enough; `RefCell` checks borrow rules at run time and is used for the optional name.
- Each node gets a serial number from a thread-local counter as its identity, and operator traits such as `Mul` make `&a * &b + &a` build nodes.
- Deriva chooses `Rc` nodes over an arena or tape for Part II: parameters persist across steps, user code has no lifetimes, and the topological sort is built and inspectable.

## Common misconceptions

- **"Cloning an `Rc` copies the data."** It copies a pointer and adds one to a counter.
- **"`RefCell` turns off the borrow checker."** It moves the same rule to run time.
- **"Interior mutability is unsafe."** `Cell` and `RefCell` are safe interfaces. Breaking their rules is a compile error or a panic, never memory corruption.
- **"Graphs always need `Weak`."** Only if links can form a cycle.
- **"An expression used twice is computed twice."** Only if you write it twice. Reusing a handle reuses the node.

## Knowledge check

**Conceptual**

1. Why can't `Box` represent the running example?
2. Why can no cycle form in Deriva's graph?
3. Why is the gradient in a `Cell` and the name in a `RefCell`?

::: details Answers
1. `a` has two users, and a `Box` has exactly one owner.
2. Inputs are fixed at creation and must already exist, so links only point to older nodes.
3. `f64` is `Copy`, so `Cell` works with no checks. `String` is not, so reading it in place needs a guard.
:::

**Mathematical**

4. Draw the graph of $y = (a + b)(a - b)$. Count nodes, edges and leaves, and give the fan-out of $a$.

::: details Answer
5 nodes ($a$, $b$, sum, difference, product), 6 edges, 2 leaves. $a$ has fan-out 2.
:::

**Programming**

5. `let a = Rc::new(1.0); let b = a.clone(); let c = b.clone(); drop(a);` What is the strong count?
6. Rewrite `a * b` so that `a` is usable afterwards.

::: details Answers
5. 2.
6. `&a * &b`.
:::

**Investigation**

7. Make a program that calls `borrow()` and keeps the guard while calling `borrow_mut()`. Then fix it without removing either call.

## Completion criteria

- [ ] I can draw a graph and name its parts.
- [ ] I can explain `Box`, `Rc`, `Weak`, `Cell` and `RefCell`, each in a sentence, with a reason to use it.
- [ ] I can give two advantages of each design in §7.

## Next

Continue to [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation), or build the first piece in [Building a Scalar Value](/course/part-2/implementation/01-building-a-scalar-value).

New terms from this lesson: [Computational graph](/glossary/a-c#computational-graph), [Node](/glossary/n-r#node), [Edge](/glossary/d-f#edge), [Leaf](/glossary/g-m#leaf), [Root](/glossary/n-r#root), [Fan-out](/glossary/d-f#fan-out), [Directed acyclic graph](/glossary/d-f#directed-acyclic-graph), [Forward pass](/glossary/d-f#forward-pass), [Smart pointer](/glossary/s-z#smart-pointer), [Box](/glossary/a-c#box), [Rc](/glossary/n-r#rc), [Weak](/glossary/s-z#weak), [Reference cycle](/glossary/n-r#reference-cycle), [Cell](/glossary/a-c#cell), [RefCell](/glossary/n-r#refcell), [Thread-local variable](/glossary/s-z#thread-local-variable), [Operator overloading](/glossary/n-r#operator-overloading), [Arena](/glossary/a-c#arena), [Tape](/glossary/s-z#tape).

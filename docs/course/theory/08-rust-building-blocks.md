---
track: theory
lesson: Part I · Theory lesson 8
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
  - text: Numbers Inside a Computer
    link: /course/theory/06-numbers-inside-a-computer
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
---

# Rust Building Blocks

<LessonMeta />

The implementation lesson uses a handful of Rust features. This lesson explains each one before you need it: **what it is called, why it has that name, what problem it solves, and what the alternatives are**. The implementation lesson then refers back here instead of explaining features in the middle of the code.

It assumes you can read basic Rust (`fn`, `let`, `if`, structs). It does not assume you know closures, traits or generics.

::: tip How to read the code in this lesson
The snippets here are **illustrations**, not files for the project. Each was compiled with Rust 1.99.1 to confirm that it behaves as described. The files you will paste into the repository are all in the [implementation lesson](/course/implementation/01-numerical-derivatives).
:::

## Learning objectives

By the end of this lesson you should be able to explain:

- How Cargo organises code into packages, crates, modules and workspaces.
- What a closure is and how `Fn`, `FnMut` and `FnOnce` differ.
- What a trait is, what a generic function is, and how they compare with `dyn Fn` trait objects.
- Why the implementation returns `Result` with an `enum` error rather than panicking or returning `NaN`.
- What `#[derive(...)]` does, and why `f64` can be `PartialEq` but not `Eq`.
- How unit tests, integration tests and doc tests differ.
- Which Rust tools (`Rc`, `RefCell`, `Arc`, `Mutex`, Rayon) are *not* used yet, and when they will be.

## 1. How Cargo organises code

Rust's build tool and package manager is **Cargo**. Its vocabulary:

| Term | What it is | In this project |
| --- | --- | --- |
| **Crate** | The unit the compiler builds at once: a *library* (code for others to use) or a *binary* (a program with `main`) | `deriva-core` is a library crate |
| **Package** | A folder with a `Cargo.toml` manifest that builds one or more crates | `crates/deriva-core/` |
| **Manifest** | The `Cargo.toml` file: name, version, dependencies, settings | Every package has one |
| **Module** | A namespace inside a crate, usually one file | `differentiation` inside `deriva-core` |
| **Workspace** | Several packages built together, sharing one `Cargo.lock` and one `target/` folder | The repository root |
| **Edition** | A version of the Rust *language rules* (2015, 2018, 2021, 2024). Not the compiler version. | `edition = "2024"` |
| **Toolchain** | A compiler version plus tools (`rustfmt`, `clippy`), selected by `rustup` | `rust-toolchain.toml` picks *stable* |

The word "crate" just means a box of code. A crate is to Rust roughly what a library is to C.

**Why a workspace, when a single package would work today?** `cargo new` gives you one package with `src/lib.rs`, and that would hold this release's code fine. But the roadmap adds crates for automatic differentiation, tensors and neural networks, each depending on the earlier ones. Starting as a workspace costs one extra `Cargo.toml` now and avoids moving files around later. *Alternative not chosen:* one big crate with many modules. It is simpler at first, but every change recompiles everything, and nothing stops the GPU code from reaching into autograd internals.

## 2. Closures: functions you write inline

A **closure** is an anonymous function you can write in the middle of an expression:

```rust
// Illustration
let square = |x: f64| x * x;        // parameters between the bars, then the body
let y = square(3.0);                // 9.0
```

The name comes from the fact that the function "closes over" its surroundings: it can **capture** variables from where it is written.

```rust
// Illustration
let a = 4.0;
let b = -1.0;
let line = |x: f64| a * x + b;      // captures a and b
line(10.0);                         // 39.0
```

**Why we need closures here.** A numerical derivative needs a *function as an input*. Closures let the caller write that function on the spot: `forward_difference(|x| x * x, 3.0, 1e-6)`. Named functions also work: `forward_difference(f64::sin, 1.0, 1e-8)`.

## 3. `Fn`, `FnMut`, `FnOnce`: what a closure may do

A closure can use its captured variables in three ways. Rust describes each with a **trait** (explained in §4):

| Trait | The closure may… | Can be called |
| --- | --- | --- |
| `FnOnce` | consume (move out of) captured values | once (the only guarantee `FnOnce` alone gives) |
| `FnMut` | modify captured values | many times, but not from two places at once |
| `Fn` | only read captured values | many times, from anywhere |

Every `Fn` closure is also `FnMut`, and every `FnMut` is also `FnOnce`. Named functions such as `f64::sin` implement all three.

**Why the implementation requires `Fn`.** A finite difference calls `f` several times and treats each call as an independent sample. Requiring `Fn` means a closure that *modifies* captured variables is rejected at compile time:

```rust
// Illustration: does NOT compile
fn apply<F: Fn(f64) -> f64>(f: F, x: f64) -> f64 { f(x) }

let mut calls = 0;
let counting = |x: f64| { calls += 1; x * x };
apply(counting, 2.0);
```

```text
error[E0525]: expected a closure that implements the `Fn` trait, but this closure only implements `FnMut`
  |     let counting = |x: f64| { calls += 1; x * x };
  |                    ^^^^^^^^   ----- closure is `FnMut` because it mutates the variable `calls` here
```

::: warning `Fn` does not guarantee a pure function
`Fn` forbids *directly* modifying captured variables. It does not forbid side effects. An `Fn` closure can still print, read the clock, or change state through **interior mutability** types such as `Cell` and `RefCell` (§9):

```rust
// Illustration: compiles and runs
use std::cell::Cell;
let calls = Cell::new(0);
let counting = |x: f64| { calls.set(calls.get() + 1); x * x };
// apply(&counting, 2.0) and apply(&counting, 3.0) print: 4 9 calls = 2
```

So purity ([Functions §5](/course/theory/01-functions#_5-functions-in-programs-vs-functions-in-mathematics)) remains *the caller's responsibility*. `Fn` is the strongest promise the type system can give cheaply, and it rules out the most common mistake.
:::

*Alternatives not chosen:* `FnMut` would accept the counting closure above, which is unnecessary. `FnOnce` would allow only a single call, and a finite difference needs two.

## 4. Traits and generics

A **trait** names a set of abilities a type can have. `Fn(f64) -> f64` is the trait "can be called with an `f64` and returns an `f64`". Other traits you will meet: `Debug` ("can be printed for debugging"), `Clone` ("can be duplicated"), `Display` ("can be printed for users").

If you know other languages: a trait is close to an *interface* in Java, Go or TypeScript.

A **generic** function works for any type that has the required abilities:

```rust
// Illustration
fn apply<F>(f: F, x: f64) -> f64
where
    F: Fn(f64) -> f64,          // a "trait bound": F must implement Fn(f64) -> f64
{
    f(x)
}
```

`F` is a **type parameter**, a placeholder for a type, just as `x` is a placeholder for a value. `F: Fn(f64) -> f64` is a **trait bound**. The `where` clause is just a tidier place to write it.

### How generics are compiled: monomorphization

For each concrete type you call `apply` with, the compiler generates a separate copy of the function specialised to that type. This is called **monomorphization** (from Greek: "making into one form"). Every closure has its own unique type, so `apply(|x| x * x, 2.0)` gets its own copy, in which the call to `f` can be **inlined**. The closure's body is pasted straight in, so there is no function-call overhead.

### The alternative: trait objects (`dyn Fn`)

You can also accept "some function, decided at run time":

```rust
// Illustration
fn apply_dyn(f: &dyn Fn(f64) -> f64, x: f64) -> f64 {
    f(x)
}

// Trait objects can be stored together even though each closure has a different type:
let fs: Vec<Box<dyn Fn(f64) -> f64>> = vec![Box::new(f64::sin), Box::new(|x| x * x)];
```

`dyn Fn` is a **trait object**: a pointer to the function plus a table of methods (a *vtable*). Calls go through the table, which is called **dynamic dispatch**.

| | Generic `F: Fn` | `&dyn Fn` |
| --- | --- | --- |
| Compiled copies | One per closure type | One |
| Call cost | Can be inlined (zero overhead) | One indirect call |
| Store different closures in one `Vec` | No | Yes |
| Signature readability | Needs a type parameter | Simple |

**Why we chose generics.** The caller passes one function per call and nothing is stored, so generics are the idiomatic default and cost nothing. `dyn Fn` would also be a correct choice here, and the speed difference would be negligible for this release. We will reach for trait objects when we need to store a collection of different operations, as an automatic-differentiation graph does.

`impl Fn(f64) -> f64` in argument position (`fn apply(f: impl Fn(f64) -> f64, ...)`) is shorthand for the generic version.

## 5. Handling failure: `Result`, `enum` and `?`

Some inputs make a derivative estimate meaningless: `h = 0`, `x = NaN`, a function evaluated outside its domain ([Numbers Inside a Computer §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)). A function has four options:

| Option | What happens | Problem |
| --- | --- | --- |
| Return `NaN` | The caller gets a "number" | NaN spreads silently; nobody is told what went wrong |
| `panic!` | The program crashes with a message | A library should not decide to crash its caller's program |
| Return `Option<f64>` | `Some(value)` or `None` | The caller learns *that* it failed, not *why* |
| **Return `Result<f64, E>`** | `Ok(value)` or `Err(reason)` | The caller must handle it, and learns why. **Chosen.** |

`Result` is an **enum**: a type whose value is exactly one of several **variants**. Rust's enums can carry data in each variant:

```rust
// Illustration (the real one is in the implementation lesson)
enum DerivativeError {
    InvalidStep { h: f64 },             // a variant with a named field
    StepTooSmall { x: f64, h: f64 },
}
```

The name comes from "enumeration": you list every possibility. `match` on an enum must handle every variant, so adding a new error variant later makes the compiler point at every place that needs updating.

The **`?` operator** means "if this is an `Err`, return it from the current function now; otherwise unwrap the `Ok` value":

```rust
// Illustration
validate(x, h)?;            // returns early with the error if validation fails
```

*Alternatives for the error type:*

- **`String` errors** (`Result<f64, String>`) are quick to write, but the caller cannot `match` on the kind of failure.
- **`Box<dyn Error>`** can hold any error type. That flexibility is useful in applications, but the error stops being part of the API.
- **The `thiserror` crate** generates the `Display` and `Error` implementations from attributes. It saves about 20 lines. We write them by hand so you can see what such a macro generates, and because each dependency must be justified (PRD §6.6).

## 6. `derive`, and why `f64` is not `Eq`

`#[derive(Debug, Clone, Copy, PartialEq)]` asks the compiler to write standard trait implementations for you:

| Trait | Gives you | Why the error type needs it |
| --- | --- | --- |
| `Debug` | `{:?}` printing | `unwrap()` and test failures print it |
| `Clone` | `.clone()` | Required by `Copy` |
| `Copy` | Implicit copying instead of moving | The error is a few numbers; copying is cheaper than tracking ownership |
| `PartialEq` | `==` | Tests compare errors with `assert_eq!` |

Why not also derive `Eq`? `Eq` promises that every value equals itself. `f64` cannot promise that, because `NaN != NaN` ([Numbers Inside a Computer §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)). Deriving `Eq` on a type containing `f64` fails:

```text
error[E0277]: the trait bound `f64: Eq` is not satisfied
```

That is why it is called *Partial*Eq: equality that is not guaranteed for every value.

Two more traits make a type a proper Rust error:

- **`Display`** is the human-readable message (`{}` formatting). You write it by hand.
- **`std::error::Error`** is the standard "this is an error" trait. It lets your error work with `Box<dyn Error>`, logging libraries and the `?` operator in applications.

## 7. Visibility and documentation

Everything in Rust is **private** by default: usable only inside its own module. `pub` makes an item part of the public API. The implementation keeps its validation helpers private, so they can change freely without breaking users.

`pub use` **re-exports** an item under a shorter path. `pub use differentiation::forward_difference;` in `lib.rs` lets users write `deriva_core::forward_difference`.

Documentation comments are part of the language:

- `///` documents the item that follows.
- `//!` documents the enclosing module or crate (written at the top of the file).

`cargo doc --open` turns these comments into a website. The workspace lint `missing_docs = "warn"` makes the compiler warn about any public item without documentation.

## 8. Three kinds of tests

| Kind | Where | Can see private items | Purpose |
| --- | --- | --- | --- |
| **Unit test** | `#[cfg(test)] mod tests` at the bottom of the same file | Yes | Test small pieces, including private helpers |
| **Integration test** | `tests/*.rs` in the package | No: public API only | Test the library the way users will use it |
| **Doc test** | Code blocks inside `///` comments | No | Keep documented examples compiling and correct |

The attributes:

- `#[test]` marks a function as a test.
- `#[cfg(test)]` means "compile this only when testing". The name comes from *configuration*.

Useful macros inside tests:

- `assert!(condition, "message")` fails if the condition is false.
- `assert_eq!(a, b)` fails if `a != b` and prints both values.
- `matches!(value, Pattern)` returns `true` if the value fits the pattern. For example, `matches!(result, Err(DerivativeError::InvalidStep { .. }))`, where `..` means "ignore the remaining fields".

In a doc test, lines starting with `# ` are compiled but hidden from the rendered documentation. They are used for setup that would distract the reader.

## 9. Tools you will meet later, and why not now

You may have seen these in Rust code about machine learning. **None of them is used in this release**, because nothing here needs them. Each will be introduced, with its own theory, when a milestone requires it.

| Tool | What it is | Why it exists | When Deriva needs it |
| --- | --- | --- | --- |
| `Box<T>` | A value stored on the heap with a single owner | Recursive types and trait objects need a fixed-size handle | Possibly Release 0.4 |
| `Rc<T>` | "Reference counted": shared ownership within one thread | Several owners keep a value alive; it is freed when the last owner goes away | Release 0.4: one graph node can feed several later nodes |
| `RefCell<T>` | Interior mutability with borrow rules checked at run time | Lets you modify data through a shared reference, panicking if borrows overlap | Release 0.4: the backward pass updates gradients in nodes that are shared |
| `Weak<T>` | A non-owning pointer to an `Rc` value | Breaks reference cycles that would otherwise leak memory | If graphs need back-pointers |
| `Arc<T>` | "Atomically reference counted": `Rc` that is safe across threads | Sharing data between threads | Release 0.8, CPU parallelism |
| `Mutex<T>` | A lock: one thread at a time may access the value | Safe shared mutation across threads | Release 0.8, if shared mutable state is unavoidable |
| Rayon | A library for data parallelism (`par_iter()`) using a *work-stealing* thread pool | Turns loops into parallel loops with little code | Release 0.8 |

Even in Release 0.4, `Rc<RefCell<Node>>` is not the only design. Many autograd engines instead store nodes in a `Vec` and refer to them by index, which is often called a *tape* or *arena*. That design avoids run-time borrow checks and reference counting. We will compare the two when we get there and record the decision.

## 10. Common misconceptions

- **"A closure is just a lambda without captures."** Capturing its environment is what makes it a closure.
- **"`Fn` means pure."** It means "does not directly modify its captures". See the warning in §3.
- **"Generics are slower because they are flexible."** Monomorphization makes them as fast as hand-written code; trait objects are what add an indirect call.
- **"`Result` is just for I/O."** It is the standard way any Rust function reports a failure the caller should handle.
- **"The edition is the compiler version."** An edition selects language rules; many compiler versions support the same edition.

## Knowledge check

**Conceptual**

1. What is the difference between a crate and a package?
2. Why does the implementation require `Fn` and not `FnMut`?
3. Give one advantage of `&dyn Fn` over a generic `F: Fn`.

::: details Answers
1. A crate is one compilation unit (a library or binary). A package is a folder with a `Cargo.toml` that builds one or more crates.
2. A finite difference calls `f` several times and treats each call as an independent sample of the same function. `Fn` rejects closures that directly modify captured state.
3. Trait objects of different underlying types can be stored together (for example in a `Vec`), and only one copy of the function is compiled.
:::

**Programming**

4. Why does `#[derive(PartialEq, Eq)]` fail on a struct with an `f64` field?
5. A function returns `Result<f64, DerivativeError>`. Write the one-line body of a caller that returns early on error and doubles the value otherwise.

::: details Answers
4. `Eq` requires every value to equal itself, and `f64` NaN does not.
5. `Ok(2.0 * forward_difference(f, x, h)?)`.
:::

**Investigation**

6. Write a closure that captures a `Cell<u32>` and counts its calls. Pass it to a function with an `Fn` bound. Does it compile? What does that tell you about `Fn` and purity?

## Completion criteria

You have finished this lesson when you can:

- [ ] Explain crate, package, module and workspace in your own words.
- [ ] Explain the difference between `Fn`, `FnMut` and `FnOnce`, and why `Fn` does not guarantee purity.
- [ ] Compare a generic `F: Fn` parameter with `&dyn Fn`, and say when you would pick each.
- [ ] Explain why returning `Result` with an `enum` error beats returning `NaN` or panicking.
- [ ] Explain why `f64` is `PartialEq` but not `Eq`.
- [ ] Name the three kinds of Rust tests and where each lives.
- [ ] Say what `Rc`, `RefCell`, `Arc`, `Mutex` and Rayon are for, and why this release does not use them.

## Next

You now have the theory to build: [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives).

New terms from this lesson: [Cargo](/glossary/#cargo), [crate](/glossary/#crate), [package](/glossary/#package), [module](/glossary/#module), [workspace](/glossary/#workspace), [edition](/glossary/#edition), [closure](/glossary/#closure), [trait](/glossary/#trait), [trait bound](/glossary/#trait-bound), [generic](/glossary/#generic), [monomorphization](/glossary/#monomorphization), [trait object](/glossary/#trait-object), [enum](/glossary/#enum), [Result](/glossary/#result), [derive](/glossary/#derive), [interior mutability](/glossary/#interior-mutability), [unit test](/glossary/#unit-test), [integration test](/glossary/#integration-test), [doc test](/glossary/#doc-test).

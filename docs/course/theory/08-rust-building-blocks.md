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
- How references borrow data and what a lifetime says about that access.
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
| **Workspace** | Several packages built together, sharing one `Cargo.lock` and one `target/` folder | The learner project’s root |
| **Edition** | A version of the Rust *language rules* (2015, 2018, 2021, 2024). Not the compiler version. | `edition = "2024"` |
| **Toolchain** | A compiler version plus tools (`rustfmt`, `clippy`), selected by `rustup` | `rust-toolchain.toml` picks *stable* |

Think of a crate as a box of code that rustc compiles as a unit. The crate can be a library or a program.

**Why a workspace, when a single package would work today?** A package made with `cargo new --lib` would hold this part’s code. Later parts add crates for automatic differentiation, tensors and neural networks. A workspace shares build settings and keeps separate crate APIs. A single crate with modules could also enforce boundaries through module visibility, but would give us a different package layout.

## References and lifetimes {#references-and-lifetimes}

A reference lends access without transferring ownership. `&T` gives shared access and can coexist with other shared references to the same data. `&mut T` gives exclusive access to that data while the borrow is in use. Two disjoint parts of a slice can have separate exclusive borrows. Types such as `Cell` and `RefCell` deliberately allow mutation through a shared reference, with their own safety rules.

A *lifetime* describes how long a borrow must be valid. In `fn first<'a>(items: &'a [f64]) -> Option<&'a f64>`, the returned reference is tied to the borrow of `items`. The name `'a` describes that relationship. It does not extend the life of the slice or add a run-time check. An `Iter<'a>` or `Stage<'a>` can carry such a borrow inside a value, so that value cannot keep using the data once the borrow ends.

Rust can often infer these relationships. `'_` explicitly asks it to infer one, as in `Formatter<'_>`. A reference typed `&'static str` can be used for the whole program, as with a string literal. A bound such as `T: 'static` means `T` has no borrowed references that require a shorter lifetime. An owned `T` meeting that bound can still be dropped early. [Rust reference types](https://doc.rust-lang.org/reference/types/pointer.html) · [Lifetime elision](https://doc.rust-lang.org/reference/lifetime-elision.html)

## 2. Closures: functions you write inline

A **closure** is an anonymous function you can write in the middle of an expression:

```rust
// Illustration
let square = |x: f64| x * x;        // parameters between the bars, then the body
let y = square(3.0);                // 9.0
```

A closure can **capture** variables from its surroundings. You can think of it as a function with access to the values it closes over.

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
| `FnOnce` | use ownership of the callable, including moving values out of captures | at most once if only this trait is known |
| `FnMut` | use a mutable reference to the callable | repeatedly through exclusive mutable access |
| `Fn` | use a shared reference to the callable | repeatedly through shared access. Calling it across threads needs the usual thread-safety bounds. |

Every `Fn` closure is also `FnMut`, and every `FnMut` is also `FnOnce`. Named functions such as `f64::sin` implement all three.

**Why the implementation requires `Fn`.** A finite difference calls `f` several times and treats each call as an independent sample. A closure that changes an ordinary captured variable through a mutable borrow cannot satisfy that `Fn` bound:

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

So purity ([Functions §5](/course/theory/01-functions#_5-functions-in-programs-vs-functions-in-mathematics)) remains *the caller’s responsibility*. The `Fn` bound requires that the closure be callable through a shared reference.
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

Rust specialises the generic `apply` for the concrete type of `f`. This is called **monomorphization**. Each closure expression has its own type, so the compiler knows the callee in `apply(|x| x * x, 2.0)`. It can **inline** the call by substituting the closure body at the call site, although inlining is an optimizer decision.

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

A reference `&dyn Fn` points to a callable value and carries a pointer to a table of methods (a *vtable*). The method selected through that table depends on the underlying type. This is called **dynamic dispatch**.

| Aspect | Generic `F: Fn` | `&dyn Fn` |
| --- | --- | --- |
| Compiled copies | One per closure type | One |
| Call cost | Known concrete type allows inlining | Indirect table lookup unless the optimizer can resolve it |
| Store different closures in one `Vec` | No | Yes |
| Signature readability | Needs a type parameter | Simple |

**Why we chose generics.** Each call uses one callable, and we want the compiler to know its concrete type. A trait object would also work. It is useful when a collection must store callables of different concrete types. Part II considers closures and uses an operation enum for this course’s graph.

`impl Fn(f64) -> f64` in argument position (`fn apply(f: impl Fn(f64) -> f64, ...)`) is shorthand for the generic version.

## 5. Handling failure: `Result`, `enum` and `?`

Some inputs make a derivative estimate meaningless: `h = 0`, `x = NaN`, a function evaluated outside its domain ([Numbers Inside a Computer §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)). A function has four options:

| Option | What happens | Problem |
| --- | --- | --- |
| Return `NaN` | The caller gets a "number" | NaN spreads silently; nobody is told what went wrong |
| `panic!` | Starts unwinding the current thread or aborts, depending on the panic strategy | An invalid sample can be a routine error the caller wants to handle |
| Return `Option<f64>` | `Some(value)` or `None` | The caller learns *that* it failed, not *why* |
| **Return `Result<f64, E>`** | `Ok(value)` or `Err(reason)` | The caller has the reason and can handle it explicitly. **Chosen.** |

`Result` is an **enum**: a type whose value is exactly one of several **variants**. Rust's enums can carry data in each variant:

```rust
// Illustration (the real one is in the implementation lesson)
enum DerivativeError {
    InvalidStep { h: f64 },             // a variant with a named field
    StepTooSmall { x: f64, h: f64 },
}
```

An enum enumerates the kinds of values the type can hold. A `match` must cover every variant, either by naming it or through a pattern such as `_`. Adding a variant can expose matches that need a new arm.

Applied to a `Result`, the **`?` operator** yields the value from `Ok`. For `Err`, it returns early with the error converted to the caller’s error type:

```rust
// Illustration
validate(x, h)?;            // returns early with the error if validation fails
```

*Alternatives for the error type:*

- **`String` errors** (`Result<f64, String>`) are quick to write, but the caller cannot `match` on the kind of failure.
- **`Box<dyn Error>`** can hold errors of different types behind a trait object. The return type still signals errors, while callers see the trait interface instead of a concrete error enum.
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

That is the meaning of *Partial*Eq here: equality need not be reflexive. For example, a NaN does not compare equal to itself.

## Rust used in the implementation lessons {#rust-used-in-implementation}

### Formatting and error chains {#rust-error-formatting}

`impl fmt::Display for DerivativeError` supplies the text for `{}`. Its method `fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result` borrows the error and writes to the caller’s formatter. `write!(f, "invalid step {h:e}")` writes to that formatter, with `e` selecting scientific notation, and returns the formatting result. This works without first allocating a `String` or printing to stdout.

`std::error::Error` requires `Debug` and `Display`. The rest of its methods have defaults, so `impl Error for DerivativeError {}` is enough for a leaf error. An outer error can override `source` and return `Some` with a borrowed reference to the underlying error. The signature `Option<&(dyn Error + 'static)>` can describe any suitable cause and ties the borrow to the error you called. That makes an error chain inspectable while keeping useful context like the coordinate that failed. [Display](https://doc.rust-lang.org/std/fmt/trait.Display.html) · [Error](https://doc.rust-lang.org/std/error/trait.Error.html)

### Function pointers, type aliases and explicit type arguments {#rust-function-pointers}

A named function has its own type. When Rust expects `fn(f64) -> f64`, a function item or a noncapturing closure can coerce to that function pointer type. The pointer is a callable value with the given parameters and return type. It carries no captured environment. A `type Method = …` alias gives the existing type a readable name without making it a different type.

`forward_difference::<fn(f64) -> f64>(…)` uses `::<…>`, called a *turbofish*, to choose the generic type explicitly. That expected pointer type allows different functions to fit into the same test table. `sum::<f64>()` uses the same syntax to choose the sum’s type. A generic `Fn` argument can preserve a capturing closure’s concrete type. A pointer fits when the table needs a single type and there are no captures. [Function pointer types](https://doc.rust-lang.org/reference/types/function-pointer.html)

### Control flow, patterns and panic tests {#rust-control-and-patterns}

`loop { break value }` makes the loop expression yield `value`. The descent loop uses this to leave with a typed stop reason. In a struct expression `Settings { tolerance, ..defaults }` takes the unspecified fields from `defaults`. In a destructuring pattern `Settings { tolerance, .. }` ignores fields the code does not need.

Patterns can inspect borrowed data without copying it. Matching a borrowed slice of `f64` with `[x, y]` binds `x` and `y` by shared reference through the default binding mode. Writing `vec![*y, *x]` copies the numbers into a new vector. An explicit reference pattern such as `&coordinate` can also bind a copied `f64` directly. `let [sample] = samples else { return …; };` binds the element only when the length matches. The `else` branch must leave the current flow, for example by returning or panicking. [Rust patterns](https://doc.rust-lang.org/reference/patterns.html#binding-modes)

A `#[should_panic]` test passes when the tested call panics. Add an `expected` message substring when you need to distinguish the intended failure from another panic. Use an ordinary `Result` assertion for a recoverable error. [Rust testing attributes](https://doc.rust-lang.org/reference/attributes/testing.html)

### Collections, iterators and optional values {#rust-collections-and-options}

| Primitive | What it does and why you would use it |
| --- | --- |
| `slice.to_vec()` | Copies an existing slice into an owned vector by cloning its elements. A borrow is cheaper when the caller needs no owned copy. |
| `Vec::with_capacity(n)` | Creates an empty vector with room for at least `n` elements. Set capacity when the final size is known and you plan to push the elements. |
| `extend_from_slice` | Appends copies or clones from a slice under one API call. Use it when building a contiguous buffer from runs of data. |
| `HashMap::insert` | Stores the new value and returns the old value as `Some` if the key existed. A replay validator can detect a duplicate by inspecting that result. |
| `flat_map` | Turns each item into an iterable and visits its items in order. It can flatten rows without allocating one combined vector first. |
| `try_fold` | Updates an accumulator until the iterator ends or a step returns `Err` or `None`. It can stop a checked dimension product immediately on overflow. |
| `Option::is_some_and` | Returns true when a value exists and satisfies a predicate. It combines a presence check with the condition, such as a stopping rule. |
| `ok_or` | Converts `Some(value)` to `Ok(value)` and `None` to an error. Use `ok_or_else` when constructing the error needs work that should run only on failure. |
| `.copied()` | Copies a `Copy` value out of a reference held by an iterator or an `Option`. It can return a small number or an index without extending a borrow. |
| `String::as_str()` | Borrows a `String` as `&str`, for example to compare it with a string literal. It needs no new allocation. |
| `saturating_add` | Adds and clamps at the integer type’s boundary. Use it for a counter that can stop increasing. Use checked arithmetic when an overflow must become an error. |

### Thread-local access {#rust-thread-local}

`thread_local!` declares a `LocalKey` whose value is independent on each thread. `KEY.with(|value| …)` borrows the current thread’s value inside the closure, where a `Cell` can read and write simple counter values. That borrow cannot be returned from the closure. A `const { … }` initializer can avoid lazy initialization where supported. Use thread-local access when sharing the counter would create an unnecessary coordination cost. [Rust thread-local storage](https://doc.rust-lang.org/std/macro.thread_local.html)

## 7. Visibility and documentation

Items such as these validation helpers are private by default. The declaring module and its descendants can use them. An item declared `pub` is accessible through a public path or public re-export. The implementation keeps its validation helpers private so they can change without breaking callers.

`pub use` **re-exports** an item under a shorter path. `pub use differentiation::forward_difference;` in `lib.rs` lets users write `deriva_core::forward_difference`.

Documentation comments are part of the language:

- `///` documents the item that follows.
- `//!` documents the enclosing module or crate (written at the top of the file).

`cargo doc --open` renders these comments and opens the generated documentation. The workspace lint `missing_docs = "warn"` warns about undocumented items in the public API.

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

Part I illustrates `Cell` and boxed trait objects, and uses `Box<dyn Error>` in documentation tests. Later parts put the other tools in the engine where their trade-offs matter.

| Tool | What it is | Why it exists | When Deriva needs it |
| --- | --- | --- | --- |
| `Box<T>` | An owning pointer | Holds a dynamically sized value such as a trait object behind a handle | Part I documentation tests and Part IV layers |
| `Rc<T>` | Reference-counted ownership within one thread | Several handles can keep one value alive | Part II: one graph node can feed several later nodes |
| `RefCell<T>` | Interior mutability with borrow rules checked at run time | Checks the [borrowing rules](#references-and-lifetimes) when the guards are obtained | Part II stores an optional scalar-node name. Part III stores tensor gradients. |
| `Weak<T>` | A non-owning pointer to an `Rc` value | Breaks reference cycles that would otherwise leak memory | If graphs need back-pointers |
| `Arc<T>` | Shared ownership with an atomic reference count | Allows sharing across threads when `T` implements `Send` and `Sync` | Part III tensor storage and Part V CPU sharing |
| `Mutex<T>` | A lock protecting exclusive access to shared data | Safe shared mutation across threads | Part V synchronization |
| Rayon | A library for data parallelism (`par_iter()`) using a work-stealing thread pool | Provides parallel iteration over sequences that can be split safely | Part V |

Part II uses `Rc<Node>` with separate mutable fields. A `Vec` of nodes addressed by index is another design. It can avoid per-node reference counting and dynamic borrow checks by giving the graph ownership of the whole collection. [Part II graph design](/course/part-2/theory/03-computational-graphs)

## Key ideas {#key-ideas}

- Cargo builds crates from packages. The project is a workspace, so later parts can add their own crates with shared build settings.
- A reference lends access without transferring ownership: `&T` is shared, `&mut T` is exclusive. A lifetime describes how long a borrow must be valid.
- A closure is an anonymous function that can capture variables from its surroundings. The implementation requires `Fn` because a finite difference calls `f` several times; `Fn` does not guarantee a pure function.
- A generic function with a trait bound such as `F: Fn(f64) -> f64` is specialised for each concrete type (monomorphization). A `dyn Fn` trait object uses dynamic dispatch and lets different closures be stored together.
- The implementation returns `Result` with an `enum` error, so the caller learns why a computation failed, and `?` returns early on `Err`.
- A type containing `f64` can derive `PartialEq` but not `Eq`, because `NaN != NaN`. Unit tests can see private items; integration tests and doc tests see only the public API.

## 10. Common misconceptions

- **"A closure is just a lambda without captures."** Rust closures are anonymous function expressions. A closure can capture variables from its surroundings, and a closure with no captures is still a closure.
- **"`Fn` means pure."** It means the callable takes a shared reference to itself. Side effects are still possible. See the warning in §3.
- **"Generics are slower because they are flexible."** A generic function can be specialised to a concrete type, with a known callee. A trait-object call dispatches through the vtable unless the optimizer can resolve it.
- **"`Result` is just for I/O."** It is the standard way any Rust function reports a failure the caller should handle.
- **"The edition is the compiler version."** An edition selects language rules; many compiler versions support the same edition.

## Knowledge check

**Conceptual**

1. What is the difference between a crate and a package?
2. Why does the implementation require `Fn` and not `FnMut`?
3. Give one advantage of `&dyn Fn` over a generic `F: Fn`.

::: details Answers
1. A crate is a unit of Rust compilation. A Cargo package has a `Cargo.toml` manifest and one or more build targets.
2. A finite difference calls `f` several times and treats each call as an independent sample of the same function. `Fn` rejects closures that directly modify captured state.
3. A collection can store trait objects that wrap different underlying types. A function accepting them needs no separate generic instantiation for each such type.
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

New terms from this lesson: [Cargo](/glossary/a-c#cargo), [crate](/glossary/a-c#crate), [package](/glossary/n-r#package), [module](/glossary/g-m#module), [workspace](/glossary/s-z#workspace), [edition](/glossary/d-f#edition), [closure](/glossary/a-c#closure), [trait](/glossary/s-z#trait), [trait bound](/glossary/s-z#trait-bound), [generic](/glossary/g-m#generic), [monomorphization](/glossary/g-m#monomorphization), [trait object](/glossary/s-z#trait-object), [enum](/glossary/d-f#enum), [Result](/glossary/n-r#result), [derive](/glossary/d-f#derive), [interior mutability](/glossary/g-m#interior-mutability), [unit test](/glossary/s-z#unit-test), [integration test](/glossary/g-m#integration-test), [doc test](/glossary/d-f#doc-test).

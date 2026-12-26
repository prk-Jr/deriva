---
track: implementation
lesson: Part I · Implementation lesson 1
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
  - text: Numbers Inside a Computer
    link: /course/theory/06-numbers-inside-a-computer
  - text: Floating-Point Precision
    link: /course/theory/07-floating-point-precision
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
companions:
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
  - text: Numbers Inside a Computer
    link: /course/theory/06-numbers-inside-a-computer
  - text: Floating-Point Precision
    link: /course/theory/07-floating-point-precision
  - text: Rust Building Blocks
    link: /course/theory/08-rust-building-blocks
---

# Numerical Derivatives in Rust

<LessonMeta />

In this lesson you build Deriva's first piece of Rust: a small library that estimates derivatives with finite differences, plus its tests and a runnable experiment. You create every file yourself. Each section gives you one **complete file** to paste, explains why it exists and why it is written that way, and shows what happens when you run it.

## Learning objective

Turn the finite-difference formulas from [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer) into a Rust library that:

- returns correct estimates for well-behaved functions,
- refuses inputs that would silently produce meaningless numbers ([Numbers Inside a Computer §4–5](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon)), and
- is checked by unit tests, integration tests, doc tests and a runnable example.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Functions, domains, `NaN` | [Understanding Functions](/course/theory/01-functions) |
| The derivative, forward and central differences | [Understanding Derivatives](/course/theory/02-derivatives) |
| `f64`, spacing, NaN, overflow | [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) |
| Cancellation, truncation vs rounding error, the best step | [Floating-Point Precision](/course/theory/07-floating-point-precision) |
| Cargo, closures, `Fn`, generics, `Result`, tests | [Rust Building Blocks](/course/theory/08-rust-building-blocks) |

**Tools:** Rust installed through [rustup](https://rustup.rs/). Check it with `cargo --version`. The commands below were run with Rust 1.99.1 on macOS (Apple Silicon).

::: info About the code in this lesson
Every code block whose title is a file path (for example `crates/deriva-core/src/lib.rs`) is the **complete contents** of that file. Paste it in full. These blocks are verified automatically: a script extracts them into an empty project, then runs the build, tests, formatter, linter and example, and checks the example's output against this page. See [Keeping this lesson honest](#keeping-this-lesson-honest).
:::

## What you will build

```text
deriva/
├── Cargo.toml                         ← step 1: becomes a workspace manifest
├── rust-toolchain.toml                ← step 1
├── crates/
│   └── deriva-core/
│       ├── Cargo.toml                 ← step 2
│       ├── src/
│       │   ├── lib.rs                 ← step 3
│       │   └── differentiation.rs     ← step 4 (implementation + unit tests)
│       └── tests/
│           └── numerical_derivatives.rs   ← step 5 (integration tests)
├── examples/
│   ├── Cargo.toml                     ← step 6
│   ├── lib.rs                         ← step 6
│   └── 01-foundations/
│       └── numerical_derivative.rs    ← step 6 (the experiment)
└── scripts/
    └── check.sh                       ← step 7
```

The public API, which is the part other code will call, is two functions and one error type:

```rust
// Overview only. The full code is in step 4.
pub fn forward_difference<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>;
pub fn central_difference<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>;
pub enum DerivativeError { /* six variants, step 4 */ }
```

## Step 0 — Create your learner project {#create-learner-project}

In a directory outside the course clone, run `cargo new --lib deriva && cd deriva`. This creates a separate learner project so updates to the course repository cannot conflict with your engine code. From here on, file paths and commands in this lesson start at the learner project’s root, the directory containing the new `Cargo.toml`.

## Step 1 — Turn the repository into a workspace

**Why.** `cargo new --lib` created a single package with `src/lib.rs`. Deriva will grow into several crates (autograd, tensors, neural networks), so we start as a **workspace** now ([Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)).

**Remove the placeholder library.** In the fresh learner project from Step 0, remove the generated `src/` directory. It contains the placeholder `add` function and its test:

```bash
rm -r src
```

**Replace the root `Cargo.toml`.** This version lists only the core crate; step 6 adds the examples package.

::: code-group

```toml [Cargo.toml]
[workspace]
resolver = "3"
members = ["crates/deriva-core"]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.85"
license = "MIT OR Apache-2.0"

[workspace.lints.rust]
missing_docs = "warn"
unsafe_code = "forbid"

[workspace.lints.clippy]
all = { level = "warn", priority = -1 }
```

:::

What each part means:

- `[workspace]` with no `[package]` section makes this a **virtual manifest**: it defines a workspace but builds nothing itself.
- `resolver = "3"` selects version 3 of Cargo’s dependency resolver. This is the default for packages on the 2024 edition. Virtual workspaces set their resolver explicitly.
- `[workspace.package]` holds settings that member crates inherit with `version.workspace = true`, so the version and edition live in one place.
- `rust-version = "1.85"` declares the minimum supported toolchain for this package. Rust 1.85 was the first stable release with edition 2024. Cargo checks the declared version by default.
- `missing_docs = "warn"` makes the compiler warn about missing documentation on items exposed in the public API.
- `unsafe_code = "forbid"` makes `unsafe` blocks a compile error everywhere. Nothing in this course needs them.
- `clippy::all = "warn"` enables Clippy's default lints. `priority = -1` lets individual lints override the group later.

**Create `rust-toolchain.toml`.** It makes `rustup` use the stable compiler, with the formatter and linter, for everyone who builds the project.

::: code-group

```toml [rust-toolchain.toml]
# Deriva uses stable Rust. Edition 2024 requires Rust 1.85 or newer
# (see `rust-version` in the workspace Cargo.toml).
[toolchain]
channel = "stable"
components = ["rustfmt", "clippy"]
```

:::

*Alternatives not chosen:*

- Keeping the single `deriva` package: simplest today, but the files would have to move once a second crate appears.
- Pinning an exact compiler version such as `1.99.1`: more reproducible, but everyone would download that exact toolchain. We record a minimum (`rust-version`) instead.

## Step 2 — The `deriva-core` package manifest

**Why.** The PRD gives `deriva-core` the job of "foundational mathematical and numerical utilities". Numerical differentiation is exactly that.

::: code-group

```toml [crates/deriva-core/Cargo.toml]
[package]
name = "deriva-core"
description = "Foundational mathematical and numerical utilities for the Deriva learning engine."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

# No dependencies: Part I needs only `f64` arithmetic from the standard library.
[dependencies]

[lints]
workspace = true
```

:::

- `version.workspace = true` and the lines like it inherit values from the root manifest.
- `[dependencies]` is empty on purpose. Everything here uses only the standard library.

*Dependencies considered and not added:*

| Crate | What it would give | Why not |
| --- | --- | --- |
| `thiserror` | Generated `Display`/`Error` code | About 20 lines by hand, and writing them teaches what the macro does ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)) · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `approx` | Float comparison macros | `(a - b).abs() < tol` is clearer while learning |
| `proptest` | Property-based testing with random inputs | The deterministic tests below already pin down every mathematical claim; worth adding when invariants over many inputs matter |
| `num-traits` | Code generic over `f32`/`f64` | No consumer needs `f32` yet |

## Step 3 — The crate root: `lib.rs`

**Why.** `lib.rs` is the **crate root**: the file the compiler starts from when building the library. It declares modules and chooses what users can reach.

::: code-group

```rust [crates/deriva-core/src/lib.rs]
//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! Part I starts with one module, [`differentiation`], which estimates
//! derivatives numerically using finite differences.
//!
//! ```
//! use deriva_core::central_difference;
//!
//! // The derivative of x² is 2x, so at x = 3 the slope is 6.
//! let slope = central_difference(|x| x * x, 3.0, 1e-5)?;
//! assert!((slope - 6.0).abs() < 1e-8);
//! # Ok::<(), deriva_core::DerivativeError>(())
//! ```

pub mod differentiation;

pub use differentiation::{DerivativeError, central_difference, forward_difference};
```

:::

- `//!` comments document the crate itself. The code block inside them is a **doc test** ([Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests)), and `cargo test` runs it.
- `# Ok::<(), deriva_core::DerivativeError>(())` is a hidden line (it starts with `# `). It lets the example use `?` by giving it a `Result` to return into.
- `pub mod differentiation;` tells the compiler to load `src/differentiation.rs` as a public module.
- `pub use` re-exports the three public items ([Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)).

::: warning This will not compile yet
`lib.rs` refers to `differentiation.rs`, which you create in step 4. If you run `cargo build` now, you get `error[E0583]: file not found for module 'differentiation'`. That is expected: the first milestone in step 4 gives you a short `differentiation.rs` to run before the complete one.
:::

## Step 4 — The implementation: `differentiation.rs`

This is the heart of the lesson. Read the design notes, then paste the file.

### Design notes {#design-notes}

**Functions, not a trait or struct.** A finite difference needs only `f`, `x` and `h`, so a plain function is the simplest correct design. A trait such as `Differentiator` would make sense only with a second implementation. Part II will introduce a separate automatic differentiation engine.

**`F: Fn(f64) -> f64` generics.** This accepts named functions, function pointers and closures that satisfy the bound. The compiler specialises the call for the concrete type, avoiding a required vtable lookup. Using a function pointer can still involve an indirect call. `Fn` requires a callable that can be invoked through a shared reference, which excludes closures that take a mutable borrow of a capture ([Rust Building Blocks §3–4](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do)). `&dyn Fn(f64) -> f64` would also work. The caller is still responsible for supplying a pure function.

**`f64` only.** Rust's 64-bit float gives about 16 significant digits ([Numbers Inside a Computer §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary)). Supporting `f32` would need generic numeric traits that no one needs yet.

**The caller chooses `h`.** There is no default step. Choosing `h` is the experiment this lesson is about, and a hidden default would hide it. The module documentation gives recommended values. A helper that picks `h` automatically, such as $\sqrt{\varepsilon}\max(1, |x|)$, is a reasonable later addition.

**Errors as values.** The checks report invalid input and non-finite evaluations as `Err(DerivativeError::…)` ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)). A panic in the supplied function still propagates.

### What can go wrong, and the variant for each {#validation}

Each row comes from the theory:

| Problem | Theory | Variant |
| --- | --- | --- |
| `x` is `NaN` or infinite | No point to differentiate at | `NonFinitePoint` |
| `h` is zero, negative, `NaN` or infinite | Division by zero; NaN slips through comparisons ([Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)) | `InvalidStep` |
| `x + h` or `x - h` rounds back to `x` | Spacing ([Numbers §4](/course/theory/06-numbers-inside-a-computer#when-adding-a-small-number-changes-nothing)); lopsided at powers of two ([Numbers §4](/course/theory/06-numbers-inside-a-computer#the-spacing-is-lopsided-at-powers-of-two)) | `StepTooSmall` |
| `x + h` or `x - h` overflows to infinity | Overflow ([Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values)) | `StepTooLarge` |
| `f` returns `NaN` or infinity | The calculation can leave its domain, overflow, or explicitly return a non-finite value. | `NonFiniteEvaluation` |
| The quotient, or the difference of the samples, overflows | Finite inputs, infinite result | `NonFiniteResult` |

**What validation cannot catch.** The sample-point checks reject a step if a required offset rounds back to `x`. Getting distinct sample points is only a starting condition for a useful answer:

- If `f(x + h)` rounds to the same value as `f(x)`, the estimate is still `0.0`. For example, `forward_difference(f64::exp, 0.0, 1e-20)` returns `Ok(0.0)`. That cannot be an error, because a constant function genuinely has slope `0.0`.
- A step just above *half* the upward spacing can be accepted but still give a poor result. `forward_difference(|x| x * x, 1.0, 1.5e-16)` returns about `2.96` instead of `2`. The code divides by the requested `h`, while the step taken in floating point, `(x + h) - x`, is larger.

These are the rounding errors from [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is). The defence is choosing a sensible `h`, not more validation.

### Primitives used in this file

| Code | What it is | Why here | Theory |
| --- | --- | --- | --- |
| `use std::fmt;` | Imports the formatting module | To implement `Display` | [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `#[derive(Debug, Clone, Copy, PartialEq)]` | Generated trait implementations | Printing, cheap copies, `assert_eq!` in tests; `Eq` is impossible with `f64` | [§6](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq) |
| `pub enum DerivativeError { … }` | An enum with named fields per variant | Each failure carries the values that caused it | [§5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `impl fmt::Display` / `impl std::error::Error` | Human-readable message; standard error trait | Makes the type a proper Rust error | [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `fn forward_difference<F>(f: F, …) where F: Fn(f64) -> f64` | A generic function with a trait bound | Accepts a callable with this signature that satisfies `Fn` and lets the compiler specialise for its type | [§4](/course/theory/08-rust-building-blocks#_4-traits-and-generics) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `validate(x, h)?;` | The `?` operator | Returns early on the first failed check | [§5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `fn evaluate<F>(f: &F, …)` | Borrowing the function | Calls it twice without moving it | [§4](/course/theory/08-rust-building-blocks#_4-traits-and-generics) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `x.is_finite()` | `false` for NaN and ±infinity | One check covers all special values | [Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |
| `(f_right - f_left) / h * 0.5` | Central-difference formula that avoids forming `2.0 * h` | Doubling a large finite step can overflow. The subtraction or division can still overflow, and halving a result near zero can introduce another rounding. | [Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |
| `#[cfg(test)] mod tests` | Unit tests included when rustc builds a test target with `--test`, as Cargo does for unit tests | Can test private helpers | [§8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

### Milestone 1: a first version you can run {#milestone-first-version}

Before the full file, run a short version that has both formulas and only the step check. Save it as `crates/deriva-core/src/differentiation.rs` (the tab title says `(milestone 1)` only to mark it as an intermediate version). `lib.rs` from step 3 now compiles, and its documentation example runs.

::: code-group

```rust [crates/deriva-core/src/differentiation.rs (milestone 1)]
//! Numerical differentiation with finite differences (first version).
//!
//! A *finite difference* estimates a derivative by evaluating the function a
//! small, finite step `h` away from `x` and dividing by `h`. This first
//! version has both formulas and one check, so you can run tests early.
//! The complete file later in the lesson replaces it.

use std::fmt;

/// Reasons a finite-difference estimate cannot be computed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DerivativeError {
    /// The step `h` is not a finite, strictly positive number.
    InvalidStep {
        /// The rejected step.
        h: f64,
    },
}

impl fmt::Display for DerivativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStep { h } => {
                write!(f, "step must be finite and greater than zero (h = {h})")
            }
        }
    }
}

impl std::error::Error for DerivativeError {}

/// Estimates `f'(x)` with the **forward difference** `(f(x + h) - f(x)) / h`.
///
/// # Errors
///
/// Returns [`DerivativeError::InvalidStep`] when `h` is not a finite
/// positive number.
pub fn forward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate_step(h)?;
    Ok((f(x + h) - f(x)) / h)
}

/// Estimates `f'(x)` with the **central difference** `(f(x + h) - f(x - h)) / (2h)`.
///
/// # Errors
///
/// Returns [`DerivativeError::InvalidStep`] when `h` is not a finite
/// positive number.
pub fn central_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate_step(h)?;
    Ok((f(x + h) - f(x - h)) / h * 0.5)
}

/// Rejects zero, negative, NaN and infinite steps.
fn validate_step(h: f64) -> Result<(), DerivativeError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidStep { h });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_difference_is_exact_for_a_line() {
        // f(x) = 2x + 1 has slope 2 everywhere; h = 0.5 keeps every value exact.
        let slope = forward_difference(|x| 2.0 * x + 1.0, 3.0, 0.5).unwrap();
        assert_eq!(slope, 2.0);
    }

    #[test]
    fn central_difference_is_exact_for_a_parabola() {
        // f(x) = x² has slope 2x, so 6 at x = 3, and the central
        // difference is exact on quadratics.
        let slope = central_difference(|x| x * x, 3.0, 0.5).unwrap();
        assert_eq!(slope, 6.0);
    }

    #[test]
    fn rejects_zero_negative_and_non_finite_steps() {
        for h in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(forward_difference(|x| x, 1.0, h).is_err(), "h = {h}");
            assert!(central_difference(|x| x, 1.0, h).is_err(), "h = {h}");
        }
    }
}
```

:::

Run the tests of the `deriva-core` package. You should see three unit tests and the documentation example in `lib.rs` pass; the `test` lines may appear in a different order, and the timings may differ:

```bash
cargo test -p deriva-core
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-core]

running 3 tests
test differentiation::tests::rejects_zero_negative_and_non_finite_steps ... ok
test differentiation::tests::forward_difference_is_exact_for_a_line ... ok
test differentiation::tests::central_difference_is_exact_for_a_parabola ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test crates/deriva-core/src/lib.rs - (line 8) ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

all doctests ran in 0.80s; merged doctests compilation took 0.42s
```

:::

If this fails, the problem is in the workspace setup from steps 1 to 3, which is much easier to find now than after the full file. The complete file below replaces this one entirely: paste it over the whole file.

### The file

::: code-group

```rust [crates/deriva-core/src/differentiation.rs]
//! Numerical differentiation with finite differences.
//!
//! A *derivative* measures how fast a function's output changes as its input
//! changes. Calculus defines it as a limit:
//!
//! ```text
//! f'(x) = lim_{h → 0} (f(x + h) - f(x)) / h
//! ```
//!
//! A computer cannot take a true limit, but it can pick a small, finite step
//! `h` and evaluate the fraction directly. That is a *finite-difference*
//! approximation. This module provides two of them:
//!
//! | Method | Formula | Error shrinks like |
//! | --- | --- | --- |
//! | [`forward_difference`] | `(f(x + h) - f(x)) / h` | `h` (first order) |
//! | [`central_difference`] | `(f(x + h) - f(x - h)) / (2h)` | `h²` (second order) |
//!
//! ## Choosing `h`
//!
//! Two kinds of error pull in opposite directions:
//!
//! - **Truncation error** comes from using a finite `h` instead of a limit.
//!   It gets *smaller* as `h` shrinks.
//! - **Rounding error** comes from `f64` storing only about 16 significant
//!   digits. Subtracting two nearly equal numbers (`f(x + h) - f(x)`) cancels
//!   most of those digits, and dividing by a tiny `h` magnifies what is left.
//!   It gets *larger* as `h` shrinks.
//!
//! For values of `x` near 1, a step around `1e-8` works well for the forward
//! difference and around `1e-5` for the central difference. Run the example
//! `cargo run --example numerical_derivative` to see the trade-off.
//!
//! ## Validation
//!
//! Both functions reject inputs that would silently produce meaningless
//! numbers, and return a [`DerivativeError`] explaining why. Validation
//! cannot catch every precision problem: a step that is accepted can still be
//! far too small for an accurate answer. Choosing `h` remains the caller's job.
//!
//! Course: `docs/course/implementation/01-numerical-derivatives.md`.

use std::fmt;

/// Reasons a finite-difference estimate cannot be computed.
///
/// Each variant carries the offending values so a caller can report them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DerivativeError {
    /// The point `x` is NaN or infinite, so there is nothing to differentiate at.
    NonFinitePoint {
        /// The rejected point.
        x: f64,
    },
    /// The step `h` is not a finite, strictly positive number.
    ///
    /// A zero step divides by zero; a negative step is valid mathematics but
    /// would make the names "forward" and "central" misleading, so the API
    /// requires `h > 0`.
    InvalidStep {
        /// The rejected step.
        h: f64,
    },
    /// The step is so small relative to `x` that `x + h` (or `x - h`) rounds
    /// back to exactly `x` in `f64` arithmetic.
    ///
    /// Without this check both samples would be taken at the same point, the
    /// numerator would be exactly zero, and every function would appear to
    /// have slope `0.0`.
    StepTooSmall {
        /// The point.
        x: f64,
        /// The step that had no effect.
        h: f64,
    },
    /// The step is so large that `x + h` (or `x - h`) overflows to infinity.
    StepTooLarge {
        /// The point.
        x: f64,
        /// The step that overflowed.
        h: f64,
    },
    /// The function returned NaN or infinity at one of the sample points,
    /// typically because the point lies outside the function's domain
    /// (for example `sqrt` of a negative number).
    NonFiniteEvaluation {
        /// The input at which the function was evaluated.
        at: f64,
        /// The non-finite value it returned.
        value: f64,
    },
    /// Every sample was finite, but the estimate is not.
    ///
    /// Either the quotient overflowed, or the difference of the two samples
    /// did before the division. The second can happen even when the true
    /// quotient fits: with samples `f64::MAX` and `-f64::MAX` and `h = 1`, the
    /// central difference is `f64::MAX`, but their difference is infinite.
    NonFiniteResult {
        /// The non-finite estimate.
        value: f64,
    },
}

impl fmt::Display for DerivativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePoint { x } => {
                write!(f, "cannot differentiate at a non-finite point (x = {x})")
            }
            Self::InvalidStep { h } => {
                write!(f, "step must be finite and greater than zero (h = {h})")
            }
            Self::StepTooSmall { x, h } => write!(
                f,
                "step h = {h:e} is too small to change x = {x:e} in f64 arithmetic"
            ),
            Self::StepTooLarge { x, h } => write!(
                f,
                "step h = {h:e} is so large that x ± h overflows (x = {x:e})"
            ),
            Self::NonFiniteEvaluation { at, value } => {
                write!(f, "function returned a non-finite value {value} at {at}")
            }
            Self::NonFiniteResult { value } => {
                write!(f, "finite-difference estimate is not finite ({value})")
            }
        }
    }
}

impl std::error::Error for DerivativeError {}

/// Estimates `f'(x)` with the **forward difference** `(f(x + h) - f(x)) / h`.
///
/// This is the slope of the *secant line* through `(x, f(x))` and
/// `(x + h, f(x + h))`. It needs two function evaluations and its truncation
/// error is proportional to `h`.
///
/// # Errors
///
/// Returns a [`DerivativeError`] when `x` is not finite, `h` is not a finite
/// positive number, `x + h` rounds to `x` or overflows, the function returns
/// a non-finite value, or the quotient overflows.
///
/// # Examples
///
/// ```
/// use deriva_core::forward_difference;
///
/// // d/dx sin(x) = cos(x)
/// let estimate = forward_difference(f64::sin, 1.0, 1e-8)?;
/// assert!((estimate - 1.0_f64.cos()).abs() < 1e-7);
/// # Ok::<(), deriva_core::DerivativeError>(())
/// ```
pub fn forward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate(x, h)?;
    let right = sample_point(x, h, x + h)?;

    let f_right = evaluate(&f, right)?;
    let f_here = evaluate(&f, x)?;
    finite_result((f_right - f_here) / h)
}

/// Estimates `f'(x)` with the **central difference** `(f(x + h) - f(x - h)) / (2h)`.
///
/// This is the slope of the secant line through the points one step on
/// either side of `x`. The symmetric placement cancels the leading error
/// term, so its truncation error is proportional to `h²`: halving `h`
/// roughly quarters the error. It also needs two function evaluations.
///
/// # Errors
///
/// Returns a [`DerivativeError`] when `x` is not finite, `h` is not a finite
/// positive number, `x + h` or `x - h` rounds to `x` or overflows, the
/// function returns a non-finite value, or the quotient overflows.
/// [`DerivativeError::NonFiniteResult`] is also returned when
/// `f(x + h) - f(x - h)` overflows, even if the true quotient would fit.
///
/// # Examples
///
/// ```
/// use deriva_core::central_difference;
///
/// // d/dx eˣ = eˣ
/// let estimate = central_difference(f64::exp, 0.0, 1e-5)?;
/// assert!((estimate - 1.0).abs() < 1e-9);
/// # Ok::<(), deriva_core::DerivativeError>(())
/// ```
pub fn central_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate(x, h)?;
    let right = sample_point(x, h, x + h)?;
    let left = sample_point(x, h, x - h)?;

    let f_right = evaluate(&f, right)?;
    let f_left = evaluate(&f, left)?;
    // Mathematically (f_right - f_left) / (2h). Halving last avoids computing
    // 2h, which overflows when h is near f64::MAX. Where 2h is finite, the two
    // forms are identical unless the result is subnormal (halving then rounds
    // a second time) or the division by h itself overflows.
    finite_result((f_right - f_left) / h * 0.5)
}

/// Checks the inputs shared by every finite-difference method.
fn validate(x: f64, h: f64) -> Result<(), DerivativeError> {
    if !x.is_finite() {
        return Err(DerivativeError::NonFinitePoint { x });
    }
    // `is_finite` is checked first because ordered comparisons with NaN are false:
    // `NaN <= 0.0` is false, so the comparison alone would let NaN through.
    // `-0.0 <= 0.0` is true, so negative zero is rejected too.
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidStep { h });
    }
    Ok(())
}

/// Checks that a sample point `at` (computed as `x + h` or `x - h`) is a
/// usable, distinct point.
fn sample_point(x: f64, h: f64, at: f64) -> Result<f64, DerivativeError> {
    if !at.is_finite() {
        return Err(DerivativeError::StepTooLarge { x, h });
    }
    if at == x {
        return Err(DerivativeError::StepTooSmall { x, h });
    }
    Ok(at)
}

/// Evaluates `f(at)` and rejects NaN or infinite results.
fn evaluate<F>(f: &F, at: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    let value = f(at);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DerivativeError::NonFiniteEvaluation { at, value })
    }
}

/// Rejects an overflowed quotient.
fn finite_result(value: f64) -> Result<f64, DerivativeError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DerivativeError::NonFiniteResult { value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64) -> f64 {
        x * x
    }

    // ----- exactness on simple functions -------------------------------
    // Most of these tests use h = 0.5, a power of two, so every intermediate
    // value is exactly representable and the results can be compared with
    // `==`. The constant-function test is exact for any step: 7 - 7 = 0.

    #[test]
    fn forward_difference_is_exact_for_a_line() {
        let slope = forward_difference(|x| 2.0 * x + 1.0, 3.0, 0.5).unwrap();
        assert_eq!(slope, 2.0);
    }

    #[test]
    fn central_difference_is_exact_for_a_parabola() {
        // For f(x) = x², (f(x+h) - f(x-h)) / 2h = 4xh / 2h = 2x exactly:
        // the central difference has no truncation error on quadratics.
        let slope = central_difference(square, 3.0, 0.5).unwrap();
        assert_eq!(slope, 6.0);
    }

    #[test]
    fn forward_difference_on_a_parabola_overshoots_by_exactly_h() {
        // ((x+h)² - x²) / h = 2x + h. This is truncation error made visible.
        let slope = forward_difference(square, 3.0, 0.5).unwrap();
        assert_eq!(slope, 6.5);
    }

    #[test]
    fn derivative_of_a_constant_is_zero() {
        assert_eq!(forward_difference(|_| 7.0, 2.0, 1e-3).unwrap(), 0.0);
        assert_eq!(central_difference(|_| 7.0, 2.0, 1e-3).unwrap(), 0.0);
    }

    // ----- validation --------------------------------------------------

    #[test]
    fn rejects_non_finite_points() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                forward_difference(square, x, 1e-3),
                Err(DerivativeError::NonFinitePoint { .. })
            ));
            assert!(matches!(
                central_difference(square, x, 1e-3),
                Err(DerivativeError::NonFinitePoint { .. })
            ));
        }
    }

    #[test]
    fn rejects_zero_negative_and_non_finite_steps() {
        for h in [0.0, -0.0, -1e-3, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    forward_difference(square, 1.0, h),
                    Err(DerivativeError::InvalidStep { .. })
                ),
                "forward should reject h = {h}"
            );
            assert!(
                matches!(
                    central_difference(square, 1.0, h),
                    Err(DerivativeError::InvalidStep { .. })
                ),
                "central should reject h = {h}"
            );
        }
    }

    #[test]
    fn rejects_steps_that_do_not_change_x() {
        // 1.0 + 1e-17 == 1.0 in f64: the step is below half the spacing.
        assert_eq!(
            forward_difference(square, 1.0, 1e-17),
            Err(DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 })
        );
        assert_eq!(
            central_difference(square, 1.0, 1e-17),
            Err(DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 })
        );
    }

    #[test]
    fn central_rejects_when_only_the_left_step_vanishes() {
        // f64 values are not evenly spaced. At x = -2 the gap to the next
        // value toward zero (-2 + 2.2e-16) is half the gap away from zero
        // (-2 - 4.4e-16). A step of 1.5e-16 is more than half the small gap,
        // so x + h moves, but less than half the large gap, so x - h rounds
        // back to x. The forward difference accepts this step (its answer is
        // inaccurate, but it is computed from two distinct points); the
        // central difference must refuse, because its left sample would be x.
        let x = -2.0_f64;
        let h = 1.5e-16;
        assert!(x + h != x, "test setup: right step should move");
        assert!(x - h == x, "test setup: left step should vanish");

        assert!(forward_difference(square, x, h).is_ok());
        assert_eq!(
            central_difference(square, x, h),
            Err(DerivativeError::StepTooSmall { x, h })
        );
    }

    #[test]
    fn rejects_steps_that_overflow() {
        // f64::MAX + 1e300 overflows to infinity.
        assert_eq!(
            forward_difference(f64::atan, f64::MAX, 1e300),
            Err(DerivativeError::StepTooLarge {
                x: f64::MAX,
                h: 1e300
            })
        );
        // For the central difference the *left* point overflows here.
        assert!(matches!(
            central_difference(f64::atan, -f64::MAX, 1e300),
            Err(DerivativeError::StepTooLarge { .. })
        ));
    }

    #[test]
    fn central_difference_handles_huge_steps_without_overflow() {
        // 2h would overflow; the implementation never computes it.
        let slope = central_difference(|x| x * 1e-10, 0.0, f64::MAX).unwrap();
        assert!((slope - 1e-10).abs() < 1e-24, "slope was {slope}");
    }

    #[test]
    fn rejects_non_finite_function_values_at_x() {
        let result = forward_difference(|x: f64| 1.0 / x, 0.0, 1e-3);
        assert_eq!(
            result,
            Err(DerivativeError::NonFiniteEvaluation {
                at: 0.0,
                value: f64::INFINITY
            })
        );
    }

    #[test]
    fn rejects_non_finite_function_values_at_the_right_sample() {
        // x + h = -1e-3 + 1e-3 = 0 exactly, where 1/x is infinite.
        let reciprocal = |x: f64| 1.0 / x;
        let expected = Err(DerivativeError::NonFiniteEvaluation {
            at: 0.0,
            value: f64::INFINITY,
        });
        assert_eq!(forward_difference(reciprocal, -1e-3, 1e-3), expected);
        assert_eq!(central_difference(reciprocal, -1e-3, 1e-3), expected);
    }

    #[test]
    fn rejects_overflowing_quotients() {
        // Both samples are finite, but their difference overflows f64.
        let step = |x: f64| if x > 0.0 { f64::MAX } else { -f64::MAX };
        assert!(matches!(
            central_difference(step, 0.0, 1.0),
            Err(DerivativeError::NonFiniteResult { .. })
        ));
    }

    #[test]
    fn error_messages_explain_the_problem() {
        let message = DerivativeError::InvalidStep { h: 0.0 }.to_string();
        assert!(message.contains("greater than zero"), "{message}");

        let message = DerivativeError::StepTooSmall { x: 1.0, h: 1e-17 }.to_string();
        assert!(message.contains("too small"), "{message}");

        let message = DerivativeError::StepTooLarge { x: 1.0, h: 1e300 }.to_string();
        assert!(message.contains("overflows"), "{message}");

        let message = DerivativeError::NonFiniteEvaluation {
            at: -1.0,
            value: f64::NAN,
        }
        .to_string();
        assert!(message.contains("non-finite"), "{message}");
    }
}
```

:::

### Reading the unit tests

| Test | Claim it proves |
| --- | --- |
| `forward_difference_is_exact_for_a_line` | The secant of a line is the line: slope exactly `2.0` |
| `forward_difference_on_a_parabola_overshoots_by_exactly_h` | For $x^2$ the forward difference is exactly $2x + h$, the result from the [worked example](/course/theory/02-derivatives#worked-example) |
| `central_difference_is_exact_for_a_parabola` | For $x^2$ the central difference has no truncation error |
| `derivative_of_a_constant_is_zero` | Both methods return exactly `0.0` |
| `rejects_non_finite_points`, `rejects_zero_negative_and_non_finite_steps` | NaN, ±infinity, zero, `-0.0` and negative steps are refused |
| `rejects_steps_that_do_not_change_x` | `1.0 + 1e-17 == 1.0` is caught |
| `central_rejects_when_only_the_left_step_vanishes` | The lopsided-spacing case at `x = -2` from [Numbers §4](/course/theory/06-numbers-inside-a-computer#the-spacing-is-lopsided-at-powers-of-two) |
| `rejects_steps_that_overflow` | `f64::MAX + 1e300` is caught |
| `central_difference_handles_huge_steps_without_overflow` | The `/ h * 0.5` form works where `2.0 * h` would overflow |
| `rejects_non_finite_function_values_at_x`, `…_at_the_right_sample` | A non-finite value is reported whichever sample produces it |
| `rejects_overflowing_quotients` | Finite samples with an infinite quotient are refused |
| `error_messages_explain_the_problem` | Messages are readable |

Three of the four exactness tests use $h = 0.5$, a power of two; the constant-function test is exact for any step, because $7 - 7 = 0$. With $h = 0.5$ every intermediate value is exactly representable, so they can use `assert_eq!` (exact equality) instead of a tolerance ([Numbers §3](/course/theory/06-numbers-inside-a-computer#_3-most-decimals-are-not-exact)).

### Run the unit tests

```bash
cargo test -p deriva-core --lib
```

`-p deriva-core` selects the package and `--lib` runs only the tests inside the library (the unit tests). Expected output, after the `Compiling` lines; the order of the `test` lines can vary, because tests run in parallel:

```text
running 14 tests
test differentiation::tests::central_difference_handles_huge_steps_without_overflow ... ok
test differentiation::tests::central_difference_is_exact_for_a_parabola ... ok
test differentiation::tests::central_rejects_when_only_the_left_step_vanishes ... ok
test differentiation::tests::forward_difference_is_exact_for_a_line ... ok
test differentiation::tests::forward_difference_on_a_parabola_overshoots_by_exactly_h ... ok
test differentiation::tests::derivative_of_a_constant_is_zero ... ok
test differentiation::tests::error_messages_explain_the_problem ... ok
test differentiation::tests::rejects_non_finite_function_values_at_x ... ok
test differentiation::tests::rejects_non_finite_function_values_at_the_right_sample ... ok
test differentiation::tests::rejects_non_finite_points ... ok
test differentiation::tests::rejects_steps_that_do_not_change_x ... ok
test differentiation::tests::rejects_overflowing_quotients ... ok
test differentiation::tests::rejects_steps_that_overflow ... ok
test differentiation::tests::rejects_zero_negative_and_non_finite_steps ... ok

test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

## Step 5 — Integration tests

**Why.** Unit tests check pieces from the inside. Integration tests use only the **public** API, exactly as other code will, and check the *mathematical* claims of the course:

1. **Agreement with calculus:** estimates match derivatives worked out by hand.
2. **Order of accuracy:** halving `h` divides the forward error by about 2 and the central error by about 4 ([Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better)).
3. **Floating-point limits:** a tiny `h` is worse than a moderate one ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)).

::: code-group

```rust [crates/deriva-core/tests/numerical_derivatives.rs]
//! Integration tests for numerical differentiation.
//!
//! These tests use only the public API of `deriva-core`, exactly as a learner's
//! program would. They check three kinds of claims made in the course:
//!
//! 1. **Agreement with calculus.** Numerical estimates match derivatives that
//!    we know analytically (worked out by hand with differentiation rules).
//! 2. **Order of accuracy.** Forward difference error shrinks roughly in
//!    proportion to `h`; central difference error shrinks roughly with `h²`.
//! 3. **Floating-point limits.** Making `h` extremely small eventually makes
//!    the estimate *worse*, because of cancellation in `f(x + h) - f(x)`.
//!
//! Theory: docs/course/theory/02-derivatives.md,
//! docs/course/theory/07-floating-point-precision.md
//! Implementation lesson: docs/course/implementation/01-numerical-derivatives.md

use deriva_core::{DerivativeError, central_difference, forward_difference};

/// A test case: a function, its analytic derivative, and a point to test at.
struct Case {
    name: &'static str,
    f: fn(f64) -> f64,
    df: fn(f64) -> f64,
    x: f64,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "x^2",
            f: |x| x * x,
            df: |x| 2.0 * x,
            x: 3.0,
        },
        Case {
            name: "x^3 - 2x",
            f: |x| x.powi(3) - 2.0 * x,
            df: |x| 3.0 * x * x - 2.0,
            x: -1.5,
        },
        Case {
            name: "sin(x)",
            f: f64::sin,
            df: f64::cos,
            x: 1.0,
        },
        Case {
            name: "exp(x)",
            f: f64::exp,
            df: f64::exp,
            x: 0.5,
        },
    ]
}

#[test]
fn forward_difference_agrees_with_analytic_derivatives() {
    let h = 1e-6;
    for case in cases() {
        let estimate = forward_difference(case.f, case.x, h).unwrap();
        let exact = (case.df)(case.x);
        let error = (estimate - exact).abs();
        assert!(
            error < 1e-4,
            "{}: forward estimate {estimate} vs exact {exact} (error {error:e})",
            case.name
        );
    }
}

#[test]
fn central_difference_agrees_with_analytic_derivatives() {
    let h = 1e-5;
    for case in cases() {
        let estimate = central_difference(case.f, case.x, h).unwrap();
        let exact = (case.df)(case.x);
        let error = (estimate - exact).abs();
        assert!(
            error < 1e-8,
            "{}: central estimate {estimate} vs exact {exact} (error {error:e})",
            case.name
        );
    }
}

#[test]
fn central_difference_beats_forward_difference_at_the_same_step() {
    let h = 1e-3;
    for case in cases() {
        let exact = (case.df)(case.x);
        let forward_error = (forward_difference(case.f, case.x, h).unwrap() - exact).abs();
        let central_error = (central_difference(case.f, case.x, h).unwrap() - exact).abs();
        assert!(
            central_error < forward_error,
            "{}: central error {central_error:e} should be below forward error {forward_error:e}",
            case.name
        );
    }
}

/// A finite-difference method applied to a plain function pointer, so the
/// forward and central methods can be passed to the same helper.
type Method = fn(fn(f64) -> f64, f64, f64) -> Result<f64, DerivativeError>;

/// Ratio `error(h) / error(h / 2)` measured on `sin` at `x = 1`.
///
/// For a method whose error behaves like `C * h^p`, halving `h` divides the
/// error by `2^p`. We use moderately sized steps so that truncation error,
/// not floating-point rounding, dominates.
fn halving_ratio(method: Method) -> f64 {
    let x: f64 = 1.0;
    let exact = x.cos();
    let h = 1e-2;
    let error_h = (method(f64::sin, x, h).unwrap() - exact).abs();
    let error_half = (method(f64::sin, x, h / 2.0).unwrap() - exact).abs();
    error_h / error_half
}

#[test]
fn forward_difference_is_first_order_accurate() {
    let ratio = halving_ratio(forward_difference);
    assert!(
        (1.8..2.2).contains(&ratio),
        "halving h should roughly halve forward error; ratio was {ratio}"
    );
}

#[test]
fn central_difference_is_second_order_accurate() {
    let ratio = halving_ratio(central_difference);
    assert!(
        (3.8..4.2).contains(&ratio),
        "halving h should roughly quarter central error; ratio was {ratio}"
    );
}

#[test]
fn extremely_small_steps_lose_accuracy_to_rounding() {
    let x: f64 = 1.0;
    let exact = x.cos();
    let good = (forward_difference(f64::sin, x, 1e-8).unwrap() - exact).abs();
    let tiny = (forward_difference(f64::sin, x, 1e-15).unwrap() - exact).abs();
    assert!(
        tiny > 100.0 * good,
        "h = 1e-15 should be far worse than h = 1e-8 (got {tiny:e} vs {good:e})"
    );
}

#[test]
fn closures_that_capture_their_environment_are_supported() {
    let a = 4.0;
    let b = -1.0;
    let line = |x: f64| a * x + b;
    let slope = central_difference(line, 10.0, 1e-3).unwrap();
    assert!(
        (slope - a).abs() < 1e-9,
        "slope of a line is a; got {slope}"
    );
}

#[test]
fn evaluation_outside_the_domain_is_reported_not_returned_as_nan() {
    // sqrt is undefined for negative inputs. Central difference at x = 0
    // must evaluate sqrt(-h), which produces NaN.
    let result = central_difference(f64::sqrt, 0.0, 1e-4);
    match result {
        Err(DerivativeError::NonFiniteEvaluation { at, value }) => {
            assert_eq!(at, -1e-4);
            assert!(value.is_nan());
        }
        other => panic!("expected NonFiniteEvaluation, got {other:?}"),
    }

    // Forward difference at a point inside the domain still works.
    let slope = forward_difference(f64::sqrt, 1.0, 1e-7).unwrap();
    assert!((slope - 0.5).abs() < 1e-6);
}

#[test]
fn invalid_inputs_are_rejected_by_both_methods() {
    let square = |x: f64| x * x;
    for method in [forward_difference::<fn(f64) -> f64>, central_difference] {
        assert!(matches!(
            method(square, 1.0, 0.0),
            Err(DerivativeError::InvalidStep { .. })
        ));
        assert!(matches!(
            method(square, f64::NAN, 1e-3),
            Err(DerivativeError::NonFinitePoint { .. })
        ));
        assert!(matches!(
            method(square, 1e20, 1e-3),
            Err(DerivativeError::StepTooSmall { .. })
        ));
    }
}
```

:::

Notes on the code:

- The `Case` table stores different noncapturing functions in fields of one pointer type. The `Method` alias lets `halving_ratio` accept either derivative routine. In `invalid_inputs_are_rejected_by_both_methods`, the explicit type in `forward_difference::<fn(f64) -> f64>` gives the two-element array a single function-pointer element type. See [Function pointers and explicit type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) for these conversions.
- Tolerances are chosen from the expected error size: `1e-4` for the forward difference at $h = 10^{-6}$, and `1e-8` for the central difference at $h = 10^{-5}$.
- The order-of-accuracy tests check the *shape* of the error, not just its size. A buggy formula can pass a single tolerance check by luck, but it is very unlikely to land in the ranges `[1.8, 2.2]` and `[3.8, 4.2]`.

### Run the integration tests

```bash
cargo test -p deriva-core --test numerical_derivatives
```

```text
running 9 tests
test central_difference_is_second_order_accurate ... ok
test central_difference_beats_forward_difference_at_the_same_step ... ok
test closures_that_capture_their_environment_are_supported ... ok
test central_difference_agrees_with_analytic_derivatives ... ok
test evaluation_outside_the_domain_is_reported_not_returned_as_nan ... ok
test extremely_small_steps_lose_accuracy_to_rounding ... ok
test forward_difference_agrees_with_analytic_derivatives ... ok
test forward_difference_is_first_order_accurate ... ok
test invalid_inputs_are_rejected_by_both_methods ... ok

test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### Run everything, including doc tests

```bash
cargo test --workspace
```

This runs the unit tests (14), the integration tests (9) and the doc tests (3), in that order. The doc-test section looks like this; the line numbers point into the files you pasted, and the three `test` lines may appear in a different order:

```text
running 3 tests
test crates/deriva-core/src/differentiation.rs - differentiation::forward_difference (line 147) ... ok
test crates/deriva-core/src/differentiation.rs - differentiation::central_difference (line 184) ... ok
test crates/deriva-core/src/lib.rs - (line 8) ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

## Step 6 — The runnable experiment

**Why.** Examples are first-class learning artifacts (PRD §8.1). This one prints the forward and central errors for $\sin$ at $x = 1$ across twelve step sizes, so you can see the truncation/rounding trade-off with real numbers.

**Where examples live.** For Part I, the `deriva-examples` package registers the foundation examples under `examples/01-foundations/`. A virtual workspace root cannot own examples directly. This package gives all the Part I examples one numbered directory and lets you run `cargo run --example numerical_derivative` from the learner workspace root. Later parts put examples in the crate whose API they teach, starting with `deriva-autograd` in Part II.

**Update the root `Cargo.toml`.** Two changes to `members`: add `"examples"`, and replace `"crates/deriva-core"` with the pattern `"crates/*"`. A pattern in `members` matches every folder under `crates/` that contains a `Cargo.toml`, so each crate added in later parts (autograd, tensors, neural networks) joins the workspace without editing this file again. This is the complete file:

::: code-group

```toml [Cargo.toml]
[workspace]
resolver = "3"
members = ["crates/*", "examples"]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.85"
license = "MIT OR Apache-2.0"

[workspace.lints.rust]
missing_docs = "warn"
unsafe_code = "forbid"

[workspace.lints.clippy]
all = { level = "warn", priority = -1 }
```

:::

**Create the examples package manifest:**

::: code-group

```toml [examples/Cargo.toml]
# Runnable learning examples.
#
# Examples live in numbered folders that follow the course order. Because a
# virtual workspace root cannot own examples, this small package registers each
# example so it can be run from the repository root:
#
#     cargo run --example numerical_derivative
[package]
name = "deriva-examples"
description = "Runnable examples that accompany the Deriva course."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
publish = false

[lib]
path = "lib.rs"

[dependencies]
deriva-core = { path = "../crates/deriva-core" }

[[example]]
name = "numerical_derivative"
path = "01-foundations/numerical_derivative.rs"

[lints]
workspace = true
```

:::

The package also gets an empty library. Cargo does not require one, because example targets count as targets, but it keeps `deriva-examples` a conventional library-plus-examples package and gives its documentation comment a home:

::: code-group

```rust [examples/lib.rs]
//! Placeholder library target for the `deriva-examples` package.
//!
//! The package exists only to register the runnable examples in the numbered
//! folders next to this file. See the example targets in this package's manifest.
```

:::

**Create the example:**

::: code-group

```rust [examples/01-foundations/numerical_derivative.rs]
//! # Example: numerical derivatives and the step-size trade-off
//!
//! **Demonstrates:** estimating the derivative of `sin(x)` at `x = 1` with the
//! forward and central finite-difference formulas, and how the error changes
//! as the step `h` shrinks.
//!
//! **Theory:** `docs/course/theory/02-derivatives.md`,
//! `docs/course/theory/07-floating-point-precision.md`
//!
//! **Implementation lesson:** `docs/course/implementation/01-numerical-derivatives.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example numerical_derivative
//! ```
//!
//! **Experiment:** change `function`, `derivative` or `x` below (try `f64::exp`
//! with `f64::exp`, or `x = 100.0`) and watch where the best step moves.

use deriva_core::{DerivativeError, central_difference, forward_difference};

fn main() -> Result<(), DerivativeError> {
    let function = f64::sin;
    let derivative = f64::cos; // the exact answer, known from calculus
    let x = 1.0;
    let exact = derivative(x);

    println!("Estimating d/dx sin(x) at x = {x}");
    println!("Exact value cos({x}) = {exact:.15}");
    println!();
    println!(
        "{:>8}  {:>18}  {:>10}  {:>18}  {:>10}",
        "h", "forward", "|error|", "central", "|error|"
    );

    for exponent in 1..=12 {
        let h = 10f64.powi(-exponent);
        let forward = forward_difference(function, x, h)?;
        let central = central_difference(function, x, h)?;
        println!(
            "{:>8.0e}  {:>18.15}  {:>10.2e}  {:>18.15}  {:>10.2e}",
            h,
            forward,
            (forward - exact).abs(),
            central,
            (central - exact).abs()
        );
    }

    println!();
    println!("Reading the table:");
    println!("  - Forward error falls ~10x per row at first (error ~ h).");
    println!("  - Central error falls ~100x per row at first (error ~ h^2).");
    println!("  - Both eventually get worse: rounding error grows as h shrinks.");
    println!();

    // Validation in action: a step that cannot change x is refused rather than
    // silently producing a slope of zero.
    match forward_difference(function, x, 1e-17) {
        Ok(value) => println!("Unexpectedly accepted h = 1e-17: {value}"),
        Err(error) => println!("h = 1e-17 is rejected: {error}"),
    }

    Ok(())
}
```

:::

- `fn main() -> Result<(), DerivativeError>` lets `main` use `?`. If an error reaches the end of `main`, Rust prints it and exits with a failure code.
- `10f64.powi(-exponent)` computes $10^{-\text{exponent}}$. `powi` takes an integer power.
- `{:>8.0e}` is a format specifier: right-aligned (`>`), width 8, zero decimal places, scientific notation (`e`). `{:>18.15}` is right-aligned, width 18, 15 decimal places.
- The final `match` demonstrates validation: `h = 1e-17` cannot change `x = 1`.

### Run the example

```bash
cargo run --example numerical_derivative
```

Expected output. On other platforms the last digits can differ, because `f64::sin` comes from the platform's maths library ([Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits)).

::: code-group

```text [Output of (macOS): cargo run --quiet --example numerical_derivative]
Estimating d/dx sin(x) at x = 1
Exact value cos(1) = 0.540302305868140

       h             forward     |error|             central     |error|
    1e-1   0.497363752535389     4.29e-2   0.539402252169760     9.00e-4
    1e-2   0.536085981011869     4.22e-3   0.540293300874733     9.00e-6
    1e-3   0.539881480360327     4.21e-4   0.540302215817745     9.01e-8
    1e-4   0.540260231418621     4.21e-5   0.540302304967710    9.00e-10
    1e-5   0.540298098505865     4.21e-6   0.540302305856999    1.11e-11
    1e-6   0.540301885121330     4.21e-7   0.540302305895857    2.77e-11
    1e-7   0.540302264040449     4.18e-8   0.540302305673812    1.94e-10
    1e-8   0.540302291796024     1.41e-8   0.540302302898255     2.97e-9
    1e-9   0.540302358409406     5.25e-8   0.540302302898255     2.97e-9
   1e-10   0.540302247387103     5.85e-8   0.540302247387103     5.85e-8
   1e-11   0.540301137164079     1.17e-6   0.540301137164079     1.17e-6
   1e-12   0.540345546085064     4.32e-5   0.540290034933832     1.23e-5

Reading the table:
  - Forward error falls ~10x per row at first (error ~ h).
  - Central error falls ~100x per row at first (error ~ h^2).
  - Both eventually get worse: rounding error grows as h shrinks.

h = 1e-17 is rejected: step h = 1e-17 is too small to change x = 1e0 in f64 arithmetic
```

:::

**How to read it.**

- **Forward column.** From `1e-1` to `1e-7`, each tenfold reduction in `h` cuts the error about tenfold: first-order accuracy.
- **Central column.** From `1e-1` to `1e-4`, each tenfold reduction cuts the error about a hundredfold: second-order accuracy.
- **Best steps.** The forward error is smallest near `1e-8` (`1.41e-8`) and the central error near `1e-5` (`1.11e-11`). That agrees, to the order of magnitude, with the $\sqrt{\varepsilon}$ and $\sqrt[3]{\varepsilon}$ estimates from [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is).
- **Below the best step**, rounding error takes over. At `1e-10` and `1e-11` both methods print the *same* estimate: rounding noise has swamped the mathematical difference between them.

## Step 7 — One command for every check

**Why.** Five commands are easy to forget. A script runs them in order and stops at the first failure.

::: code-group

```bash [scripts/check.sh]
#!/usr/bin/env bash
# Runs every Rust quality check required by the project, in order.
# Usage (from anywhere): scripts/check.sh
set -euo pipefail

cd "$(dirname "$0")/.."

run() {
  echo
  echo "==> $*"
  "$@"
}

run cargo check --workspace --all-targets
run cargo test --workspace
run cargo fmt --all -- --check
run cargo clippy --workspace --all-targets --all-features -- -D warnings
run cargo run --quiet --example numerical_derivative

echo
echo "All Rust checks passed."
```

:::

- `set -euo pipefail` stops the script on any failing command (`-e`), on use of an unset variable (`-u`), and on a failure anywhere in a pipeline (`pipefail`).
- `cd "$(dirname "$0")/.."` moves to the repository root, so the script works from any folder.
- `-- -D warnings` passes `-D warnings` to Clippy itself, turning every warning into an error. That is stricter than the PRD's command; it keeps the code clean as it grows.

Make it executable and run it:

```bash
chmod +x scripts/check.sh
scripts/check.sh
```

The script prints a `==>` line before each check, then the check's own output. It ends with:

```text
All Rust checks passed.
```

## Experiments

Edit `examples/01-foundations/numerical_derivative.rs`, run it again, and record what you see in the [research journal](/research-notes/).

1. **Change the function.** Use `f64::exp` for both `function` and `derivative`. Does the best `h` move?
2. **Move the point.** Set `x = 100.0`. Where is the best step now? Input spacing grows with $|x|$. Use the [step-size model](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is) to distinguish this effect from rounding of the function value.
3. **A quadratic.** Use `|x: f64| x * x` with derivative `|x: f64| 2.0 * x`. The central column should show almost no truncation error. Which error remains?
4. **A corner.** Use `f64::abs` and set the example’s derivative function to `f64::signum` at `x = 0.0`. The “exact” line then prints `1.000000000000000` because `f64::signum(0.0)` returns `1.0`. The absolute-value function has no derivative there. Explain the results with [Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist).
5. **Predict, then run.** For $x^3$ at $x = 2$ with $h = 0.1$, the theory predicts forward error $3xh + h^2 = 0.61$ and central error $h^2 = 0.01$. Write a small program to check.
6. **The realised step.** Change the forward difference to divide by `(right - x)` instead of `h`, and compare the results for very small `h`. Does it help?

Experiments 1, 4 and 5 can also be explored visually in the [Derivative Explorer](/visual-lab/derivative-explorer).

## Common mistakes and debugging

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `error[E0583]: file not found for module 'differentiation'` | `lib.rs` exists but `differentiation.rs` does not | Finish step 4 |
| `failed to load manifest for workspace member` | `members` lists `examples` before `examples/Cargo.toml` exists | Use the step 1 `Cargo.toml` until step 6 |
| `can't call method 'cos' on ambiguous numeric type '{float}'` (E0689) | A literal such as `1.0` with no type, followed by a method call | Write `1.0_f64`, or annotate: `let x: f64 = 1.0;` |
| `expected a closure that implements the 'Fn' trait, but this closure only implements 'FnMut'` (E0525) | Your closure modifies a captured variable | Remove the mutation ([Rust Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do)) |
| Estimate is exactly `0.0` for a non-flat function | `h` far too small for `x` (either `x + h == x`, which is reported, or `f(x + h) == f(x)`, which is not) | For the forward difference, start near `h ≈ 1e-8 · max(1, \|x\|)`: an order-of-magnitude guide, not a guarantee |
| `NonFiniteEvaluation` near a domain edge | A sample lies outside the domain, for example `sqrt(-h)` | Use the forward difference, or move `x` inside the domain |
| Central error no better than forward | Dividing by `h` instead of `2h`, or using `f(x)` instead of `f(x - h)` | Compare with the formula; the order-of-accuracy test catches this |
| Error grows as `h` shrinks | Rounding error, which is expected | See [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is) |

## Keeping this lesson honest {#keeping-this-lesson-honest}

You create the code on this page yourself; the lessons are its only source. The finished product in the repository's `deriva/` folder is generated from them, for comparison. To prove the code works as shown, the course repository includes a verification script that:

1. extracts every code block whose title is a file path into an empty temporary project (when a file appears twice, as `Cargo.toml` does, the last version wins),
2. runs `cargo fmt --check`, `cargo clippy -- -D warnings` and `cargo test --workspace`,
3. runs every command shown in an `Output of:` block, comparing the output with the page byte for byte, and
4. before that, stops at each milestone, such as the short `differentiation.rs` in step 4: it writes the files in page order up to that point, runs the same checks, and compares the milestone's output (for `cargo test`, ignoring the order of the `test` lines and the timings).

Run it from your clone of the course repository, not from your learner project:

```bash
cd docs
npm run verify:code
```

## Completion criteria

You have finished this lesson when you have:

- [ ] Created every file above and seen `scripts/check.sh` end with `All Rust checks passed.`
- [ ] Explained each column of the example output.
- [ ] Explained why `StepTooSmall` exists, and the two precision problems it cannot catch.
- [ ] Explained why the central difference checks both `x + h` and `x - h`.
- [ ] Explained why the code requires `Fn`, and why that does not guarantee purity.
- [ ] Explained why a single tolerance test is weaker than an order-of-accuracy test.
- [ ] Completed at least one experiment and recorded it.

## Next

- Revisit the trade-off visually: [Derivative Explorer](/visual-lab/derivative-explorer).
- Read a recorded experiment: [Step size and accuracy](/research-notes/0001-step-size).
- Continue to [The Chain Rule](/course/theory/03-the-chain-rule).

New terms from this lesson: [crate root](/glossary/a-c#crate-root), [virtual manifest](/glossary/s-z#virtual-manifest), [function pointer](/glossary/d-f#function-pointer), [type alias](/glossary/s-z#type-alias), [order of accuracy](/glossary/n-r#order-of-accuracy).

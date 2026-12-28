---
track: implementation
lesson: Part X · Implementation lesson 1
status: available
prerequisites:
  - text: Sequences and Tokens
    link: /course/part-10/theory/01-sequences-and-tokens
  - text: Embeddings
    link: /course/part-10/theory/02-embeddings
  - text: Positional Information
    link: /course/part-10/theory/05-positional-information
companions:
  - text: Embeddings
    link: /course/part-10/theory/02-embeddings
---

# Tokens, Embeddings and Positions

<LessonMeta />

Start the crate `deriva-attention`: a character vocabulary that turns text into token ids and back, an embedding layer built from a one-hot matrix product, and the fixed sinusoidal position codes. Every titled file below is complete; paste it at the path in its title. Work in your learner workspace, after Part IV at least.

## Learning objective

Turn text into a `[T, d]` matrix of differentiable vectors, one row per character, and give the model the fixed position codes it will add to them, using only the tensor operations of Part III.

## Before you start

| Theory | Used for |
| --- | --- |
| [Tokens, vocabulary and ids](/course/part-10/theory/01-sequences-and-tokens#tokens) | What `Vocabulary` stores and why ids are names. |
| [Rust used by the vocabulary](/course/part-10/theory/01-sequences-and-tokens#rust-vocabulary) | `char`, `sort_unstable`, `dedup`, `binary_search`, collecting `Result`s. |
| [A lookup is a product with a one-hot matrix](/course/part-10/theory/02-embeddings#one-hot-product) | `select_rows` and `Embedding::forward`. |
| [The gradient of a lookup](/course/part-10/theory/02-embeddings#gradient) | Why a repeated token's row collects several gradients. |
| [Sinusoidal codes](/course/part-10/theory/05-positional-information#sinusoidal) and [offsets](/course/part-10/theory/05-positional-information#offsets) | `sinusoidal_positions` and its test. |

Finish [First Classification Model](/course/part-4/implementation/08-first-classification-model) first: this crate depends on `deriva-tensor` and `deriva-nn` and uses `Linear`, `Init`, `Random`, `Adam` and `cross_entropy` unchanged. Parts V to IX do not change anything it uses, and it does not depend on them.

Tools: the Rust toolchain from Part I. No new registry crate. The outputs below were recorded with Rust 1.99.1 on an Apple M3 running macOS; this lesson's outputs do not depend on the platform.

## What you will build

```text
crates/deriva-attention/
  Cargo.toml
  src/lib.rs              grows in every lesson of Part X
  src/vocab.rs            characters <-> token ids
  src/embedding.rs        select_rows, Embedding, sinusoidal_positions
  tests/support/mod.rs    finite-difference gradient checks
  tests/embedding.rs
  examples/attn_embeddings.rs
```

**Overview only:**

```rust
impl Vocabulary {
    pub fn from_text(text: &str) -> Self;
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownCharacter>;
    pub fn decode(&self, ids: &[usize]) -> String;
}
pub fn select_rows(matrix: &Var, rows: &[usize]) -> Result<Var, NnError>;
impl Embedding { pub fn forward(&self, tokens: &[usize]) -> Result<Var, NnError>; }
pub fn sinusoidal_positions(len: usize, dim: usize) -> Result<Tensor, NnError>;
```

## Step 1 — Cargo.toml {#step-manifest}

A new crate keeps attention apart from the general layers of Part IV. Cargo finds it through the workspace's `crates/*` member pattern; do not edit the root `Cargo.toml`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `[dependencies]` with `path` | Reuse `deriva-tensor` (`Var`, `Tensor`) and `deriva-nn` (`Linear`, `Init`, `Random`, `Adam`, `cross_entropy`, `one_hot`). | [How Cargo organises code](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |
| `[dev-dependencies]` | `deriva-core`'s central difference is needed only by the gradient-check tests. | [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `version.workspace` and `[lints] workspace = true` | Same version, edition, minimum Rust and lint policy as every other crate. | [How Cargo organises code](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |

**Alternatives not chosen.** Adding attention to `deriva-nn` would need a changed earlier crate and would mix sequence code into the general layer crate; a new crate leaves Parts III and IV exactly as their lessons printed them. A registry crate for embeddings or attention would hide exactly what this part teaches.

::: code-group

```toml [crates/deriva-attention/Cargo.toml]
[package]
name = "deriva-attention"
description = "Attention, transformer blocks and a character language model for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

# Everything is built from the tensor operations and layers of Parts III and IV.
[dependencies]
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }

# Tests compare gradients with the finite differences from Part I.
[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

## Step 2 — A first crate root {#step-lib-first}

The crate root grows with the lesson. This first version declares only the vocabulary module, so you can build and test the crate after Step 3. Save it as `crates/deriva-attention/src/lib.rs`; the complete version for this lesson comes in Step 5 and replaces it.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `//!` with a fenced example | A documentation test: `cargo test` compiles and runs it, so the crate's front page cannot go stale. | [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `pub mod` and `pub use` | Declare the module and re-export its types at the crate root. | [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `Ok::<(), E>(())` | Gives the documentation test's hidden `main` a `Result` type so `?` works in it. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

::: code-group

```rust [crates/deriva-attention/src/lib.rs (milestone 1)]
//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::Vocabulary;
//! let vocab = Vocabulary::from_text("abba");
//! assert_eq!(vocab.encode("abba")?, [0, 1, 1, 0]);
//! assert_eq!(vocab.decode(&[1, 0]), "ba");
//! # Ok::<(), deriva_attention::UnknownCharacter>(())
//! ```

pub mod vocab;

pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 3 — src/vocab.rs {#step-vocab}

The vocabulary is the sorted list of distinct characters of a text; a character's id is its position in that list ([Theory 1 §2](/course/part-10/theory/01-sequences-and-tokens#tokens)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `str::chars`, `sort_unstable`, `dedup` | Walk the text by character (not byte), sort, and keep one copy of each. | [Rust used by the vocabulary](/course/part-10/theory/01-sequences-and-tokens#rust-vocabulary) |
| `binary_search(...).ok()` | Find an id in $O(\log V)$ steps in the sorted list; `Err` (not found) becomes `None`. | [Rust used by the vocabulary](/course/part-10/theory/01-sequences-and-tokens#rust-vocabulary) |
| `collect::<Result<Vec<_>, _>>()` | `encode` stops at the first unknown character and returns it, otherwise all ids. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Option::ok_or` | Turns a missing id into the `UnknownCharacter` error with its position. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `impl Display` and `impl Error` | A readable message, and a type `?` can convert into `Box<dyn Error>` in examples. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `#[derive(Debug, Clone, Copy, PartialEq, Eq)]` | Errors can be compared in tests; a `char` and a `usize` are `Eq`, unlike `f64`. | [`derive`, and why `f64` is not `Eq`](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq) |

**Alternatives not chosen.**

- *A `HashMap<char, usize>`.* Constant-time lookups, but a second structure for id-to-character, and a random iteration order that would make ids differ between runs unless sorted anyway.
- *Bytes instead of characters.* `text.bytes()` would split any non-ASCII character into several tokens. The course text is ASCII, but the vocabulary should not silently depend on that.
- *Mapping unknown characters to a special token.* Language models often reserve an "unknown" id. Here every text the model sees is the training text, so an unknown character is a mistake, and an error names it.
- *`decode` returning a `Result`.* Generated ids always come from the model's own vocabulary; printing `?` for an impossible id keeps example code short. The unit test pins that behaviour.

::: code-group

```rust [crates/deriva-attention/src/vocab.rs]
//! Characters as numbered tokens.

use std::fmt;

/// A character that is not in the vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnknownCharacter {
    /// The character.
    pub character: char,
    /// Its position in the text, counted in characters from 0.
    pub position: usize,
}

impl fmt::Display for UnknownCharacter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "character {:?} at position {} is not in the vocabulary",
            self.character, self.position
        )
    }
}

impl std::error::Error for UnknownCharacter {}

/// The distinct characters of a text, in sorted order. A character's token
/// id is its position in that order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    characters: Vec<char>,
}

impl Vocabulary {
    /// Every distinct character of `text`, sorted by code point.
    pub fn from_text(text: &str) -> Self {
        let mut characters: Vec<char> = text.chars().collect();
        characters.sort_unstable();
        characters.dedup();
        Self { characters }
    }

    /// The number of distinct tokens.
    pub fn len(&self) -> usize {
        self.characters.len()
    }

    /// Whether there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.characters.is_empty()
    }

    /// The token id of one character, if it is in the vocabulary.
    pub fn id(&self, character: char) -> Option<usize> {
        self.characters.binary_search(&character).ok()
    }

    /// The token ids of every character of `text`.
    ///
    /// # Errors
    ///
    /// [`UnknownCharacter`] for the first character not in the vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownCharacter> {
        text.chars()
            .enumerate()
            .map(|(position, character)| {
                self.id(character).ok_or(UnknownCharacter {
                    character,
                    position,
                })
            })
            .collect()
    }

    /// The characters of some token ids. An id outside the vocabulary
    /// becomes `'?'`.
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| self.characters.get(id).copied().unwrap_or('?'))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_follow_sorted_order_and_round_trip() {
        let vocab = Vocabulary::from_text("hello");
        assert_eq!(vocab.len(), 4); // e, h, l, o
        assert_eq!(vocab.encode("hello").unwrap(), [1, 0, 2, 2, 3]);
        assert_eq!(vocab.decode(&[1, 0, 2, 2, 3]), "hello");
        assert_eq!(vocab.decode(&[9]), "?");
        assert!(!vocab.is_empty() && Vocabulary::from_text("").is_empty());
    }

    #[test]
    fn unknown_characters_are_reported_with_their_position() {
        let error = Vocabulary::from_text("ab").encode("abc").unwrap_err();
        let expected = UnknownCharacter {
            character: 'c',
            position: 2,
        };
        assert_eq!(error, expected);
        assert_eq!(
            error.to_string(),
            "character 'c' at position 2 is not in the vocabulary"
        );
    }
}
```

:::

### Milestone 1: test the vocabulary {#milestone-vocab}

With `Cargo.toml`, the first `lib.rs` and `vocab.rs` saved, run the two unit tests. The timings may differ:

```bash
cargo test -p deriva-attention --lib
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-attention --lib]

running 2 tests
test vocab::tests::ids_follow_sorted_order_and_round_trip ... ok
test vocab::tests::unknown_characters_are_reported_with_their_position ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

## Step 4 — src/embedding.rs {#step-embedding}

Three functions turn ids into vectors. `select_rows` is the one-hot product of [Theory 2 §2](/course/part-10/theory/02-embeddings#one-hot-product); `Embedding` owns a table and calls it; `sinusoidal_positions` computes the codes of [Theory 5 §3](/course/part-10/theory/05-positional-information#sinusoidal).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `deriva_nn::loss::one_hot` | Builds the `[T, V]` chooser and reports an out-of-range id as `LabelOutOfRange`. | [Cross-entropy selects the correct class](/course/part-4/theory/05-loss-functions#cross-entropy) |
| `Var::constant(...).matmul(matrix)` | The chooser has no gradient; the product's backward rule gives the table the gradient $X^{\mathsf T}G$. | [The gradient of a lookup](/course/part-10/theory/02-embeddings#gradient) |
| `let &[count, _] = shape.as_slice() else { ... }` | Takes the row count from a rank-2 shape, and returns an error for any other rank in one pattern. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `Init::Normal(std).sample` with `Random` | A seeded random table; the same seed gives the same model. | [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) |
| `f64::powf`, `sin`, `cos`, `Vec::with_capacity` | The frequencies and codes, built in one allocation. | [Rust used here](/course/part-10/theory/05-positional-information#rust-positions) |

**Alternatives not chosen.**

- *A gather operation in `deriva-tensor`.* Faster, but a new differentiable operation in an earlier crate; [Theory 2 §4](/course/part-10/theory/02-embeddings#cost) counts what the product costs instead.
- *Returning the codes as a `Var`.* They are constants; returning a `Tensor` makes the caller decide, and the model wraps them in `Var::constant`.
- *A position-code struct.* There is nothing to store between calls; a function is enough.

::: code-group

```rust [crates/deriva-attention/src/embedding.rs]
//! Token ids become vectors; positions become fixed patterns.

use deriva_nn::loss::one_hot;
use deriva_nn::{Init, NnError, Random};
use deriva_tensor::{Tensor, Var};

/// Rows of `matrix`, in the order given: row `k` of the result is row
/// `rows[k]` of `matrix`. Computed as a one-hot matrix times `matrix`, so the
/// gradient of each chosen row is the sum of the gradients of its copies.
///
/// # Errors
///
/// If `matrix` is not a matrix, `rows` is empty, or a row does not exist.
pub fn select_rows(matrix: &Var, rows: &[usize]) -> Result<Var, NnError> {
    let shape = matrix.shape();
    let &[count, _] = shape.as_slice() else {
        return Err(NnError::Shape {
            op: "select_rows matrix",
            expected: vec![0, 0],
            actual: shape,
        });
    };
    if rows.is_empty() {
        return Err(NnError::Zero { what: "rows" });
    }
    let chooser = Var::constant(one_hot(rows, count)?);
    Ok(chooser.matmul(matrix)?)
}

/// A table with one learned vector per token.
pub struct Embedding {
    table: Var,
}

impl Embedding {
    /// A `[vocab, dim]` table of normal random numbers with standard deviation
    /// `std`.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(vocab: usize, dim: usize, std: f64, random: &mut Random) -> Result<Self, NnError> {
        Ok(Self::from_tensor(
            Init::Normal(std).sample(vocab, dim, random)?,
        ))
    }

    /// An embedding with the given `[vocab, dim]` table.
    pub fn from_tensor(table: Tensor) -> Self {
        Self {
            table: Var::new(table),
        }
    }

    /// A handle to the table.
    pub fn table(&self) -> &Var {
        &self.table
    }

    /// One row per token: shape `[tokens.len(), dim]`.
    ///
    /// # Errors
    ///
    /// [`NnError::LabelOutOfRange`] for a token outside the vocabulary,
    /// [`NnError::Zero`] for no tokens.
    pub fn forward(&self, tokens: &[usize]) -> Result<Var, NnError> {
        select_rows(&self.table, tokens)
    }
}

/// The fixed position codes of "Attention Is All You Need": row `p`, column
/// `2i` is `sin(p / 10000^(2i / dim))` and column `2i + 1` is the cosine of
/// the same angle.
///
/// # Errors
///
/// [`NnError::Zero`] if `len` or `dim` is 0.
pub fn sinusoidal_positions(len: usize, dim: usize) -> Result<Tensor, NnError> {
    for (what, count) in [("positions", len), ("dimensions", dim)] {
        if count == 0 {
            return Err(NnError::Zero { what });
        }
    }
    let mut values = Vec::with_capacity(len * dim);
    for position in 0..len {
        for column in 0..dim {
            let pair = (column / 2) as f64;
            let frequency = 10_000_f64.powf(-2.0 * pair / dim as f64);
            let angle = position as f64 * frequency;
            values.push(if column % 2 == 0 {
                angle.sin()
            } else {
                angle.cos()
            });
        }
    }
    Ok(Tensor::from_vec(values, &[len, dim])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_is_sine_zero_cosine_one() {
        let codes = sinusoidal_positions(3, 4).unwrap();
        assert_eq!(codes.shape(), [3, 4]);
        assert_eq!(codes.to_vec()[..4], [0.0, 1.0, 0.0, 1.0]);
        // Column 0 has frequency 1: row 2 is sin(2).
        assert_eq!(codes.get(&[2, 0]).unwrap(), 2.0_f64.sin());
        // Column 3 has frequency 10000^(-1/2) = 0.01: row 1 is cos(0.01).
        assert!((codes.get(&[1, 3]).unwrap() - 0.01_f64.cos()).abs() < 1e-15);
    }

    #[test]
    fn empty_sizes_are_rejected() {
        assert_eq!(
            sinusoidal_positions(0, 4),
            Err(NnError::Zero { what: "positions" })
        );
        assert_eq!(
            sinusoidal_positions(4, 0),
            Err(NnError::Zero { what: "dimensions" })
        );
    }
}
```

:::

## Step 5 — The crate root for this lesson {#step-lib}

Declare `embedding` beside `vocab` and re-export its items. The documentation test now embeds a two-token text through a known table. This version replaces the milestone file; later lessons replace it again.

::: code-group

```rust [crates/deriva-attention/src/lib.rs]
//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::{Embedding, Vocabulary};
//! use deriva_tensor::Tensor;
//! let vocab = Vocabulary::from_text("abba");
//! let ids = vocab.encode("abba")?;
//! assert_eq!(ids, [0, 1, 1, 0]);
//! // Row 0 is the vector of 'a', row 1 that of 'b'.
//! let table = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let vectors = Embedding::from_tensor(table).forward(&ids)?;
//! assert_eq!(vectors.value().to_vec(), [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod embedding;
pub mod vocab;

pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 6 — tests/support/mod.rs {#step-support}

The tests compare every gradient with a central difference, exactly as Part IV's tests do. This is the same helper file as `crates/deriva-nn/tests/support/mod.rs`; integration tests cannot import another crate's test helpers, so each crate keeps its own copy.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `central_difference` from `deriva-core` | The finite-difference reference of Part I. | [Gradient checking](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |
| `set_value` on each element | Perturb one parameter entry, rerun the loss, restore it. | [Handles, snapshots and updates](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `weighted_sum` | Reduces an output to one number with a different weight per element, so errors in different places cannot cancel. | [Gradient checking](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |

**Alternatives not chosen.** A shared test-helper crate would remove the duplicate, but would add a crate that exists only for tests, used by two crates.

::: code-group

```rust [crates/deriva-attention/tests/support/mod.rs]
//! Compares gradients with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

/// Runs `loss` and checks every element of every variable's gradient.
pub fn check_gradients(name: &str, variables: &[Var], loss: impl Fn() -> Result<Var, NnError>) {
    for v in variables {
        v.zero_grad();
    }
    loss().unwrap().backward().unwrap();
    for (which, variable) in variables.iter().enumerate() {
        let grad = variable.grad().expect("every variable affects the loss");
        assert_eq!(grad.shape(), variable.shape(), "{name}: variable {which}");
        let original = variable.value();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let loss_at = |x: f64| {
                let mut values = original.to_vec();
                values[position] = x;
                let changed = Tensor::from_vec(values, original.shape()).unwrap();
                variable.set_value(changed).unwrap();
                loss().unwrap().value().item().unwrap()
            };
            let at = original.to_vec()[position];
            let estimate = central_difference(loss_at, at, H).unwrap();
            variable.set_value(original.clone()).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: variable {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// Reduces any output to one number, weighting each element differently so
/// that errors in position cannot cancel.
pub fn weighted_sum(output: &Var) -> Result<Var, NnError> {
    let weights = Tensor::arange(output.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&output.shape())?;
    Ok(output.try_mul(&Var::constant(weights))?.sum())
}

/// Values of both signs, away from 0.
pub fn mixed(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| {
        let size = 0.4 + (i * 7 % 11) as f64 * 0.17;
        if i % 2 == 0 { size } else { -size }
    });
    Tensor::from_vec(values.collect(), shape).unwrap()
}
```

:::

## Step 7 — tests/embedding.rs {#step-tests}

What the tests pin down:

- **Order.** Rows come out in the order asked, repeats included.
- **Accumulation.** With tokens `[2, 0, 2]` and the sum as loss, row 2 of the table's gradient is `[2, 2]`, row 0 is `[1, 1]` and row 1 is `[0, 0]`, the counting rule of [Theory 2 §3](/course/part-10/theory/02-embeddings#gradient).
- **Gradients.** `select_rows` matches finite differences on a $[4,3]$ matrix with a repeated row.
- **Errors.** An id equal to the vocabulary size, no ids, and a rank-1 "table" are errors, not panics.
- **NaN.** A NaN in a chosen row reaches the output and its gradient.
- **Codes.** Every code has squared length $d/2$, and $\mathrm{PE}(p)\cdot\mathrm{PE}(p+k)$ does not depend on $p$, for $k=1$ and $3$ ([Theory 5 §4](/course/part-10/theory/05-positional-information#offsets)).

`std::slice::from_ref(&matrix)` makes a one-element slice that borrows `matrix` without cloning it, which is what `check_gradients` takes ([References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes)).

::: code-group

```rust [crates/deriva-attention/tests/embedding.rs]
//! Row selection, embeddings and position codes.

mod support;

use deriva_attention::{Embedding, select_rows, sinusoidal_positions};
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn table() -> Tensor {
    Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap()
}

#[test]
fn rows_come_out_in_the_order_asked() {
    let rows = select_rows(&Var::constant(table()), &[2, 0, 2]).unwrap();
    assert_eq!(rows.shape(), [3, 2]);
    assert_eq!(rows.value().to_vec(), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
}

#[test]
fn a_repeated_token_collects_the_gradient_of_every_copy() {
    let embedding = Embedding::from_tensor(table());
    embedding
        .forward(&[2, 0, 2])
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    // Row 2 was used twice, row 0 once, row 1 never.
    let grad = embedding.table().grad().unwrap().to_vec();
    assert_eq!(grad, [1.0, 1.0, 0.0, 0.0, 2.0, 2.0]);
}

#[test]
fn selection_gradients_match_finite_differences() {
    let matrix = Var::new(mixed(&[4, 3]));
    check_gradients("select_rows", std::slice::from_ref(&matrix), || {
        weighted_sum(&select_rows(&matrix, &[3, 1, 3, 0])?)
    });
}

#[test]
fn bad_tokens_and_shapes_are_reported() {
    let embedding = Embedding::from_tensor(table());
    let out_of_range = embedding.forward(&[0, 3]).err();
    let expected = NnError::LabelOutOfRange {
        label: 3,
        classes: 3,
    };
    assert_eq!(out_of_range, Some(expected));
    assert_eq!(
        embedding.forward(&[]).err(),
        Some(NnError::Zero { what: "rows" })
    );
    let vector = select_rows(&Var::constant(Tensor::vector(&[1.0])), &[0]).err();
    assert!(matches!(vector, Some(NnError::Shape { .. })));
}

#[test]
fn nan_in_a_chosen_row_stays_visible() {
    let values = vec![f64::NAN, 1.0, 2.0, 3.0];
    let matrix = Var::new(Tensor::from_vec(values, &[2, 2]).unwrap());
    let rows = select_rows(&matrix, &[0, 1]).unwrap();
    assert!(rows.value().to_vec()[0].is_nan());
    rows.try_mul(&rows).unwrap().sum().backward().unwrap();
    assert!(matrix.grad().unwrap().to_vec()[0].is_nan());
}

#[test]
fn position_codes_have_constant_length_and_offset_dot_products() {
    let dim = 8;
    let codes = sinusoidal_positions(20, dim).unwrap();
    let row = |p: usize| codes.select(0, p).unwrap().to_vec();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for p in 0..20 {
        // sin^2 + cos^2 = 1 for each of the dim / 2 pairs.
        assert!((dot(&row(p), &row(p)) - (dim / 2) as f64).abs() < 1e-12);
    }
    // The dot product of two codes depends only on how far apart they are.
    for offset in [1, 3] {
        let first = dot(&row(0), &row(offset));
        for p in 1..(20 - offset) {
            assert!((dot(&row(p), &row(p + offset)) - first).abs() < 1e-12);
        }
    }
}
```

:::

```bash
cargo test -p deriva-attention
```

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 4 passed; 0 failed; 0 ignored` |
| `tests/embedding.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Step 8 — Run and inspect {#step-run}

The example encodes `to be or not to be`, embeds it through a table whose row $k$ is $[k, 10k]$ so every vector shows its id, backpropagates the sum, and prints the first four position codes of width 4. Predict the gradient column before running: it should count how often each character occurs ([Theory 2 §3](/course/part-10/theory/02-embeddings#gradient)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Box<dyn std::error::Error>` as `main`'s error | One `?` handles both `UnknownCharacter` and `NnError`. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `ok_or(NnError::MissingGradient { .. })` | An absent gradient after `backward` would mean a broken graph; report it instead of panicking. | [Handles, snapshots and updates](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `Tensor::select(0, p)` | Row `p` of the code matrix, for printing. | [Views](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) |

::: code-group

```rust [crates/deriva-attention/examples/attn_embeddings.rs]
//! Characters become token ids, ids become vectors, positions become codes.
use deriva_attention::{Embedding, Vocabulary, sinusoidal_positions};
use deriva_nn::NnError;
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = "to be or not to be";
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    println!(
        "vocabulary: {:?} ({} tokens)",
        vocab.decode(&(0..vocab.len()).collect::<Vec<_>>()),
        vocab.len()
    );
    println!("ids: {ids:?}");
    println!("decoded: {:?}", vocab.decode(&ids));

    // A table with 2 numbers per token: row k is [k, 10k], easy to recognize.
    let rows: Vec<f64> = (0..vocab.len())
        .flat_map(|k| [k as f64, 10.0 * k as f64])
        .collect();
    let embedding = Embedding::from_tensor(Tensor::from_vec(rows, &[vocab.len(), 2])?);
    let first = embedding.forward(&ids[..5])?; // "to be"
    println!("vectors for \"to be\": {:?}", first.value().to_vec());
    let vectors = embedding.forward(&ids)?;
    println!("whole text: shape {:?}", vectors.shape());
    vectors.sum().backward()?;
    let grad = embedding
        .table()
        .grad()
        .ok_or(NnError::MissingGradient { parameter: 0 })?;
    let counts: Vec<f64> = grad.to_vec().chunks(2).map(|row| row[0]).collect();
    println!("table gradient, first column (uses of each token): {counts:?}");

    let codes = sinusoidal_positions(4, 4)?;
    for p in 0..4 {
        let row: Vec<String> = codes
            .select(0, p)?
            .iter()
            .map(|v| format!("{v:7.4}"))
            .collect();
        println!("position {p}: [{}]", row.join(", "));
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet --example attn_embeddings
```

::: code-group

```text [Output of: cargo run --quiet --example attn_embeddings]
vocabulary: " benort" (7 tokens)
ids: [6, 4, 0, 1, 2, 0, 4, 5, 0, 3, 4, 6, 0, 6, 4, 0, 1, 2]
decoded: "to be or not to be"
vectors for "to be": [6.0, 60.0, 4.0, 40.0, 0.0, 0.0, 1.0, 10.0, 2.0, 20.0]
whole text: shape [18, 2]
table gradient, first column (uses of each token): [5.0, 2.0, 2.0, 1.0, 4.0, 1.0, 3.0]
position 0: [ 0.0000,  1.0000,  0.0000,  1.0000]
position 1: [ 0.8415,  0.5403,  0.0100,  1.0000]
position 2: [ 0.9093, -0.4161,  0.0200,  0.9998]
position 3: [ 0.1411, -0.9900,  0.0300,  0.9996]
```

:::

**Read the output.** The vocabulary is the seven distinct characters in sorted order, with the space first because its code point (32) is the smallest. Each embedded vector is $[k,10k]$ for its id $k$, so `t` (id 6) gives `[6.0, 60.0]`. The gradient column counts uses: five spaces, two `b`, two `e`, one `n`, four `o`, one `r`, three `t`, eighteen in total, one per position. The codes match the table in [Theory 5 §3](/course/part-10/theory/05-positional-information#sinusoidal): the first pair turns fast, the second barely moves.

## Experiments

1. **Unknown character.** Encode `"to be!"` with the same vocabulary and print the error. Predict the position it reports.
2. **Mean instead of sum.** Replace `vectors.sum()` by `vectors.mean()?`. Predict the new gradient column (each count divided by the number of entries, $18\times2=36$).
3. **Offset dot products.** Print $\mathrm{PE}(p)\cdot\mathrm{PE}(p+1)$ for $p=0,1,2$ with width 4. Predict the value from [Theory 5 §4](/course/part-10/theory/05-positional-information#offsets): $\cos 1+\cos 0.01\approx1.5403$.

Record each prediction, the change, the command and the observed output in your journal.

## Common mistakes and debugging

**Forgetting a re-export.** With `pub use embedding::{...};` missing from `lib.rs`, `cargo check -p deriva-attention --example attn_embeddings` reports:

> `` error[E0432]: unresolved imports `deriva_attention::Embedding`, `deriva_attention::sinusoidal_positions` ``

The module is declared, so the items exist, but only at `deriva_attention::embedding::Embedding`. Restore the `pub use` line.

**Comparing floating-point codes with `assert_eq!`.** `sin` and `cos` come from the platform's maths library, so an exact comparison with a value typed into a test can fail on another machine. The tests compare `codes.get(&[2, 0])` with `2.0_f64.sin()` (the same function, so the same bits) and everything else within $10^{-12}$ or $10^{-15}$.

## Completion criteria

- [ ] `cargo test -p deriva-attention` passes: 4 unit tests, 6 integration tests, 1 documentation test.
- [ ] My `attn_embeddings` output matches the one above.
- [ ] I can explain why the table's gradient counts token uses.
- [ ] I can explain why `select_rows` needs no new differentiable operation.

## Next

Continue to [Scaled Dot-Product Attention](/course/part-10/implementation/02-scaled-dot-product-attention).

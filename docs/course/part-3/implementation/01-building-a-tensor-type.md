---
track: implementation
lesson: Part III · Implementation lesson 1
status: available
prerequisites:
  - text: Scalars, Vectors, Matrices and Tensors
    link: /course/part-3/theory/01-scalars-vectors-matrices-and-tensors
  - text: Tensor Shapes and Dimensions
    link: /course/part-3/theory/02-tensor-shapes-and-dimensions
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
  - text: Contiguous vs Non-contiguous Memory
    link: /course/part-3/theory/04-contiguous-vs-non-contiguous-memory
companions:
  - text: Tensor Shapes and Dimensions
    link: /course/part-3/theory/02-tensor-shapes-and-dimensions
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
---

# Building a Tensor Type

<LessonMeta />

You create the `deriva-tensor` crate and its central type: numbers in a flat block, described by a shape, strides and an offset.

## Learning objective

Build a tensor that can be created, described and printed, and that refuses impossible shapes.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Rank, axis, shape, element count | [Theory 1](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors), [Theory 2](/course/part-3/theory/02-tensor-shapes-and-dimensions) |
| `usize`, `Vec`, slices, `checked_mul` | [Theory 2 §5–6](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize) |
| Row-major strides and the position formula | [Theory 3](/course/part-3/theory/03-memory-layout-and-strides#strides) |
| `Arc<[f64]>` and the storage decision | [Theory 4 §6–7](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#ownership) |
| The workspace | [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives) |

**Tools:** the workspace from Part I. Commands were run with Rust 1.99.1 on macOS (Apple Silicon). Run them from the workspace root.

## What you will build

```text
crates/deriva-tensor/
├── Cargo.toml              ← step 1
├── src/
│   ├── error.rs            ← step 2
│   ├── shape.rs            ← step 3
│   ├── tensor.rs           ← step 4
│   └── lib.rs              ← step 5
└── examples/
    └── tensor_basics.rs    ← step 6
```

```rust
// Overview only.
Tensor::from_vec(data, &[2, 3])?   Tensor::scalar(x)    Tensor::vector(&[..])
Tensor::zeros(&[..])?              Tensor::ones(&[..])? Tensor::full(&[..], x)?
Tensor::arange(n)
t.shape()  t.strides()  t.offset()  t.rank()  t.len()  t.is_empty()
```

## Step 1 — The crate

**Why.** Tensors are a separate subject from scalar autograd, so they get a separate crate. The root manifest's `members = ["crates/*", …]` finds it automatically.

| Primitive | Why here |
| --- | --- |
| `version.workspace = true` | Inherits shared settings ([Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)) |
| `[dependencies]` (empty) | The standard library is enough |
| `[dev-dependencies]` | Compiled only for tests and examples; lesson 6 compares gradients with Part I's finite differences |

*Alternatives not chosen:* `ndarray` would replace what we want to learn ([Theory 3](/course/part-3/theory/03-memory-layout-and-strides#why-not-ndarray)). `proptest` generates random test cases and shrinks failures; lesson 3's twenty-line generator is enough for our small shapes and adds nothing to compile.

::: code-group

```toml [crates/deriva-tensor/Cargo.toml]
[package]
name = "deriva-tensor"
description = "N-dimensional f64 tensors with shapes, strides and automatic differentiation."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

# The library itself uses only the standard library.
[dependencies]

# Tests compare tensor gradients with the finite differences from Part I.
[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

## Step 2 — The errors

**Why.** Every operation in this part reports failure through one type. All its variants appear now so that you write this file once:

| Variant | First used in lesson |
| --- | --- |
| `SizeOverflow`, `DataLength` | 1 |
| `RankMismatch`, `AxisOutOfRange`, `IndexOutOfBounds`, `InvalidPermutation`, `ReshapeMismatch` | 2 |
| `ShapeMismatch`, `EmptyReduction` | 3 |
| `NonScalarBackward`, `NotALeaf` | 6 |

| Primitive | Why here |
| --- | --- |
| `enum` with fields | Each failure carries what caused it ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)) |
| `#[derive(… Eq)]`, no `Copy` | No `f64` inside, but `Vec`s are ([Theory 2 §7](/course/part-3/theory/02-tensor-shapes-and-dimensions#shape-errors)) |
| `&'static str` | Operation names are string literals, which live for the whole program · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternatives not chosen:* one error type per module (callers would juggle several); `thiserror` (the hand-written version is short and has no dependency).

::: code-group

```rust [crates/deriva-tensor/src/error.rs]
//! The errors every tensor operation can report.

use std::fmt;

/// Why a tensor operation could not be carried out.
///
/// Shapes are stored as `Vec<usize>` so a message can show both operands.
/// Because no variant holds an `f64`, the type can be `Eq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// The number of elements in a shape does not fit in `usize`, or that many
    /// `f64` values would not fit in one allocation.
    SizeOverflow {
        /// The shape whose product overflowed.
        shape: Vec<usize>,
    },
    /// The data does not hold exactly one value per element of the shape.
    DataLength {
        /// Elements the shape requires.
        expected: usize,
        /// Elements supplied.
        actual: usize,
    },
    /// An index or permutation has the wrong number of entries.
    RankMismatch {
        /// Entries required.
        expected: usize,
        /// Entries supplied.
        actual: usize,
    },
    /// An axis number is not smaller than the tensor's rank.
    AxisOutOfRange {
        /// The rejected axis.
        axis: usize,
        /// The tensor's rank.
        rank: usize,
    },
    /// A position along one axis lies outside it.
    IndexOutOfBounds {
        /// The axis being indexed.
        axis: usize,
        /// The rejected position.
        index: usize,
        /// The length of that axis.
        size: usize,
    },
    /// A permutation does not name every axis exactly once.
    InvalidPermutation {
        /// The rejected list of axes.
        axes: Vec<usize>,
    },
    /// A reshape would change the number of elements.
    ReshapeMismatch {
        /// The current shape.
        from: Vec<usize>,
        /// The requested shape.
        to: Vec<usize>,
    },
    /// Two operands have shapes the operation cannot combine.
    ShapeMismatch {
        /// The operation's name.
        op: &'static str,
        /// The left operand's shape.
        left: Vec<usize>,
        /// The right operand's shape.
        right: Vec<usize>,
    },
    /// A mean or maximum was requested over zero elements.
    EmptyReduction {
        /// The reduction's name.
        op: &'static str,
    },
    /// `backward` was called on a value that does not have exactly one element.
    NonScalarBackward {
        /// The shape of that value.
        shape: Vec<usize>,
    },
    /// The value of a computed (non-leaf) variable was about to be replaced.
    NotALeaf,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow { shape } => {
                write!(f, "shape {shape:?} has too many elements to store")
            }
            Self::DataLength { expected, actual } => {
                write!(f, "shape needs {expected} elements, got {actual}")
            }
            Self::RankMismatch { expected, actual } => {
                write!(f, "expected {expected} axes, got {actual}")
            }
            Self::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} does not exist in a tensor of rank {rank}")
            }
            Self::IndexOutOfBounds { axis, index, size } => {
                write!(
                    f,
                    "index {index} is out of bounds for axis {axis} of size {size}"
                )
            }
            Self::InvalidPermutation { axes } => {
                write!(f, "{axes:?} does not list every axis exactly once")
            }
            Self::ReshapeMismatch { from, to } => {
                write!(
                    f,
                    "cannot reshape {from:?} into {to:?}: element counts differ"
                )
            }
            Self::ShapeMismatch { op, left, right } => {
                write!(f, "{op}: shapes {left:?} and {right:?} are incompatible")
            }
            Self::EmptyReduction { op } => write!(f, "{op} of zero elements is undefined"),
            Self::NonScalarBackward { shape } => {
                write!(f, "backward needs a one-element value, got shape {shape:?}")
            }
            Self::NotALeaf => write!(f, "only leaf variables can be given a new value"),
        }
    }
}

impl std::error::Error for TensorError {}
```

:::

## Step 3 — Shape arithmetic

**Why.** Two formulas, the element count and the row-major strides, are used everywhere. Keeping them free of `Tensor` makes them easy to test.

| Primitive | Why here |
| --- | --- |
| `try_fold` + `checked_mul` | A product that detects overflow ([Theory 2 §5](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize)) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Option::filter` | Keeps `Some(count)` only if the closure returns `true` for it, otherwise gives `None`: here, when the count is too large to allocate · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `isize::MAX as usize / size_of::<f64>()` | `isize` is the signed pointer-sized integer, and `isize::MAX` bytes is the largest allocation Rust allows. `size_of::<f64>()` is 8, the bytes per value; `as usize` converts the positive maximum without loss. A `const`, so it is computed at compile time |
| `ok_or_else` | Turns `None` into an `Err`, building the error only when needed · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `(0..n).rev()` | Strides grow from the last axis ([Theory 3 §4](/course/part-3/theory/03-memory-layout-and-strides#deriving-strides)) |

The zero check comes first: `[usize::MAX, 2, 0]` has no elements, although multiplying from the left would overflow. Once the count is known to fit, no stride can overflow, because every stride divides the count.

A count that fits in `usize` can still be too large to store. Rust limits every allocation to `isize::MAX` bytes, and a vector that asks for more panics with "capacity overflow". At 8 bytes per `f64` that allows at most `isize::MAX / 8` elements, about $2^{60}$ on a 64-bit target. `element_count` reports a larger count as `SizeOverflow` too, so `Tensor::zeros(&[1 << 61, 1])` is an error and not a panic.

*Alternative not chosen:* a `Shape` struct wrapping the `Vec`. It would be useful if shapes had more behaviour; two functions do not justify it.

::: code-group

```rust [crates/deriva-tensor/src/shape.rs]
//! Arithmetic on shapes: element counts and row-major strides.

use crate::TensorError;

/// Number of elements in a tensor of this shape (the product of its sizes).
///
/// The empty shape `[]` has one element: the empty product is 1.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`] if the product does not fit in `usize`, or
/// if that many `f64` values would need more than `isize::MAX` bytes.
pub fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1_usize, |count, &size| count.checked_mul(size))
        .filter(|&count| count <= MAX_ELEMENTS)
        .ok_or_else(|| TensorError::SizeOverflow {
            shape: shape.to_vec(),
        })
}

/// The most `f64` values one allocation can hold: Rust limits every
/// allocation to `isize::MAX` bytes.
const MAX_ELEMENTS: usize = isize::MAX as usize / size_of::<f64>();

/// Row-major strides: how many elements apart neighbours on each axis are.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`], as for [`element_count`].
pub fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, TensorError> {
    let mut strides = vec![0; shape.len()];
    if element_count(shape)? == 0 {
        return Ok(strides); // no element exists, so no step is ever taken
    }
    let mut step = 1;
    for axis in (0..shape.len()).rev() {
        strides[axis] = step;
        step *= shape[axis];
    }
    Ok(strides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_count_is_the_product_of_sizes() {
        assert_eq!(element_count(&[2, 3, 4]), Ok(24));
        assert_eq!(element_count(&[5]), Ok(5));
    }

    #[test]
    fn the_empty_shape_has_one_element() {
        assert_eq!(element_count(&[]), Ok(1));
    }

    #[test]
    fn a_zero_sized_axis_means_no_elements() {
        assert_eq!(element_count(&[3, 0, 4]), Ok(0));
        assert_eq!(element_count(&[usize::MAX, 2, 0]), Ok(0));
    }

    #[test]
    fn an_overflowing_product_is_an_error() {
        let shape = vec![usize::MAX, 2];
        assert_eq!(
            element_count(&shape),
            Err(TensorError::SizeOverflow { shape })
        );
        // A count that fits in usize can still be too large to allocate.
        assert_eq!(element_count(&[MAX_ELEMENTS]), Ok(MAX_ELEMENTS));
        let shape = vec![MAX_ELEMENTS + 1];
        assert_eq!(
            element_count(&shape),
            Err(TensorError::SizeOverflow { shape })
        );
    }

    #[test]
    fn strides_grow_from_the_last_axis() {
        assert_eq!(row_major_strides(&[2, 3]), Ok(vec![3, 1]));
        assert_eq!(row_major_strides(&[2, 3, 4]), Ok(vec![12, 4, 1]));
        assert_eq!(row_major_strides(&[]), Ok(vec![]));
        assert_eq!(row_major_strides(&[2, 0]), Ok(vec![0, 0]));
    }
}
```

:::

## Step 4 — The tensor

**Why.** This is the representation everything else builds on.

| Primitive | Why here |
| --- | --- |
| `Arc<[f64]>` | Shared, immutable storage; makes clones and views cheap ([Theory 4 §6](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc)) |
| `pub(crate)` fields | Other modules of this crate may use them; users may not, so they cannot create inconsistent tensors |
| `data.into()` | Converts `Vec<f64>` to `Arc<[f64]>` |
| `#[derive(Clone)]` | Copies the description and increments the counter |
| `fmt::Display` | Printing; forwarding to `f64`'s `Display` passes `{:.3}` through · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |

**Design notes.**

- `fmt_axis` is recursive: it follows strides one axis at a time. It therefore already works for the views of lesson 2. Recursion depth equals the rank, so it is safe.
- Constructors that take a shape return `Result`, because a shape can be impossible. `scalar`, `vector` and `arange` cannot fail that way.
- `SizeOverflow` reports a count that does not fit in `usize` or exceeds Rust’s allocation limit (Step 3). A count below that limit can still exceed the memory available. The constructors use ordinary `Vec` allocation, which then invokes Rust’s allocation-error handler.
- `len` is the number of elements, following `Vec`. Clippy asks every type with `len` to have `is_empty`.

*Alternatives not chosen:* an owned `Vec<f64>`, `Rc<[f64]>`, and borrowed views are compared in [Theory 4 §7](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#decision). Generic elements (`Tensor<T>`) wait until a second number type is needed.

::: code-group

```rust [crates/deriva-tensor/src/tensor.rs]
//! The [`Tensor`] type: shared storage seen through a shape and strides.

use std::fmt;
use std::sync::Arc;

use crate::TensorError;
use crate::shape::{element_count, row_major_strides};

/// An immutable n-dimensional array of `f64`.
///
/// Four fields describe it:
///
/// - `storage`: the numbers, in one flat block that several tensors may share;
/// - `shape`: the length of each axis;
/// - `strides`: how far to move in storage for one step along each axis;
/// - `offset`: where element `[0, 0, …]` is in storage.
///
/// Element `[i0, i1, …]` is at `offset + i0*strides[0] + i1*strides[1] + …`.
/// Cloning copies only the description, never the numbers.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) storage: Arc<[f64]>,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
}

impl Tensor {
    /// Builds a tensor from values in row-major order (last axis fastest).
    ///
    /// # Errors
    ///
    /// [`TensorError::DataLength`] if `data` has the wrong length, or
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    ///
    /// # Examples
    ///
    /// ```
    /// use deriva_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// assert_eq!(t.shape(), &[2, 3]);
    /// assert_eq!(t.strides(), &[3, 1]);
    /// # Ok::<(), deriva_tensor::TensorError>(())
    /// ```
    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Result<Self, TensorError> {
        let expected = element_count(shape)?;
        if data.len() != expected {
            return Err(TensorError::DataLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            storage: data.into(),
            shape: shape.to_vec(),
            strides: row_major_strides(shape)?,
            offset: 0,
        })
    }

    /// A tensor of rank 0 holding one number.
    pub fn scalar(value: f64) -> Self {
        Self {
            storage: vec![value].into(),
            shape: Vec::new(),
            strides: Vec::new(),
            offset: 0,
        }
    }

    /// A rank-1 tensor holding these values.
    pub fn vector(values: &[f64]) -> Self {
        Self {
            storage: values.into(),
            shape: vec![values.len()],
            strides: vec![usize::from(!values.is_empty())],
            offset: 0,
        }
    }

    /// The vector `[0, 1, …, n - 1]`.
    pub fn arange(n: usize) -> Self {
        let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
        Self::vector(&values)
    }

    /// A tensor with every element equal to `value`.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn full(shape: &[usize], value: f64) -> Result<Self, TensorError> {
        Self::from_vec(vec![value; element_count(shape)?], shape)
    }

    /// A tensor of zeros.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn zeros(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 0.0)
    }

    /// A tensor of ones.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn ones(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 1.0)
    }

    /// The length of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The distance in storage, in elements, of one step along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Where element `[0, 0, …]` is in storage.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of axes.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        // Checked when the tensor was built, so this product cannot overflow.
        if self.shape.contains(&0) {
            0
        } else {
            self.shape.iter().product()
        }
    }

    /// Whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes everything below `axis`, starting at storage position `at`.
    fn fmt_axis(&self, f: &mut fmt::Formatter<'_>, axis: usize, at: usize) -> fmt::Result {
        if axis == self.rank() {
            // Passes `{:.3}` through to each number.
            return fmt::Display::fmt(&self.storage[at], f);
        }
        write!(f, "[")?;
        for i in 0..self.shape[axis] {
            if i > 0 && axis + 1 == self.rank() {
                write!(f, ", ")?;
            } else if i > 0 {
                write!(f, ",\n{}", " ".repeat(axis + 1))?;
            }
            self.fmt_axis(f, axis + 1, at + i * self.strides[axis])?;
        }
        write!(f, "]")
    }
}

/// Nested brackets, one row per line. `{:.3}` sets the digits per element.
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_axis(f, 0, self.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_vec_describes_row_major_data() {
        let t = Tensor::from_vec(vec![0.0; 24], &[2, 3, 4]).unwrap();
        assert_eq!(t.shape(), &[2, 3, 4]);
        assert_eq!(t.strides(), &[12, 4, 1]);
        assert_eq!((t.rank(), t.len(), t.offset()), (3, 24, 0));
    }

    #[test]
    fn from_vec_rejects_the_wrong_number_of_values() {
        assert_eq!(
            Tensor::from_vec(vec![1.0; 5], &[2, 3]).unwrap_err(),
            TensorError::DataLength {
                expected: 6,
                actual: 5
            }
        );
    }

    #[test]
    fn a_scalar_has_rank_zero_and_one_element() {
        let t = Tensor::scalar(7.5);
        assert_eq!((t.rank(), t.len()), (0, 1));
        assert_eq!(t.to_string(), "7.5");
    }

    #[test]
    fn zero_sized_tensors_are_allowed() {
        let t = Tensor::zeros(&[2, 0]).unwrap();
        assert!(t.is_empty());
        assert_eq!(t.to_string(), "[[],\n []]");
        assert!(Tensor::vector(&[]).is_empty());
    }

    #[test]
    fn an_impossible_shape_is_an_error_and_does_not_allocate() {
        assert!(matches!(
            Tensor::zeros(&[usize::MAX, 2]),
            Err(TensorError::SizeOverflow { .. })
        ));
        // About 2^61 elements fit in usize, but not 8 bytes each in memory.
        assert!(matches!(
            Tensor::zeros(&[usize::MAX / 8, 1]),
            Err(TensorError::SizeOverflow { .. })
        ));
    }

    #[test]
    fn cloning_shares_storage() {
        let a = Tensor::arange(4);
        let b = a.clone();
        assert!(Arc::ptr_eq(&a.storage, &b.storage));
    }

    #[test]
    fn display_shows_rows_and_respects_precision() {
        let t = Tensor::from_vec(vec![1.0, 2.5, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(t.to_string(), "[[1, 2.5],\n [3, 4]]");
        assert_eq!(format!("{t:.2}"), "[[1.00, 2.50],\n [3.00, 4.00]]");
    }
}
```

:::

## Step 5 — The crate root

**Why.** It declares the modules and re-exports the two types users need. Later lessons replace it as modules are added.

| Primitive | Why here |
| --- | --- |
| `pub mod`, `pub use` | Modules stay reachable; the main types get short paths ([Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)) |

*Alternative not chosen:* one large `lib.rs`. A module per subject keeps each lesson's file readable.

::: code-group

```rust [crates/deriva-tensor/src/lib.rs]
//! # deriva-tensor
//!
//! N-dimensional `f64` tensors, built from first principles.
//!
//! ```
//! use deriva_tensor::Tensor;
//!
//! let t = Tensor::arange(3);
//! assert_eq!(t.to_string(), "[0, 1, 2]");
//! ```

pub mod error;
pub mod shape;
pub mod tensor;

pub use error::TensorError;
pub use tensor::Tensor;
```

:::

### Run the unit tests

```bash
cargo test -p deriva-tensor
```

You should see 12 unit tests and 2 doc tests pass.

## Step 6 — The example

**Why.** It prints the description of tensors of rank 0 to 3, and two rejections.

| Primitive | Why here |
| --- | --- |
| `f64::from` | Converts an `i32` to `f64` without loss |
| `match` on `Result` | Shows the error message instead of stopping |

*Alternative not chosen:* the course-wide `examples/` package; keeping examples in the crate means no shared manifest has to change.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_basics.rs]
//! Builds tensors of several ranks and prints how each is described.
//!
//! Theory: Part III theory lessons 1 to 3.
//! Run with: `cargo run --example tensor_basics`
//! Experiment: change a shape and predict the strides before running.

use deriva_tensor::{Tensor, TensorError};

fn describe(name: &str, t: &Tensor) {
    println!(
        "{name}: rank {}, shape {:?}, strides {:?}, {} element(s)",
        t.rank(),
        t.shape(),
        t.strides(),
        t.len()
    );
    println!("{t}\n");
}

fn main() -> Result<(), TensorError> {
    describe("scalar", &Tensor::scalar(5.0));
    describe("vector", &Tensor::vector(&[1.0, 2.0, 3.0]));

    let values: Vec<f64> = (1..=6).map(f64::from).collect();
    describe("matrix", &Tensor::from_vec(values.clone(), &[2, 3])?);
    describe("same data", &Tensor::from_vec(values, &[3, 2])?);
    describe("rank 3", &Tensor::full(&[2, 2, 2], 0.5)?);

    match Tensor::from_vec(vec![1.0, 2.0, 3.0], &[2, 2]) {
        Ok(t) => println!("unexpectedly built {t}"),
        Err(error) => println!("rejected: {error}"),
    }
    match Tensor::zeros(&[usize::MAX, 2]) {
        Ok(_) => println!("unexpectedly allocated"),
        Err(error) => println!("rejected: {error}"),
    }
    Ok(())
}
```

:::

```bash
cargo run --example tensor_basics
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_basics]
scalar: rank 0, shape [], strides [], 1 element(s)
5

vector: rank 1, shape [3], strides [1], 3 element(s)
[1, 2, 3]

matrix: rank 2, shape [2, 3], strides [3, 1], 6 element(s)
[[1, 2, 3],
 [4, 5, 6]]

same data: rank 2, shape [3, 2], strides [2, 1], 6 element(s)
[[1, 2],
 [3, 4],
 [5, 6]]

rank 3: rank 3, shape [2, 2, 2], strides [4, 2, 1], 8 element(s)
[[[0.5, 0.5],
  [0.5, 0.5]],
 [[0.5, 0.5],
  [0.5, 0.5]]]

rejected: shape needs 4 elements, got 3
rejected: shape [18446744073709551615, 2] has too many elements to store
```

:::

**How to read it.** The scalar has empty shape and strides, and still one element. The two matrices hold the same six numbers; only the shape and strides differ. In the rank-3 tensor, strides `[4, 2, 1]` follow $s_k = d_{k+1} s_{k+1}$.

## Experiments

1. Predict the strides of `[2, 1, 5]`, then print them.
2. Print a tensor of shape `[2, 0, 3]`. Explain the output.
3. Remove the zero check in `element_count`. Which test fails, and why?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `error[E0583]: file not found for module` | `lib.rs` names a file you have not created | Finish steps 2–4 |
| ``error[E0616]: field `storage` of struct `Tensor` is private`` | Code outside the crate reads a `pub(crate)` field | Use the accessors |
| ``error[E0608]: cannot index into a value of type `Tensor` `` | `t[0]` is not defined | Use `t.get(&[…])` (lesson 2) |
| `shape needs 4 elements, got 3` | Data and shape disagree | Check the product of the sizes |

## Completion criteria

- [ ] `scripts/check.sh` ends with `All Rust checks passed.`
- [ ] You can explain each of the four fields.
- [ ] You can explain why `zeros` returns a `Result` and `scalar` does not.

## Next

Continue to [Tensor Indexing](/course/part-3/implementation/02-tensor-indexing).

---
track: implementation
lesson: Part III · Implementation lesson 2
status: available
prerequisites:
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
  - text: Contiguous vs Non-contiguous Memory
    link: /course/part-3/theory/04-contiguous-vs-non-contiguous-memory
  - text: Building a Tensor Type
    link: /course/part-3/implementation/01-building-a-tensor-type
companions:
  - text: Contiguous vs Non-contiguous Memory
    link: /course/part-3/theory/04-contiguous-vs-non-contiguous-memory
---

# Tensor Indexing

<LessonMeta />

You add reading, iterating and views. Everything rests on one formula: `offset + Σ index × stride`.

## Learning objective

Read any element, visit all elements in row-major order whatever the layout, and create transposes, selections, ranges and reshapes without copying when possible.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The position formula and the odometer | [Theory 3 §3](/course/part-3/theory/03-memory-layout-and-strides#strides), [§5](/course/part-3/theory/03-memory-layout-and-strides#odometer) |
| Views and contiguity | [Theory 4 §1–2](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) |
| Why reshape may copy | [Theory 4 §4](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#reshape-copy) |
| Iterators and associated types | [Theory 6 §5](/course/part-3/theory/06-element-wise-operations#iterators) |

**Tools:** the crate from lesson 1.

## What you will build

```text
crates/deriva-tensor/
├── src/indexing.rs            ← step 1
├── src/lib.rs                 ← step 2 (replaced)
├── tests/indexing.rs          ← step 3
└── examples/tensor_views.rs   ← step 4
```

```rust
// Overview only.
t.get(&[i, j])?   t.item()   t.iter()   t.to_vec()
t.is_contiguous()   t.as_slice()   t.to_contiguous()   t.shares_storage_with(&u)
t.reshape(&[..])?   t.permute(&[..])?   t.transpose(a, b)?
t.narrow(axis, start, len)?   t.select(axis, index)?
```

## Step 1 — Indexing and views

**Why.** Operations must not care about layout. `iter` gives every operation the elements in the same order; `as_slice` gives a fast path when they are consecutive.

| Primitive | Why here |
| --- | --- |
| A second `impl Tensor` block | Methods may be spread over the modules of a crate |
| `impl Iterator for Iter<'_>` | Gives us `map`, `zip`, `collect` and more ([Theory 6 §5](/course/part-3/theory/06-element-wise-operations#iterators)) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `ExactSizeIterator` | Promises that the size hint is exact |
| `Arc::clone` | A view shares the storage ([Theory 4 §6](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc)) |
| `bool::then` | `Some(value)` if true, otherwise `None` |
| `..base` | Struct update: take the remaining fields from `base` |
| `saturating_add` | `start + len` cannot wrap past the bounds check · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `expect` | Documents an invariant: the values were produced one per element |

**Design notes.**

- `position` trusts its index and is `pub(crate)`; `get` checks and is public. Even an incorrect position cannot read foreign memory, because slices check bounds.
- `to_contiguous` returns a cheap clone when nothing needs copying.
- `narrow` leaves the offset alone when the range is empty, so an empty view never points past the storage by its start.
- `PartialEq` is written by hand: two tensors are equal if shapes and elements are, whatever their strides. The derived version would compare storage and strides. As with `f64`, a tensor containing NaN is not equal to itself.

*Alternatives not chosen:*

- **Implementing `Index` for `t[[i, j]]`.** The trait’s `index` method would return `&f64` for `Output = f64`. With that signature, a bad index would have no error to return. This lesson uses `get` to report a rank or bounds error through `Result`. [Rust’s `Index` trait](https://doc.rust-lang.org/std/ops/trait.Index.html)
- **Negative strides**, used by NumPy to reverse an axis. They require signed arithmetic for little benefit here.
- **Computing the position afresh from a flat counter** with `/` and `%`. Simpler state, but divisions are slow. An incremental iterator that updates the position would be faster still; ours recomputes the sum and is easier to verify.

::: code-group

```rust [crates/deriva-tensor/src/indexing.rs]
//! Reading elements, walking them in order, and making views.
//!
//! A *view* is a tensor that shares another tensor's storage and differs only
//! in shape, strides or offset. Making one never copies a number.

use std::sync::Arc;

use crate::shape::{element_count, row_major_strides};
use crate::{Tensor, TensorError};

/// Advances `index` to the next position in row-major order, like an odometer.
///
/// Returns `false` after the last position, when it has wrapped back to zeros.
pub(crate) fn next_index(index: &mut [usize], shape: &[usize]) -> bool {
    for axis in (0..shape.len()).rev() {
        index[axis] += 1;
        if index[axis] < shape[axis] {
            return true;
        }
        index[axis] = 0; // carry into the axis to the left
    }
    false
}

/// Iterator over a tensor's elements in row-major order. See [`Tensor::iter`].
#[derive(Debug, Clone)]
pub struct Iter<'a> {
    tensor: &'a Tensor,
    index: Vec<usize>,
    remaining: usize,
}

impl Iterator for Iter<'_> {
    type Item = f64;

    fn next(&mut self) -> Option<f64> {
        if self.remaining == 0 {
            return None;
        }
        let value = self.tensor.storage[self.tensor.position(&self.index)];
        self.remaining -= 1;
        next_index(&mut self.index, &self.tensor.shape);
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl Tensor {
    /// Storage position of an index that is already known to be valid.
    pub(crate) fn position(&self, index: &[usize]) -> usize {
        let steps = index.iter().zip(&self.strides);
        self.offset + steps.map(|(&i, &stride)| i * stride).sum::<usize>()
    }

    /// Checks that `axis` exists.
    pub(crate) fn check_axis(&self, axis: usize) -> Result<(), TensorError> {
        if axis < self.rank() {
            return Ok(());
        }
        Err(TensorError::AxisOutOfRange {
            axis,
            rank: self.rank(),
        })
    }

    /// The element at `index`, which needs one entry per axis.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] or [`TensorError::IndexOutOfBounds`].
    pub fn get(&self, index: &[usize]) -> Result<f64, TensorError> {
        if index.len() != self.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.rank(),
                actual: index.len(),
            });
        }
        for (axis, (&i, &size)) in index.iter().zip(&self.shape).enumerate() {
            if i >= size {
                return Err(TensorError::IndexOutOfBounds {
                    axis,
                    index: i,
                    size,
                });
            }
        }
        Ok(self.storage[self.position(index)])
    }

    /// The only element of a one-element tensor, or `None`.
    pub fn item(&self) -> Option<f64> {
        (self.len() == 1).then(|| self.storage[self.offset])
    }

    /// The elements in row-major order, whatever the strides.
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            tensor: self,
            index: vec![0; self.rank()],
            remaining: self.len(),
        }
    }

    /// Copies the elements into a `Vec` in row-major order.
    pub fn to_vec(&self) -> Vec<f64> {
        match self.as_slice() {
            Some(values) => values.to_vec(),
            None => self.iter().collect(),
        }
    }

    /// Whether the elements lie next to each other in row-major order.
    ///
    /// Axes of length 1 are ignored: no step is ever taken along them.
    pub fn is_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        let mut expected = 1;
        for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if size == 1 {
                continue;
            }
            if stride != expected {
                return false;
            }
            expected *= size;
        }
        true
    }

    /// The elements as one slice, if they are contiguous. Copies nothing.
    pub fn as_slice(&self) -> Option<&[f64]> {
        if self.is_empty() {
            return Some(&[]);
        }
        self.is_contiguous()
            .then(|| &self.storage[self.offset..self.offset + self.len()])
    }

    /// A contiguous tensor with the same elements: `self` if it already is
    /// one, otherwise a copy.
    pub fn to_contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone();
        }
        Self::with_same_shape(self, self.iter().collect())
    }

    /// A new contiguous tensor of `like`'s shape. `values` must fit it.
    pub(crate) fn with_same_shape(like: &Tensor, values: Vec<f64>) -> Tensor {
        Tensor::from_vec(values, &like.shape).expect("one value per element of a valid shape")
    }

    /// Whether both tensors read from the same block of memory.
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// The same elements, in the same order, under another shape.
    ///
    /// A view if the tensor is contiguous, otherwise a copy.
    ///
    /// # Errors
    ///
    /// [`TensorError::ReshapeMismatch`] if the element counts differ, or
    /// [`TensorError::SizeOverflow`].
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        if element_count(shape)? != self.len() {
            return Err(TensorError::ReshapeMismatch {
                from: self.shape.clone(),
                to: shape.to_vec(),
            });
        }
        let base = self.to_contiguous();
        Ok(Tensor {
            shape: shape.to_vec(),
            strides: row_major_strides(shape)?,
            ..base
        })
    }

    /// A view whose axis `k` is this tensor's axis `axes[k]`.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] or [`TensorError::InvalidPermutation`].
    pub fn permute(&self, axes: &[usize]) -> Result<Tensor, TensorError> {
        if axes.len() != self.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.rank(),
                actual: axes.len(),
            });
        }
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(k, &axis)| k != axis) {
            return Err(TensorError::InvalidPermutation {
                axes: axes.to_vec(),
            });
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: axes.iter().map(|&a| self.shape[a]).collect(),
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
            offset: self.offset,
        })
    }

    /// A view with two axes exchanged.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`] if either axis does not exist.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Tensor, TensorError> {
        self.check_axis(a)?;
        self.check_axis(b)?;
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(a, b);
        self.permute(&axes)
    }

    /// A view of `len` consecutive positions along `axis`, from `start`.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], or [`TensorError::IndexOutOfBounds`]
    /// naming the end of the range if it passes the end of the axis.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        let size = self.shape[axis];
        let end = start.saturating_add(len);
        if end > size {
            return Err(TensorError::IndexOutOfBounds {
                axis,
                index: end,
                size,
            });
        }
        let mut view = self.clone();
        view.shape[axis] = len;
        if len > 0 {
            view.offset += start * self.strides[axis];
        }
        Ok(view)
    }

    /// A view of one position along `axis`, which is removed from the shape.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`] or [`TensorError::IndexOutOfBounds`].
    pub fn select(&self, axis: usize, index: usize) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        let size = self.shape[axis];
        if index >= size {
            return Err(TensorError::IndexOutOfBounds { axis, index, size });
        }
        let mut view = self.clone();
        view.offset += index * self.strides[axis];
        view.shape.remove(axis);
        view.strides.remove(axis);
        Ok(view)
    }
}

/// Equal shapes and equal elements. Strides and storage do not matter.
impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.iter().eq(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> Tensor {
        Tensor::arange(6).reshape(&[2, 3]).unwrap()
    }

    #[test]
    fn the_odometer_visits_every_index_once() {
        let shape = [2, 3];
        let mut index = [0, 0];
        let mut seen = vec![index];
        while next_index(&mut index, &shape) {
            seen.push(index);
        }
        assert_eq!(seen, [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]);
        assert_eq!(index, [0, 0]);
    }

    #[test]
    fn transpose_swaps_strides_and_shares_storage() {
        let a = matrix();
        let t = a.transpose(0, 1).unwrap();
        assert_eq!((t.shape(), t.strides()), (&[3, 2][..], &[1, 3][..]));
        assert!(t.shares_storage_with(&a));
        assert!(!t.is_contiguous());
        assert_eq!(t.as_slice(), None);
    }

    #[test]
    fn reshape_copies_only_when_it_must() {
        let a = matrix();
        assert!(a.reshape(&[3, 2]).unwrap().shares_storage_with(&a));
        let t = a.transpose(0, 1).unwrap();
        let flat = t.reshape(&[6]).unwrap();
        assert!(!flat.shares_storage_with(&a));
        assert_eq!(flat.to_vec(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn reshape_keeps_the_offset_of_a_contiguous_view() {
        let row = matrix().select(0, 1).unwrap();
        let column = row.reshape(&[3, 1]).unwrap();
        assert!(column.shares_storage_with(&row));
        assert_eq!(column.to_vec(), [3.0, 4.0, 5.0]);
    }

    #[test]
    fn size_one_axes_do_not_break_contiguity() {
        let column = matrix().narrow(1, 0, 1).unwrap();
        assert!(!column.is_contiguous());
        let single = column.narrow(0, 0, 1).unwrap();
        assert!(single.is_contiguous());
    }

    #[test]
    fn an_empty_narrow_at_the_end_is_allowed() {
        let empty = matrix().narrow(0, 2, 0).unwrap();
        assert_eq!(empty.shape(), &[0, 3]);
        // An empty view keeps its offset, so it never points past the storage.
        assert_eq!(empty.offset(), 0);
        assert_eq!(empty.as_slice(), Some(&[][..]));
        assert!(empty.to_vec().is_empty());
    }
}
```

:::

## Step 2 — The crate root

**Why.** Declares the new module and re-exports `Iter`, since `iter` returns it.

| Primitive | Why here |
| --- | --- |
| `pub use indexing::Iter` | Users can name the iterator's type |

*Alternative not chosen:* returning `impl Iterator`, which hides the type but then it cannot be stored in a struct field by name.

::: code-group

```rust [crates/deriva-tensor/src/lib.rs]
//! # deriva-tensor
//!
//! N-dimensional `f64` tensors, built from first principles.
//!
//! ```
//! use deriva_tensor::Tensor;
//!
//! let t = Tensor::arange(6).reshape(&[2, 3])?;
//! assert_eq!(t.get(&[1, 0])?, 3.0);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod error;
pub mod indexing;
pub mod shape;
pub mod tensor;

pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;
```

:::

## Step 3 — Integration tests

**Why.** They use only the public API, and check *relations*: transposing twice restores the tensor, permuting moves the index with its axis, and equality ignores layout.

| Primitive | Why here |
| --- | --- |
| `assert_eq!` on `Result` | Possible because `TensorError` is `PartialEq` |
| `unwrap` | A failure in a test should stop it |

*Alternative not chosen:* comparing with stored outputs. A relation checks many positions and explains itself.

::: code-group

```rust [crates/deriva-tensor/tests/indexing.rs]
//! Integration tests for reading elements and making views.

use deriva_tensor::{Tensor, TensorError};

fn cube() -> Tensor {
    Tensor::arange(24).reshape(&[2, 3, 4]).unwrap()
}

#[test]
fn every_element_is_where_the_stride_formula_says() {
    let t = cube();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                let expected = (12 * i + 4 * j + k) as f64;
                assert_eq!(t.get(&[i, j, k]), Ok(expected));
            }
        }
    }
}

#[test]
fn bad_indices_are_reported() {
    let t = cube();
    assert_eq!(
        t.get(&[0, 1]),
        Err(TensorError::RankMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        t.get(&[0, 3, 0]),
        Err(TensorError::IndexOutOfBounds {
            axis: 1,
            index: 3,
            size: 3
        })
    );
    assert!(t.transpose(0, 3).is_err());
    assert!(t.permute(&[0, 0, 1]).is_err());
    assert!(t.narrow(2, 3, 2).is_err());
    assert!(t.narrow(2, usize::MAX, 2).is_err());
    assert!(t.select(0, 2).is_err());
    assert!(t.reshape(&[5, 5]).is_err());
}

#[test]
fn permute_moves_indices_with_their_axes() {
    let t = cube();
    let p = t.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), &[4, 2, 3]);
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(p.get(&[k, i, j]), t.get(&[i, j, k]));
            }
        }
    }
}

#[test]
fn transposing_twice_changes_nothing() {
    for (a, b) in [(0, 1), (0, 2), (1, 2), (1, 1)] {
        let t = cube();
        let back = t.transpose(a, b).unwrap().transpose(a, b).unwrap();
        assert_eq!(back, t);
        assert!(back.is_contiguous());
    }
}

#[test]
fn views_compose() {
    // Rows 1..3 of the second 3x4 matrix, then column 2.
    let view = cube().select(0, 1).unwrap().narrow(0, 1, 2).unwrap();
    assert_eq!(view.select(1, 2).unwrap().to_vec(), [18.0, 22.0]);
}

#[test]
fn equality_ignores_layout() {
    let view = cube().transpose(0, 2).unwrap();
    let copy = view.to_contiguous();
    assert!(!copy.shares_storage_with(&view));
    assert_eq!(view, copy);
    assert_ne!(view, cube());
}

#[test]
fn the_iterator_knows_its_length() {
    let view = cube().narrow(1, 0, 2).unwrap();
    assert_eq!(view.iter().len(), 16);
    assert_eq!(view.iter().count(), 16);
    assert_eq!(Tensor::scalar(3.0).iter().collect::<Vec<_>>(), [3.0]);
}
```

:::

```bash
cargo test -p deriva-tensor
```

You should see 18 unit tests, 7 integration tests and 2 doc tests pass.

## Step 4 — The example

**Why.** It prints each view's shape, strides and offset and whether it shares storage.

| Primitive | Why here |
| --- | --- |
| `shares_storage_with` | Makes "no copy" visible instead of asserted |

*Alternative not chosen:* printing addresses, which differ between runs.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_views.rs]
//! Shows that views share storage and when a copy becomes necessary.
//!
//! Theory: Part III theory lessons 3 and 4.
//! Run with: `cargo run --example tensor_views`
//! Experiment: add a `permute` and predict its strides and contiguity.

use deriva_tensor::{Tensor, TensorError};

fn report(name: &str, t: &Tensor, original: &Tensor) {
    println!(
        "{name}: shape {:?}, strides {:?}, offset {}, contiguous {}, shared {}",
        t.shape(),
        t.strides(),
        t.offset(),
        t.is_contiguous(),
        t.shares_storage_with(original)
    );
    println!("{t}\n");
}

fn main() -> Result<(), TensorError> {
    let a = Tensor::arange(12).reshape(&[3, 4])?;
    report("a", &a, &a);
    report("transpose", &a.transpose(0, 1)?, &a);
    report("row 1", &a.select(0, 1)?, &a);
    report("column 1", &a.select(1, 1)?, &a);
    report("middle block", &a.narrow(0, 1, 2)?.narrow(1, 1, 2)?, &a);
    report("reshape a", &a.reshape(&[2, 6])?, &a);
    report(
        "reshape transpose",
        &a.transpose(0, 1)?.reshape(&[2, 6])?,
        &a,
    );

    println!("a[2, 3] = {}", a.get(&[2, 3])?);
    if let Err(error) = a.get(&[3, 0]) {
        println!("a[3, 0]: {error}");
    }
    Ok(())
}
```

:::

```bash
cargo run --example tensor_views
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_views]
a: shape [3, 4], strides [4, 1], offset 0, contiguous true, shared true
[[0, 1, 2, 3],
 [4, 5, 6, 7],
 [8, 9, 10, 11]]

transpose: shape [4, 3], strides [1, 4], offset 0, contiguous false, shared true
[[0, 4, 8],
 [1, 5, 9],
 [2, 6, 10],
 [3, 7, 11]]

row 1: shape [4], strides [1], offset 4, contiguous true, shared true
[4, 5, 6, 7]

column 1: shape [3], strides [4], offset 1, contiguous false, shared true
[1, 5, 9]

middle block: shape [2, 2], strides [4, 1], offset 5, contiguous false, shared true
[[5, 6],
 [9, 10]]

reshape a: shape [2, 6], strides [6, 1], offset 0, contiguous true, shared true
[[0, 1, 2, 3, 4, 5],
 [6, 7, 8, 9, 10, 11]]

reshape transpose: shape [2, 6], strides [6, 1], offset 0, contiguous true, shared false
[[0, 4, 8, 1, 5, 9],
 [2, 6, 10, 3, 7, 11]]

a[2, 3] = 11
a[3, 0]: index 3 is out of bounds for axis 0 of size 3
```

:::

**How to read it.** The transpose has swapped strides and the same storage. Row 1 starts at offset 4 and is contiguous; column 1 has stride 4 and is not. The last reshape shows `shared false`: no strides could describe that order, so it copied. Try the same steps in the [Tensor Explorer](/visual-lab/tensor-explorer).

## Experiments

1. Permute a `[2, 3, 4]` tensor with `[1, 2, 0]`. Predict strides and contiguity first.
2. Make `reshape` skip the copy (`let base = self.clone();`). Which tests fail?
3. Take one row of a large tensor and drop the original. How much memory stays alive, and how would you release it?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0624]: method `position` is private`` | It is `pub(crate)` | Use `get` |
| `expected 3 axes, got 2` | The index has too few entries | One entry per axis; use `select` to fix some |
| `as_slice` returns `None` | The tensor is a non-contiguous view | `to_contiguous()` first, or use `iter` |
| Elements in an unexpected order after `reshape` | A reshape is not a transpose | Use `transpose` or `permute` |

## Completion criteria

- [ ] `scripts/check.sh` passes.
- [ ] You can predict shape, strides and offset of every view in the example.
- [ ] You can explain why equality is not derived.

## Next

Continue to [Tensor Operations](/course/part-3/implementation/03-tensor-operations).

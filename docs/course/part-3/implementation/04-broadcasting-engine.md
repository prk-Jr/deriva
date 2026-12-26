---
track: implementation
lesson: Part III · Implementation lesson 4
status: available
prerequisites:
  - text: Broadcasting
    link: /course/part-3/theory/05-broadcasting
  - text: Tensor Operations
    link: /course/part-3/implementation/03-tensor-operations
companions:
  - text: Broadcasting
    link: /course/part-3/theory/05-broadcasting
---

# Broadcasting Engine

<LessonMeta />

You teach every binary operation to combine different shapes. The views of lesson 2 do nearly all the work.

## Learning objective

Implement the broadcasting rule, stride-0 views, and their mirror image `sum_to_shape`, which lesson 6 needs for gradients.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The rule | [Theory 5 §2](/course/part-3/theory/05-broadcasting#rule) |
| Stride 0 | [Theory 5 §3](/course/part-3/theory/05-broadcasting#stride-zero) |
| Stretching forward, summing backward | [Theory 5 §5](/course/part-3/theory/05-broadcasting#gradient) |

**Tools:** the crate from lesson 3.

## What you will build

```text
crates/deriva-tensor/
├── src/broadcast.rs                 ← step 1
├── src/elementwise.rs               ← step 2 (replaced)
├── src/lib.rs                       ← step 3 (replaced)
├── tests/broadcasting.rs            ← step 4
└── examples/tensor_broadcasting.rs  ← step 5
```

```rust
// Overview only.
broadcast_shapes("op", &[2, 1], &[1, 3])?   // [2, 3]
t.broadcast_to(&[4, 3])?                    // a view, no copy
g.sum_to_shape(&[3])?                       // adds the copies back together
```

## Step 1 — The rule, the view and its mirror

**Why.** The rule is a function of two shapes. Stretching is a view. Summing back uses reductions.

| Primitive | Why here |
| --- | --- |
| A closure `size_at` | Captures `rank`; treats missing axes as 1 |
| `match` on a tuple with guard `if a == b` | The three rules, one per line |
| `collect` into `Result<Vec<_>, _>` | Collects successes and stops at the first error |
| `Arc::clone` | The stretched tensor shares storage |

**Design notes.**

- `broadcast_to` calls `element_count` first, so an impossible size is an error. That includes a count too large to store, although a view stores nothing: a tensor of any shape can be copied with `to_contiguous`, so every shape must stay within the allocation limit. A huge view within that limit costs nothing until something reads all of it.
- `broadcast_to` may only stretch. If combining the two shapes would change the target, it refuses.
- `sum_to_shape` removes leading axes first, then sums stretched ones with `keep_dim`.

*Alternatives not chosen:* copying into a full-size tensor (simple but uses memory in proportion to the result); computing both indices by hand in a special loop (faster, and duplicates the rule in every operation).

::: code-group

```rust [crates/deriva-tensor/src/broadcast.rs]
//! Broadcasting: combining tensors of different but compatible shapes.

use std::sync::Arc;

use crate::shape::element_count;
use crate::{Tensor, TensorError};

/// The shape that results from combining two shapes.
///
/// Shapes are aligned at the last axis. Two sizes agree if they are equal or
/// one of them is 1; a missing axis counts as 1. `op` names the operation in
/// the error message.
///
/// # Errors
///
/// [`TensorError::ShapeMismatch`] if some pair of sizes disagrees.
pub fn broadcast_shapes(
    op: &'static str,
    left: &[usize],
    right: &[usize],
) -> Result<Vec<usize>, TensorError> {
    let rank = left.len().max(right.len());
    // Size of `shape` on an axis of the result; 1 where it has no such axis.
    let size_at = |shape: &[usize], axis: usize| {
        let missing = rank - shape.len();
        if axis < missing {
            1
        } else {
            shape[axis - missing]
        }
    };
    (0..rank)
        .map(|axis| match (size_at(left, axis), size_at(right, axis)) {
            (a, b) if a == b => Ok(a),
            (1, b) => Ok(b),
            (a, 1) => Ok(a),
            _ => Err(TensorError::ShapeMismatch {
                op,
                left: left.to_vec(),
                right: right.to_vec(),
            }),
        })
        .collect()
}

impl Tensor {
    /// A view that repeats this tensor to fill `shape`, without copying.
    ///
    /// Repeated axes get stride 0: moving along them stays in place.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if this shape does not stretch to
    /// `shape`, or [`TensorError::SizeOverflow`].
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        element_count(shape)?;
        if broadcast_shapes("broadcast_to", &self.shape, shape)? != shape {
            return Err(TensorError::ShapeMismatch {
                op: "broadcast_to",
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let missing = shape.len() - self.rank();
        let mut strides = vec![0; shape.len()];
        for axis in 0..self.rank() {
            if self.shape[axis] == shape[missing + axis] {
                strides[missing + axis] = self.strides[axis];
            }
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: shape.to_vec(),
            strides,
            offset: self.offset,
        })
    }

    /// Undoes [`Tensor::broadcast_to`] by adding up the repeated positions.
    ///
    /// Reverse-mode differentiation uses this to give a broadcast operand a
    /// gradient of its own shape.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`], with this tensor's shape as `left` and
    /// `shape` as `right`, if `shape` does not stretch to this tensor's shape.
    pub fn sum_to_shape(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        // Operands in the same order as the error below, so both errors agree.
        if broadcast_shapes("sum_to_shape", &self.shape, shape)? != self.shape {
            return Err(TensorError::ShapeMismatch {
                op: "sum_to_shape",
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let mut result = self.clone();
        while result.rank() > shape.len() {
            result = result.sum_axis(0, false)?; // an axis the target lacks
        }
        for (axis, &size) in shape.iter().enumerate() {
            if size != result.shape[axis] {
                result = result.sum_axis(axis, true)?; // an axis stretched from 1
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_shapes_stretch() {
        let combine = |a, b| broadcast_shapes("test", a, b).unwrap();
        assert_eq!(combine(&[2, 3], &[2, 3]), [2, 3]);
        assert_eq!(combine(&[2, 3], &[3]), [2, 3]);
        assert_eq!(combine(&[2, 1], &[1, 3]), [2, 3]);
        assert_eq!(combine(&[], &[4, 5]), [4, 5]);
        assert_eq!(combine(&[3, 1], &[3]), [3, 3]);
        assert_eq!(combine(&[0, 3], &[1, 3]), [0, 3]);
    }

    #[test]
    fn incompatible_shapes_are_rejected() {
        assert!(broadcast_shapes("test", &[2, 3], &[2]).is_err());
        assert!(broadcast_shapes("test", &[2, 3], &[4, 3]).is_err());
        assert!(broadcast_shapes("test", &[0], &[2]).is_err());
    }

    #[test]
    fn broadcast_to_is_a_view_with_zero_strides() {
        let row = Tensor::vector(&[1.0, 2.0, 3.0]);
        let wide = row.broadcast_to(&[4, 3]).unwrap();
        assert_eq!(wide.strides(), &[0, 1]);
        assert!(wide.shares_storage_with(&row));
        assert!(!wide.is_contiguous());
        assert_eq!(wide.sum(), 24.0);
    }

    #[test]
    fn broadcast_to_never_shrinks() {
        let t = Tensor::zeros(&[2, 3]).unwrap();
        assert!(t.broadcast_to(&[3]).is_err());
        assert!(t.broadcast_to(&[1, 3]).is_err());
        assert!(t.broadcast_to(&[usize::MAX, 2, 3]).is_err());
    }

    #[test]
    fn sum_to_shape_adds_the_copies() {
        let t = Tensor::arange(6).reshape(&[2, 3]).unwrap();
        let to = |shape: &[usize]| t.sum_to_shape(shape).unwrap();
        assert_eq!(to(&[3]), Tensor::vector(&[3.0, 5.0, 7.0]));
        assert_eq!(to(&[2, 1]).to_vec(), [3.0, 12.0]);
        assert_eq!(to(&[]).item(), Some(15.0));
        assert_eq!(to(&[2, 3]), t);
        // Both kinds of failure name this tensor's shape first, the target second.
        for target in [vec![2], vec![5, 2, 3]] {
            let mismatch = TensorError::ShapeMismatch {
                op: "sum_to_shape",
                left: vec![2, 3],
                right: target.clone(),
            };
            assert_eq!(t.sum_to_shape(&target), Err(mismatch));
        }
    }
}
```

:::

## Step 2 — Broadcasting in every binary operation

**Why.** Only `zip_with` changes: if the shapes differ, stretch both operands and continue as before. `try_add`, `+` and the rest broadcast without modification. This is the complete new version.

| Primitive | Why here |
| --- | --- |
| Early `return` | Equal shapes skip broadcasting and keep the fast path |

*Alternative not chosen:* separate `broadcast_add` methods, which would make accidental broadcasting impossible ([Theory 5 §4](/course/part-3/theory/05-broadcasting#accidental)) but differ from the convention of every mainstream library.

::: code-group

```rust [crates/deriva-tensor/src/elementwise.rs]
//! The two loops behind every element-wise operation.

use crate::broadcast::broadcast_shapes;
use crate::{Tensor, TensorError};

impl Tensor {
    /// A new tensor with `f` applied to every element.
    pub fn map<F>(&self, f: F) -> Tensor
    where
        F: Fn(f64) -> f64,
    {
        let values = match self.as_slice() {
            Some(slice) => slice.iter().map(|&x| f(x)).collect(),
            None => self.iter().map(f).collect(),
        };
        Tensor::with_same_shape(self, values)
    }

    /// A new tensor with `f` applied to each pair of matching elements, after
    /// broadcasting both tensors to a common shape.
    ///
    /// `op` names the operation in the error message.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be broadcast
    /// together, or [`TensorError::SizeOverflow`].
    pub fn zip_with<F>(&self, other: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if self.shape == other.shape {
            return Ok(zip_same_shape(self, other, f));
        }
        let shape = broadcast_shapes(op, &self.shape, &other.shape)?;
        let (left, right) = (self.broadcast_to(&shape)?, other.broadcast_to(&shape)?);
        Ok(zip_same_shape(&left, &right, f))
    }
}

/// Combines two tensors already known to have the same shape.
fn zip_same_shape<F>(a: &Tensor, b: &Tensor, f: F) -> Tensor
where
    F: Fn(f64, f64) -> f64,
{
    let values = match (a.as_slice(), b.as_slice()) {
        (Some(x), Some(y)) => x.iter().zip(y).map(|(&p, &q)| f(p, q)).collect(),
        _ => a.iter().zip(b.iter()).map(|(p, q)| f(p, q)).collect(),
    };
    Tensor::with_same_shape(a, values)
}
```

:::

## Step 3 — The crate root

**Why.** Adds the module and re-exports `broadcast_shapes`.

| Primitive | Why here |
| --- | --- |
| `pub use broadcast::broadcast_shapes` | Callers can check shapes without computing |

*Alternative not chosen:* keeping it private; checking compatibility first is useful.

::: code-group

```rust [crates/deriva-tensor/src/lib.rs]
//! # deriva-tensor
//!
//! N-dimensional `f64` tensors, built from first principles.
//!
//! ```
//! use deriva_tensor::Tensor;
//!
//! let rows = Tensor::arange(6).reshape(&[2, 3])?;
//! let shifted = &rows + &Tensor::vector(&[10.0, 20.0, 30.0]);
//! assert_eq!(shifted.to_vec(), [10.0, 21.0, 32.0, 13.0, 24.0, 35.0]);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod broadcast;
pub mod elementwise;
pub mod error;
pub mod indexing;
pub mod ops;
pub mod reduce;
pub mod shape;
pub mod summation;
pub mod tensor;

pub use broadcast::broadcast_shapes;
pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;
```

:::

## Step 4 — Tests against an independent definition

**Why.** A test that repeats the implementation's reasoning repeats its mistakes. `element` applies the rule to one index directly, with no strides.

| Primitive | Why here |
| --- | --- |
| `mod support;` | Reuses lesson 3's generator |
| `let mut operand = \|\| …` | A closure that uses the generator twice |

`summing_back_is_the_mirror_image_of_stretching` tests the identity from [Theory 5 §5](/course/part-3/theory/05-broadcasting#gradient). If it holds, the gradient rule is right for every shape generated.

*Alternative not chosen:* listing a few shapes by hand. The generator also finds ranks and sizes you would not think of.

::: code-group

```rust [crates/deriva-tensor/tests/broadcasting.rs]
//! Broadcasting checked against an independent, slow definition.

mod support;

use deriva_tensor::{Tensor, TensorError, broadcast_shapes};
use support::Random;

/// Element of `t` used at `index` of the broadcast result, by the rules alone.
fn element(t: &Tensor, index: &[usize]) -> f64 {
    let missing = index.len() - t.rank();
    let own: Vec<usize> = t
        .shape()
        .iter()
        .zip(&index[missing..])
        .map(|(&size, &i)| if size == 1 { 0 } else { i })
        .collect();
    t.get(&own).unwrap()
}

/// Two random tensors that broadcast together, of possibly different rank.
fn compatible_pair(random: &mut Random) -> (Tensor, Tensor) {
    let full: Vec<usize> = (0..3).map(|_| random.size(4)).collect();
    let mut operand = || {
        let mut shape = full.clone();
        for size in &mut shape {
            if random.size(3) == 1 {
                *size = 1;
            }
        }
        let skip = random.size(3) - 1;
        random.tensor(&shape[skip..])
    };
    (operand(), operand())
}

#[test]
fn broadcast_addition_matches_the_definition() {
    let mut random = Random(11);
    for _ in 0..300 {
        let (a, b) = compatible_pair(&mut random);
        let shape = broadcast_shapes("test", a.shape(), b.shape()).unwrap();
        let sum = a.try_add(&b).unwrap();
        assert_eq!(sum.shape(), shape);
        for flat in 0..sum.len() {
            // Turn a position in row-major order back into an index.
            let mut rest = flat;
            let mut index = vec![0; shape.len()];
            for axis in (0..shape.len()).rev() {
                index[axis] = rest % shape[axis];
                rest /= shape[axis];
            }
            let expected = element(&a, &index) + element(&b, &index);
            assert_eq!(sum.get(&index), Ok(expected));
        }
    }
}

#[test]
fn broadcasting_is_symmetric() {
    let mut random = Random(12);
    for _ in 0..300 {
        let (a, b) = compatible_pair(&mut random);
        assert_eq!(&a * &b, &b * &a);
    }
}

#[test]
fn summing_back_is_the_mirror_image_of_stretching() {
    // For every x and g: sum(broadcast(x) * g) == sum(x * sum_to_shape(g)).
    // This identity is why the gradient of a broadcast is a sum.
    let mut random = Random(13);
    for _ in 0..300 {
        let (x, other) = compatible_pair(&mut random);
        let shape = broadcast_shapes("test", x.shape(), other.shape()).unwrap();
        let g = random.tensor(&shape);
        let stretched = &x.broadcast_to(&shape).unwrap() * &g;
        let summed = &x * &g.sum_to_shape(x.shape()).unwrap();
        assert_eq!(stretched.sum(), summed.sum());
    }
}

#[test]
fn a_vector_aligns_with_the_last_axis_not_the_first() {
    let matrix = Tensor::zeros(&[2, 3]).unwrap();
    let error = matrix.try_add(&Tensor::arange(2)).unwrap_err();
    assert_eq!(
        error,
        TensorError::ShapeMismatch {
            op: "add",
            left: vec![2, 3],
            right: vec![2]
        }
    );
    let column = Tensor::arange(2).reshape(&[2, 1]).unwrap();
    assert_eq!((&matrix + &column).to_vec(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
}
```

:::

```bash
cargo test -p deriva-tensor
```

You should see 37 unit tests, 18 integration tests (4, 7 and 7) and 2 doc tests pass.

## Step 5 — The example

**Why.** Shows the rule, the strides and a silent surprise.

| Primitive | Why here |
| --- | --- |
| `[(&[usize], &[usize]); 6]` | An array of pairs of slices of different lengths · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternative not chosen:* only successful cases; the failing pair teaches the alignment rule.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_broadcasting.rs]
//! Broadcasting as zero-stride views, and its mirror image, summing back.
//!
//! Theory: Part III theory lesson 5.
//! Run with: `cargo run --example tensor_broadcasting`
//! Experiment: try other pairs of shapes and predict which are rejected.

use deriva_tensor::{Tensor, TensorError, broadcast_shapes};

fn main() -> Result<(), TensorError> {
    let pairs: [(&[usize], &[usize]); 6] = [
        (&[2, 3], &[3]),
        (&[2, 3], &[2, 1]),
        (&[2, 1], &[1, 3]),
        (&[3, 1], &[3]),
        (&[2, 3], &[]),
        (&[2, 3], &[2]),
    ];
    for (a, b) in pairs {
        match broadcast_shapes("add", a, b) {
            Ok(shape) => println!("{a:?} with {b:?} -> {shape:?}"),
            Err(error) => println!("{a:?} with {b:?} -> error: {error}"),
        }
    }

    let x = Tensor::arange(6).reshape(&[2, 3])?;
    let bias = Tensor::vector(&[10.0, 20.0, 30.0]);
    println!("\nx =\n{x}");
    println!("x + [10, 20, 30] =\n{}", &x + &bias);
    let column = Tensor::vector(&[100.0, 200.0]).reshape(&[2, 1])?;
    println!("x + [[100], [200]] =\n{}", &x + &column);

    let wide = bias.broadcast_to(&[2, 3])?;
    println!(
        "\nbias stretched to {:?}: strides {:?}, shared {}",
        wide.shape(),
        wide.strides(),
        wide.shares_storage_with(&bias)
    );
    println!("{wide}");
    println!("summed back to [3]: {}", wide.sum_to_shape(&[3])?);

    let predictions = Tensor::vector(&[1.0, 2.0, 3.0]);
    let targets = predictions.reshape(&[3, 1])?;
    println!("\nA silent surprise, [3] - [3, 1]:");
    println!("{}", &predictions - &targets);
    Ok(())
}
```

:::

```bash
cargo run --example tensor_broadcasting
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_broadcasting]
[2, 3] with [3] -> [2, 3]
[2, 3] with [2, 1] -> [2, 3]
[2, 1] with [1, 3] -> [2, 3]
[3, 1] with [3] -> [3, 3]
[2, 3] with [] -> [2, 3]
[2, 3] with [2] -> error: add: shapes [2, 3] and [2] are incompatible

x =
[[0, 1, 2],
 [3, 4, 5]]
x + [10, 20, 30] =
[[10, 21, 32],
 [13, 24, 35]]
x + [[100], [200]] =
[[100, 101, 102],
 [203, 204, 205]]

bias stretched to [2, 3]: strides [0, 1], shared true
[[10, 20, 30],
 [10, 20, 30]]
summed back to [3]: [20, 40, 60]

A silent surprise, [3] - [3, 1]:
[[0, 1, 2],
 [-1, 0, 1],
 [-2, -1, 0]]
```

:::

**How to read it.** The stretched bias has strides `[0, 1]` and shares its storage. Summed back, each element is doubled, because two rows used it. The last block is the surprise from [Theory 5 §4](/course/part-3/theory/05-broadcasting#accidental): nine differences instead of three, and no error. Compare with the [Tensor Explorer](/visual-lab/tensor-explorer).

## Experiments

1. Predict, then check: `[4, 1, 2]` with `[3, 1]`.
2. Set `let missing = 0;` in `broadcast_to`. How many tests fail?
3. Stretch a scalar to `[1000, 1000]` and print `shares_storage_with`.

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `add: shapes [2, 3] and [2] are incompatible` | Aligned on the last axis, 3 meets 2 | Reshape to `[2, 1]` |
| A result with more axes than expected | Accidental broadcasting | Print both shapes before the operation |
| `broadcast_to` refuses | The target is smaller, or has a different size | It only stretches size 1 |
| `as_slice` is `None` after `broadcast_to` | Stride 0 is not contiguous | `to_contiguous()` |

## Completion criteria

- [ ] `scripts/check.sh` passes.
- [ ] You can explain each line of `broadcast_to`.
- [ ] You can explain why `sum_to_shape` is its mirror image.

## Next

Continue to [Matrix Multiplication](/course/part-3/implementation/05-matrix-multiplication).

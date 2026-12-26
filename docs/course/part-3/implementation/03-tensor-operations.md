---
track: implementation
lesson: Part III · Implementation lesson 3
status: available
prerequisites:
  - text: Element-wise Operations
    link: /course/part-3/theory/06-element-wise-operations
  - text: Reductions
    link: /course/part-3/theory/07-reductions
  - text: Numerical Precision in Tensor Computing
    link: /course/part-3/theory/09-numerical-precision-in-tensor-computing
  - text: Tensor Indexing
    link: /course/part-3/implementation/02-tensor-indexing
companions:
  - text: Element-wise Operations
    link: /course/part-3/theory/06-element-wise-operations
  - text: Reductions
    link: /course/part-3/theory/07-reductions
---

# Tensor Operations

<LessonMeta />

You add arithmetic, functions and reductions, along with three summation algorithms to choose from.

## Learning objective

Compute with whole tensors, on any layout, and test the results with mathematical laws over many generated inputs.

## Before you start

| You need | Where it is explained |
| --- | --- |
| Element-wise operations, the Hadamard product | [Theory 6](/course/part-3/theory/06-element-wise-operations#element-wise) |
| Iterators, operator traits, `try_add` versus `+` | [Theory 6 §5–6](/course/part-3/theory/06-element-wise-operations#iterators) |
| Axes, lanes, `keep_dim`, empty reductions | [Theory 7](/course/part-3/theory/07-reductions#axis) |
| Naive, pairwise and Kahan summation | [Theory 9](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive) |

**Tools:** the crate from lesson 2.

## What you will build

```text
crates/deriva-tensor/
├── src/
│   ├── elementwise.rs            ← step 1
│   ├── ops.rs                    ← step 2
│   ├── summation.rs              ← step 3
│   ├── reduce.rs                 ← step 4
│   └── lib.rs                    ← step 5 (replaced)
├── tests/
│   ├── support/mod.rs            ← step 6
│   └── operations.rs             ← step 6
└── examples/
    ├── tensor_ops.rs             ← step 7
    └── tensor_summation.rs       ← step 8
```

```rust
// Overview only.
a.try_add(&b)?  a.try_sub(&b)?  a.try_mul(&b)?  a.try_div(&b)?   // Result
&a + &b         &a - &b         &a * &b         &a / &b    -&a   // panics on bad shapes
a.add_scalar(c) a.mul_scalar(c) a.exp() a.ln() a.tanh() a.relu()
a.map(f)        a.zip_with(&b, "name", f)?
a.sum()  a.mean()?  a.max()?
a.sum_axis(k, keep)?  a.mean_axis(k, keep)?  a.max_axis(k, keep)?
```

## Step 1 — Two loops for everything

**Why.** Every element-wise operation is `map` or `zip_with` with a different function. Two loops means two places to get layouts right.

| Primitive | Why here |
| --- | --- |
| `F: Fn(f64) -> f64` | Accepts any function, inlined ([Rust Building Blocks §3–4](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do)) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `as_slice` / `iter` | A fast path for contiguous data, a general path for the rest |
| `zip` | Pairs elements; safe only after the shape check ([Theory 6 §5](/course/part-3/theory/06-element-wise-operations#iterators)) |

*Alternatives not chosen:* only the general iterator (simpler, but the [experiments](/course/part-3/practice/experiments#views-cost) measure what the fast path saves); a `dyn Fn` (an indirect call per element).

For now `zip_with` requires equal shapes. Lesson 4 replaces this file to broadcast.

::: code-group

```rust [crates/deriva-tensor/src/elementwise.rs]
//! The two loops behind every element-wise operation.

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

    /// A new tensor with `f` applied to each pair of matching elements.
    ///
    /// `op` names the operation in the error message.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes differ.
    pub fn zip_with<F>(&self, other: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if self.shape != other.shape {
            return Err(TensorError::ShapeMismatch {
                op,
                left: self.shape.clone(),
                right: other.shape.clone(),
            });
        }
        Ok(zip_same_shape(self, other, f))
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

## Step 2 — Names and operators

**Why.** Gives the operations names and Rust's operators their meaning for tensors.

| Primitive | Why here |
| --- | --- |
| `std::ops::{Add, Sub, Mul, Div, Neg}` | The traits behind `+ - * /` and unary `-` ([Theory 6 §6](/course/part-3/theory/06-element-wise-operations#operators)) |
| `impl Add for &Tensor` | Operands are borrowed, not consumed · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `type Output = Tensor` | The result of `&a + &b` |
| `#[should_panic(expected = …)]` | A test that passes only if the code panics with this text · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |

Note `relu`: `x.max(0.0)` would turn NaN into `0`, hiding an error. The explicit `if` keeps it.

*Alternatives not chosen:* operators returning `Result`, and operators only; see [Theory 6](/course/part-3/theory/06-element-wise-operations#try-and-operators). A macro to generate the four operator impls would save lines but hide what is being learned.

::: code-group

```rust [crates/deriva-tensor/src/ops.rs]
//! Named element-wise operations and Rust's arithmetic operators.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::{Tensor, TensorError};

impl Tensor {
    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "add", |a, b| a + b)
    }

    /// Element-wise difference.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "sub", |a, b| a - b)
    }

    /// Element-wise (Hadamard) product. Not matrix multiplication.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "mul", |a, b| a * b)
    }

    /// Element-wise quotient. Dividing by zero gives infinity or NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "div", |a, b| a / b)
    }

    /// Adds one number to every element.
    pub fn add_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x + c)
    }

    /// Multiplies every element by one number.
    pub fn mul_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x * c)
    }

    /// `e` to the power of every element.
    pub fn exp(&self) -> Tensor {
        self.map(f64::exp)
    }

    /// The natural logarithm of every element. NaN for negative elements.
    pub fn ln(&self) -> Tensor {
        self.map(f64::ln)
    }

    /// The hyperbolic tangent of every element.
    pub fn tanh(&self) -> Tensor {
        self.map(f64::tanh)
    }

    /// `max(0, x)` for every element. NaN stays NaN.
    pub fn relu(&self) -> Tensor {
        self.map(|x| if x <= 0.0 { 0.0 } else { x })
    }
}

/// Unwraps an operator's result. Operators cannot return `Result` usefully.
fn or_panic(result: Result<Tensor, TensorError>) -> Tensor {
    result.unwrap_or_else(|error| panic!("{error}"))
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_add`].
impl Add for &Tensor {
    type Output = Tensor;

    fn add(self, other: &Tensor) -> Tensor {
        or_panic(self.try_add(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_sub`].
impl Sub for &Tensor {
    type Output = Tensor;

    fn sub(self, other: &Tensor) -> Tensor {
        or_panic(self.try_sub(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_mul`].
impl Mul for &Tensor {
    type Output = Tensor;

    fn mul(self, other: &Tensor) -> Tensor {
        or_panic(self.try_mul(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_div`].
impl Div for &Tensor {
    type Output = Tensor;

    fn div(self, other: &Tensor) -> Tensor {
        or_panic(self.try_div(other))
    }
}

impl Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.map(|x| -x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(values: &[f64]) -> Tensor {
        Tensor::vector(values)
    }

    #[test]
    fn the_four_operations_work_element_by_element() {
        let (a, b) = (v(&[6.0, 8.0]), v(&[2.0, 4.0]));
        assert_eq!(&a + &b, v(&[8.0, 12.0]));
        assert_eq!(&a - &b, v(&[4.0, 4.0]));
        assert_eq!(&a * &b, v(&[12.0, 32.0]));
        assert_eq!(&a / &b, v(&[3.0, 2.0]));
        assert_eq!(-&a, v(&[-6.0, -8.0]));
    }

    #[test]
    fn scalars_apply_to_every_element() {
        let a = v(&[1.0, -2.0]);
        assert_eq!(a.add_scalar(0.5), v(&[1.5, -1.5]));
        assert_eq!(a.mul_scalar(-2.0), v(&[-2.0, 4.0]));
    }

    #[test]
    fn unary_functions_have_their_known_values() {
        assert_eq!(v(&[0.0]).exp(), v(&[1.0]));
        assert_eq!(v(&[1.0]).ln(), v(&[0.0]));
        assert_eq!(v(&[0.0]).tanh(), v(&[0.0]));
        assert_eq!(v(&[-1.0, 0.0, 2.0]).relu(), v(&[0.0, 0.0, 2.0]));
    }

    #[test]
    fn invalid_arithmetic_is_visible_as_nan_or_infinity() {
        let q = &v(&[1.0, 0.0]) / &v(&[0.0, 0.0]);
        assert_eq!(q.get(&[0]), Ok(f64::INFINITY));
        assert!(q.get(&[1]).unwrap().is_nan());
        assert!(v(&[f64::NAN]).relu().item().unwrap().is_nan());
    }

    #[test]
    #[should_panic(expected = "add: shapes [2] and [3] are incompatible")]
    fn operators_panic_with_the_error_message() {
        let _ = &v(&[1.0, 2.0]) + &v(&[1.0, 2.0, 3.0]);
    }
}
```

:::

## Step 3 — Three ways to add

**Why.** A sum is the basis of every loss, so its accuracy matters. The functions take slices, so they can be used and tested without tensors.

| Primitive | Why here |
| --- | --- |
| `fold(0.0, …)` | A running total that starts at the identity |
| `split_at` | Two halves without copying |
| Recursion | Depth is about $\log_2(n/32)$, so it cannot exhaust the stack |

*Alternatives not chosen:* the standard `sum()` (naive; also, it may start from `-0.0`, an implementation detail we would rather not depend on); sorting by magnitude first (accurate but slow).

::: code-group

```rust [crates/deriva-tensor/src/summation.rs]
//! Three ways to add a list of numbers, with different rounding error.

/// Below this many values, pairwise summation adds them one by one.
const BLOCK: usize = 32;

/// Adds from left to right. The error bound grows with the number of values.
pub fn naive_sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |sum, &x| sum + x)
}

/// Adds the two halves separately, then their sums.
///
/// The error bound grows with the logarithm of the number of values.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    if values.len() <= BLOCK {
        return naive_sum(values);
    }
    let (left, right) = values.split_at(values.len() / 2);
    pairwise_sum(left) + pairwise_sum(right)
}

/// Kahan's compensated sum: measures each rounding error and feeds it back.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut lost = 0.0; // what rounding added too much, so far uncorrected
    for &x in values {
        let corrected = x - lost;
        let next = sum + corrected;
        lost = (next - sum) - corrected;
        sum = next;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_agree_when_nothing_is_rounded() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        for sum in [naive_sum, pairwise_sum, kahan_sum] {
            assert_eq!(sum(&values), 5050.0);
            assert_eq!(sum(&[]), 0.0);
            assert_eq!(sum(&[2.5]), 2.5);
        }
    }

    #[test]
    fn kahan_recovers_digits_the_naive_sum_drops() {
        // Neighbouring f64 values near 1e16 are 2 apart, so 1e16 + 1 is a tie
        // that rounds back to 1e16.
        let values = [1e16, 1.0, 1.0];
        assert_eq!(naive_sum(&values), 1e16);
        assert_eq!(kahan_sum(&values), 1e16 + 2.0);
    }

    #[test]
    fn pairwise_beats_naive_on_a_million_tenths() {
        let values = vec![0.1; 1_000_000];
        let error = |sum: f64| (sum - 100_000.0).abs();
        assert!(error(pairwise_sum(&values)) < error(naive_sum(&values)) / 1000.0);
        assert!(error(kahan_sum(&values)) <= error(pairwise_sum(&values)));
    }
}
```

:::

## Step 4 — Reductions

**Why.** `reduce_axis` gathers each lane into a `Vec` and hands it to a function, so sums, means and maxima share one loop.

| Primitive | Why here |
| --- | --- |
| `&[f64]` argument | Any reduction is a function from a lane to a number · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `lane.clear()` + `extend` | Reuses one buffer instead of allocating per lane |
| `is_nan` | NaN must not be lost ([Theory 7 §4](/course/part-3/theory/07-reductions#empty)) |

`first` is the same tensor with the reduced axis shortened to one position; its positions are the starts of the lanes.

*Alternatives not chosen:* folding directly into the output (no buffer, but cannot use pairwise summation); returning `NaN` or `-∞` for empty means and maxima (silent).

::: code-group

```rust [crates/deriva-tensor/src/reduce.rs]
//! Reductions: sums, means and maxima over a whole tensor or one axis.

use crate::indexing::next_index;
use crate::shape::element_count;
use crate::summation::pairwise_sum;
use crate::{Tensor, TensorError};

/// The largest value, or NaN if any value is NaN. `-∞` for no values.
fn max_of(values: &[f64]) -> f64 {
    values.iter().fold(f64::NEG_INFINITY, |best, &x| {
        if x.is_nan() || x > best { x } else { best }
    })
}

fn mean_of(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

impl Tensor {
    /// The sum of all elements. Zero for an empty tensor.
    pub fn sum(&self) -> f64 {
        match self.as_slice() {
            Some(values) => pairwise_sum(values),
            None => pairwise_sum(&self.to_vec()),
        }
    }

    /// The mean of all elements.
    ///
    /// # Errors
    ///
    /// [`TensorError::EmptyReduction`] if there are none.
    pub fn mean(&self) -> Result<f64, TensorError> {
        self.require_elements(self.len(), "mean")?;
        Ok(self.sum() / self.len() as f64)
    }

    /// The largest element, or NaN if any element is NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::EmptyReduction`] if there are no elements.
    pub fn max(&self) -> Result<f64, TensorError> {
        self.require_elements(self.len(), "max")?;
        Ok(max_of(&self.to_vec()))
    }

    /// Sums along one axis. `keep_dim` leaves that axis in place with length 1.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], or [`TensorError::SizeOverflow`] if
    /// the result's shape is too large.
    pub fn sum_axis(&self, axis: usize, keep_dim: bool) -> Result<Tensor, TensorError> {
        self.reduce_axis(axis, keep_dim, pairwise_sum)
    }

    /// Averages along one axis. `keep_dim` leaves that axis with length 1.
    ///
    /// # Errors
    ///
    /// As [`Tensor::sum_axis`], and [`TensorError::EmptyReduction`] if the
    /// axis has length 0.
    pub fn mean_axis(&self, axis: usize, keep_dim: bool) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        self.require_elements(self.shape[axis], "mean")?;
        self.reduce_axis(axis, keep_dim, mean_of)
    }

    /// The maximum along one axis. `keep_dim` leaves that axis with length 1.
    ///
    /// # Errors
    ///
    /// As [`Tensor::sum_axis`], and [`TensorError::EmptyReduction`] if the
    /// axis has length 0.
    pub fn max_axis(&self, axis: usize, keep_dim: bool) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        self.require_elements(self.shape[axis], "max")?;
        self.reduce_axis(axis, keep_dim, max_of)
    }

    fn require_elements(&self, count: usize, op: &'static str) -> Result<(), TensorError> {
        if count == 0 {
            return Err(TensorError::EmptyReduction { op });
        }
        Ok(())
    }

    /// Applies `f` to every *lane*: the elements met by moving along `axis`
    /// while all other indices stay fixed.
    fn reduce_axis<F>(&self, axis: usize, keep_dim: bool, f: F) -> Result<Tensor, TensorError>
    where
        F: Fn(&[f64]) -> f64,
    {
        self.check_axis(axis)?;
        let (size, stride) = (self.shape[axis], self.strides[axis]);
        // The same tensor with `axis` reduced to a single position.
        let mut first = self.clone();
        first.shape[axis] = 1;
        let count = element_count(&first.shape)?;

        let mut index = vec![0; self.rank()];
        // With no lanes, `size` may be more f64s than memory could hold.
        let mut lane = Vec::with_capacity(if count == 0 { 0 } else { size });
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let start = first.position(&index);
            lane.clear();
            lane.extend((0..size).map(|k| self.storage[start + k * stride]));
            values.push(f(&lane));
            next_index(&mut index, &first.shape);
        }

        let mut shape = first.shape;
        if !keep_dim {
            shape.remove(axis);
        }
        Tensor::from_vec(values, &shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> Tensor {
        Tensor::arange(6).reshape(&[2, 3]).unwrap()
    }

    #[test]
    fn whole_tensor_reductions() {
        let t = matrix();
        assert_eq!((t.sum(), t.mean(), t.max()), (15.0, Ok(2.5), Ok(5.0)));
    }

    #[test]
    fn reducing_an_axis_removes_it() {
        let t = matrix();
        assert_eq!(
            t.sum_axis(0, false).unwrap(),
            Tensor::vector(&[3.0, 5.0, 7.0])
        );
        assert_eq!(t.sum_axis(1, false).unwrap(), Tensor::vector(&[3.0, 12.0]));
        assert_eq!(t.mean_axis(1, false).unwrap(), Tensor::vector(&[1.0, 4.0]));
        let column = Tensor::from_vec(vec![4.0, 6.0], &[2, 1]).unwrap();
        assert_eq!(
            column.mean_axis(1, false).unwrap(),
            Tensor::vector(&[4.0, 6.0])
        );
        assert_eq!(t.max_axis(1, false).unwrap(), Tensor::vector(&[2.0, 5.0]));
    }

    #[test]
    fn keep_dim_leaves_an_axis_of_length_one() {
        assert_eq!(matrix().sum_axis(0, true).unwrap().shape(), &[1, 3]);
        assert_eq!(matrix().sum_axis(1, true).unwrap().shape(), &[2, 1]);
    }

    #[test]
    fn sums_of_nothing_are_zero_but_means_and_maxima_are_errors() {
        let t = Tensor::zeros(&[2, 0]).unwrap();
        assert_eq!(t.sum(), 0.0);
        assert_eq!(t.sum_axis(1, false).unwrap(), Tensor::vector(&[0.0, 0.0]));
        assert_eq!(t.sum_axis(0, false).unwrap().shape(), &[0]);
        assert_eq!(t.mean(), Err(TensorError::EmptyReduction { op: "mean" }));
        assert!(t.max().is_err());
        assert!(t.mean_axis(1, false).is_err());
        assert!(t.max_axis(1, false).is_err());
        // No lanes, each 2^61 long: nothing is read, so nothing is allocated.
        let wide = Tensor::zeros(&[0, usize::MAX / 8]).unwrap();
        assert_eq!(wide.sum_axis(1, false).unwrap().shape(), &[0]);
        assert!(matches!(
            wide.sum_axis(0, false),
            Err(TensorError::SizeOverflow { .. })
        ));
    }

    #[test]
    fn max_handles_negatives_and_propagates_nan() {
        assert_eq!(Tensor::vector(&[-3.0, -1.0]).max(), Ok(-1.0));
        for values in [[f64::NAN, 1.0], [1.0, f64::NAN]] {
            assert!(Tensor::vector(&values).max().unwrap().is_nan());
        }
    }

    #[test]
    fn a_missing_axis_is_an_error() {
        assert!(matrix().sum_axis(2, false).is_err());
        assert!(Tensor::scalar(1.0).mean_axis(0, false).is_err());
    }
}
```

:::

## Step 5 — The crate root

**Why.** Declares the four new modules.

| Primitive | Why here |
| --- | --- |
| `pub mod summation` | Users may call the algorithms directly |

*Alternative not chosen:* re-exporting the summation functions at the root, which would crowd it.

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
//! assert_eq!(t.sum_axis(0, false)?.to_vec(), [3.0, 5.0, 7.0]);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod elementwise;
pub mod error;
pub mod indexing;
pub mod ops;
pub mod reduce;
pub mod shape;
pub mod summation;
pub mod tensor;

pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;
```

:::

## Step 6 — Property-style tests

**Why.** Example tests check cases you thought of. **Property tests** check laws, such as $a + b = b + a$, on many generated inputs. Values are small whole numbers, so every sum and product is exact and `==` is valid ([Theory 9 §6](/course/part-3/theory/09-numerical-precision-in-tensor-computing#_6-matrix-products-and-parallel-sums)).

| Primitive | Why here |
| --- | --- |
| `tests/support/mod.rs` | Shared by test files. A file directly in `tests/` would become a test program of its own |
| SplitMix64 | A tiny **pseudo-random generator**: looks random, but the same seed gives the same sequence, so failures can be reproduced |
| `wrapping_add`, `wrapping_mul` | Overflow is intended here, so we say so |
| `^`, `>>` and literals such as `0x9E37_79B9_7F4A_7C15` | `^` is bitwise XOR and `>>` shifts bits right; together they mix high bits into low ones. `0x` starts a hexadecimal literal and `_` only separates digits. [Weight Initialization §5](/course/part-4/theory/09-weight-initialization#rust-random) explains these operators fully when Part IV builds its own generator |
| `impl FnMut` | The check may modify what it captures |

*Alternatives not chosen:* `proptest`, which shrinks failing cases to small ones; our shapes are already small. The `rand` crate, whose sequences may change between versions.

::: code-group

```rust [crates/deriva-tensor/tests/support/mod.rs]
//! Reproducible pseudo-random tensors for property-style tests.

use deriva_tensor::Tensor;

/// SplitMix64: a small generator that always repeats the same sequence.
pub struct Random(pub u64);

impl Random {
    /// The next 64 pseudo-random bits.
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A whole number in `1..=max`.
    pub fn size(&mut self, max: u64) -> usize {
        (self.bits() % max + 1) as usize
    }

    /// A tensor of small whole numbers, so that sums and products are exact.
    pub fn tensor(&mut self, shape: &[usize]) -> Tensor {
        let count = shape.iter().product();
        let values = (0..count)
            .map(|_| (self.bits() % 19) as f64 - 9.0)
            .collect();
        Tensor::from_vec(values, shape).unwrap()
    }
}
```

:::

::: code-group

```rust [crates/deriva-tensor/tests/operations.rs]
//! Property-style tests: rules that must hold for many generated tensors.

mod support;

use deriva_tensor::{Tensor, TensorError};
use support::Random;

const CASES: usize = 200;

/// Calls `check` with many random tensors of rank 3, half of them permuted
/// so that strided (non-contiguous) inputs are covered too.
fn for_many(seed: u64, mut check: impl FnMut(&Tensor, &mut Random)) {
    let mut random = Random(seed);
    for case in 0..CASES {
        let shape = [random.size(4), random.size(4), random.size(4)];
        let t = random.tensor(&shape);
        let t = if case % 2 == 0 {
            t
        } else {
            t.permute(&[2, 0, 1]).unwrap()
        };
        check(&t, &mut random);
    }
}

#[test]
fn addition_and_multiplication_commute() {
    for_many(1, |a, random| {
        let b = random.tensor(a.shape());
        assert_eq!(a + &b, &b + a);
        assert_eq!(a * &b, &b * a);
    });
}

#[test]
fn multiplication_distributes_over_addition() {
    for_many(2, |a, random| {
        let (b, c) = (random.tensor(a.shape()), random.tensor(a.shape()));
        assert_eq!(a * &(&b + &c), &(a * &b) + &(a * &c));
    });
}

#[test]
fn subtracting_a_tensor_from_itself_gives_zeros() {
    for_many(3, |a, _| {
        assert_eq!(a - a, Tensor::zeros(a.shape()).unwrap());
        assert_eq!(a + &-a, Tensor::zeros(a.shape()).unwrap());
    });
}

#[test]
fn layout_never_changes_a_result() {
    for_many(4, |a, _| {
        let copy = a.to_contiguous();
        assert_eq!(a.relu(), copy.relu());
        assert_eq!(a.sum(), copy.sum());
        for axis in 0..3 {
            assert_eq!(a.sum_axis(axis, false), copy.sum_axis(axis, false));
            assert_eq!(a.max_axis(axis, true), copy.max_axis(axis, true));
        }
    });
}

#[test]
fn summing_axis_by_axis_gives_the_total() {
    for_many(5, |a, _| {
        for axis in 0..3 {
            assert_eq!(a.sum_axis(axis, true).unwrap().sum(), a.sum());
        }
        let total = a.sum_axis(0, false).unwrap().sum_axis(0, false).unwrap();
        assert_eq!(total.sum_axis(0, false).unwrap().item(), Some(a.sum()));
    });
}

#[test]
fn the_maximum_is_an_element_and_bounds_every_element() {
    for_many(6, |a, _| {
        let max = a.max().unwrap();
        assert!(a.iter().any(|x| x == max));
        assert!(a.iter().all(|x| x <= max));
    });
}

#[test]
fn incompatible_shapes_are_an_error_naming_the_operation() {
    let result = Tensor::arange(2).try_mul(&Tensor::arange(3));
    assert_eq!(
        result,
        Err(TensorError::ShapeMismatch {
            op: "mul",
            left: vec![2],
            right: vec![3]
        })
    );
}
```

:::

```bash
cargo test -p deriva-tensor
```

You should see 32 unit tests, 14 integration tests (7 and 7) and 2 doc tests pass.

## Step 7 — Operations example

**Why.** Shows one matrix through every kind of operation.

| Primitive | Why here |
| --- | --- |
| `{:.3}` | Reaches each element through our `Display` |
| `if let Err(error)` | Handles only the failing case |

*Alternative not chosen:* large random data. Small numbers can be checked by hand.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_ops.rs]
//! Element-wise operations and reductions on one small matrix.
//!
//! Theory: Part III theory lessons 6 and 7.
//! Run with: `cargo run --example tensor_ops`
//! Experiment: predict each result's shape before reading the output.

use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let a = Tensor::from_vec(vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3])?;
    let b = Tensor::full(&[2, 3], 10.0)?;

    println!("a =\n{a}");
    println!("a + b =\n{}", &a + &b);
    println!("a * a =\n{}", &a * &a);
    println!("relu(a) =\n{}", a.relu());
    println!("tanh(a) =\n{:.3}", a.tanh());

    println!(
        "sum = {}, mean = {}, max = {}",
        a.sum(),
        a.mean()?,
        a.max()?
    );
    println!("sum over axis 0 = {}", a.sum_axis(0, false)?);
    println!("sum over axis 1 = {}", a.sum_axis(1, false)?);
    println!("sum over axis 1, keep_dim =\n{}", a.sum_axis(1, true)?);

    if let Err(error) = a.try_add(&Tensor::arange(2)) {
        println!("a + [0, 1]: {error}");
    }
    if let Err(error) = Tensor::vector(&[]).mean() {
        println!("mean of []: {error}");
    }
    Ok(())
}
```

:::

```bash
cargo run --example tensor_ops
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_ops]
a =
[[1, -2, 3],
 [-4, 5, -6]]
a + b =
[[11, 8, 13],
 [6, 15, 4]]
a * a =
[[1, 4, 9],
 [16, 25, 36]]
relu(a) =
[[1, 0, 3],
 [0, 5, 0]]
tanh(a) =
[[0.762, -0.964, 0.995],
 [-0.999, 1.000, -1.000]]
sum = -3, mean = -0.5, max = 5
sum over axis 0 = [-3, 3, -3]
sum over axis 1 = [2, -5]
sum over axis 1, keep_dim =
[[2],
 [-5]]
a + [0, 1]: add: shapes [2, 3] and [2] are incompatible
mean of []: mean of zero elements is undefined
```

:::

**How to read it.** `a * a` squares each element: it is the Hadamard product. `[2, 3]` summed over axis 0 leaves 3 numbers. The two messages at the end show the errors. The addition with a `[2]` fails even after lesson 4, because 3 meets 2 when shapes are aligned on the right.

## Step 8 — Summation example

**Why.** Turns [Theory 9](/course/part-3/theory/09-numerical-precision-in-tensor-computing) into numbers.

| Primitive | Why here |
| --- | --- |
| `{:>9.2e}` | Right-aligned scientific notation |
| `vec![0.1; n]` | `n` copies of a value |

*Alternative not chosen:* timing the algorithms in the same program. Timings change between runs; these errors do not.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_summation.rs]
//! Compares three summation algorithms on lists whose exact sum is known.
//!
//! Theory: Part III theory lesson 9.
//! Run with: `cargo run --example tensor_summation`
//! Experiment: reverse the order of the values, or use `f32`.

use deriva_tensor::summation::{kahan_sum, naive_sum, pairwise_sum};

fn main() {
    println!("n copies of 0.1: absolute error of the sum, compared with n / 10");
    println!(
        "{:>9}  {:>9}  {:>9}  {:>9}",
        "n", "naive", "pairwise", "kahan"
    );
    for exponent in 1..=7 {
        let n = 10_usize.pow(exponent);
        let values = vec![0.1; n];
        let exact = n as f64 / 10.0;
        println!(
            "{:>9}  {:>9.2e}  {:>9.2e}  {:>9.2e}",
            n,
            (naive_sum(&values) - exact).abs(),
            (pairwise_sum(&values) - exact).abs(),
            (kahan_sum(&values) - exact).abs()
        );
    }

    let values = [1e16, 1.0, 1.0, -1e16];
    println!("\n[1e16, 1, 1, -1e16]: the exact sum is 2");
    println!("naive    {}", naive_sum(&values));
    println!("pairwise {}", pairwise_sum(&values));
    println!("kahan    {}", kahan_sum(&values));

    println!("\nOrder matters:");
    println!("(0.1 + 0.2) + 0.3 = {}", (0.1 + 0.2) + 0.3);
    println!("0.1 + (0.2 + 0.3) = {}", 0.1 + (0.2 + 0.3));
}
```

:::

```bash
cargo run --example tensor_summation
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_summation]
n copies of 0.1: absolute error of the sum, compared with n / 10
        n      naive   pairwise      kahan
       10   1.11e-16   1.11e-16     0.00e0
      100   1.95e-14   3.55e-15     0.00e0
     1000   1.41e-12   4.26e-14     0.00e0
    10000   1.59e-10   3.41e-13     0.00e0
   100000    1.88e-8   3.64e-12     0.00e0
  1000000    1.33e-6   5.82e-11     0.00e0
 10000000    1.61e-4   2.33e-10     0.00e0

[1e16, 1, 1, -1e16]: the exact sum is 2
naive    0
pairwise 0
kahan    2

Order matters:
(0.1 + 0.2) + 0.3 = 0.6000000000000001
0.1 + (0.2 + 0.3) = 0.6
```

:::

**How to read it.** The naive error grows about $10^{12}$ times while $n$ grows $10^6$ times; here the rounding errors share a sign for long stretches. Pairwise grows much more slowly. Kahan stays at zero. In `[1e16, 1, 1, -1e16]` the list is shorter than the block of 32, so pairwise behaves exactly like naive.

## Experiments

1. Set `BLOCK` to 1. Do the pairwise errors change?
2. Replace `pairwise_sum` in `sum` with `kahan_sum`. Do all tests still pass?
3. Start the maximum's fold at `0.0`. Which tests fail?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0369]: cannot add `Tensor` to `Tensor` `` | `a + b` on values | Write `&a + &b` |
| Panic: `add: shapes [2] and [3] are incompatible` | An operator met mismatched shapes | Use `try_add` and handle the error |
| A matrix product looks wrong | `*` is element-wise | Use `matmul` (lesson 5) |
| The result has the wrong axis | The named axis disappears | [Theory 7 §2](/course/part-3/theory/07-reductions#axis) |

## Completion criteria

- [ ] `scripts/check.sh` passes.
- [ ] You can explain why both `try_add` and `+` exist.
- [ ] You can explain why the property tests use whole numbers.

## Next

Continue to [Broadcasting Engine](/course/part-3/implementation/04-broadcasting-engine).

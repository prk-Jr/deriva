---
track: implementation
lesson: Part V · Implementation lesson 1
status: available
prerequisites:
  - text: How a CPU Works
    link: /course/part-5/theory/01-how-a-cpu-works#rust-kernels
  - text: SIMD
    link: /course/part-5/theory/05-simd
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism#map-and-zip
  - text: Work Partitioning
    link: /course/part-5/theory/08-work-partitioning#disjoint-slices
companions:
  - text: How a CPU Works
    link: /course/part-5/theory/01-how-a-cpu-works#rust-kernels
  - text: SIMD
    link: /course/part-5/theory/05-simd
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism#map-and-zip
---

# Sequential Tensor Operations

<LessonMeta />

## Learning objective

Build inspectable one-thread kernels before scheduling them. Preserve logical tensor order and make reduction grouping explicit.

## Before you start

Complete Parts I–IV in the same learner workspace. Paste each file below in full; do not create engine files in the course repository. Use the workspace toolchain and Cargo from the earlier lessons.

| Required theory | Why now |
| --- | --- |
| [How a CPU Works](/course/part-5/theory/01-how-a-cpu-works#rust-kernels) | Borrowed slices, Vec ownership and repeatable Fn kernels. |
| [SIMD](/course/part-5/theory/05-simd) | Independent accumulator lanes expose arithmetic without promising SIMD instructions. |
| [Data Parallelism](/course/part-5/theory/07-data-parallelism#map-and-zip) | Define map/zip correspondence and fixed-tree reductions. |
| [Work Partitioning](/course/part-5/theory/08-work-partitioning#disjoint-slices) | Prove output chunks are disjoint and cover the remainder. |

## What you will build

Overview only: the files below extend `crates/deriva-cpu/`. The public API is `kernels::{map_into, zip_into, larger, max_of, sum_lanes}` and `sequential::{map, zip_with, sum, mean, max, sum_axis}`.

```text
crates/deriva-cpu/
  Cargo.toml
  src/lib.rs
  src/kernels.rs
  src/layout.rs
  src/sequential.rs
  tests/support/mod.rs
  tests/sequential.rs
  examples/cpu_sequential.rs
```

The CPU crate depends on `deriva-tensor`, not `deriva-nn` or scalar autograd. Converting a view to contiguous storage is an explicit boundary cost. Sum uses pairwise arithmetic within fixed 4096-element chunks and then over the ordered partials; it need not match the tensor crate’s different sum tree bit for bit. Empty sum is positive zero, while empty mean and max are errors. `larger` retains the first equal value and keeps NaN visible.

## Step 1 — `Cargo.toml` {#step-1-cargo-toml}

Create the CPU crate as a workspace member. The existing `crates/*` glob discovers its manifest. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)

| Primitive | Why this file uses it |
| --- | --- |
| `version.workspace`, `edition.workspace`, `rust-version.workspace` | Keep the release version, language edition and compiler floor in the workspace manifest so the learner's crates adopt policy changes together. |
| `[lints] workspace = true` | Apply the existing documentation lint and forbid unsafe code in the numerical kernels. |
| Path dependency `deriva-tensor` | Use the learner's Part III `Tensor` and shape errors directly. This keeps strided and broadcast views compatible with existing tensor callers. [CPU kernel boundary](/course/part-5/theory/01-how-a-cpu-works#rust-kernels) |

Copying package and lint values into this manifest would require updating each crate when those policies change. Giving the CPU crate its own tensor type would require conversion at every call boundary and duplicate the rules for shape and layout.

::: code-group

```toml [crates/deriva-cpu/Cargo.toml]
[package]
name = "deriva-cpu"
description = "CPU kernels for deriva-tensor, checked against sequential references."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }

[lints]
workspace = true
```

:::

## Step 2 — `src/lib.rs` {#step-2-src-lib-rs}

Publish the one-thread entry points and open the crate docs with a runnable reduction. [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

| Primitive | Why this file uses it |
| --- | --- |
| `pub mod kernels`, `pub mod sequential` | Give callers distinct paths for reusable buffer kernels and allocating tensor operations. |
| `pub mod layout` with `pub(crate)` helpers in that module | Let external examples and tests name `layout::CHUNK` while callers use the public wrappers to normalize tensors. |
| `//!` and the doctest | Put the closure and numeric contracts at the crate entrance, then check a public `sequential::sum` call when running doctests. [Integration tests and doctests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Putting the kernels and tensor wrappers in `lib.rs` would mix slice preconditions with shape and allocation rules. Making all of `layout` private would force examples to repeat the chunk size or make the crate expose it at a different path.

::: code-group

```rust [crates/deriva-cpu/src/lib.rs]
//! Inspectable CPU operations over immutable tensors.
//! Pure closures are required for scheduling-independent element results.
//! Finite bit equality is tested per build/platform; NaN payloads are not promised.
//!
//! ```
//! use deriva_cpu::sequential;
//! use deriva_tensor::Tensor;
//! assert_eq!(sequential::sum(&Tensor::vector(&[1.0, 2.0, 3.0])), 6.0);
//! ```

pub mod kernels;
pub mod layout;
pub mod sequential;
```

:::

## Step 3 — `src/kernels.rs` {#step-3-src-kernels-rs}

Define the scalar work independently of tensor allocation and scheduling.

| Primitive | Why here |
| --- | --- |
| `&mut [f64]` | Exclusive output borrowing prevents aliasing writes; a borrowed slice reuses allocation. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Fn` | Lets the caller supply a repeatedly callable closure, including one that captures a setting through shared access. Scheduling equivalence requires a pure deterministic closure. |
| `iter_mut/zip` | Pairs disjoint output slots with input values; explicit length assertions prevent silent zip truncation. |
| `chunks_exact/remainder` | Eight independent totals expose independent arithmetic; the tail is added explicitly. |
| `is_nan` | Preserves a NaN instead of f64::max silently selecting the other argument. |

Returning a new vector on every call would include allocation in every measurement and remove the caller’s ability to reuse a buffer. A function pointer could handle noncapturing callables, but would prevent a caller from supplying a closure that captures configuration. Explicit SIMD intrinsics would require platform-specific code. Fixed independent accumulators express the potential parallelism in safe, portable Rust while leaving instruction selection to the compiler. [Slices and closures](/course/part-5/theory/01-how-a-cpu-works#rust-kernels), [Independent lanes](/course/part-5/theory/05-simd#accumulators)

::: code-group

```rust [crates/deriva-cpu/src/kernels.rs]
//! Plain loops over slices: the work one core does on one piece of data.

/// Writes `f(x)` for every element of `input` into `out`.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn map_into<F>(out: &mut [f64], input: &[f64], f: F)
where
    F: Fn(f64) -> f64,
{
    assert_eq!(out.len(), input.len(), "map_into: lengths differ");
    for (o, &x) in out.iter_mut().zip(input) {
        *o = f(x);
    }
}

/// Writes `f(x, y)` for every pair of matching elements into `out`.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn zip_into<F>(out: &mut [f64], a: &[f64], b: &[f64], f: F)
where
    F: Fn(f64, f64) -> f64,
{
    assert_eq!(out.len(), a.len(), "zip_into: lengths differ");
    assert_eq!(out.len(), b.len(), "zip_into: lengths differ");
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = f(x, y);
    }
}

/// The larger of two values, or NaN if either is NaN. Equal values keep `a`.
pub fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b <= a { a } else { b }
}

/// The largest value, NaN if any value is NaN, `-∞` for no values.
pub fn max_of(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(f64::NEG_INFINITY, |best, &x| larger(best, x))
}

/// Adds with eight independent running totals.
///
/// The totals do not depend on each other, so the compiler may update several
/// of them with one SIMD instruction. The grouping differs from a left-to-right
/// sum, and so may the last digits.
pub fn sum_lanes(values: &[f64]) -> f64 {
    const LANES: usize = 8;
    let mut totals = [0.0; LANES];
    let mut chunks = values.chunks_exact(LANES);
    for chunk in &mut chunks {
        for (total, &x) in totals.iter_mut().zip(chunk) {
            *total += x;
        }
    }
    let rest = chunks.remainder().iter().fold(0.0, |sum, &x| sum + x);
    totals.iter().fold(rest, |sum, &x| sum + x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_and_zip_visit_every_position() {
        let mut out = [0.0; 3];
        map_into(&mut out, &[1.0, 2.0, 3.0], |x| x * 10.0);
        assert_eq!(out, [10.0, 20.0, 30.0]);
        zip_into(&mut out, &[5.0, 6.0, 7.0], &[1.0, 2.0, 4.0], |x, y| x - y);
        assert_eq!(out, [4.0, 4.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "map_into: lengths differ")]
    fn map_rejects_a_short_output() {
        map_into(&mut [0.0], &[1.0, 2.0], |x| x);
    }

    #[test]
    #[should_panic(expected = "zip_into: lengths differ")]
    fn zip_rejects_a_short_left_input() {
        zip_into(&mut [0.0; 2], &[1.0], &[1.0, 2.0], |x, _| x);
    }

    #[test]
    #[should_panic(expected = "zip_into: lengths differ")]
    fn zip_rejects_a_short_right_input() {
        zip_into(&mut [0.0; 2], &[1.0, 2.0], &[1.0], |x, _| x);
    }

    #[test]
    fn larger_keeps_nan_from_either_side_and_the_first_of_equals() {
        assert!(larger(f64::NAN, 1.0).is_nan());
        assert!(larger(1.0, f64::NAN).is_nan());
        assert_eq!((larger(1.0, 2.0), larger(2.0, 1.0)), (2.0, 2.0));
        assert!(larger(-0.0, 0.0).is_sign_negative());
        assert!(larger(0.0, -0.0).is_sign_positive());
    }

    #[test]
    fn max_of_handles_negatives_nothing_and_nan() {
        assert_eq!(max_of(&[-3.0, -1.0, -2.0]), -1.0);
        assert_eq!(max_of(&[]), f64::NEG_INFINITY);
        for at in 0..3 {
            let mut values = [1.0; 3];
            values[at] = f64::NAN;
            assert!(max_of(&values).is_nan());
        }
    }

    #[test]
    fn lanes_add_every_element_at_every_length() {
        for n in 0..40 {
            let values: Vec<f64> = (1..=n).map(f64::from).collect();
            assert_eq!(sum_lanes(&values), f64::from(n * (n + 1) / 2));
        }
    }

    #[test]
    fn lanes_keep_nan_in_the_body_and_in_the_remainder() {
        for at in 0..19 {
            let mut values = [1.0; 19];
            values[at] = f64::NAN;
            assert!(sum_lanes(&values).is_nan());
        }
    }
}
```

:::

## Step 4 — `src/layout.rs` {#step-4-src-layout-rs}

Normalize strided and broadcast tensors once, then describe logical reduction lanes. For shape [2,3,4] reduced on axis 1, output shape is [2,4], count=8, inner=4, size=3. Lane 5 has outer=5/4=1 and position=5%4=1; start=1×3×4+1=13, so its input positions are 13,17,21. The lifetime `'a` ties the values slice to the contiguous tensor. If count is zero, inner=1 is a sentinel: no lanes will be read. If size is zero but count is positive, each lane is empty and its sum is positive zero.

| Primitive | Why here |
| --- | --- |
| `to_contiguous`, `as_slice().expect(...)` and `broadcast_shapes` | Normalize both broadcast inputs in logical order before borrowing a flat slice. The assertion checks the wrapper’s own contiguous-storage invariant. |
| `Result/?` | Preserves TensorError shape, axis and overflow errors. |
| `checked element_count` | Detects overflowing output shapes even when the input has zero elements. |
| `Vec::clear` and `extend` | Reuse capacity when gathering successive strided lanes. This lets the reduction pass each lane to the same slice-based sum used elsewhere. |

Indexing Tensor::get for every scalar would repeat coordinate checks. Borrowing underlying storage directly would confuse physical order with logical order. Packing/materialization costs remain part of tensor-level calls. See [Borrowed layout helpers](/course/part-5/theory/01-how-a-cpu-works#rust-kernels), [Logical partitioning](/course/part-5/theory/08-work-partitioning#disjoint-slices).

::: code-group

```rust [crates/deriva-cpu/src/layout.rs]
//! Turning tensors into contiguous pieces of work.

use deriva_tensor::shape::element_count;
use deriva_tensor::{Tensor, TensorError, broadcast_shapes};

/// Elements per unit of work: 32 KiB of `f64`.
///
/// Reductions cut their input at multiples of this number and nowhere else.
/// Arithmetic grouping is fixed; compiler/platform floating-point behavior still matters.
pub const CHUNK: usize = 4096;

/// The elements of a contiguous tensor.
pub(crate) fn elements(t: &Tensor) -> &[f64] {
    t.as_slice().expect("callers pass a contiguous tensor")
}

/// Wraps values computed for every element of `like`.
pub(crate) fn rebuild(values: Vec<f64>, like: &Tensor) -> Tensor {
    Tensor::from_vec(values, like.shape()).expect("one value per element")
}

/// Broadcasts two tensors to one shape and makes both contiguous.
pub(crate) fn pair(
    a: &Tensor,
    b: &Tensor,
    op: &'static str,
) -> Result<(Tensor, Tensor), TensorError> {
    let shape = broadcast_shapes(op, a.shape(), b.shape())?;
    let contiguous = |t: &Tensor| Ok(t.broadcast_to(&shape)?.to_contiguous());
    Ok((contiguous(a)?, contiguous(b)?))
}

/// The lanes of a contiguous tensor along one axis.
pub(crate) struct Lanes<'a> {
    values: &'a [f64],
    size: usize,
    inner: usize,
    /// The shape that is left once the axis is removed.
    pub shape: Vec<usize>,
    /// The number of lanes.
    pub count: usize,
}

impl<'a> Lanes<'a> {
    pub fn new(t: &'a Tensor, axis: usize) -> Result<Self, TensorError> {
        if axis >= t.rank() {
            return Err(TensorError::AxisOutOfRange {
                axis,
                rank: t.rank(),
            });
        }
        let mut shape = t.shape().to_vec();
        let size = shape.remove(axis);
        let count = element_count(&shape)?;
        // With no lanes nothing is read, so the step between elements is moot.
        let inner = if count == 0 {
            1
        } else {
            shape[axis..].iter().product()
        };
        Ok(Self {
            values: elements(t),
            size,
            inner,
            shape,
            count,
        })
    }

    /// Copies lane number `index` (in row-major order) into `buffer`.
    pub fn read(&self, index: usize, buffer: &mut Vec<f64>) {
        let (outer, position) = (index / self.inner, index % self.inner);
        let start = outer * self.size * self.inner + position;
        buffer.clear();
        buffer.extend((0..self.size).map(|k| self.values[start + k * self.inner]));
    }
}
```

:::

## Step 5 — `src/sequential.rs` {#step-5-src-sequential-rs}

Make one-thread references with a stated reduction tree.

| Primitive | Why here |
| --- | --- |
| `chunks(CHUNK)` | Fixes cut positions independently of thread count. |
| `pairwise_sum` | Uses the earlier tested reduction routine inside chunks and over partials. |
| `Vec::resize` and indexed setup in the test | Put a large value at index zero and put all the ones in a separate chunk. The two groups have known partial sums and distinguish chunking from a left fold. |
| `enumerate` | Maps each output index to its logical lane. |
| `EmptyReduction` | Keep the empty sum identity separate from an undefined mean or maximum. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |
| `to_contiguous`, `pair` and `rebuild` | Share the layout rules with later schedules and return one owned result value for each logical element. [CPU kernel boundary](/course/part-5/theory/01-how-a-cpu-works#rust-kernels) |

A single left fold would change the rounding path and would give the later parallel version a serial chain of additions to reproduce. A fixture with the large value last would let the left fold add all the ones exactly before reaching it. With the large value first, every direct addition of one is absorbed. The chunked path can add the separately accumulated ones in one step. Calling the whole-array tensor sum would reuse an existing routine but lose the fixed chunk cuts the later schedule needs. For an axis sum, a direct strided reducer could avoid copying each lane into scratch at the cost of implementing and checking that reducer’s addition tree. [Fixed trees and axis reductions](/course/part-5/theory/07-data-parallelism#reductions)

::: code-group

```rust [crates/deriva-cpu/src/sequential.rs]
//! One thread, plain loops. The reference that defines every result.

use deriva_tensor::summation::pairwise_sum;
use deriva_tensor::{Tensor, TensorError};

use crate::kernels;
use crate::layout::{CHUNK, Lanes, elements, pair, rebuild};

/// Applies `f` to every element.
pub fn map<F>(t: &Tensor, f: F) -> Tensor
where
    F: Fn(f64) -> f64,
{
    let t = t.to_contiguous();
    let mut out = vec![0.0; t.len()];
    kernels::map_into(&mut out, elements(&t), f);
    rebuild(out, &t)
}

/// Applies `f` to matching elements after broadcasting. `op` names the
/// operation in errors.
///
/// # Errors
///
/// [`TensorError::ShapeMismatch`] if the shapes cannot be broadcast together,
/// or [`TensorError::SizeOverflow`].
pub fn zip_with<F>(a: &Tensor, b: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
where
    F: Fn(f64, f64) -> f64,
{
    let (a, b) = pair(a, b, op)?;
    let mut out = vec![0.0; a.len()];
    kernels::zip_into(&mut out, elements(&a), elements(&b), f);
    Ok(rebuild(out, &a))
}

/// The sum: pairwise inside each chunk of [`CHUNK`] elements, then pairwise
/// over the chunk sums. Zero for an empty tensor.
pub fn sum(t: &Tensor) -> f64 {
    let t = t.to_contiguous();
    let partials: Vec<f64> = elements(&t).chunks(CHUNK).map(pairwise_sum).collect();
    pairwise_sum(&partials)
}

/// The mean of all elements.
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if there are none.
pub fn mean(t: &Tensor) -> Result<f64, TensorError> {
    if t.is_empty() {
        return Err(TensorError::EmptyReduction { op: "mean" });
    }
    Ok(sum(t) / t.len() as f64)
}

/// The largest element, or NaN if any element is NaN.
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if there are no elements.
pub fn max(t: &Tensor) -> Result<f64, TensorError> {
    if t.is_empty() {
        return Err(TensorError::EmptyReduction { op: "max" });
    }
    Ok(kernels::max_of(elements(&t.to_contiguous())))
}

/// Sums along one axis, which is removed from the shape.
///
/// # Errors
///
/// [`TensorError::AxisOutOfRange`], or [`TensorError::SizeOverflow`] if the
/// result's shape is too large.
pub fn sum_axis(t: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let t = t.to_contiguous();
    let lanes = Lanes::new(&t, axis)?;
    let mut lane = Vec::new();
    let mut out = vec![0.0; lanes.count];
    for (index, slot) in out.iter_mut().enumerate() {
        lanes.read(index, &mut lane);
        *slot = pairwise_sum(&lane);
    }
    Tensor::from_vec(out, &lanes.shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_tensor_sums_to_zero_and_has_no_mean_or_maximum() {
        let t = Tensor::zeros(&[2, 0]).unwrap();
        assert_eq!(sum(&t), 0.0);
        assert_eq!(mean(&t), Err(TensorError::EmptyReduction { op: "mean" }));
        assert_eq!(max(&t), Err(TensorError::EmptyReduction { op: "max" }));
        assert_eq!(map(&t, f64::exp).shape(), &[2, 0]);
    }

    #[test]
    fn chunk_sums_keep_small_values_apart_from_large_ones() {
        // A left fold absorbs each one into 1e16. The second chunk adds its
        // ones first, so their sum survives the final addition.
        let mut values = vec![0.0; CHUNK];
        values[0] = 1e16;
        values.resize(2 * CHUNK, 1.0);
        assert_eq!(sum(&Tensor::vector(&values)), 1e16 + CHUNK as f64);
    }

    #[test]
    fn the_cut_is_at_chunk_and_nowhere_else() {
        // 1e16 + 1 rounds to 1e16, so the place of the cut is visible.
        let mut values = vec![0.0; 2 * CHUNK];
        values[CHUNK - 1] = 1e16;
        values[CHUNK] = 1.0;
        values[CHUNK + 1] = 1.0;
        assert_eq!(sum(&Tensor::vector(&values)), 1e16 + 2.0);
    }
}
```

:::

## Step 6 — `tests/support/mod.rs` {#step-6-tests-support-mod-rs}

Generate repeatable finite, rounding-sensitive inputs and compare shape plus values.

| Primitive | Why here |
| --- | --- |
| `wrapping_add/wrapping_mul` | Explicit modulo-2^64 arithmetic keeps the seeded generator independent of debug overflow checks. |
| `shifts/xor` | Mix bits deterministically; this is test data, not cryptography. |
| `>>11 and division by 2^53` | Converts exactly representable 53-bit integers to a reproducible unit interval. |
| `powi` | Scales by powers of two to expose cancellation across magnitudes. |
| `to_bits` and `is_nan` | Check exact representations for finite values, including signed zeros, and compare NaNs by classification. Check shapes before zipping so a size difference cannot be hidden by iterator truncation. |
| `#[track_caller]` and `enumerate` | Report the location of the test that used the helper and the mismatching element index. |

All-ones data can hide rounding changes because the running totals can be exact. A property-testing framework could generate and shrink failures, but these tests already choose the dimensions around specific kernel boundaries and can replay each failure from a fixed seed. Ordinary tensor equality would miss a flipped zero sign and fail on matching NaN classifications. [Rust test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives)

::: code-group

```rust [crates/deriva-cpu/tests/support/mod.rs]
//! Reproducible data whose sums and products really round.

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

    /// Values in -1..1 multiplied by powers of two from 2^-8 to 2^7.
    pub fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                let unit = (self.bits() >> 11) as f64 / (1u64 << 53) as f64;
                let exponent = (self.bits() % 16) as i32 - 8;
                (2.0 * unit - 1.0) * 2f64.powi(exponent)
            })
            .collect()
    }

    /// A tensor of such values.
    pub fn tensor(&mut self, shape: &[usize]) -> Tensor {
        let count = shape.iter().product();
        Tensor::from_vec(self.values(count), shape).unwrap()
    }
}

/// Asserts the same shape and the same bits; any NaN equals any NaN.
#[track_caller]
pub fn assert_same(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (x, y)) in actual.iter().zip(expected.iter()).enumerate() {
        let same = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        assert!(same, "element {i}: {x:e} is not {y:e}");
    }
}
```

:::

## Step 7 — `tests/sequential.rs` {#step-7-tests-sequential-rs}

Use public operations to check logical order, validation and the numerical contract against the Part III tensor API.

| Primitive | Why this file uses it |
| --- | --- |
| `transpose`, `permute` and a broadcast row | Make input positions differ from physical order, then check that mapping, zipping and all-axis summation still follow the logical view. [Map and zip](/course/part-5/theory/07-data-parallelism#map-and-zip) |
| `EPSILON` and summed magnitudes | Compare two finite sums within a bound for these fixtures because the CPU sum and the tensor sum group additions differently. [Reduction trees](/course/part-5/theory/07-data-parallelism#reductions) |
| `matches!(..., Err(TensorError::...))` | Check the error kind for a scalar axis and for a zero-sized input whose reduced output overflows. |
| Boundary NaN injection and `item().unwrap()` | Place NaNs on both sides of chunk cuts and in the short tail. After removing the only axis of a vector, the result must be scalar before the test checks its NaN classification. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |

A same-shape-only test with contiguous inputs could pass even if a kernel read a transpose in backing-store order. An exact whole-sum comparison with the tensor crate would treat expected rounding from different addition trees as a failure. The tests still compare element-wise and axis results with the stricter shared helper where the operations use the same arithmetic.

::: code-group

```rust [crates/deriva-cpu/tests/sequential.rs]
//! The reference itself is checked against deriva-tensor.

mod support;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::sequential;
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const SIZES: [usize; 7] = [0, 1, 31, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK + 77];

#[test]
fn map_and_zip_match_the_tensor_methods() {
    let mut random = Random(1);
    for n in SIZES {
        let (a, b) = (random.tensor(&[n]), random.tensor(&[n]));
        assert_same(&sequential::map(&a, f64::tanh), &a.map(f64::tanh));
        let product = sequential::zip_with(&a, &b, "mul", |x, y| x * y).unwrap();
        assert_same(&product, &a.try_mul(&b).unwrap());
    }
}

#[test]
fn views_and_broadcasts_match_too() {
    let mut random = Random(2);
    let a = random.tensor(&[7, 5]).transpose(0, 1).unwrap();
    let row = random.tensor(&[7]);
    assert_same(&sequential::map(&a, f64::exp), &a.map(f64::exp));
    let shifted = sequential::zip_with(&a, &row, "sub", |x, y| x - y).unwrap();
    assert_same(&shifted, &a.try_sub(&row).unwrap());
    assert!(matches!(
        sequential::zip_with(&a, &Tensor::arange(4), "sub", |x, y| x - y),
        Err(TensorError::ShapeMismatch { op: "sub", .. })
    ));
}

#[test]
fn sums_stay_within_the_rounding_bound_of_the_tensor_sum() {
    let mut random = Random(3);
    for n in SIZES {
        let t = random.tensor(&[n]);
        let magnitude: f64 = t.iter().map(f64::abs).sum();
        // Each sum makes fewer than 64 roundings per element.
        let bound = 64.0 * f64::EPSILON * magnitude;
        assert!((sequential::sum(&t) - t.sum()).abs() <= bound);
    }
}

#[test]
fn means_and_maxima() {
    let mut random = Random(4);
    let t = random.tensor(&[CHUNK + 5]);
    assert_eq!(
        sequential::mean(&t).unwrap(),
        sequential::sum(&t) / t.len() as f64
    );
    assert_eq!(sequential::max(&t), t.max());
    let view = random.tensor(&[3, 4]).transpose(0, 1).unwrap();
    assert_eq!(sequential::max(&view), view.max());
    assert_eq!(
        sequential::sum(&view),
        sequential::sum(&view.to_contiguous())
    );
}

#[test]
fn axis_sums_match_on_every_axis() {
    let t = Random(5).tensor(&[3, 4, 5]);
    for view in [t.clone(), t.permute(&[2, 0, 1]).unwrap()] {
        for axis in 0..3 {
            let expected = view.sum_axis(axis, false).unwrap();
            assert_same(&sequential::sum_axis(&view, axis).unwrap(), &expected);
        }
    }
}

#[test]
fn axis_sums_of_unusual_shapes() {
    for shape in [vec![2, 0], vec![0, 2], vec![0, 3, 0], vec![4]] {
        let t = Tensor::ones(&shape).unwrap();
        for axis in 0..shape.len() {
            let expected = t.sum_axis(axis, false).unwrap();
            assert_same(&sequential::sum_axis(&t, axis).unwrap(), &expected);
        }
    }
    assert!(matches!(
        sequential::sum_axis(&Tensor::scalar(1.0), 0),
        Err(TensorError::AxisOutOfRange { axis: 0, rank: 0 })
    ));
    let huge = Tensor::zeros(&[usize::MAX, 0, 2]).unwrap();
    assert!(matches!(
        sequential::sum_axis(&huge, 1),
        Err(TensorError::SizeOverflow { .. })
    ));
    // The result's count fits in usize, but its f64s would not fit in memory.
    let wide = Tensor::zeros(&[0, usize::MAX / 8]).unwrap();
    assert!(matches!(
        sequential::sum_axis(&wide, 0),
        Err(TensorError::SizeOverflow { .. })
    ));
}

#[test]
fn nan_survives_every_operation_at_every_chunk_boundary() {
    let n = 2 * CHUNK + 3;
    for at in [0, CHUNK - 1, CHUNK, 2 * CHUNK, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        assert!(sequential::sum(&t).is_nan());
        assert!(sequential::mean(&t).unwrap().is_nan());
        assert!(sequential::max(&t).unwrap().is_nan());
        assert!(
            sequential::map(&t, |x| x * 2.0)
                .get(&[at])
                .unwrap()
                .is_nan()
        );
        assert!(
            sequential::sum_axis(&t, 0)
                .unwrap()
                .item()
                .unwrap()
                .is_nan()
        );
    }
}
```

:::

## Step 8 — `examples/cpu_sequential.rs` {#step-8-examples-cpu-sequential-rs}

Inspect logical tensor operations on a small matrix, then compare floating-point grouping and NaN behavior on controlled inputs.

| Primitive | Why this file uses it |
| --- | --- |
| `reshape`, `map`, `zip_with` and `sum_axis` | Give the same six values a visible row and column structure, then show independent mapping, row broadcasting and one sum per column. [Map and zip](/course/part-5/theory/07-data-parallelism#map-and-zip) |
| `vec![0.1; n]` and the four sum calls | Hold the addends fixed across the left-to-right, eight-lane, whole-slice pairwise and fixed-chunk routines. Repeated binary approximations to 0.1 can round differently under these groupings. [Accumulator order](/course/part-5/theory/05-simd#accumulators) |
| `fold(0.0, f64::max)` | Apply the alternative maximum to the same positive finite inputs and NaN used by the public reductions. The contrasting output exposes the hidden NaN. [Reduction policies](/course/part-5/theory/07-data-parallelism#reduction-policy) |
| `Result<(), TensorError>` and `?` | Let failures in reshape, broadcasting and scalar or axis reductions reach the executable caller with the tensor error type. |

Printing just the chunked sum would give one decimal to inspect without showing how much the grouping matters. Small integer inputs can make these sums agree exactly when every intermediate addition is representable. The repeated tenths make rounding observable without changing inputs between methods.

::: code-group

```rust [crates/deriva-cpu/examples/cpu_sequential.rs]
//! The sequential reference, and why the grouping of a sum is visible.
//!
//! Theory: Part V theory lessons 1, 5, 7 and 8.
//! Run with: `cargo run --example cpu_sequential`
//! Experiment: change the number of copies and predict which sums agree.

use deriva_cpu::{kernels, layout::CHUNK, sequential};
use deriva_tensor::summation::{naive_sum, pairwise_sum};
use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let t = Tensor::arange(6).reshape(&[2, 3])?;
    println!("t =\n{t}");
    println!("t * t =\n{}", sequential::map(&t, |x| x * x));
    let row = Tensor::vector(&[10.0, 20.0, 30.0]);
    let shifted = sequential::zip_with(&t, &row, "add", |x, y| x + y)?;
    println!("t + [10, 20, 30] =\n{shifted}");
    println!("sum of columns = {}", sequential::sum_axis(&t, 0)?);
    println!(
        "sum {}, mean {}, max {}",
        sequential::sum(&t),
        sequential::mean(&t)?,
        sequential::max(&t)?
    );

    let n = 1_000_000;
    let tenths = vec![0.1; n];
    println!("\none million times 0.1, chunk = {CHUNK}");
    println!("left to right  {}", naive_sum(&tenths));
    println!("eight lanes    {}", kernels::sum_lanes(&tenths));
    println!("pairwise       {}", pairwise_sum(&tenths));
    println!(
        "chunked        {}",
        sequential::sum(&Tensor::vector(&tenths))
    );

    let hidden = Tensor::vector(&[1.0, f64::NAN, 2.0]);
    println!("\nsum with a NaN: {}", sequential::sum(&hidden));
    println!("max with a NaN: {}", sequential::max(&hidden)?);
    println!(
        "f64::max folds it away: {}",
        hidden.iter().fold(0.0, f64::max)
    );
    Ok(())
}
```

:::

## Run and inspect

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p deriva-cpu
cargo run --quiet --example cpu_sequential
```

Expect these summaries from `cargo test -p deriva-cpu`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

Compare the example’s output with the reference below.

::: code-group

```text [Output of: cargo run --quiet --example cpu_sequential]
t =
[[0, 1, 2],
 [3, 4, 5]]
t * t =
[[0, 1, 4],
 [9, 16, 25]]
t + [10, 20, 30] =
[[10, 21, 32],
 [13, 24, 35]]
sum of columns = [3, 5, 7]
sum 15, mean 2.5, max 5

one million times 0.1, chunk = 4096
left to right  100000.00000133288
eight lanes    100000.00000022353
pairwise       100000.00000000006
chunked        100000.00000000009

sum with a NaN: NaN
max with a NaN: NaN
f64::max folds it away: 2
```

:::

## Experiments

Predict before running: replace `CHUNK` with 3 and compare the million-tenths sums; which grouping changed? Record the input, prediction, actual result and explanation in your journal.

## Common mistakes and debugging

`zip` silently stops at the shorter input; the assertions are part of the contract. A transposed tensor cannot be read through a contiguous slice until normalized. Do not replace NaN-aware maximum with `f64::max`.

## Completion criteria

- [ ] Paste every complete file and run the commands.
- [ ] Explain each primitive in the tables and the rejected alternative.
- [ ] Predict and check a remainder, empty input and nonfinite case.
- [ ] State what the numerical contract guarantees and what was only measured.

## Next

Continue to [Parallel Tensor Operations](/course/part-5/implementation/02-parallel-tensor-operations).

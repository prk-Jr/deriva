---
track: implementation
lesson: Part V · Implementation lesson 4
status: available
prerequisites:
  - text: Cache Hierarchy
    link: /course/part-5/theory/03-cache-hierarchy
  - text: SIMD
    link: /course/part-5/theory/05-simd
  - text: Rayon
    link: /course/part-5/theory/10-rayon#indexed-order
  - text: BLAS
    link: /course/part-5/theory/11-blas#packing
companions:
  - text: BLAS
    link: /course/part-5/theory/11-blas#packing
---

# Optimized Matrix Multiplication

<LessonMeta />

## Learning objective

Inspect locality, blocking and panel packing while keeping increasing inner-index additions for every real output.

## Before you start

Complete Parts I–IV in the same learner workspace. Paste each file below in full; do not create engine files in the course repository. Use the workspace toolchain and Cargo from the earlier lessons.

| Required theory | Why now |
| --- | --- |
| [Cache Hierarchy](/course/part-5/theory/03-cache-hierarchy) | Explain row reuse, cache blocks and the cost of packing. |
| [SIMD](/course/part-5/theory/05-simd) | Independent accumulator lanes expose arithmetic without promising SIMD instructions. |
| [Rayon](/course/part-5/theory/10-rayon#indexed-order) | Explain indexed order, pool reuse and task-local scratch. |
| [BLAS](/course/part-5/theory/11-blas#packing) | Relate scalar GEMM, blocking and packed panels to the BLAS interface. |

## What you will build

Overview only: the files below extend `crates/deriva-cpu/`. The public API is `matmul::{Method, matmul, matmul_with}` and the checked public packing helpers.

```text
crates/deriva-cpu/
  src/lib.rs
  src/packing.rs
  src/matmul.rs
  tests/packing_contract.rs
  tests/matmul.rs
  examples/cpu_matmul.rs
```

Each real result starts at positive zero and receives products in increasing inner index. Packing pads missing output rows and columns. Those padded cells can encounter infinity times zero and are discarded. The reduction uses the exact depth to avoid extra multiply-adds. Rank, inner-shape and output-overflow checks precede allocation. The next lesson measures these methods.

`MC = 64` sets the row-block height in both blocked and packed schedules. The teaching `blocked` loops also reuse that constant for the output-column block width, which Goto/BLIS terminology calls `NC`. The packed schedules have no outer `NC` loop. Within each `KC` depth block, they pack all output columns into the B panel, then split that output into independent row blocks. This keeps the loop nest small at the cost of a larger B panel for wide outputs. See the separately tiled column, depth and row loops in [the BLIS matrix-multiplication study](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf).

`ParallelPacked` has $\lceil m/\mathrm{MC}\rceil$ independent row blocks in each depth pass. The passes execute in sequence to retain summation order. At $96\times96$, only two blocks can run concurrently, even in a four-worker pool.

## Step 1 — `src/lib.rs` {#step-1-src-lib-rs}

Add the public matrix multiplication schedules and panel routines to the crate index. [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

| Primitive | Why this file uses it |
| --- | --- |
| `pub mod matmul` and `pub mod packing` | Give tensor callers a path for complete matrix products and let examples and tests inspect packed slices and kernel validation through a separate path. [Packed panels](/course/part-5/theory/11-blas#packing) |
| Crate `//!` docs and retained sum doctest | Keep the existing numerical policy visible and continue checking the sequential reduction entry point with doctests. [Integration tests and doctests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

Putting panel packing inside a private matrix multiplication module would prevent integration tests from calling its validation paths directly. Flattening the packing and tensor functions into root re-exports would place low-level slice operations next to validated tensor operations without their module names to signal the boundary.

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
pub mod matmul;
pub mod packing;
pub mod parallel;
pub mod reductions;
pub mod scoped;
pub mod sequential;
```

:::

## Step 2 — `src/packing.rs` {#step-2-src-packing-rs}

Lay out small panels for a portable 4 by 8 accumulator tile.

| Primitive | Why here |
| --- | --- |
| `Vec::clear/resize` | Reuses capacity while zeroing padding. |
| `checked_mul` | Rejects padded panel size overflow before allocation. |
| `chunks_exact_mut` | Addresses complete padded strips; empty panels return before a zero-size chunk. |
| `[[f64; NR]; MR]` | Fixed-size stack accumulator keeps tile dimensions visible. |
| `let mut sums = *tile` and `#[inline]` | Start from the existing partial output when processing another depth block. Suggest inlining the small kernel without depending on the compiler to do it. |
| Length assertions before `chunks_exact` and `zip` | Prevent either a partial strip or unequal depths from being silently dropped. |

Handling short output tiles entirely inside the kernel would require bounds or tail logic in its accumulation loops. Zero padding keeps those loops fixed, and the caller copies back only real output positions. Padding the depth on both sides with zeros would add extra `0.0 * 0.0` terms. With accumulators starting at positive zero, these terms preserve the value, zero sign and NaN classification. Extra depth steps would still waste multiply-adds. If one panel's depth padding were stale or missing, an extra step could mix zero with infinity and introduce a NaN into a real cell. The kernel visits exactly the real depth entries in order. Allocating a new panel vector for every call would make allocation part of each packing operation. [Packed panels](/course/part-5/theory/11-blas#packing), [Portable accumulator lanes](/course/part-5/theory/05-simd)

::: code-group

```rust [crates/deriva-cpu/src/packing.rs]
//! Packed panels and the small kernel at the centre of a fast matrix product.

/// Rows of the result that the kernel computes at once.
pub const MR: usize = 4;

/// Columns of the result that the kernel computes at once.
pub const NR: usize = 8;

/// Copies the block of `rows` rows and `cols` columns at the start of `a`
/// (whose rows are `stride` apart) into strips of [`MR`] rows.
///
/// Inside a strip the elements of one column are next to each other, and the
/// columns follow in order. Missing rows of the last strip are zeros.
///
/// # Panics
///
/// If `a` does not hold the block, or the padded size overflows.
pub fn pack_rows(out: &mut Vec<f64>, a: &[f64], stride: usize, rows: usize, cols: usize) {
    out.clear();
    if rows == 0 || cols == 0 {
        return;
    }
    let size = rows
        .div_ceil(MR)
        .checked_mul(MR)
        .and_then(|n| n.checked_mul(cols))
        .expect("packed panel size overflow");
    out.resize(size, 0.0);
    for (strip, first) in out.chunks_exact_mut(MR * cols).zip((0..rows).step_by(MR)) {
        for r in 0..MR.min(rows - first) {
            let start = (first + r) * stride;
            let row = &a[start..start + cols];
            for (column, &x) in strip.chunks_exact_mut(MR).zip(row) {
                column[r] = x;
            }
        }
    }
}

/// Copies `rows` complete rows of `b`, each `cols` long, into strips of
/// [`NR`] columns.
///
/// Inside a strip the elements of one row are next to each other, and the rows
/// follow in order. Missing columns of the last strip are zeros.
///
/// # Panics
///
/// If `b` does not hold the rows, or the padded size overflows.
pub fn pack_columns(out: &mut Vec<f64>, b: &[f64], rows: usize, cols: usize) {
    out.clear();
    if rows == 0 || cols == 0 {
        return;
    }
    let size = cols
        .div_ceil(NR)
        .checked_mul(NR)
        .and_then(|n| n.checked_mul(rows))
        .expect("packed panel size overflow");
    out.resize(size, 0.0);
    for (strip, first) in out.chunks_exact_mut(NR * rows).zip((0..cols).step_by(NR)) {
        let width = NR.min(cols - first);
        for (p, row) in strip.chunks_exact_mut(NR).enumerate() {
            let start = p * cols + first;
            row[..width].copy_from_slice(&b[start..start + width]);
        }
    }
}

/// Adds one packed strip of `a` times one packed strip of `b` to `tile`.
///
/// Every element of the tile receives its products one at a time, in order,
/// exactly as the textbook loops would add them.
///
/// # Panics
///
/// If packed lengths are not complete strips of equal depth.
#[inline]
pub fn kernel(tile: &mut [[f64; NR]; MR], a: &[f64], b: &[f64]) {
    assert!(
        a.len() % MR == 0 && b.len() % NR == 0 && a.len() / MR == b.len() / NR,
        "packed kernel lengths"
    );
    let mut sums = *tile;
    for (a_column, b_row) in a.chunks_exact(MR).zip(b.chunks_exact(NR)) {
        for (row, &x) in sums.iter_mut().zip(a_column) {
            for (sum, &y) in row.iter_mut().zip(b_row) {
                *sum += x * y;
            }
        }
    }
    *tile = sums;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_packed_column_by_column_and_padded() {
        // A 5 by 2 block inside a matrix with rows 3 apart.
        let a: Vec<f64> = (0..15).map(f64::from).collect();
        let mut out = vec![9.0; 100];
        pack_rows(&mut out, &a, 3, 5, 2);
        assert_eq!(out[..8], [0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0]);
        assert_eq!(out[8..], [12.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn columns_are_packed_row_by_row_and_padded() {
        // Two rows of 9: one full strip of 8 columns, and one column left over.
        let b: Vec<f64> = (0..18).map(f64::from).collect();
        let mut out = vec![9.0; 100];
        pack_columns(&mut out, &b, 2, 9);
        assert_eq!(out[..8], b[..8]);
        assert_eq!(out[8..16], b[9..17]);
        assert_eq!(out[16..24], [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out[24..], [17.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_kernel_adds_to_what_the_tile_holds() {
        let mut tile = [[100.0; NR]; MR];
        let a: Vec<f64> = (1..=8).map(f64::from).collect();
        let b: Vec<f64> = (1..=16).map(f64::from).collect();
        kernel(&mut tile, &a, &b);
        for r in 0..MR {
            for c in 0..NR {
                let expected = a[r] * b[c] + a[MR + r] * b[NR + c];
                assert_eq!(tile[r][c], 100.0 + expected);
            }
        }
    }

    #[test]
    fn the_kernel_adds_in_order() {
        // (1 + 1e16) - 1e16 is 0; 1 + (1e16 - 1e16) would be 1.
        let mut tile = [[1.0; NR]; MR];
        let mut a = [1e16; 2 * MR];
        a[MR..].fill(-1e16);
        kernel(&mut tile, &a, &[1.0; 2 * NR]);
        assert_eq!(tile, [[0.0; NR]; MR]);
    }
}
```

:::

## Step 3 — `src/matmul.rs` {#step-3-src-matmul-rs}

Compare six schedules for the same rank-two product without connecting a new engine backend.

| Primitive | Why here |
| --- | --- |
| `enum Method` | Makes the experiment explicit and exhaustive. |
| `saturating_mul` | Estimates dispatch work without wrapping; output sizes still use checked element_count. |
| `chunks_exact/par_chunks_exact_mut` | Gives each task complete rows with exclusive ownership. |
| `for_each_init` | Reuses task-local A panel capacity across scheduled work. |
| `step_by/min` | Handles final partial cache blocks. |
| `slices/copy_from_slice` | Copies only real output rows and columns out of padded tiles. |

Splitting work along the inner dimension would give tasks partial values for the same output element. The implementation would need a merge and an explicit policy for the resulting change in addition order. Dividing by output rows gives each task exclusive writes while keeping increasing depth order. Transposing the whole right operand would give each textbook dot product contiguous reads but would require preparing storage for the whole operand. Panel packing prepares strips for reuse across the small kernel’s outputs and is included in end-to-end measurements. The block and tile constants are teaching choices. [Matrix row ownership](/course/part-5/theory/08-work-partitioning#matrix-rows), [Blocking and packing](/course/part-5/theory/11-blas#packing), [Task-local packing](/course/part-5/theory/10-rayon#scratch-buffers)

::: code-group

```rust [crates/deriva-cpu/src/matmul.rs]
//! One matrix product, six ways to compute it.

use deriva_tensor::shape::element_count;
use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::layout::elements;
use crate::packing::{MR, NR, kernel, pack_columns, pack_rows};

/// Output rows per packed block. `blocked` also uses this for its column block width.
pub const MC: usize = 64;

/// Columns of `a`, and rows of `b`, handled at a time.
pub const KC: usize = 256;

/// Below this many multiplications [`matmul`] stays on the calling thread.
pub const PARALLEL_FROM: usize = 64 * 64 * 64;

/// How to compute a product. Each real output receives products in increasing
/// inner-index order. Finite test data agrees bitwise on the tested build;
/// NaN payloads and cross-platform equality are not promised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Loops i, j, p: the definition.
    Textbook,
    /// Loops i, p, j: consecutive memory. The sequential reference.
    Rows,
    /// Loops i, p, j inside tiles of `b`.
    Blocked,
    /// Packed panels and a small kernel.
    Packed,
    /// `Rows`, with the rows of the result shared between threads.
    ParallelRows,
    /// `Packed`, with blocks of rows shared between threads.
    ParallelPacked,
}

impl Method {
    /// Every method, from the simplest to the most elaborate.
    pub const ALL: [Method; 6] = [
        Method::Textbook,
        Method::Rows,
        Method::Blocked,
        Method::Packed,
        Method::ParallelRows,
        Method::ParallelPacked,
    ];
}

/// The product of an `[m, k]` and a `[k, n]` tensor, with a method chosen
/// from the size.
///
/// # Errors
///
/// As [`matmul_with`].
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let (m, k, n) = sizes(a, b)?;
    // Saturating: only the comparison matters, so "too large to count" is fine.
    let work = m.saturating_mul(k).saturating_mul(n);
    let method = if work < PARALLEL_FROM {
        Method::Packed
    } else {
        Method::ParallelPacked
    };
    matmul_with(method, a, b)
}

/// The product of an `[m, k]` and a `[k, n]` tensor by a given method.
///
/// # Errors
///
/// [`TensorError::ShapeMismatch`] unless both tensors have rank 2 and the
/// inner sizes agree, or [`TensorError::SizeOverflow`].
pub fn matmul_with(method: Method, a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let (m, k, n) = sizes(a, b)?;
    let mut c = vec![0.0; element_count(&[m, n])?];
    if k > 0 && !c.is_empty() {
        let (a, b) = (a.to_contiguous(), b.to_contiguous());
        let (a, b) = (elements(&a), elements(&b));
        match method {
            Method::Textbook => textbook(a, b, &mut c, k, n),
            Method::Rows => rows(a, b, &mut c, k, n),
            Method::Blocked => blocked(a, b, &mut c, k, n),
            Method::Packed => packed(a, b, &mut c, k, n, false),
            Method::ParallelRows => parallel_rows(a, b, &mut c, k, n),
            Method::ParallelPacked => packed(a, b, &mut c, k, n, true),
        }
    }
    Tensor::from_vec(c, &[m, n])
}

fn sizes(a: &Tensor, b: &Tensor) -> Result<(usize, usize, usize), TensorError> {
    match (a.shape(), b.shape()) {
        (&[m, k], &[inner, n]) if k == inner => Ok((m, k, n)),
        _ => Err(TensorError::ShapeMismatch {
            op: "matmul",
            left: a.shape().to_vec(),
            right: b.shape().to_vec(),
        }),
    }
}

fn textbook(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (j, c_ij) in c_row.iter_mut().enumerate() {
            for (p, &a_ip) in a_row.iter().enumerate() {
                *c_ij += a_ip * b[p * n + j];
            }
        }
    }
}

/// Adds `scale` times a row of `b` to a row of the result.
fn add_scaled(c: &mut [f64], scale: f64, b: &[f64]) {
    for (c, &b) in c.iter_mut().zip(b) {
        *c += scale * b;
    }
}

fn row_times_matrix(a_row: &[f64], b: &[f64], c_row: &mut [f64], n: usize) {
    for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
        add_scaled(c_row, a_ip, b_row);
    }
}

fn rows(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        row_times_matrix(a_row, b, c_row, n);
    }
}

fn parallel_rows(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    a.par_chunks_exact(k)
        .zip(c.par_chunks_exact_mut(n))
        .for_each(|(a_row, c_row)| row_times_matrix(a_row, b, c_row, n));
}

/// Order i, p, j on tiles of `b` with at most [`KC`] rows and [`MC`] columns,
/// so that the same 128 KiB of `b` is reused for every row of `a`.
fn blocked(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for p0 in (0..k).step_by(KC) {
        let p1 = k.min(p0 + KC);
        for j0 in (0..n).step_by(MC) {
            let j1 = n.min(j0 + MC);
            for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
                for p in p0..p1 {
                    add_scaled(&mut c_row[j0..j1], a_row[p], &b[p * n + j0..p * n + j1]);
                }
            }
        }
    }
}

/// Packs `b` block by block; blocks of rows of the result are then independent
/// tasks, run in parallel or one after the other.
fn packed(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize, parallel: bool) {
    let mut b_packed = Vec::new();
    // Columns p0..p1 of `a` must be finished before the next ones: that keeps
    // the additions into each element in order.
    for p0 in (0..k).step_by(KC) {
        let depth = KC.min(k - p0);
        pack_columns(&mut b_packed, &b[p0 * n..(p0 + depth) * n], depth, n);
        let task = |a_packed: &mut Vec<f64>, (block, c): (usize, &mut [f64])| {
            let rows = c.len() / n;
            pack_rows(a_packed, &a[block * MC * k + p0..], k, rows, depth);
            multiply_block(a_packed, &b_packed, c, depth, n);
        };
        if parallel {
            c.par_chunks_mut(MC * n)
                .enumerate()
                .for_each_init(Vec::new, task);
        } else {
            let mut a_packed = Vec::new();
            for block in c.chunks_mut(MC * n).enumerate() {
                task(&mut a_packed, block);
            }
        }
    }
}

/// Adds packed `a` times packed `b` to the rows of `c`, tile by tile.
fn multiply_block(a: &[f64], b: &[f64], c: &mut [f64], depth: usize, n: usize) {
    for (b_strip, j0) in b.chunks_exact(NR * depth).zip((0..n).step_by(NR)) {
        let width = NR.min(n - j0);
        for (a_strip, c_rows) in a.chunks_exact(MR * depth).zip(c.chunks_mut(MR * n)) {
            let mut tile = [[0.0; NR]; MR];
            for (t, row) in tile.iter_mut().zip(c_rows.chunks_exact(n)) {
                t[..width].copy_from_slice(&row[j0..j0 + width]);
            }
            kernel(&mut tile, a_strip, b_strip);
            for (t, row) in tile.iter().zip(c_rows.chunks_exact_mut(n)) {
                row[j0..j0 + width].copy_from_slice(&t[..width]);
            }
        }
    }
}
```

:::

## Step 4 — `tests/packing_contract.rs` {#step-4-tests-packing-contract-rs}

Check malformed panel sizes, mismatched depths and buffer reuse directly against the public packing API.

| Primitive | Why this file uses it |
| --- | --- |
| `should_panic(expected = "...")` | Require the explicit depth or size message for each checked contract. The short-input fixtures require a panic without constraining its text. · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `usize::MAX` with tiny or empty slices | Exercise padded-size rounding and multiplication overflows without constructing an enormous matrix. |
| A reused `Vec` seeded with `9.0` | Give each empty packing call stale contents to clear. The three dimension pairs exercise zero rows, zero columns and both. |
| `MR`, `NR` and a fixed-size output tile | Construct one depth step on one side of the kernel and pair it with missing or incomplete-depth data on the other. [Panel shape contracts](/course/part-5/theory/11-blas#packing) |

A bare panic assertion could pass when an incidental bounds check fires later, even if the checked-size error contract disappeared. A fresh empty vector would already satisfy `is_empty()` if a packer returned early without clearing it. Seeding and reusing the output makes that bug visible for both packers.

::: code-group

```rust [crates/deriva-cpu/tests/packing_contract.rs]
//! Packing boundary contracts.
use deriva_cpu::packing::{MR, NR, kernel, pack_columns, pack_rows};
#[test]
fn empty_panels_clear_reused_buffers() {
    for (rows, cols) in [(0, 0), (0, 3), (3, 0)] {
        let mut out = vec![9.0];
        pack_rows(&mut out, &[], 0, rows, cols);
        assert!(out.is_empty());
        out.push(9.0);
        pack_columns(&mut out, &[], rows, cols);
        assert!(out.is_empty());
    }
}

#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_mismatched_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR], &[]);
}
#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_partial_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR + 1], &[1.0; NR]);
}
#[test]
#[should_panic(expected = "packed panel size overflow")]
fn packing_overflow_is_explicit() {
    pack_rows(&mut Vec::new(), &[], 1, usize::MAX, 2);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn column_packing_overflow_is_explicit() {
    pack_columns(&mut Vec::new(), &[], usize::MAX, 2);
}

#[test]
#[should_panic(expected = "packed kernel lengths")]
fn kernel_rejects_partial_b_depth() {
    kernel(&mut [[0.0; NR]; MR], &[1.0; MR], &[1.0; NR + 1]);
}

#[test]
#[should_panic]
fn row_packing_rejects_short_input() {
    pack_rows(&mut Vec::new(), &[1.0], 2, 2, 2);
}

#[test]
#[should_panic]
fn column_packing_rejects_short_input() {
    pack_columns(&mut Vec::new(), &[1.0], 2, 2);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn column_padding_roundup_overflow_is_explicit() {
    pack_columns(&mut Vec::new(), &[], 1, usize::MAX);
}

#[test]
#[should_panic(expected = "packed panel size overflow")]
fn row_panel_product_overflow_is_explicit() {
    pack_rows(&mut Vec::new(), &[], 0, 1, usize::MAX);
}
```

:::

## Step 5 — `tests/matmul.rs` {#step-5-tests-matmul-rs}

Check every public schedule against Part III's matrix product, across panel boundaries, invalid shapes and nonfinite data.

| Primitive | Why this file uses it |
| --- | --- |
| `Method::ALL` and `assert_same` | Apply one reference comparison to all six methods and to the automatic selector. The helper checks shape and finite bit patterns and compares NaNs by classification. [Test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives) |
| Seeded `Random` and dimensions around `MR`, `NR`, `MC` and `KC` | Exercise addition rounding, partial tiles and short cache blocks. [Packing and order](/course/part-5/theory/11-blas#packing) |
| `transpose`, `broadcast_to` and `matches!` | Exercise logical-order normalization and distinguish an overflowing output shape from ordinary shape mismatches. |
| `ThreadPoolBuilder` and `install` | Compare both parallel methods against the row-wise result for several explicit pool sizes. [Custom pools](/course/part-5/theory/10-rayon#pools) |

Testing only exact multiples of the tile sizes could miss a dropped last row or column. Testing only finite inputs would let a zero-skipping shortcut pass when multiplying by zero even if it also hid NaN. The NaN and infinity fixtures check that input arithmetic remains visible while padded output positions stay outside the returned tensor.

::: code-group

```rust [crates/deriva-cpu/tests/matmul.rs]
//! Every method must reproduce deriva-tensor's product, bit for bit.

mod support;

use deriva_cpu::matmul::{KC, MC, Method, PARALLEL_FROM, matmul, matmul_with};
use deriva_cpu::packing::{MR, NR};
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

fn every_method(a: &Tensor, b: &Tensor) {
    let expected = a.matmul(b).unwrap();
    for method in Method::ALL {
        assert_same(&matmul_with(method, a, b).unwrap(), &expected);
    }
    assert_same(&matmul(a, b).unwrap(), &expected);
}

#[test]
fn all_methods_agree_around_every_kernel_boundary() {
    let mut random = Random(31);
    for m in [1, MR - 1, MR, MR + 1, 2 * MR + 3] {
        for n in [1, NR - 1, NR, NR + 1, 2 * NR + 5] {
            for k in [1, 2, 9] {
                every_method(&random.tensor(&[m, k]), &random.tensor(&[k, n]));
            }
        }
    }
}

#[test]
fn all_methods_agree_around_every_block_boundary() {
    let mut random = Random(32);
    for (m, k, n) in [
        (MC - 1, KC, 9),
        (MC, KC + 1, MC),
        (MC + 1, KC - 1, MC + 1),
        (2 * MC + 5, 2 * KC + 3, 2 * MC + 7),
    ] {
        every_method(&random.tensor(&[m, k]), &random.tensor(&[k, n]));
    }
}

#[test]
fn parallel_methods_do_not_depend_on_the_pool() {
    let mut random = Random(33);
    let a = random.tensor(&[3 * MC + 1, KC + 7]);
    let b = random.tensor(&[KC + 7, 45]);
    let expected = matmul_with(Method::Rows, &a, &b).unwrap();
    for threads in [1, 2, 3, 4, 8] {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(|| {
            for method in [Method::ParallelRows, Method::ParallelPacked] {
                assert_same(&matmul_with(method, &a, &b).unwrap(), &expected);
            }
        });
    }
}

#[test]
fn views_are_accepted() {
    let mut random = Random(34);
    let a = random.tensor(&[20, 70]).transpose(0, 1).unwrap();
    let b = random.tensor(&[30]).broadcast_to(&[20, 30]).unwrap();
    every_method(&a, &b);
}

#[test]
fn both_sides_of_the_threshold_agree() {
    let mut random = Random(35);
    for n in [63, 64] {
        assert_eq!(n * n * n < PARALLEL_FROM, n == 63);
        every_method(&random.tensor(&[n, n]), &random.tensor(&[n, n]));
    }
}

#[test]
fn zero_sized_matrices_follow_the_definition() {
    for (m, k, n) in [(2, 0, 3), (0, 2, 3), (2, 3, 0), (0, 0, 0)] {
        every_method(
            &Tensor::zeros(&[m, k]).unwrap(),
            &Tensor::zeros(&[k, n]).unwrap(),
        );
    }
}

#[test]
fn wrong_shapes_are_errors_for_every_method() {
    let a = Tensor::zeros(&[2, 3]).unwrap();
    let wrong = Err(TensorError::ShapeMismatch {
        op: "matmul",
        left: vec![2, 3],
        right: vec![2, 3],
    });
    assert_eq!(matmul(&a, &a), wrong);
    for method in Method::ALL {
        assert_eq!(matmul_with(method, &a, &a), wrong);
        assert!(matmul_with(method, &a, &Tensor::arange(3)).is_err());
        assert!(matmul_with(method, &Tensor::scalar(1.0), &a).is_err());
    }
    let tall = Tensor::zeros(&[usize::MAX, 0]).unwrap();
    let wide = Tensor::zeros(&[0, 2]).unwrap();
    assert!(matches!(
        matmul(&tall, &wide),
        Err(TensorError::SizeOverflow { .. })
    ));
    // m * n fits in usize, but m * n f64s would not fit in memory.
    let tall = Tensor::zeros(&[usize::MAX / 8, 0]).unwrap();
    let wide = Tensor::zeros(&[0, 1]).unwrap();
    assert!(matches!(
        matmul(&tall, &wide),
        Err(TensorError::SizeOverflow { .. })
    ));
    for method in Method::ALL {
        assert!(matches!(
            matmul_with(method, &tall, &wide),
            Err(TensorError::SizeOverflow { .. })
        ));
    }
}

#[test]
fn nan_is_hidden_neither_by_zeros_nor_by_packing() {
    let (m, k, n) = (MR + 1, 5, NR + 1);
    let zeros = Tensor::zeros(&[k, n]).unwrap();
    for at in 0..m * k {
        let mut values = vec![1.0; m * k];
        values[at] = f64::NAN;
        let a = Tensor::from_vec(values, &[m, k]).unwrap();
        every_method(&a, &zeros);
        for method in Method::ALL {
            let c = matmul_with(method, &a, &zeros).unwrap();
            let nans = c.iter().filter(|x| x.is_nan()).count();
            assert_eq!(nans, n, "{method:?}: one whole row is NaN");
        }
    }
    // The padding of a strip is zero; infinity times it must not leak out.
    let infinite = Tensor::full(&[m, k], f64::INFINITY).unwrap();
    every_method(&infinite, &Tensor::ones(&[k, n]).unwrap());
}
```

:::

## Step 6 — `examples/cpu_matmul.rs` {#step-6-examples-cpu-matmul-rs}

Print physical panel storage for small matrices, then compare the six complete schedules on a shared product.

| Primitive | Why this file uses it |
| --- | --- |
| `pack_rows`, `pack_columns` and `chunks` | Reuse the same destination vector, then print each complete physical strip with its padding. The six-row and ten-column fixtures make each packer's final strip incomplete before padding. [Packed panels](/course/part-5/theory/11-blas#packing) |
| `Method::ALL` and the tensor crate's `matmul` | Compare a common input and reference, including values computed with division that can round. |
| `zip`, `all` and `to_bits` | Check the representations of corresponding values on this input and build. The separate integration tests also check shape. [Test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives) |
| `format!("{method:?}")` | Give each comparison a readable method name in the order of the public method list. |

Printing just the complete products could confirm results without revealing how panel storage differs from the logical matrix. Using only whole-number inputs with exactly representable products and sums could let changes to addition order go undetected. The panel display and the separate fractional-input comparison expose different properties.

::: code-group

```rust [crates/deriva-cpu/examples/cpu_matmul.rs]
//! Packing made visible, and six methods compared bit for bit.
//!
//! Theory: Part V theory lessons 3, 5 and 11.
//! Run with: `cargo run --example cpu_matmul`
//! Experiment: change the shapes; do all methods still agree?

use deriva_cpu::matmul::{KC, MC, Method, matmul_with};
use deriva_cpu::packing::{MR, NR, pack_columns, pack_rows};
use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    println!("kernel {MR} x {NR}, blocks MC = {MC}, KC = {KC}");

    let a = Tensor::arange(12).reshape(&[6, 2])?;
    let mut strips = Vec::new();
    pack_rows(&mut strips, &a.to_vec(), 2, 6, 2);
    println!("a =\n{a}\npacked in strips of {MR} rows:");
    for strip in strips.chunks(MR * 2) {
        println!("  {strip:?}");
    }

    let b = Tensor::arange(20).reshape(&[2, 10])?;
    pack_columns(&mut strips, &b.to_vec(), 2, 10);
    println!("b =\n{b}\npacked in strips of {NR} columns:");
    for strip in strips.chunks(NR * 2) {
        println!("  {strip:?}");
    }

    // Values that really round: sevenths are not exact in binary.
    let (m, k, n) = (150, 300, 70);
    let left = Tensor::arange(m * k).map(|x| x / 7.0).reshape(&[m, k])?;
    let right = Tensor::arange(k * n)
        .map(|x| 1.0 / (x + 1.0))
        .reshape(&[k, n])?;
    let reference = left.matmul(&right)?;
    println!("[{m}, {k}] by [{k}, {n}], compared with deriva-tensor:");
    for method in Method::ALL {
        let product = matmul_with(method, &left, &right)?;
        let mut pairs = product.iter().zip(reference.iter());
        let same = pairs.all(|(x, y)| x.to_bits() == y.to_bits());
        println!("  {:<15} same bits: {same}", format!("{method:?}"));
    }
    Ok(())
}
```

:::

## Run and inspect

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p deriva-cpu
cargo run --quiet --example cpu_matmul
```

Expect these summaries from `cargo test -p deriva-cpu`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 19 passed; 0 failed; 0 ignored` |
| `tests/boundaries.rs` | `test result: ok. 3 passed; 0 failed; 0 ignored` |
| `tests/matmul.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/packing_contract.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `tests/parallel.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/reductions.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

Compare the example’s output with the reference below.

::: code-group

```text [Output of: cargo run --quiet --example cpu_matmul]
kernel 4 x 8, blocks MC = 64, KC = 256
a =
[[0, 1],
 [2, 3],
 [4, 5],
 [6, 7],
 [8, 9],
 [10, 11]]
packed in strips of 4 rows:
  [0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]
  [8.0, 10.0, 0.0, 0.0, 9.0, 11.0, 0.0, 0.0]
b =
[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
 [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]
packed in strips of 8 columns:
  [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
  [8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 18.0, 19.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
[150, 300] by [300, 70], compared with deriva-tensor:
  Textbook        same bits: true
  Rows            same bits: true
  Blocked         same bits: true
  Packed          same bits: true
  ParallelRows    same bits: true
  ParallelPacked  same bits: true
```

:::

## Experiments

Predict before running: use 5×257 by 257×9 inputs; inspect row, column and depth remainders separately. Record the input, prediction, actual result and explanation in your journal.

## Common mistakes and debugging

Ignoring strip remainders drops output cells. Paired zeros at extra depth indices waste multiply-adds. Stale or unpaired padding can introduce 0×infinity into valid outputs. The public kernel rejects mismatched packed depths.

Observed before repair: `empty_panels_clear_reused_buffers` panicked with `chunk size must be non-zero`; `kernel_rejects_mismatched_depth` failed because the kernel did not panic. These tests now protect the repaired contracts.

## Completion criteria

- [ ] Paste every complete file and run the commands.
- [ ] Explain each primitive in the tables and the rejected alternative.
- [ ] Predict and check a remainder, empty input and nonfinite case.
- [ ] State what the numerical contract guarantees and what was only measured.

## Next

When you reach [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine#observe-part-v-calls), replace `crates/deriva-cpu/src/matmul.rs` there to observe the selected method in tests. Use this lesson’s version until that step.

Continue to [Benchmarking CPU Execution](/course/part-5/implementation/05-benchmarking-cpu-execution).

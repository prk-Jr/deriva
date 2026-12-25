//! One matrix product, six ways to compute it.

use std::cell::RefCell;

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

thread_local! {
    static METHOD_TRACE: RefCell<Option<Vec<Method>>> = const { RefCell::new(None) };
}

struct RestoreTrace(Option<Vec<Method>>);

impl Drop for RestoreTrace {
    fn drop(&mut self) {
        METHOD_TRACE.replace(self.0.take());
    }
}

/// Runs a closure and returns its result and the Part V matmul methods requested.
///
/// The trace records calls to [`matmul_with`] on the calling thread in order,
/// including calls that return an error. Nested captures keep separate lists.
/// The previous capture is restored if the closure unwinds.
pub fn capture_matmul_methods<R>(run: impl FnOnce() -> R) -> (R, Vec<Method>) {
    let _restore = RestoreTrace(METHOD_TRACE.replace(Some(Vec::new())));
    let result = run();
    let methods = METHOD_TRACE.take().unwrap_or_default();
    (result, methods)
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
    METHOD_TRACE.with_borrow_mut(|trace| {
        if let Some(methods) = trace {
            methods.push(method);
        }
    });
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

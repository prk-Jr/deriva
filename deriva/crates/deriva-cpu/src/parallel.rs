//! Parallel operations on Rayon's thread pool.
//!
//! Each output applies the same operation as [`crate::sequential`].
//! Equality requires a pure deterministic closure; invocation order is unspecified.

use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::kernels;
use crate::layout::{CHUNK, elements, pair, rebuild};
use crate::sequential;

/// Below this many elements the tensor operations stay on the calling thread.
///
/// A teaching policy, not a measured universal crossover. Benchmark on your machine.
pub const PARALLEL_FROM: usize = 64 * 1024;

/// Writes `f(x)` into `out` for every input element, in chunks of up to `chunk` elements.
/// Rayon can group several chunks into one job.
///
/// # Panics
///
/// If the lengths differ, `chunk` is 0, or `f` panics.
pub fn map_into<F>(out: &mut [f64], input: &[f64], chunk: usize, f: F)
where
    F: Fn(f64) -> f64 + Sync,
{
    assert_eq!(out.len(), input.len(), "map_into: lengths differ");
    out.par_chunks_mut(chunk)
        .zip(input.par_chunks(chunk))
        .for_each(|(out, input)| kernels::map_into(out, input, &f));
}

/// Writes `f(x, y)` into `out` for matching inputs in chunks of up to `chunk` elements.
/// Rayon can group several chunks into one job.
///
/// # Panics
///
/// If the lengths differ, `chunk` is 0, or `f` panics.
pub fn zip_into<F>(out: &mut [f64], a: &[f64], b: &[f64], chunk: usize, f: F)
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    assert_eq!(out.len(), a.len(), "zip_into: lengths differ");
    assert_eq!(out.len(), b.len(), "zip_into: lengths differ");
    out.par_chunks_mut(chunk)
        .zip(a.par_chunks(chunk))
        .zip(b.par_chunks(chunk))
        .for_each(|((out, a), b)| kernels::zip_into(out, a, b, &f));
}

/// Applies `f` to every element.
pub fn map<F>(t: &Tensor, f: F) -> Tensor
where
    F: Fn(f64) -> f64 + Sync,
{
    if t.len() < PARALLEL_FROM {
        return sequential::map(t, f);
    }
    let t = t.to_contiguous();
    let mut out = vec![0.0; t.len()];
    map_into(&mut out, elements(&t), CHUNK, f);
    rebuild(out, &t)
}

/// Applies `f` to matching elements after broadcasting. `op` names the
/// operation in errors.
///
/// # Errors
///
/// As [`sequential::zip_with`].
pub fn zip_with<F>(a: &Tensor, b: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let (a, b) = pair(a, b, op)?;
    let mut out = vec![0.0; a.len()];
    if a.len() < PARALLEL_FROM {
        kernels::zip_into(&mut out, elements(&a), elements(&b), f);
    } else {
        zip_into(&mut out, elements(&a), elements(&b), CHUNK, f);
    }
    Ok(rebuild(out, &a))
}

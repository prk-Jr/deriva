//! Parallel reductions whose results do not depend on the thread count.
//!
//! Floating-point addition is not associative, so the grouping of a sum is
//! part of its result. Here the grouping is fixed by the length of the input
//! and by [`CHUNK`]; threads only decide who computes which group.

use deriva_tensor::summation::pairwise_sum;
use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::kernels;
use crate::layout::{CHUNK, Lanes, elements};
use crate::parallel::PARALLEL_FROM;
use crate::sequential;

/// Fixed-tree sum matching [`sequential::sum`] arithmetic order. Zero if empty.
pub fn sum(t: &Tensor) -> f64 {
    let t = t.to_contiguous();
    if t.len() < PARALLEL_FROM {
        return sequential::sum(&t);
    }
    // `collect` puts every partial sum at its chunk's position, whichever
    // thread computed it and whenever it finished.
    let partials: Vec<f64> = elements(&t).par_chunks(CHUNK).map(pairwise_sum).collect();
    pairwise_sum(&partials)
}

/// Fixed-tree mean with the arithmetic order of [`sequential::mean`].
///
/// # Errors
///
/// [`TensorError::EmptyReduction`] if there are no elements.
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
    if t.len() < PARALLEL_FROM {
        return sequential::max(t);
    }
    let contiguous = t.to_contiguous();
    let partials: Vec<f64> = elements(&contiguous)
        .par_chunks(CHUNK)
        .map(kernels::max_of)
        .collect();
    Ok(kernels::max_of(&partials))
}

/// Sums along one axis in the order of [`sequential::sum_axis`].
///
/// # Errors
///
/// As [`sequential::sum_axis`].
pub fn sum_axis(t: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let t = t.to_contiguous();
    if t.len() < PARALLEL_FROM {
        return sequential::sum_axis(&t, axis);
    }
    let lanes = Lanes::new(&t, axis)?;
    // Enough lanes per task to make up one chunk of elements.
    let lanes_per_task = (CHUNK / t.shape()[axis]).max(1);
    let out: Vec<f64> = (0..lanes.count)
        .into_par_iter()
        .with_min_len(lanes_per_task)
        .map_init(Vec::new, |buffer, index| {
            lanes.read(index, buffer);
            pairwise_sum(buffer)
        })
        .collect();
    Tensor::from_vec(out, &lanes.shape)
}

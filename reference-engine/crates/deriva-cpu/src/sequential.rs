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

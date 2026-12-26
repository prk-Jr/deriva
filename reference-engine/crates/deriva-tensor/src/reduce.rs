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

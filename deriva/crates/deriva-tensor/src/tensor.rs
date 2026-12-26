//! The [`Tensor`] type: shared storage seen through a shape and strides.

use std::fmt;
use std::sync::Arc;

use crate::TensorError;
use crate::shape::{element_count, row_major_strides};

/// An immutable n-dimensional array of `f64`.
///
/// Four fields describe it:
///
/// - `storage`: the numbers, in one flat block that several tensors may share;
/// - `shape`: the length of each axis;
/// - `strides`: how far to move in storage for one step along each axis;
/// - `offset`: where element `[0, 0, …]` is in storage.
///
/// Element `[i0, i1, …]` is at `offset + i0*strides[0] + i1*strides[1] + …`.
/// Cloning copies only the description, never the numbers.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) storage: Arc<[f64]>,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
}

impl Tensor {
    /// Builds a tensor from values in row-major order (last axis fastest).
    ///
    /// # Errors
    ///
    /// [`TensorError::DataLength`] if `data` has the wrong length, or
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    ///
    /// # Examples
    ///
    /// ```
    /// use deriva_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// assert_eq!(t.shape(), &[2, 3]);
    /// assert_eq!(t.strides(), &[3, 1]);
    /// # Ok::<(), deriva_tensor::TensorError>(())
    /// ```
    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Result<Self, TensorError> {
        let expected = element_count(shape)?;
        if data.len() != expected {
            return Err(TensorError::DataLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            storage: data.into(),
            shape: shape.to_vec(),
            strides: row_major_strides(shape)?,
            offset: 0,
        })
    }

    /// A tensor of rank 0 holding one number.
    pub fn scalar(value: f64) -> Self {
        Self {
            storage: vec![value].into(),
            shape: Vec::new(),
            strides: Vec::new(),
            offset: 0,
        }
    }

    /// A rank-1 tensor holding these values.
    pub fn vector(values: &[f64]) -> Self {
        Self {
            storage: values.into(),
            shape: vec![values.len()],
            strides: vec![usize::from(!values.is_empty())],
            offset: 0,
        }
    }

    /// The vector `[0, 1, …, n - 1]`.
    pub fn arange(n: usize) -> Self {
        let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
        Self::vector(&values)
    }

    /// A tensor with every element equal to `value`.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn full(shape: &[usize], value: f64) -> Result<Self, TensorError> {
        Self::from_vec(vec![value; element_count(shape)?], shape)
    }

    /// A tensor of zeros.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn zeros(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 0.0)
    }

    /// A tensor of ones.
    ///
    /// # Errors
    ///
    /// [`TensorError::SizeOverflow`] if the shape is too large.
    pub fn ones(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 1.0)
    }

    /// The length of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The distance in storage, in elements, of one step along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Where element `[0, 0, …]` is in storage.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of axes.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        // Checked when the tensor was built, so this product cannot overflow.
        if self.shape.contains(&0) {
            0
        } else {
            self.shape.iter().product()
        }
    }

    /// Whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes everything below `axis`, starting at storage position `at`.
    fn fmt_axis(&self, f: &mut fmt::Formatter<'_>, axis: usize, at: usize) -> fmt::Result {
        if axis == self.rank() {
            // Passes `{:.3}` through to each number.
            return fmt::Display::fmt(&self.storage[at], f);
        }
        write!(f, "[")?;
        for i in 0..self.shape[axis] {
            if i > 0 && axis + 1 == self.rank() {
                write!(f, ", ")?;
            } else if i > 0 {
                write!(f, ",\n{}", " ".repeat(axis + 1))?;
            }
            self.fmt_axis(f, axis + 1, at + i * self.strides[axis])?;
        }
        write!(f, "]")
    }
}

/// Nested brackets, one row per line. `{:.3}` sets the digits per element.
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_axis(f, 0, self.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_vec_describes_row_major_data() {
        let t = Tensor::from_vec(vec![0.0; 24], &[2, 3, 4]).unwrap();
        assert_eq!(t.shape(), &[2, 3, 4]);
        assert_eq!(t.strides(), &[12, 4, 1]);
        assert_eq!((t.rank(), t.len(), t.offset()), (3, 24, 0));
    }

    #[test]
    fn from_vec_rejects_the_wrong_number_of_values() {
        assert_eq!(
            Tensor::from_vec(vec![1.0; 5], &[2, 3]).unwrap_err(),
            TensorError::DataLength {
                expected: 6,
                actual: 5
            }
        );
    }

    #[test]
    fn a_scalar_has_rank_zero_and_one_element() {
        let t = Tensor::scalar(7.5);
        assert_eq!((t.rank(), t.len()), (0, 1));
        assert_eq!(t.to_string(), "7.5");
    }

    #[test]
    fn zero_sized_tensors_are_allowed() {
        let t = Tensor::zeros(&[2, 0]).unwrap();
        assert!(t.is_empty());
        assert_eq!(t.to_string(), "[[],\n []]");
        assert!(Tensor::vector(&[]).is_empty());
    }

    #[test]
    fn an_impossible_shape_is_an_error_and_does_not_allocate() {
        assert!(matches!(
            Tensor::zeros(&[usize::MAX, 2]),
            Err(TensorError::SizeOverflow { .. })
        ));
        // About 2^61 elements fit in usize, but not 8 bytes each in memory.
        assert!(matches!(
            Tensor::zeros(&[usize::MAX / 8, 1]),
            Err(TensorError::SizeOverflow { .. })
        ));
    }

    #[test]
    fn cloning_shares_storage() {
        let a = Tensor::arange(4);
        let b = a.clone();
        assert!(Arc::ptr_eq(&a.storage, &b.storage));
    }

    #[test]
    fn display_shows_rows_and_respects_precision() {
        let t = Tensor::from_vec(vec![1.0, 2.5, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(t.to_string(), "[[1, 2.5],\n [3, 4]]");
        assert_eq!(format!("{t:.2}"), "[[1.00, 2.50],\n [3.00, 4.00]]");
    }
}

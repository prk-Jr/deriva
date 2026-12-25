//! Reading elements, walking them in order, and making views.
//!
//! A *view* is a tensor that shares another tensor's storage and differs only
//! in shape, strides or offset. Making one never copies a number.

use std::sync::Arc;

use crate::shape::{element_count, row_major_strides};
use crate::{Tensor, TensorError};

/// Advances `index` to the next position in row-major order, like an odometer.
///
/// Returns `false` after the last position, when it has wrapped back to zeros.
pub(crate) fn next_index(index: &mut [usize], shape: &[usize]) -> bool {
    for axis in (0..shape.len()).rev() {
        index[axis] += 1;
        if index[axis] < shape[axis] {
            return true;
        }
        index[axis] = 0; // carry into the axis to the left
    }
    false
}

/// Iterator over a tensor's elements in row-major order. See [`Tensor::iter`].
#[derive(Debug, Clone)]
pub struct Iter<'a> {
    tensor: &'a Tensor,
    index: Vec<usize>,
    remaining: usize,
}

impl Iterator for Iter<'_> {
    type Item = f64;

    fn next(&mut self) -> Option<f64> {
        if self.remaining == 0 {
            return None;
        }
        let value = self.tensor.storage[self.tensor.position(&self.index)];
        self.remaining -= 1;
        next_index(&mut self.index, &self.tensor.shape);
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl Tensor {
    /// Storage position of an index that is already known to be valid.
    pub(crate) fn position(&self, index: &[usize]) -> usize {
        let steps = index.iter().zip(&self.strides);
        self.offset + steps.map(|(&i, &stride)| i * stride).sum::<usize>()
    }

    /// Checks that `axis` exists.
    pub(crate) fn check_axis(&self, axis: usize) -> Result<(), TensorError> {
        if axis < self.rank() {
            return Ok(());
        }
        Err(TensorError::AxisOutOfRange {
            axis,
            rank: self.rank(),
        })
    }

    /// The element at `index`, which needs one entry per axis.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] or [`TensorError::IndexOutOfBounds`].
    pub fn get(&self, index: &[usize]) -> Result<f64, TensorError> {
        if index.len() != self.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.rank(),
                actual: index.len(),
            });
        }
        for (axis, (&i, &size)) in index.iter().zip(&self.shape).enumerate() {
            if i >= size {
                return Err(TensorError::IndexOutOfBounds {
                    axis,
                    index: i,
                    size,
                });
            }
        }
        Ok(self.storage[self.position(index)])
    }

    /// The only element of a one-element tensor, or `None`.
    pub fn item(&self) -> Option<f64> {
        (self.len() == 1).then(|| self.storage[self.offset])
    }

    /// The elements in row-major order, whatever the strides.
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            tensor: self,
            index: vec![0; self.rank()],
            remaining: self.len(),
        }
    }

    /// Copies the elements into a `Vec` in row-major order.
    pub fn to_vec(&self) -> Vec<f64> {
        match self.as_slice() {
            Some(values) => values.to_vec(),
            None => self.iter().collect(),
        }
    }

    /// Whether the elements lie next to each other in row-major order.
    ///
    /// Axes of length 1 are ignored: no step is ever taken along them.
    pub fn is_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        let mut expected = 1;
        for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if size == 1 {
                continue;
            }
            if stride != expected {
                return false;
            }
            expected *= size;
        }
        true
    }

    /// The elements as one slice, if they are contiguous. Copies nothing.
    pub fn as_slice(&self) -> Option<&[f64]> {
        if self.is_empty() {
            return Some(&[]);
        }
        self.is_contiguous()
            .then(|| &self.storage[self.offset..self.offset + self.len()])
    }

    /// A contiguous tensor with the same elements: `self` if it already is
    /// one, otherwise a copy.
    pub fn to_contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone();
        }
        Self::with_same_shape(self, self.iter().collect())
    }

    /// A new contiguous tensor of `like`'s shape. `values` must fit it.
    pub(crate) fn with_same_shape(like: &Tensor, values: Vec<f64>) -> Tensor {
        Tensor::from_vec(values, &like.shape).expect("one value per element of a valid shape")
    }

    /// Whether both tensors read from the same block of memory.
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// The same elements, in the same order, under another shape.
    ///
    /// A view if the tensor is contiguous, otherwise a copy.
    ///
    /// # Errors
    ///
    /// [`TensorError::ReshapeMismatch`] if the element counts differ, or
    /// [`TensorError::SizeOverflow`].
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        if element_count(shape)? != self.len() {
            return Err(TensorError::ReshapeMismatch {
                from: self.shape.clone(),
                to: shape.to_vec(),
            });
        }
        let base = self.to_contiguous();
        Ok(Tensor {
            shape: shape.to_vec(),
            strides: row_major_strides(shape)?,
            ..base
        })
    }

    /// A view whose axis `k` is this tensor's axis `axes[k]`.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] or [`TensorError::InvalidPermutation`].
    pub fn permute(&self, axes: &[usize]) -> Result<Tensor, TensorError> {
        if axes.len() != self.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.rank(),
                actual: axes.len(),
            });
        }
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(k, &axis)| k != axis) {
            return Err(TensorError::InvalidPermutation {
                axes: axes.to_vec(),
            });
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: axes.iter().map(|&a| self.shape[a]).collect(),
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
            offset: self.offset,
        })
    }

    /// A view with two axes exchanged.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`] if either axis does not exist.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Tensor, TensorError> {
        self.check_axis(a)?;
        self.check_axis(b)?;
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(a, b);
        self.permute(&axes)
    }

    /// A view of `len` consecutive positions along `axis`, from `start`.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], or [`TensorError::IndexOutOfBounds`]
    /// naming the end of the range if it passes the end of the axis.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        let size = self.shape[axis];
        let end = start.saturating_add(len);
        if end > size {
            return Err(TensorError::IndexOutOfBounds {
                axis,
                index: end,
                size,
            });
        }
        let mut view = self.clone();
        view.shape[axis] = len;
        if len > 0 {
            view.offset += start * self.strides[axis];
        }
        Ok(view)
    }

    /// A view of one position along `axis`, which is removed from the shape.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`] or [`TensorError::IndexOutOfBounds`].
    pub fn select(&self, axis: usize, index: usize) -> Result<Tensor, TensorError> {
        self.check_axis(axis)?;
        let size = self.shape[axis];
        if index >= size {
            return Err(TensorError::IndexOutOfBounds { axis, index, size });
        }
        let mut view = self.clone();
        view.offset += index * self.strides[axis];
        view.shape.remove(axis);
        view.strides.remove(axis);
        Ok(view)
    }
}

/// Equal shapes and equal elements. Strides and storage do not matter.
impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.iter().eq(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> Tensor {
        Tensor::arange(6).reshape(&[2, 3]).unwrap()
    }

    #[test]
    fn the_odometer_visits_every_index_once() {
        let shape = [2, 3];
        let mut index = [0, 0];
        let mut seen = vec![index];
        while next_index(&mut index, &shape) {
            seen.push(index);
        }
        assert_eq!(seen, [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]);
        assert_eq!(index, [0, 0]);
    }

    #[test]
    fn transpose_swaps_strides_and_shares_storage() {
        let a = matrix();
        let t = a.transpose(0, 1).unwrap();
        assert_eq!((t.shape(), t.strides()), (&[3, 2][..], &[1, 3][..]));
        assert!(t.shares_storage_with(&a));
        assert!(!t.is_contiguous());
        assert_eq!(t.as_slice(), None);
    }

    #[test]
    fn reshape_copies_only_when_it_must() {
        let a = matrix();
        assert!(a.reshape(&[3, 2]).unwrap().shares_storage_with(&a));
        let t = a.transpose(0, 1).unwrap();
        let flat = t.reshape(&[6]).unwrap();
        assert!(!flat.shares_storage_with(&a));
        assert_eq!(flat.to_vec(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn reshape_keeps_the_offset_of_a_contiguous_view() {
        let row = matrix().select(0, 1).unwrap();
        let column = row.reshape(&[3, 1]).unwrap();
        assert!(column.shares_storage_with(&row));
        assert_eq!(column.to_vec(), [3.0, 4.0, 5.0]);
    }

    #[test]
    fn size_one_axes_do_not_break_contiguity() {
        let column = matrix().narrow(1, 0, 1).unwrap();
        assert!(!column.is_contiguous());
        let single = column.narrow(0, 0, 1).unwrap();
        assert!(single.is_contiguous());
    }

    #[test]
    fn an_empty_narrow_at_the_end_is_allowed() {
        let empty = matrix().narrow(0, 2, 0).unwrap();
        assert_eq!(empty.shape(), &[0, 3]);
        // An empty view keeps its offset, so it never points past the storage.
        assert_eq!(empty.offset(), 0);
        assert_eq!(empty.as_slice(), Some(&[][..]));
        assert!(empty.to_vec().is_empty());
    }
}

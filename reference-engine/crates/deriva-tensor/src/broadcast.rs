//! Broadcasting: combining tensors of different but compatible shapes.

use std::sync::Arc;

use crate::shape::element_count;
use crate::{Tensor, TensorError};

/// The shape that results from combining two shapes.
///
/// Shapes are aligned at the last axis. Two sizes agree if they are equal or
/// one of them is 1; a missing axis counts as 1. `op` names the operation in
/// the error message.
///
/// # Errors
///
/// [`TensorError::ShapeMismatch`] if some pair of sizes disagrees.
pub fn broadcast_shapes(
    op: &'static str,
    left: &[usize],
    right: &[usize],
) -> Result<Vec<usize>, TensorError> {
    let rank = left.len().max(right.len());
    // Size of `shape` on an axis of the result; 1 where it has no such axis.
    let size_at = |shape: &[usize], axis: usize| {
        let missing = rank - shape.len();
        if axis < missing {
            1
        } else {
            shape[axis - missing]
        }
    };
    (0..rank)
        .map(|axis| match (size_at(left, axis), size_at(right, axis)) {
            (a, b) if a == b => Ok(a),
            (1, b) => Ok(b),
            (a, 1) => Ok(a),
            _ => Err(TensorError::ShapeMismatch {
                op,
                left: left.to_vec(),
                right: right.to_vec(),
            }),
        })
        .collect()
}

impl Tensor {
    /// A view that repeats this tensor to fill `shape`, without copying.
    ///
    /// Repeated axes get stride 0: moving along them stays in place.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if this shape does not stretch to
    /// `shape`, or [`TensorError::SizeOverflow`].
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        element_count(shape)?;
        if broadcast_shapes("broadcast_to", &self.shape, shape)? != shape {
            return Err(TensorError::ShapeMismatch {
                op: "broadcast_to",
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let missing = shape.len() - self.rank();
        let mut strides = vec![0; shape.len()];
        for axis in 0..self.rank() {
            if self.shape[axis] == shape[missing + axis] {
                strides[missing + axis] = self.strides[axis];
            }
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: shape.to_vec(),
            strides,
            offset: self.offset,
        })
    }

    /// Undoes [`Tensor::broadcast_to`] by adding up the repeated positions.
    ///
    /// Reverse-mode differentiation uses this to give a broadcast operand a
    /// gradient of its own shape.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`], with this tensor's shape as `left` and
    /// `shape` as `right`, if `shape` does not stretch to this tensor's shape.
    pub fn sum_to_shape(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        // Operands in the same order as the error below, so both errors agree.
        if broadcast_shapes("sum_to_shape", &self.shape, shape)? != self.shape {
            return Err(TensorError::ShapeMismatch {
                op: "sum_to_shape",
                left: self.shape.clone(),
                right: shape.to_vec(),
            });
        }
        let mut result = self.clone();
        while result.rank() > shape.len() {
            result = result.sum_axis(0, false)?; // an axis the target lacks
        }
        for (axis, &size) in shape.iter().enumerate() {
            if size != result.shape[axis] {
                result = result.sum_axis(axis, true)?; // an axis stretched from 1
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_shapes_stretch() {
        let combine = |a, b| broadcast_shapes("test", a, b).unwrap();
        assert_eq!(combine(&[2, 3], &[2, 3]), [2, 3]);
        assert_eq!(combine(&[2, 3], &[3]), [2, 3]);
        assert_eq!(combine(&[2, 1], &[1, 3]), [2, 3]);
        assert_eq!(combine(&[], &[4, 5]), [4, 5]);
        assert_eq!(combine(&[3, 1], &[3]), [3, 3]);
        assert_eq!(combine(&[0, 3], &[1, 3]), [0, 3]);
    }

    #[test]
    fn incompatible_shapes_are_rejected() {
        assert!(broadcast_shapes("test", &[2, 3], &[2]).is_err());
        assert!(broadcast_shapes("test", &[2, 3], &[4, 3]).is_err());
        assert!(broadcast_shapes("test", &[0], &[2]).is_err());
    }

    #[test]
    fn broadcast_to_is_a_view_with_zero_strides() {
        let row = Tensor::vector(&[1.0, 2.0, 3.0]);
        let wide = row.broadcast_to(&[4, 3]).unwrap();
        assert_eq!(wide.strides(), &[0, 1]);
        assert!(wide.shares_storage_with(&row));
        assert!(!wide.is_contiguous());
        assert_eq!(wide.sum(), 24.0);
    }

    #[test]
    fn broadcast_to_never_shrinks() {
        let t = Tensor::zeros(&[2, 3]).unwrap();
        assert!(t.broadcast_to(&[3]).is_err());
        assert!(t.broadcast_to(&[1, 3]).is_err());
        assert!(t.broadcast_to(&[usize::MAX, 2, 3]).is_err());
    }

    #[test]
    fn sum_to_shape_adds_the_copies() {
        let t = Tensor::arange(6).reshape(&[2, 3]).unwrap();
        let to = |shape: &[usize]| t.sum_to_shape(shape).unwrap();
        assert_eq!(to(&[3]), Tensor::vector(&[3.0, 5.0, 7.0]));
        assert_eq!(to(&[2, 1]).to_vec(), [3.0, 12.0]);
        assert_eq!(to(&[]).item(), Some(15.0));
        assert_eq!(to(&[2, 3]), t);
        // Both kinds of failure name this tensor's shape first, the target second.
        for target in [vec![2], vec![5, 2, 3]] {
            let mismatch = TensorError::ShapeMismatch {
                op: "sum_to_shape",
                left: vec![2, 3],
                right: target.clone(),
            };
            assert_eq!(t.sum_to_shape(&target), Err(mismatch));
        }
    }
}

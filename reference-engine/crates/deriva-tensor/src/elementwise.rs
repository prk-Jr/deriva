//! The two loops behind every element-wise operation.

use crate::broadcast::broadcast_shapes;
use crate::{Tensor, TensorError};

impl Tensor {
    /// A new tensor with `f` applied to every element.
    pub fn map<F>(&self, f: F) -> Tensor
    where
        F: Fn(f64) -> f64,
    {
        let values = match self.as_slice() {
            Some(slice) => slice.iter().map(|&x| f(x)).collect(),
            None => self.iter().map(f).collect(),
        };
        Tensor::with_same_shape(self, values)
    }

    /// A new tensor with `f` applied to each pair of matching elements, after
    /// broadcasting both tensors to a common shape.
    ///
    /// `op` names the operation in the error message.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be broadcast
    /// together, or [`TensorError::SizeOverflow`].
    pub fn zip_with<F>(&self, other: &Tensor, op: &'static str, f: F) -> Result<Tensor, TensorError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if self.shape == other.shape {
            return Ok(zip_same_shape(self, other, f));
        }
        let shape = broadcast_shapes(op, &self.shape, &other.shape)?;
        let (left, right) = (self.broadcast_to(&shape)?, other.broadcast_to(&shape)?);
        Ok(zip_same_shape(&left, &right, f))
    }
}

/// Combines two tensors already known to have the same shape.
fn zip_same_shape<F>(a: &Tensor, b: &Tensor, f: F) -> Tensor
where
    F: Fn(f64, f64) -> f64,
{
    let values = match (a.as_slice(), b.as_slice()) {
        (Some(x), Some(y)) => x.iter().zip(y).map(|(&p, &q)| f(p, q)).collect(),
        _ => a.iter().zip(b.iter()).map(|(p, q)| f(p, q)).collect(),
    };
    Tensor::with_same_shape(a, values)
}

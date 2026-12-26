//! Turning tensors into contiguous pieces of work.

use deriva_tensor::shape::element_count;
use deriva_tensor::{Tensor, TensorError, broadcast_shapes};

/// Elements per unit of work: 32 KiB of `f64`.
///
/// Reductions cut their input at multiples of this number and nowhere else.
/// Arithmetic grouping is fixed; compiler/platform floating-point behavior still matters.
pub const CHUNK: usize = 4096;

/// The elements of a contiguous tensor.
pub(crate) fn elements(t: &Tensor) -> &[f64] {
    t.as_slice().expect("callers pass a contiguous tensor")
}

/// Wraps values computed for every element of `like`.
pub(crate) fn rebuild(values: Vec<f64>, like: &Tensor) -> Tensor {
    Tensor::from_vec(values, like.shape()).expect("one value per element")
}

/// Broadcasts two tensors to one shape and makes both contiguous.
pub(crate) fn pair(
    a: &Tensor,
    b: &Tensor,
    op: &'static str,
) -> Result<(Tensor, Tensor), TensorError> {
    let shape = broadcast_shapes(op, a.shape(), b.shape())?;
    let contiguous = |t: &Tensor| Ok(t.broadcast_to(&shape)?.to_contiguous());
    Ok((contiguous(a)?, contiguous(b)?))
}

/// The lanes of a contiguous tensor along one axis.
pub(crate) struct Lanes<'a> {
    values: &'a [f64],
    size: usize,
    inner: usize,
    /// The shape that is left once the axis is removed.
    pub shape: Vec<usize>,
    /// The number of lanes.
    pub count: usize,
}

impl<'a> Lanes<'a> {
    pub fn new(t: &'a Tensor, axis: usize) -> Result<Self, TensorError> {
        if axis >= t.rank() {
            return Err(TensorError::AxisOutOfRange {
                axis,
                rank: t.rank(),
            });
        }
        let mut shape = t.shape().to_vec();
        let size = shape.remove(axis);
        let count = element_count(&shape)?;
        // With no lanes nothing is read, so the step between elements is moot.
        let inner = if count == 0 {
            1
        } else {
            shape[axis..].iter().product()
        };
        Ok(Self {
            values: elements(t),
            size,
            inner,
            shape,
            count,
        })
    }

    /// Copies lane number `index` (in row-major order) into `buffer`.
    pub fn read(&self, index: usize, buffer: &mut Vec<f64>) {
        let (outer, position) = (index / self.inner, index % self.inner);
        let start = outer * self.size * self.inner + position;
        buffer.clear();
        buffer.extend((0..self.size).map(|k| self.values[start + k * self.inner]));
    }
}

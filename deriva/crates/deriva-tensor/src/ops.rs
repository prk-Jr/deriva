//! Named element-wise and selection operations, and Rust's arithmetic operators.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::shape::element_count;
use crate::{Tensor, TensorError};

impl Tensor {
    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "add", |a, b| a + b)
    }

    /// Element-wise difference.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "sub", |a, b| a - b)
    }

    /// Element-wise (Hadamard) product. Not matrix multiplication.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "mul", |a, b| a * b)
    }

    /// Element-wise quotient. Dividing by zero gives infinity or NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "div", |a, b| a / b)
    }

    /// Adds one number to every element.
    pub fn add_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x + c)
    }

    /// Multiplies every element by one number.
    pub fn mul_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x * c)
    }

    /// `e` to the power of every element.
    pub fn exp(&self) -> Tensor {
        self.map(f64::exp)
    }

    /// The natural logarithm of every element. NaN for negative elements.
    pub fn ln(&self) -> Tensor {
        self.map(f64::ln)
    }

    /// The hyperbolic tangent of every element.
    pub fn tanh(&self) -> Tensor {
        self.map(f64::tanh)
    }

    /// `max(0, x)` for every element. NaN stays NaN.
    pub fn relu(&self) -> Tensor {
        self.map(|x| if x <= 0.0 { 0.0 } else { x })
    }

    /// The square root of every element. NaN for negative elements, and
    /// `-0.0` for `-0.0`, as IEEE 754 requires.
    pub fn sqrt(&self) -> Tensor {
        self.map(f64::sqrt)
    }

    /// The larger of each pair of matching elements, with broadcasting.
    /// NaN where either element is NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn maximum(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "maximum", larger)
    }

    /// The slices at `indices` along `axis`, in that order. Slice `k` of the
    /// result is slice `indices[k]` of this tensor; an index may repeat.
    /// The result has the same shape except that `axis` has `indices.len()`
    /// positions.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], or [`TensorError::IndexOutOfBounds`]
    /// for the first index past the end of the axis.
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Tensor, TensorError> {
        let front = self.transpose(0, axis)?.to_contiguous();
        let (size, slice) = front_layout(front.shape())?;
        let source = front.to_vec();
        let mut values = Vec::with_capacity(indices.len().saturating_mul(slice));
        for &index in indices {
            if index >= size {
                return Err(TensorError::IndexOutOfBounds { axis, index, size });
            }
            values.extend_from_slice(&source[index * slice..(index + 1) * slice]);
        }
        let mut shape = front.shape().to_vec();
        shape[0] = indices.len();
        Tensor::from_vec(values, &shape)?.transpose(0, axis)
    }

    /// The reverse of [`Tensor::gather`]: a tensor of shape `shape`, zero
    /// except that slice `k` of this tensor is *added* to slice `indices[k]`
    /// along `axis`. Repeated indices add up, in the order given.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], [`TensorError::ShapeMismatch`] unless
    /// this tensor has the shape `gather` would give, and
    /// [`TensorError::IndexOutOfBounds`].
    pub fn scatter_add(
        &self,
        axis: usize,
        indices: &[usize],
        shape: &[usize],
    ) -> Result<Tensor, TensorError> {
        let mut expected = shape.to_vec();
        if axis < expected.len() {
            expected[axis] = indices.len();
        }
        if self.shape() != expected {
            return Err(TensorError::ShapeMismatch {
                op: "scatter_add",
                left: self.shape().to_vec(),
                right: shape.to_vec(),
            });
        }
        let source = self.transpose(0, axis)?.to_contiguous().to_vec();
        let mut target_shape = shape.to_vec();
        target_shape.swap(0, axis);
        let (size, slice) = front_layout(&target_shape)?;
        let mut values = vec![0.0; element_count(&target_shape)?];
        for (k, &index) in indices.iter().enumerate() {
            if index >= size {
                return Err(TensorError::IndexOutOfBounds { axis, index, size });
            }
            let to = &mut values[index * slice..(index + 1) * slice];
            for (sum, &extra) in to.iter_mut().zip(&source[k * slice..(k + 1) * slice]) {
                *sum += extra;
            }
        }
        Tensor::from_vec(values, &target_shape)?.transpose(0, axis)
    }
}

/// The larger of two numbers, or NaN if either is NaN. `f64::max` would
/// return the other number and hide the NaN.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// For a shape `[n, rest…]`: `n`, and the number of elements in one slice.
fn front_layout(shape: &[usize]) -> Result<(usize, usize), TensorError> {
    Ok((shape[0], element_count(&shape[1..])?))
}

/// Unwraps an operator's result. Operators cannot return `Result` usefully.
fn or_panic(result: Result<Tensor, TensorError>) -> Tensor {
    result.unwrap_or_else(|error| panic!("{error}"))
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_add`].
impl Add for &Tensor {
    type Output = Tensor;

    fn add(self, other: &Tensor) -> Tensor {
        or_panic(self.try_add(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_sub`].
impl Sub for &Tensor {
    type Output = Tensor;

    fn sub(self, other: &Tensor) -> Tensor {
        or_panic(self.try_sub(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_mul`].
impl Mul for &Tensor {
    type Output = Tensor;

    fn mul(self, other: &Tensor) -> Tensor {
        or_panic(self.try_mul(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_div`].
impl Div for &Tensor {
    type Output = Tensor;

    fn div(self, other: &Tensor) -> Tensor {
        or_panic(self.try_div(other))
    }
}

impl Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.map(|x| -x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(values: &[f64]) -> Tensor {
        Tensor::vector(values)
    }

    #[test]
    fn the_four_operations_work_element_by_element() {
        let (a, b) = (v(&[6.0, 8.0]), v(&[2.0, 4.0]));
        assert_eq!(&a + &b, v(&[8.0, 12.0]));
        assert_eq!(&a - &b, v(&[4.0, 4.0]));
        assert_eq!(&a * &b, v(&[12.0, 32.0]));
        assert_eq!(&a / &b, v(&[3.0, 2.0]));
        assert_eq!(-&a, v(&[-6.0, -8.0]));
    }

    #[test]
    fn scalars_apply_to_every_element() {
        let a = v(&[1.0, -2.0]);
        assert_eq!(a.add_scalar(0.5), v(&[1.5, -1.5]));
        assert_eq!(a.mul_scalar(-2.0), v(&[-2.0, 4.0]));
    }

    #[test]
    fn unary_functions_have_their_known_values() {
        assert_eq!(v(&[0.0]).exp(), v(&[1.0]));
        assert_eq!(v(&[1.0]).ln(), v(&[0.0]));
        assert_eq!(v(&[0.0]).tanh(), v(&[0.0]));
        assert_eq!(v(&[-1.0, 0.0, 2.0]).relu(), v(&[0.0, 0.0, 2.0]));
    }

    #[test]
    fn invalid_arithmetic_is_visible_as_nan_or_infinity() {
        let q = &v(&[1.0, 0.0]) / &v(&[0.0, 0.0]);
        assert_eq!(q.get(&[0]), Ok(f64::INFINITY));
        assert!(q.get(&[1]).unwrap().is_nan());
        assert!(v(&[f64::NAN]).relu().item().unwrap().is_nan());
    }

    #[test]
    fn sqrt_and_maximum_keep_nan_visible() {
        assert_eq!(v(&[4.0, 0.25]).sqrt(), v(&[2.0, 0.5]));
        assert!(v(&[-1.0]).sqrt().item().unwrap().is_nan());
        assert!(v(&[-0.0]).sqrt().item().unwrap().is_sign_negative());
        let m = v(&[1.0, 5.0, f64::NAN])
            .maximum(&v(&[3.0, 2.0, 0.0]))
            .unwrap();
        assert_eq!(m.get(&[0]), Ok(3.0));
        assert_eq!(m.get(&[1]), Ok(5.0));
        assert!(m.get(&[2]).unwrap().is_nan());
        let row = Tensor::from_vec(vec![1.0, 7.0], &[2, 1]).unwrap();
        assert_eq!(row.maximum(&v(&[4.0])).unwrap().to_vec(), [4.0, 7.0]);
    }

    #[test]
    fn gather_copies_slices_and_scatter_add_sums_them_back() {
        let m = Tensor::from_vec((0..6).map(f64::from).collect(), &[3, 2]).unwrap();
        let rows = m.gather(0, &[2, 0, 2]).unwrap();
        assert_eq!(rows.shape(), [3, 2]);
        assert_eq!(rows.to_vec(), [4.0, 5.0, 0.0, 1.0, 4.0, 5.0]);
        let columns = m.gather(1, &[1]).unwrap();
        assert_eq!(columns.shape(), [3, 1]);
        assert_eq!(columns.to_vec(), [1.0, 3.0, 5.0]);
        let ones = Tensor::ones(&[3, 2]).unwrap();
        let back = ones.scatter_add(0, &[2, 0, 2], &[3, 2]).unwrap();
        assert_eq!(back.to_vec(), [1.0, 1.0, 0.0, 0.0, 2.0, 2.0]);
    }

    #[test]
    fn gather_and_scatter_add_report_bad_indices_and_shapes() {
        let m = Tensor::zeros(&[3, 2]).unwrap();
        let bad = TensorError::IndexOutOfBounds {
            axis: 0,
            index: 3,
            size: 3,
        };
        assert_eq!(m.gather(0, &[0, 3]), Err(bad.clone()));
        assert!(matches!(
            m.gather(2, &[0]),
            Err(TensorError::AxisOutOfRange { axis: 2, rank: 2 })
        ));
        let g = Tensor::zeros(&[2, 2]).unwrap();
        assert_eq!(g.scatter_add(0, &[0, 3], &[3, 2]), Err(bad));
        assert!(matches!(
            g.scatter_add(0, &[0], &[3, 2]),
            Err(TensorError::ShapeMismatch {
                op: "scatter_add",
                ..
            })
        ));
        assert_eq!(m.gather(0, &[]).unwrap().shape(), [0, 2]);
    }

    #[test]
    #[should_panic(expected = "add: shapes [2] and [3] are incompatible")]
    fn operators_panic_with_the_error_message() {
        let _ = &v(&[1.0, 2.0]) + &v(&[1.0, 2.0, 3.0]);
    }
}

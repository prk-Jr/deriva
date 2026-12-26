//! Named element-wise operations and Rust's arithmetic operators.

use std::ops::{Add, Div, Mul, Neg, Sub};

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
    #[should_panic(expected = "add: shapes [2] and [3] are incompatible")]
    fn operators_panic_with_the_error_message() {
        let _ = &v(&[1.0, 2.0]) + &v(&[1.0, 2.0, 3.0]);
    }
}

//! Hessian–vector products from two reverse-mode gradients, and exact
//! products for functions whose Hessian is known.
//!
//! Shared by the `hessian_vector` example and `tests/hessian_vector.rs`.

use std::error::Error;
use std::fmt;

use deriva_tensor::{Tensor, TensorError, Var};

/// A scalar function of a `[1, n]` row, built from `Var` operations.
pub type Function = fn(&Var) -> Result<Var, TensorError>;

/// Why a gradient or a product could not be computed.
#[derive(Debug, PartialEq)]
pub enum HvpError {
    /// The step is not a finite positive number.
    Step(f64),
    /// The point and the direction have different lengths, or are empty.
    Length {
        /// Entries of the point.
        point: usize,
        /// Entries of the direction.
        direction: usize,
    },
    /// The function returned more than one number.
    NotScalar(Vec<usize>),
    /// A tensor operation failed.
    Tensor(TensorError),
}

impl fmt::Display for HvpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Step(h) => write!(f, "the step must be finite and positive, not {h}"),
            Self::Length { point, direction } => {
                write!(f, "point has {point} entries, direction {direction}")
            }
            Self::NotScalar(shape) => write!(f, "the function returned shape {shape:?}"),
            Self::Tensor(error) => write!(f, "{error}"),
        }
    }
}

impl Error for HvpError {}

impl From<TensorError> for HvpError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// The gradient of `f` at `x`, from one forward and one backward pass on a
/// fresh leaf, so no earlier gradient can accumulate into it.
///
/// # Errors
///
/// If `x` is empty, `f` fails or does not return a single number.
pub fn gradient(f: Function, x: &[f64]) -> Result<Vec<f64>, HvpError> {
    if x.is_empty() {
        return Err(HvpError::Length {
            point: 0,
            direction: 0,
        });
    }
    let leaf = Var::new(Tensor::from_vec(x.to_vec(), &[1, x.len()])?);
    let y = f(&leaf)?;
    if y.value().len() != 1 {
        return Err(HvpError::NotScalar(y.shape()));
    }
    y.backward()?;
    // A function that ignores `x` leaves no gradient on it: the gradient is 0.
    Ok(leaf
        .grad()
        .map_or_else(|| vec![0.0; x.len()], |g| g.to_vec()))
}

/// The central difference `(g(x + h v) - g(x - h v)) / (2 h)` of the
/// gradient `g` of `f`: an approximation of the Hessian–vector product
/// `H(x) v` that uses only first-order reverse mode.
///
/// # Errors
///
/// If `h` is not finite and positive, the lengths differ, or a gradient fails.
pub fn central_hvp(f: Function, x: &[f64], v: &[f64], h: f64) -> Result<Vec<f64>, HvpError> {
    if !(h.is_finite() && h > 0.0) {
        return Err(HvpError::Step(h));
    }
    if x.len() != v.len() || x.is_empty() {
        return Err(HvpError::Length {
            point: x.len(),
            direction: v.len(),
        });
    }
    let shifted =
        |sign: f64| -> Vec<f64> { x.iter().zip(v).map(|(x, v)| x + sign * h * v).collect() };
    let forward = gradient(f, &shifted(1.0))?;
    let backward = gradient(f, &shifted(-1.0))?;
    Ok(forward
        .iter()
        .zip(&backward)
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect())
}

/// Column `index` of the 2 × 2 identity, used to pick one entry of a `[1, 2]`
/// row with a matrix product (`Var` has no indexing operation).
fn pick(x: &Var, index: usize) -> Result<Var, TensorError> {
    let mut column = vec![0.0, 0.0];
    column[index] = 1.0;
    x.matmul(&Var::constant(Tensor::from_vec(column, &[2, 1])?))
}

/// The theory page's example `f(a, b) = a² b + b³` for `x = [a, b]`.
///
/// # Errors
///
/// If `x` is not a `[1, 2]` row.
pub fn theory_cubic(x: &Var) -> Result<Var, TensorError> {
    let (a, b) = (pick(x, 0)?, pick(x, 1)?);
    let a2b = a.try_mul(&a)?.try_mul(&b)?;
    let b3 = b.try_mul(&b)?.try_mul(&b)?;
    Ok(a2b.try_add(&b3)?.sum())
}

/// The exact Hessian of [`theory_cubic`]: `[[2b, 2a], [2a, 6b]]`.
pub fn theory_cubic_hessian(a: f64, b: f64) -> [[f64; 2]; 2] {
    [[2.0 * b, 2.0 * a], [2.0 * a, 6.0 * b]]
}

/// The symmetric matrix `A` of [`quartic`].
pub const COUPLING: [[f64; 3]; 3] = [[2.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 1.0]];

/// `f(x) = ¼ Σ xᵢ⁴ + ½ xᵀ A x` for a `[1, 3]` row, with `A` = [`COUPLING`].
/// Its gradient is `xᵢ³ + (A x)ᵢ` and its Hessian `diag(3 xᵢ²) + A`.
///
/// # Errors
///
/// If `x` is not a `[1, 3]` row.
pub fn quartic(x: &Var) -> Result<Var, TensorError> {
    let squares = x.try_mul(x)?;
    let fourth = squares.try_mul(&squares)?.sum().mul_scalar(0.25);
    let a = Tensor::from_vec(COUPLING.concat(), &[3, 3])?;
    let quadratic = x
        .matmul(&Var::constant(a))?
        .try_mul(x)?
        .sum()
        .mul_scalar(0.5);
    fourth.try_add(&quadratic)
}

/// The exact product `(diag(3 xᵢ²) + A) v` for [`quartic`].
pub fn quartic_hvp(x: &[f64; 3], v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        let coupled: f64 = (0..3).map(|j| COUPLING[i][j] * v[j]).sum();
        3.0 * x[i] * x[i] * v[i] + coupled
    })
}

/// The largest absolute difference between two equally long lists.
/// NaN anywhere gives NaN.
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lists of different lengths");
    a.iter().zip(b).fold(0.0, |worst, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() || worst.is_nan() {
            f64::NAN
        } else {
            worst.max(d)
        }
    })
}

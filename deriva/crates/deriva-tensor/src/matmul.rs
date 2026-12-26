//! Matrix multiplication.

use crate::shape::element_count;
use crate::{Tensor, TensorError};

impl Tensor {
    /// The matrix product of an `[m, k]` and a `[k, n]` tensor.
    ///
    /// Element `[i, j]` of the `[m, n]` result is the sum over `p` of
    /// `self[i, p] * other[p, j]`. Inputs that are not contiguous are copied.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] unless both tensors have rank 2 and the
    /// inner sizes agree, or [`TensorError::SizeOverflow`].
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        let (m, k, n) = match (self.shape(), other.shape()) {
            (&[m, k], &[inner, n]) if k == inner => (m, k, n),
            _ => {
                return Err(TensorError::ShapeMismatch {
                    op: "matmul",
                    left: self.shape.clone(),
                    right: other.shape.clone(),
                });
            }
        };
        let mut c = vec![0.0; element_count(&[m, n])?];
        // With k = 0 every sum is empty; with m = 0 or n = 0 there is no
        // result. `chunks_exact` does not accept a length of 0.
        if k > 0 && !c.is_empty() {
            multiply(&self.to_vec(), &other.to_vec(), &mut c, k, n);
        }
        Tensor::from_vec(c, &[m, n])
    }
}

/// Adds the product of row-major `a` (rows of length `k`) and `b` (rows of
/// length `n`) into `c`, in loop order i, p, j: every inner step moves by one
/// element in both `b` and `c`.
fn multiply(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                *c_ij += a_ip * b_pj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_a_known_pair() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn rejects_wrong_ranks_and_inner_sizes() {
        let a = Tensor::zeros(&[2, 3]).unwrap();
        assert!(a.matmul(&a).is_err());
        assert!(a.matmul(&Tensor::arange(3)).is_err());
        assert!(Tensor::scalar(1.0).matmul(&a).is_err());
    }

    #[test]
    fn zero_sized_matrices_follow_the_definition() {
        let product = |m, k, n| {
            let a = Tensor::zeros(&[m, k]).unwrap();
            a.matmul(&Tensor::zeros(&[k, n]).unwrap()).unwrap()
        };
        assert_eq!(product(2, 0, 3), Tensor::zeros(&[2, 3]).unwrap());
        assert_eq!(product(0, 2, 3).shape(), &[0, 3]);
        assert_eq!(product(2, 3, 0).shape(), &[2, 0]);
    }

    #[test]
    fn nan_is_not_hidden_by_a_zero() {
        let zero = Tensor::zeros(&[1, 1]).unwrap();
        let nan = Tensor::full(&[1, 1], f64::NAN).unwrap();
        assert!(zero.matmul(&nan).unwrap().item().unwrap().is_nan());
    }
}

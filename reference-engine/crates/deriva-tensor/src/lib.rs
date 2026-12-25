//! # deriva-tensor
//!
//! N-dimensional `f64` tensors with automatic differentiation, built from
//! first principles.
//!
//! ```
//! use deriva_tensor::{Tensor, Var};
//!
//! // L = sum(x * x), so the gradient of L with respect to x is 2x.
//! let x = Var::new(Tensor::vector(&[1.0, -2.0, 3.0]));
//! x.try_mul(&x)?.sum().backward()?;
//! assert_eq!(x.grad().unwrap().to_vec(), [2.0, -4.0, 6.0]);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod autograd;
mod backward;
pub mod broadcast;
pub mod elementwise;
pub mod error;
pub mod indexing;
pub mod matmul;
pub mod ops;
pub mod reduce;
pub mod shape;
pub mod summation;
pub mod tensor;

pub use autograd::Var;
pub use broadcast::broadcast_shapes;
pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;

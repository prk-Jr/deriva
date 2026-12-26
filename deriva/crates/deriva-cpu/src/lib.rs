//! Inspectable CPU operations over immutable tensors.
//! Pure closures are required for scheduling-independent element results.
//! Finite bit equality is tested per build/platform; NaN payloads are not promised.
//!
//! ```
//! use deriva_cpu::sequential;
//! use deriva_tensor::Tensor;
//! assert_eq!(sequential::sum(&Tensor::vector(&[1.0, 2.0, 3.0])), 6.0);
//! ```

pub mod kernels;
pub mod layout;
pub mod matmul;
pub mod packing;
pub mod parallel;
pub mod reductions;
pub mod scoped;
pub mod sequential;

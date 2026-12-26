//! # deriva-core
//!
//! Foundational mathematical and numerical utilities for Deriva.
//!
//! - [`differentiation`] estimates derivatives of functions with one input.
//! - [`gradient`] estimates gradients of functions with several inputs.
//! - [`descent`] minimises a function by following its gradient downhill.
//!
//! ```
//! use deriva_core::{central_difference, central_gradient};
//!
//! // The derivative of x² is 2x, so at x = 3 the slope is 6.
//! let slope = central_difference(|x| x * x, 3.0, 1e-5)?;
//! assert!((slope - 6.0).abs() < 1e-8);
//!
//! // The gradient of x² + y² is (2x, 2y), so at (3, 4) it is (6, 8).
//! let gradient = central_gradient(|p| p[0] * p[0] + p[1] * p[1], &[3.0, 4.0], 1e-5)?;
//! assert!((gradient[0] - 6.0).abs() < 1e-8);
//! assert!((gradient[1] - 8.0).abs() < 1e-8);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod descent;
pub mod differentiation;
pub mod gradient;

pub use descent::{
    DescentError, DescentReport, DescentSettings, StopReason, descent_step, gradient_descent,
};
pub use differentiation::{DerivativeError, central_difference, forward_difference};
pub use gradient::{GradientError, central_gradient, forward_gradient, norm};

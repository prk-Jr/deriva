//! # deriva-autograd
//!
//! A scalar automatic-differentiation engine.
//!
//! ```
//! use deriva_autograd::Value;
//!
//! // d/dx tanh(x²) = 2x (1 - tanh²(x²))
//! let x = Value::new(0.5);
//! let y = x.pow(2.0).tanh();
//! y.backward();
//! assert!((x.grad() - (1.0 - 0.25_f64.tanh().powi(2))).abs() < 1e-12);
//! ```

pub mod backward;
pub mod graph;
pub mod op;
pub mod ops;
pub mod snapshot;
pub mod value;

pub use backward::BackwardStep;
pub use op::Op;
pub use snapshot::{SnapshotError, Stage};
pub use value::Value;

//! Neural networks on the tensor engine.
//!
//! ```
//! use deriva_nn::{Layer, Linear};
//! use deriva_tensor::{Tensor, Var};
//! let model = Linear::from_tensors(Tensor::zeros(&[2, 3])?, Tensor::zeros(&[3])?)?;
//! assert_eq!(model.forward(&Var::constant(Tensor::zeros(&[4, 2])?))?.shape(), [4, 3]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod activation;
pub mod adam;
pub mod data;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod metrics;
pub mod optimizer;
pub mod random;
pub mod sequential;
pub mod sgd;
pub mod synthetic;
pub mod train;

pub use activation::Activation;
pub use adam::{Adam, AdamSettings};
pub use data::{Dataset, Standardizer};
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use optimizer::Optimizer;
pub use random::Random;
pub use sequential::Sequential;
pub use sgd::{Sgd, SgdSettings};
pub use train::{EpochRecord, Evaluation, FitSettings, evaluate, fit, train_epoch};

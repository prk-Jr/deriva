//! Convolutional networks on the tensor engine, without new autograd
//! operations: patches are taken with a constant 0/1 matrix, so every
//! gradient comes from `matmul`, `reshape` and `transpose`. The `shapes`
//! module draws the small synthetic images the experiments use.
//!
//! ```
//! use deriva_nn::{Init, Layer, Random};
//! use deriva_tensor::{Tensor, Var};
//! use deriva_vision::{AvgPool2d, Conv2d, Window};
//! // Two 8×8 one-channel images; 4 filters of 3×3 keep the size (padding 1).
//! let conv = Conv2d::new(Window::new(8, 8, 3, 1, 1)?, 1, 4, Init::He, &mut Random::new(1))?;
//! let pool = AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 4)?;
//! let images = Var::constant(Tensor::zeros(&[2, 64])?);
//! assert_eq!(pool.forward(&conv.forward(&images)?)?.shape(), [2, 4 * 4 * 4]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod conv;
pub mod patches;
pub mod pool;
pub mod shapes;
pub mod window;

pub use conv::Conv2d;
pub use patches::{extract_patches, selection_matrix};
pub use pool::{AvgPool2d, averaging_matrix};
pub use window::Window;

//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod batch_norm;
pub mod clip;
pub mod dropout;
pub mod fit;
pub mod loss;
pub mod mode;
pub mod schedule;
pub mod scheduled;

pub use batch_norm::{BatchNorm, BatchNormSettings, RunningStats};
pub use clip::{clip_gradient_norm, gradient_norm};
pub use dropout::Dropout;
pub use fit::{RunSettings, fit_with_mode};
pub use loss::cross_entropy;
pub use mode::{Mode, Phase};
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};

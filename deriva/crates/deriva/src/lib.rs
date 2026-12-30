//! # Deriva
//!
//! A deep-learning engine written from first principles in the Deriva
//! course. This crate adds no code of its own: it gathers the course's
//! crates under one name, so a program depends on `deriva` alone.
//!
//! | Module | Crate | What it holds | Course part |
//! | --- | --- | --- | --- |
//! | [`numerical`] | `deriva-core` | finite differences, gradient descent | I |
//! | [`autograd`] | `deriva-autograd` | scalar automatic differentiation | II |
//! | [`tensor`] | `deriva-tensor` | tensors and tensor autograd | III |
//! | [`nn`] | `deriva-nn` | layers, losses, optimizers, training | IV |
//! | [`cpu`] | `deriva-cpu` | parallel CPU kernels | V |
//! | [`gpu`] | `deriva-gpu` | GPU kernels through `wgpu` | VI |
//! | [`engine`] | `deriva-engine` | graphs, backends, the MLP archive | VII |
//! | [`vision`] | `deriva-vision` | convolution and pooling | IX |
//! | [`attention`] | `deriva-attention` | attention and transformers | X |
//! | [`io`] | `deriva-io` | data files and model files | XI |
//! | [`train`] | `deriva-train` | schedules, clipping, dropout, batch normalization | XII |
//!
//! The [`prelude`] re-exports the names most programs need:
//!
//! ```
//! use deriva::prelude::*;
//!
//! let model = Sequential::mlp(&[2, 4, 3], Activation::Tanh, Init::Xavier, &mut Random::new(1))?;
//! let scores = model.forward(&Var::constant(Tensor::zeros(&[5, 2])?))?;
//! assert_eq!(scores.shape(), [5, 3]);
//! # Ok::<(), NnError>(())
//! ```

pub use deriva_attention as attention;
pub use deriva_autograd as autograd;
pub use deriva_core as numerical;
pub use deriva_cpu as cpu;
pub use deriva_engine as engine;
pub use deriva_gpu as gpu;
pub use deriva_io as io;
pub use deriva_nn as nn;
pub use deriva_tensor as tensor;
pub use deriva_train as train;
pub use deriva_vision as vision;

/// The types and functions most programs use, for `use deriva::prelude::*`.
///
/// It is a short, explicit list: names that clash or are rarely needed stay
/// in their modules (for example [`crate::autograd::Value`], the scalar
/// value of Part II, and [`crate::engine::model::Model`]).
pub mod prelude {
    pub use deriva_attention::{
        Decoding, Transformer, TransformerConfig, Vocabulary, generate, next_token_window,
    };
    pub use deriva_io::{
        ArchiveError, CnnLayer, CnnSpec, Columns, Corpus, DataError, ImageFile, ImageModel,
        ImageSet, Kind, Scaler, TabularModel, TextModel, kind_of, parse_table, read_image_file,
        read_images,
    };
    pub use deriva_nn::{
        Activation, Adam, AdamSettings, Dataset, Init, Layer, Linear, NnError, Optimizer, Random,
        Sequential, Sgd, SgdSettings, cross_entropy, evaluate, train_epoch,
    };
    pub use deriva_tensor::{Tensor, TensorError, Var};
    pub use deriva_train::{
        BatchNorm, BatchNormSettings, Dropout, LrSchedule, Mode, Phase, Schedule, Scheduled,
        clip_gradient_norm, fit_with_mode,
    };
    pub use deriva_vision::{AvgPool2d, Conv2d, Window};
}

//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::{Transformer, TransformerConfig};
//! use deriva_nn::Random;
//! let config = TransformerConfig {
//!     vocab: 5,
//!     dim: 8,
//!     heads: 2,
//!     layers: 1,
//!     hidden: 16,
//!     positions: true,
//! };
//! let model = Transformer::new(config, &mut Random::new(1))?;
//! // One row of next-token scores per input token.
//! assert_eq!(model.forward(&[0, 3, 1])?.shape(), [3, 5]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod attention;
pub mod block;
pub mod embedding;
pub mod language;
pub mod model;
pub mod norm;
pub mod softmax;
pub mod tasks;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use block::TransformerBlock;
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use language::{Decoding, generate, next_token_window};
pub use model::{Transformer, TransformerConfig};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use tasks::k_back;
pub use vocab::{UnknownCharacter, Vocabulary};

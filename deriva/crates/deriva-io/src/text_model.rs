//! A saved character language model: the transformer's sizes, its context
//! length, its vocabulary and every parameter.
//!
//! Format version 1 also fixes what the sizes do not say: sinusoidal
//! position codes (when enabled) and layer normalization with epsilon 1e-5,
//! exactly as Part X's `Transformer::new` builds them. A model built any
//! other way would need a new version.

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_nn::Random;

use crate::archive::{ArchiveError, Kind, MAX_PARAMETERS, Reader, Writer};
use crate::corpus::MAX_VOCABULARY;

/// The largest width, MLP size and context accepted.
pub const MAX_SIZE: usize = 4096;

/// The most transformer blocks accepted.
pub const MAX_BLOCKS: usize = 64;

/// The number of parameter numbers of a transformer, or `None` if it
/// overflows. Per block: two layer norms (`4d`), the attention projections
/// (`4d²`: query, key and value of width `d / heads` per head, plus an output
/// projection per head) and the MLP (`2dh + h + d`).
pub fn parameter_count(config: &TransformerConfig) -> Option<usize> {
    let TransformerConfig {
        vocab: v,
        dim: d,
        hidden: h,
        layers,
        ..
    } = *config;
    let square = d.checked_mul(d)?.checked_mul(4)?;
    let mlp = d
        .checked_mul(h)?
        .checked_mul(2)?
        .checked_add(h)?
        .checked_add(d)?;
    let block = square.checked_add(mlp)?.checked_add(d.checked_mul(4)?)?;
    let tables = v.checked_mul(d)?.checked_mul(2)?.checked_add(v)?;
    block
        .checked_mul(layers)?
        .checked_add(tables)?
        .checked_add(d.checked_mul(2)?)
}

/// The most numbers one forward pass over a full context may hold
/// (128 MiB of `f64`), as counted by [`activation_count`].
pub const MAX_ACTIVATION: usize = 1 << 24;

/// The numbers a forward pass over `context` tokens holds, roughly: per
/// block, the attention weights of every head (`heads · context²`) and the
/// block's vectors (`context · (4·width + MLP units)`). `None` on overflow.
/// Generation never runs the model on more than `context` tokens, so this
/// bounds its memory too, however many characters it adds.
pub fn activation_count(config: &TransformerConfig, context: usize) -> Option<usize> {
    let weights = config.heads.checked_mul(context)?.checked_mul(context)?;
    let vectors = config
        .dim
        .checked_mul(4)?
        .checked_add(config.hidden)?
        .checked_mul(context)?;
    weights.checked_add(vectors)?.checked_mul(config.layers)
}

fn check_activation(config: &TransformerConfig, context: usize) -> Result<(), ArchiveError> {
    match activation_count(config, context) {
        Some(count) if count <= MAX_ACTIVATION => Ok(()),
        count => Err(ArchiveError::TooLarge {
            what: "numbers in one forward pass",
            value: count.unwrap_or(usize::MAX),
            limit: MAX_ACTIVATION,
        }),
    }
}

/// A transformer with the vocabulary it reads and writes and the number of
/// tokens it looks at.
pub struct TextModel {
    vocabulary: Vocabulary,
    context: usize,
    model: Transformer,
}

impl TextModel {
    /// Puts the pieces together.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] unless the vocabulary has one token per
    /// row of the embedding table and the context is between 1 and
    /// [`MAX_SIZE`].
    pub fn new(
        vocabulary: Vocabulary,
        context: usize,
        model: Transformer,
    ) -> Result<Self, ArchiveError> {
        let tokens = model.config().vocab;
        if vocabulary.len() != tokens {
            let characters = vocabulary.len();
            return Err(ArchiveError::Invalid(format!(
                "a vocabulary of {characters} characters for a model of {tokens} tokens"
            )));
        }
        if !(1..=MAX_SIZE).contains(&context) {
            return Err(ArchiveError::Invalid(format!(
                "a context of {context} tokens; it must be between 1 and {MAX_SIZE}"
            )));
        }
        check_activation(&model.config(), context)?;
        Ok(Self {
            vocabulary,
            context,
            model,
        })
    }

    /// The characters the model knows.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// How many tokens each prediction looks back at.
    pub fn context(&self) -> usize {
        self.context
    }

    /// The transformer.
    pub fn model(&self) -> &Transformer {
        &self.model
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let config = self.model.config();
        let mut writer = Writer::new(Kind::Text);
        writer.size("tokens", config.vocab)?;
        writer.size("width", config.dim)?;
        writer.size("heads", config.heads)?;
        writer.size("blocks", config.layers)?;
        writer.size("MLP units", config.hidden)?;
        writer.u8(u8::from(config.positions));
        writer.size("context", self.context)?;
        let ids: Vec<usize> = (0..self.vocabulary.len()).collect();
        writer.text("the vocabulary", &self.vocabulary.decode(&ids))?;
        writer.parameters(&self.model.parameters())?;
        Ok(writer.finish())
    }

    /// Reads and checks a text-model file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]. Sizes are checked, and the parameter bytes
    /// counted, before the transformer is built.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Text)?;
        let config = TransformerConfig {
            vocab: reader.size("tokens", MAX_VOCABULARY)?,
            dim: reader.size("width", MAX_SIZE)?,
            heads: reader.size("heads", MAX_SIZE)?,
            layers: reader.size("blocks", MAX_BLOCKS)?,
            hidden: reader.size("MLP units", MAX_SIZE)?,
            positions: match reader.u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(ArchiveError::Invalid(format!(
                        "position flag {other}; it must be 0 or 1"
                    )));
                }
            },
        };
        let context = reader.size("context", MAX_SIZE)?;
        let characters = reader.text("the vocabulary")?;
        let sorted = characters
            .chars()
            .zip(characters.chars().skip(1))
            .all(|(a, b)| a < b);
        if !sorted {
            return Err(ArchiveError::Invalid(
                "the vocabulary is not sorted or repeats a character".into(),
            ));
        }
        let vocabulary = Vocabulary::from_text(&characters);
        // `usize::MAX` is reported only if the count itself overflowed.
        let count = match parameter_count(&config) {
            Some(count) if count <= MAX_PARAMETERS => count,
            count => {
                return Err(ArchiveError::TooLarge {
                    what: "parameter numbers",
                    value: count.unwrap_or(usize::MAX),
                    limit: MAX_PARAMETERS,
                });
            }
        };
        check_activation(&config, context)?;
        if reader.remaining() < count.saturating_mul(8) {
            return Err(ArchiveError::Truncated);
        }
        // The weights drawn here are all replaced by the stored ones.
        let model = Transformer::new(config, &mut Random::new(0))?;
        reader.parameters(&model.parameters())?;
        reader.finish()?;
        Self::new(vocabulary, context, model)
    }
}

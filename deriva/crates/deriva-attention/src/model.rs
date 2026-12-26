//! A decoder-only transformer: embeddings, blocks, a final norm and a
//! linear layer that scores every token of the vocabulary.

use deriva_nn::{Init, Layer, Linear, NnError, Optimizer, Random, cross_entropy};
use deriva_tensor::{Tensor, Var};

use crate::{Embedding, LayerNorm, TransformerBlock, select_rows, sinusoidal_positions};

/// The sizes of a [`Transformer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformerConfig {
    /// Number of distinct tokens.
    pub vocab: usize,
    /// Width of every position's vector.
    pub dim: usize,
    /// Attention heads per block; must divide `dim`.
    pub heads: usize,
    /// Number of blocks.
    pub layers: usize,
    /// Units in each block's MLP.
    pub hidden: usize,
    /// Whether sinusoidal position codes are added to the embeddings.
    pub positions: bool,
}

/// A causal transformer that gives, for every position, scores (logits)
/// for the token that comes next.
pub struct Transformer {
    config: TransformerConfig,
    embedding: Embedding,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    output: Linear,
}

impl Transformer {
    /// A model with random weights drawn from `random`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for an empty size, or as the layers' constructors.
    pub fn new(config: TransformerConfig, random: &mut Random) -> Result<Self, NnError> {
        if config.layers == 0 {
            return Err(NnError::Zero { what: "layers" });
        }
        let embedding = Embedding::new(config.vocab, config.dim, 1.0, random)?;
        let blocks = (0..config.layers)
            .map(|_| TransformerBlock::new(config.dim, config.heads, config.hidden, random))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            config,
            embedding,
            blocks,
            norm: LayerNorm::new(config.dim, 1e-5)?,
            output: Linear::new(config.dim, config.vocab, Init::Xavier, random)?,
        })
    }

    /// The sizes this model was built with.
    pub fn config(&self) -> TransformerConfig {
        self.config
    }

    /// Handles to every trainable value: embedding table, blocks, final norm
    /// and output layer.
    pub fn parameters(&self) -> Vec<Var> {
        let mut all = vec![self.embedding.table().clone()];
        for block in &self.blocks {
            all.extend(block.parameters());
        }
        all.extend(self.norm.parameters());
        all.extend(self.output.parameters());
        all
    }

    /// The vectors entering the first block: embeddings plus position codes.
    fn embed(&self, tokens: &[usize]) -> Result<Var, NnError> {
        let x = self.embedding.forward(tokens)?;
        if !self.config.positions {
            return Ok(x);
        }
        let codes = sinusoidal_positions(tokens.len(), self.config.dim)?;
        Ok(x.try_add(&Var::constant(codes))?)
    }

    /// Logits of shape `[tokens.len(), vocab]`. Row `t` depends only on
    /// `tokens[..=t]`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no tokens, [`NnError::LabelOutOfRange`] for a
    /// token outside the vocabulary.
    pub fn forward(&self, tokens: &[usize]) -> Result<Var, NnError> {
        let mut x = self.embed(tokens)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        self.output.forward(&self.norm.forward(&x)?)
    }

    /// The attention weights of every head of every block, `[len, len]` each,
    /// for one sequence: `result[block][head]`.
    ///
    /// # Errors
    ///
    /// As [`Transformer::forward`].
    pub fn attention_weights(&self, tokens: &[usize]) -> Result<Vec<Vec<Tensor>>, NnError> {
        let mut x = self.embed(tokens)?;
        let mut all = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let input = block.attention_input(&x)?;
            let heads = block.attention().heads();
            let weights = heads.iter().map(|h| Ok(h.weights(&input)?.value()));
            all.push(weights.collect::<Result<Vec<_>, NnError>>()?);
            x = block.forward(&x)?;
        }
        Ok(all)
    }

    /// Mean cross-entropy of predicting `targets[t]` at position `t`, for
    /// every `t` from `first` on. Earlier positions are not scored.
    ///
    /// # Errors
    ///
    /// [`NnError::LabelCount`] unless there is one target per token;
    /// [`NnError::Zero`] if no position is scored.
    pub fn loss(&self, tokens: &[usize], targets: &[usize], first: usize) -> Result<Var, NnError> {
        if targets.len() != tokens.len() {
            return Err(NnError::LabelCount {
                examples: tokens.len(),
                labels: targets.len(),
            });
        }
        let scored: Vec<usize> = (first..tokens.len()).collect();
        let logits = select_rows(&self.forward(tokens)?, &scored)?;
        cross_entropy(&logits, &targets[first..])
    }

    /// One optimizer step on a batch of `(tokens, targets)` sequences: the
    /// mean of their losses, one backward pass per sequence. Returns that
    /// mean, measured before the step.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for an empty batch, or as [`Transformer::loss`] and
    /// the optimizer.
    pub fn train_step(
        &self,
        optimizer: &mut impl Optimizer,
        batch: &[(Vec<usize>, Vec<usize>)],
        first: usize,
    ) -> Result<f64, NnError> {
        if batch.is_empty() {
            return Err(NnError::Zero { what: "sequences" });
        }
        optimizer.zero_grad();
        let scale = 1.0 / batch.len() as f64;
        let mut total = 0.0;
        for (tokens, targets) in batch {
            let loss = self.loss(tokens, targets, first)?.mul_scalar(scale);
            total += loss.value().item().unwrap_or(f64::NAN);
            loss.backward()?;
        }
        optimizer.step()?;
        Ok(total)
    }

    /// The mean loss over some sequences, without changing anything.
    ///
    /// # Errors
    ///
    /// As [`Transformer::train_step`].
    pub fn mean_loss(
        &self,
        batch: &[(Vec<usize>, Vec<usize>)],
        first: usize,
    ) -> Result<f64, NnError> {
        if batch.is_empty() {
            return Err(NnError::Zero { what: "sequences" });
        }
        let mut total = 0.0;
        for (tokens, targets) in batch {
            total += self
                .loss(tokens, targets, first)?
                .value()
                .item()
                .unwrap_or(f64::NAN);
        }
        Ok(total / batch.len() as f64)
    }
}

---
track: implementation
lesson: Part X · Implementation lesson 4
status: available
prerequisites:
  - text: Training Language Models
    link: /course/part-10/theory/07-training-language-models
  - text: Positional Information
    link: /course/part-10/theory/05-positional-information
  - text: The Transformer Block
    link: /course/part-10/theory/06-the-transformer-block
companions:
  - text: Training Language Models
    link: /course/part-10/theory/07-training-language-models
---

# The Transformer and the k-back Task

<LessonMeta />

Assemble the whole model, embeddings, position codes, blocks, a final norm and an output layer, and train it on a task that cannot be solved without attention: at every position, output the token seen $k$ places earlier. Then print the trained attention weights and watch the model look exactly three places back. Continue in the workspace of [The Transformer Block](/course/part-10/implementation/03-transformer-block).

## Learning objective

Train a one-block transformer from random weights to perfect accuracy on held-out k-back sequences, read its attention pattern, and measure what removing the position codes costs.

## Before you start

| Theory | Used for |
| --- | --- |
| [The model and its loss](/course/part-10/theory/07-training-language-models#loss) | `Transformer::forward` and `Transformer::loss`. |
| [Batches without a batch dimension](/course/part-10/theory/07-training-language-models#batches) | `Transformer::train_step`. |
| [Where the order goes](/course/part-10/theory/05-positional-information#where) and [what the causal mask leaks](/course/part-10/theory/05-positional-information#causal-leak) | The `positions` switch and the no-positions run. |
| [Why the networks so far are not enough](/course/part-10/theory/01-sequences-and-tokens#why-not-mlp) | Why this task needs attention. |
| [Adam](/course/part-4/theory/06-optimizers#adam) | The optimizer, unchanged from Part IV. |

Tools: as before. The training outputs below were recorded with Rust 1.99.1 on an Apple M3 running macOS. They depend on the last bits of `exp`, `ln`, `sin` and `cos`, which come from the platform's maths library, so they are compared exactly only on macOS; on Linux the commands run but the numbers may differ slightly. The example takes about 15 seconds in the default debug build.

## The task {#kback-task}

Each example is a sequence of $T=10$ tokens drawn independently and uniformly from $V=8$ symbols. The target at position $t$ is the token at position $t-3$; positions 0, 1 and 2 have no target and are not scored.

| $t$ | 0 | 1 | 2 | 3 | 4 | 5 | … |
| --- | --- | --- | --- | --- | --- | --- | --- |
| token | 0 | 5 | 4 | 0 | 1 | 5 | … |
| target | — | — | — | 0 | 5 | 4 | … |

Why it needs attention: the token three back is independent of everything at position $t$ itself, so a model that sees only its own position (the per-position MLP of [Theory 1 §5](/course/part-10/theory/01-sequences-and-tokens#why-not-mlp)) can do no better than guess, with expected loss $\ln 8\approx2.0794$ and accuracy $1/8$. To beat that, position $t$ must find position $t-3$. That is a *positional* lookup, so it also needs to know where positions are. Fresh random sequences are drawn for every batch and a separate seed makes 200 test sequences, so the model cannot memorize answers.

## What you will build

```text
crates/deriva-attention/
  src/model.rs            TransformerConfig, Transformer
  src/tasks.rs            k_back
  src/lib.rs              (replaced)
  tests/model.rs
  examples/attn_kback.rs
```

**Overview only:**

```rust
pub struct TransformerConfig { pub vocab, pub dim, pub heads, pub layers, pub hidden: usize, pub positions: bool }
impl Transformer {
    pub fn new(config: TransformerConfig, random: &mut Random) -> Result<Self, NnError>;
    pub fn forward(&self, tokens: &[usize]) -> Result<Var, NnError>;          // [T, vocab]
    pub fn attention_weights(&self, tokens: &[usize]) -> Result<Vec<Vec<Tensor>>, NnError>;
    pub fn loss(&self, tokens: &[usize], targets: &[usize], first: usize) -> Result<Var, NnError>;
    pub fn train_step(&self, optimizer: &mut impl Optimizer, batch: &[(Vec<usize>, Vec<usize>)], first: usize) -> Result<f64, NnError>;
    pub fn mean_loss(&self, batch: &[(Vec<usize>, Vec<usize>)], first: usize) -> Result<f64, NnError>;
}
pub fn k_back(random: &mut Random, len: usize, vocab: usize, k: usize) -> Result<(Vec<usize>, Vec<usize>), NnError>;
```

## Step 1 — src/model.rs {#step-model}

`forward` is the formula of [Theory 7 §1](/course/part-10/theory/07-training-language-models#loss). `loss` scores rows `first..T` by selecting them with `select_rows` and calling Part IV's `cross_entropy`. `train_step` runs one backward pass per sequence on its loss divided by the batch size, then one optimizer step ([Theory 7 §2](/course/part-10/theory/07-training-language-models#batches)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `#[derive(Clone, Copy, PartialEq, Eq)]` on the config | Five sizes and a flag: cheap to copy, comparable in tests. | [`derive`](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq) |
| `collect::<Result<Vec<_>, _>>()?` for the blocks | Build `layers` blocks, stopping at the first error. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Var::constant(sinusoidal_positions(...))` | Position codes have no gradient. | [The course's choice](/course/part-10/theory/05-positional-information#decision) |
| `select_rows(&logits, &scored)` and `cross_entropy` | Score only positions with a target, with the stable loss of Part IV. | [The model and its loss](/course/part-10/theory/07-training-language-models#loss) |
| `&mut impl Optimizer` | Accept `Adam` or `Sgd` without naming either; the compiler generates a copy per optimizer type. | [How generics are compiled](/course/theory/08-rust-building-blocks#how-generics-are-compiled-monomorphization) |
| `mul_scalar(1/B)` then `backward()` per sequence | Gradients accumulate into the batch mean. | [Batches without a batch dimension](/course/part-10/theory/07-training-language-models#batches) |
| `item().unwrap_or(f64::NAN)` | A loss is one number; if it were not, report NaN rather than panic. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

**Alternatives not chosen.**

- *Implementing `Layer` for the model.* `Layer::forward` takes a `Var`; the model takes token ids. A separate `forward(&[usize])` says what it really needs.
- *A batched 3-D forward pass.* Part III's matrix product is 2-D; accumulating per-sequence gradients is mathematically the same and needs no new tensor code.
- *Part IV's `fit`.* It shuffles rows of one matrix and computes accuracy over classes; a k-back example is a whole sequence with only some positions scored.
- *Tying the output layer to the embedding table.* Many language models reuse $E^{\mathsf T}$ as the output weights; a separate `Linear` keeps every parameter's role visible.

::: code-group

```rust [crates/deriva-attention/src/model.rs]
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
```

:::

## Step 2 — Declare the model module {#step-lib-model}

Add `model` to the crate root. The documentation test now builds a two-head model and checks that three tokens give a `[3, 5]` matrix of scores. Save it as `crates/deriva-attention/src/lib.rs`; Step 4 replaces it.

::: code-group

```rust [crates/deriva-attention/src/lib.rs (milestone 1)]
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
pub mod model;
pub mod norm;
pub mod softmax;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use block::TransformerBlock;
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use model::{Transformer, TransformerConfig};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

### Milestone 1: the model builds and runs {#milestone-model}

Run only the documentation test; it constructs a `Transformer` and runs a forward pass. The timings may differ:

```bash
cargo test -p deriva-attention --doc
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-attention --doc]

running 1 test
test crates/deriva-attention/src/lib.rs - (line 3) ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

all doctests ran in 0.63s; merged doctests compilation took 0.32s
```

:::

## Step 3 — src/tasks.rs {#step-tasks}

`k_back` draws one sequence and its targets. Unscored positions get target 0; any value would do, since `loss(…, first = k)` never reads them.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `random.below(vocab)` | Uniform, seeded tokens from Part IV's generator. | [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) |
| `NnError::InvalidSetting` for `k >= len` | Such a sequence would have nothing to score. | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |

**Alternatives not chosen.** A copy task (repeat the first half of the sequence in the second half) also needs attention, but its offset changes with the length; a fixed offset gives one clean diagonal to look for in the weights.

::: code-group

```rust [crates/deriva-attention/src/tasks.rs]
//! A synthetic task that only attention can solve.

use deriva_nn::{NnError, Random};

/// One sequence of `len` tokens drawn uniformly from `vocab`, with the
/// targets of the "k back" task: `targets[t] = tokens[t - k]`. Positions
/// before `k` have no defined target and get 0; score from `k` on.
///
/// # Errors
///
/// [`NnError::Zero`] if `vocab` is 0, [`NnError::InvalidSetting`] unless
/// `k < len`.
pub fn k_back(
    random: &mut Random,
    len: usize,
    vocab: usize,
    k: usize,
) -> Result<(Vec<usize>, Vec<usize>), NnError> {
    if vocab == 0 {
        return Err(NnError::Zero { what: "tokens" });
    }
    if k >= len {
        return Err(NnError::InvalidSetting {
            name: "k (it must be below the length)",
            value: k as f64,
        });
    }
    let tokens: Vec<usize> = (0..len).map(|_| random.below(vocab)).collect();
    let targets = (0..len)
        .map(|t| if t < k { 0 } else { tokens[t - k] })
        .collect();
    Ok((tokens, targets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_repeat_the_token_k_steps_back() {
        let (tokens, targets) = k_back(&mut Random::new(7), 6, 4, 2).unwrap();
        assert_eq!(targets[..2], [0, 0]);
        assert_eq!(targets[2..], tokens[..4]);
        assert!(tokens.iter().all(|&t| t < 4));
        assert!(k_back(&mut Random::new(7), 3, 4, 3).is_err());
        assert!(k_back(&mut Random::new(7), 3, 0, 1).is_err());
    }
}
```

:::

## Step 4 — The crate root for this lesson {#step-lib}

Declare `tasks` and re-export `k_back`. This replaces the milestone file.

::: code-group

```rust [crates/deriva-attention/src/lib.rs]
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
pub mod model;
pub mod norm;
pub mod softmax;
pub mod tasks;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use block::TransformerBlock;
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use model::{Transformer, TransformerConfig};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use tasks::k_back;
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 5 — tests/model.rs {#step-tests}

- **Shapes.** Four tokens give `[4, 6]` logits; attention weights come per block and per head, and position 0's single weight is exactly 1.
- **Parameter count.** The total equals the layer-by-layer formula of [Theory 6 §6](/course/part-10/theory/06-the-transformer-block#parameters) plus embeddings, final norm and output layer.
- **Causality.** Changing tokens 2 and 3 leaves rows 0 and 1 of the logits bit-identical, through two blocks.
- **Positions.** With one block and no codes, swapping the first two tokens changes the last row by at most $10^{-12}$ (only the order of a sum changes); with codes it changes by more than $10^{-3}$ ([Theory 5 §5](/course/part-10/theory/05-positional-information#causal-leak)).
- **Scored positions.** `loss(…, first = 2)` equals `cross_entropy` on rows 2 to 4 exactly; a label-count mismatch and `first = T` are errors.
- **Batch gradient.** One SGD step with learning rate 1 through `train_step` lands every parameter exactly where one step along the gradient of the explicitly averaged loss does, within $10^{-12}$.
- **Learning.** 150 steps on a smaller k-back task ($V=4$, $T=6$, $k=2$) bring the test loss below 0.5, well under $\ln 4\approx1.386$. The threshold leaves a wide margin; it is a check that training works at all, not a recorded number.

::: code-group

```rust [crates/deriva-attention/tests/model.rs]
//! The whole model: shapes, causality, the scored positions and training.

use deriva_attention::{Transformer, TransformerConfig, k_back, select_rows};
use deriva_nn::{Adam, AdamSettings, NnError, Random, Sgd, SgdSettings, cross_entropy};

fn config(positions: bool) -> TransformerConfig {
    TransformerConfig {
        vocab: 6,
        dim: 8,
        heads: 2,
        layers: 2,
        hidden: 16,
        positions,
    }
}

fn model() -> Transformer {
    Transformer::new(config(true), &mut Random::new(1)).unwrap()
}

#[test]
fn every_position_gets_one_score_per_token() {
    let model = model();
    assert_eq!(model.forward(&[0, 5, 2, 2]).unwrap().shape(), [4, 6]);
    assert_eq!(model.config(), config(true));
    let weights = model.attention_weights(&[0, 5, 2]).unwrap();
    assert_eq!((weights.len(), weights[0].len()), (2, 2));
    assert_eq!(weights[1][0].shape(), [3, 3]);
    assert_eq!(weights[0][1].get(&[0, 0]).unwrap(), 1.0); // nothing else to see
}

#[test]
fn parameters_are_counted_layer_by_layer() {
    let model = model();
    // Embedding 6 x 8; per block 2 x 16 (norms) + 2 x (3 x 8 x 4 + 4 x 8)
    // (heads) + 8 x 16 + 16 + 16 x 8 + 8 (MLP); final norm 16; output 8 x 6 + 6.
    let block = 32 + 256 + 280;
    let total: usize = model.parameters().iter().map(|p| p.value().len()).sum();
    assert_eq!(total, 48 + 2 * block + 16 + 54);
}

#[test]
fn scores_for_earlier_positions_ignore_later_tokens() {
    let model = model();
    let a = model.forward(&[1, 2, 3, 4]).unwrap().value().to_vec();
    let b = model.forward(&[1, 2, 0, 5]).unwrap().value().to_vec();
    assert_eq!(a[..12], b[..12]);
    assert_ne!(a[12..], b[12..]);
}

#[test]
fn without_position_codes_one_block_cannot_tell_the_order_apart() {
    for positions in [true, false] {
        let one_block = TransformerConfig {
            layers: 1,
            ..config(positions)
        };
        let model = Transformer::new(one_block, &mut Random::new(1)).unwrap();
        // The last position sees the same tokens in both orders.
        let a = model.forward(&[1, 2, 3]).unwrap().value().to_vec();
        let b = model.forward(&[2, 1, 3]).unwrap().value().to_vec();
        let gap = a[12..].iter().zip(&b[12..]).map(|(x, y)| (x - y).abs());
        let gap = gap.fold(0.0, f64::max);
        // Without codes only the order of a sum changes: rounding at most.
        assert_eq!(gap > 1e-3, positions, "positions {positions}, gap {gap}");
        assert!(positions || gap < 1e-12, "gap {gap}");
    }
}

#[test]
fn the_loss_scores_only_positions_from_first_on() {
    let model = model();
    let (tokens, targets) = ([1, 2, 3, 4, 5], [0, 0, 1, 2, 3]);
    let loss = model
        .loss(&tokens, &targets, 2)
        .unwrap()
        .value()
        .item()
        .unwrap();
    let logits = select_rows(&model.forward(&tokens).unwrap(), &[2, 3, 4]).unwrap();
    let expected = cross_entropy(&logits, &[1, 2, 3]).unwrap().value().item();
    assert_eq!(Some(loss), expected);
    let mismatch = model.loss(&tokens, &targets[..4], 0).err();
    let wanted = NnError::LabelCount {
        examples: 5,
        labels: 4,
    };
    assert_eq!(mismatch, Some(wanted));
    assert!(model.loss(&tokens, &targets, 5).is_err());
}

#[test]
fn a_training_step_follows_the_gradient_of_the_mean_loss() {
    let batch = vec![
        (vec![1, 2, 3, 4], vec![0, 1, 2, 3]),
        (vec![4, 4, 0, 1], vec![0, 4, 4, 0]),
    ];
    // Model a: one train_step with plain SGD, learning rate 1.
    let a = model();
    let settings = SgdSettings {
        learning_rate: 1.0,
        ..SgdSettings::default()
    };
    let mut sgd = Sgd::new(a.parameters(), settings).unwrap();
    let mean = a.train_step(&mut sgd, &batch, 1).unwrap();
    // Model b, identical: the gradient of the mean of the two losses.
    let b = model();
    let first = b.loss(&batch[0].0, &batch[0].1, 1).unwrap();
    let second = b.loss(&batch[1].0, &batch[1].1, 1).unwrap();
    let total = first.try_add(&second).unwrap().mul_scalar(0.5);
    assert!((total.value().item().unwrap() - mean).abs() < 1e-15);
    total.backward().unwrap();
    for (pa, pb) in a.parameters().iter().zip(b.parameters()) {
        let stepped = pb.value().try_sub(&pb.grad().unwrap()).unwrap();
        for (x, y) in pa.value().iter().zip(stepped.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    assert!(a.train_step(&mut sgd, &[], 0).is_err());
}

#[test]
fn a_short_run_learns_the_k_back_task() {
    let config = TransformerConfig {
        vocab: 4,
        dim: 8,
        heads: 1,
        layers: 1,
        hidden: 16,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(1)).unwrap();
    let mut data = Random::new(2);
    let mut batch = |count: usize| -> Vec<_> {
        (0..count)
            .map(|_| k_back(&mut data, 6, 4, 2).unwrap())
            .collect()
    };
    let test = batch(50);
    let before = model.mean_loss(&test, 2).unwrap();
    let settings = AdamSettings {
        learning_rate: 0.02,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), settings).unwrap();
    for _ in 0..150 {
        let examples = batch(8);
        model.train_step(&mut adam, &examples, 2).unwrap();
    }
    let after = model.mean_loss(&test, 2).unwrap();
    // ln 4 = 1.386 is the best possible loss without looking back.
    assert!(after < 0.5, "before {before}, after {after}");
}
```

:::

```bash
cargo test -p deriva-attention --test model
```

The summary should read `test result: ok. 7 passed; 0 failed; 0 ignored`. The learning test takes about a second in a debug build.

## Step 6 — Train and inspect {#step-run}

The example trains a model with width 16, one head, one block and an MLP of 32 units, using Adam with learning rate 0.01, batches of 16 fresh sequences and 300 steps. It prints the test loss every 50 steps, the final accuracy on the 1,400 scored test positions, and the attention weights for the first test sequence. With the argument `no-positions` it trains the same model without position codes.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `deriva_nn::metrics::predictions` | Argmax of each row, NaN reported as an error. | [Evaluate a fixed model](/course/part-4/theory/07-training-and-evaluation#evaluation) |
| `std::env::args().nth(1).as_deref()` | Read an optional argument as `Option<&str>` and compare it with a literal. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `type Batch = …` | Name the long `Vec<(Vec<usize>, Vec<usize>)>` once. | [Type aliases](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| Separate seeds 1, 2 and 3 | Weights, training data and test data come from independent streams, so changing one does not change the others. | [Reproducible does not mean universal](/course/part-4/theory/07-training-and-evaluation#reproducibility) |

::: code-group

```rust [crates/deriva-attention/examples/attn_kback.rs]
//! Train a one-block transformer to repeat the token it saw K steps earlier.
//!
//! Run with `-- no-positions` to train the same model without position codes.
use deriva_attention::{Transformer, TransformerConfig, k_back, select_rows};
use deriva_nn::metrics::predictions;
use deriva_nn::{Adam, AdamSettings, NnError, Random};

const LEN: usize = 10;
const VOCAB: usize = 8;
const K: usize = 3;
const STEPS: usize = 300;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

fn sequences(random: &mut Random, count: usize) -> Result<Batch, NnError> {
    (0..count).map(|_| k_back(random, LEN, VOCAB, K)).collect()
}

/// Correct predictions at the scored positions, and how many there were.
fn accuracy(model: &Transformer, data: &Batch) -> Result<(usize, usize), NnError> {
    let scored: Vec<usize> = (K..LEN).collect();
    let mut correct = 0;
    for (tokens, targets) in data {
        let logits = select_rows(&model.forward(tokens)?, &scored)?.value();
        let predicted = predictions(&logits)?;
        let hits = predicted.iter().zip(&targets[K..]).filter(|(p, t)| p == t);
        correct += hits.count();
    }
    Ok((correct, data.len() * scored.len()))
}

fn main() -> Result<(), NnError> {
    let positions = std::env::args().nth(1).as_deref() != Some("no-positions");
    let config = TransformerConfig {
        vocab: VOCAB,
        dim: 16,
        heads: 1,
        layers: 1,
        hidden: 32,
        positions,
    };
    let model = Transformer::new(config, &mut Random::new(1))?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), settings)?;
    let test = sequences(&mut Random::new(3), 200)?;
    println!("task: predict the token {K} steps back; {VOCAB} tokens, length {LEN}");
    println!(
        "position codes: {positions}; guessing gives ln {VOCAB} = {:.4}",
        (VOCAB as f64).ln()
    );
    println!("step   0: test loss {:.4}", model.mean_loss(&test, K)?);
    let mut data = Random::new(2);
    for step in 1..=STEPS {
        let batch = sequences(&mut data, BATCH)?;
        let train = model.train_step(&mut adam, &batch, K)?;
        if step % 50 == 0 {
            let test_loss = model.mean_loss(&test, K)?;
            println!("step {step:3}: batch loss {train:.4}, test loss {test_loss:.4}");
        }
    }
    let (correct, total) = accuracy(&model, &test)?;
    println!("test accuracy: {correct}/{total}");
    let (tokens, _) = &test[0];
    println!("attention weights for tokens {tokens:?} (row = position):");
    let weights = &model.attention_weights(tokens)?[0][0];
    for (row, values) in weights.to_vec().chunks(LEN).enumerate() {
        let cells: Vec<String> = values.iter().map(|w| format!("{w:.2}")).collect();
        println!("  {row}: {}", cells.join(" "));
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet --example attn_kback
cargo run --quiet --example attn_kback -- no-positions
```

::: code-group

```text [Output of (macOS): cargo run --quiet --example attn_kback]
task: predict the token 3 steps back; 8 tokens, length 10
position codes: true; guessing gives ln 8 = 2.0794
step   0: test loss 2.6425
step  50: batch loss 1.7356, test loss 1.7194
step 100: batch loss 0.8764, test loss 0.7602
step 150: batch loss 0.0082, test loss 0.0065
step 200: batch loss 0.0027, test loss 0.0025
step 250: batch loss 0.0018, test loss 0.0016
step 300: batch loss 0.0011, test loss 0.0012
test accuracy: 1400/1400
attention weights for tokens [0, 5, 4, 0, 1, 5, 1, 7, 3, 7] (row = position):
  0: 1.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  1: 0.93 0.07 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  2: 0.99 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  3: 0.79 0.21 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  4: 0.05 0.89 0.06 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  5: 0.00 0.03 0.93 0.04 0.00 0.00 0.00 0.00 0.00 0.00
  6: 0.00 0.00 0.12 0.80 0.08 0.00 0.00 0.00 0.00 0.00
  7: 0.00 0.00 0.00 0.12 0.80 0.08 0.00 0.00 0.00 0.00
  8: 0.01 0.00 0.00 0.00 0.07 0.74 0.17 0.00 0.00 0.00
  9: 0.04 0.00 0.00 0.00 0.00 0.10 0.85 0.01 0.00 0.00
```

:::

::: code-group

```text [Output of (macOS): cargo run --quiet --example attn_kback -- no-positions]
task: predict the token 3 steps back; 8 tokens, length 10
position codes: false; guessing gives ln 8 = 2.0794
step   0: test loss 2.5512
step  50: batch loss 1.7947, test loss 1.7629
step 100: batch loss 1.6830, test loss 1.5995
step 150: batch loss 1.4896, test loss 1.5494
step 200: batch loss 1.4970, test loss 1.5206
step 250: batch loss 1.4513, test loss 1.4963
step 300: batch loss 1.5262, test loss 1.4810
test accuracy: 523/1400
attention weights for tokens [0, 5, 4, 0, 1, 5, 1, 7, 3, 7] (row = position):
  0: 1.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  1: 0.66 0.34 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  2: 0.42 0.29 0.28 0.00 0.00 0.00 0.00 0.00 0.00 0.00
  3: 0.17 0.32 0.34 0.17 0.00 0.00 0.00 0.00 0.00 0.00
  4: 0.22 0.22 0.19 0.22 0.15 0.00 0.00 0.00 0.00 0.00
  5: 0.21 0.11 0.16 0.21 0.19 0.11 0.00 0.00 0.00 0.00
  6: 0.16 0.16 0.14 0.16 0.11 0.16 0.11 0.00 0.00 0.00
  7: 0.14 0.12 0.12 0.14 0.13 0.12 0.13 0.10 0.00 0.00
  8: 0.11 0.12 0.12 0.11 0.11 0.12 0.11 0.11 0.10 0.00
  9: 0.11 0.10 0.10 0.11 0.11 0.10 0.11 0.08 0.09 0.08
```

:::

## Read the result {#kback-read}

- **Start.** The initial test loss (2.6425 with codes) is *above* guessing ($\ln 8=2.0794$): random weights make confident wrong predictions.
- **Learning.** By step 150 the test loss is 0.0065; at step 300 it is 0.0012 and every one of the 1,400 scored test positions is right. Test and batch losses agree because both are fresh sequences; there is nothing to overfit to.
- **The pattern.** From row 3 on, each row's largest weight sits three columns to the left of the diagonal: row 4 puts 0.89 on position 1, row 7 puts 0.80 on position 4, row 9 puts 0.85 on position 6. That is the lookup the task requires. The weights are not one-hot: neighbours get 0.01 to 0.21, and the value projection and MLP turn a mostly-right mixture into the right answer. Rows 0 to 2 are never scored, so their pattern is whatever training left there. Row 0 must put weight 1 on itself; the mask allows nothing else.
- **Without codes.** The test loss stalls at 1.4810 and accuracy is 523 of 1,400 (37%). That beats guessing (12.5%) but not an order-blind rule: guessing the most frequent token among positions $0,\dots,t-1$ scores 519 of 1,400 on this test set, and the best order-blind loss is about 1.345 ([Theory 5 §5](/course/part-10/theory/05-positional-information#causal-leak)). The mask separates past from future, so the answer is among the visible tokens; the run does not show that the model learned their order. The attention rows are close to uniform averages over the visible positions, with no diagonal, which is what counting the visible tokens needs.

This is one seed and one run. Other seeds will take a different number of steps; the experiments below vary them.

## Experiments

1. **Other seeds.** Change the weight seed (`Random::new(1)`) to 2, 3 and 4. Record the step at which the test loss first falls below 0.1, and the final accuracy.
2. **Larger offset.** Set `K` to 6 and keep everything else. Predict the attention pattern, then run. Does 300 steps still suffice?
3. **No attention.** Zero the attention output projection after construction (`model.parameters()[6]` for one head: the embedding table, then the block's norm gain and shift, query, key, value, output) and freeze them by leaving them out of the optimizer's list. Predict the final loss from [the task section](#kback-task).
4. **Two heads.** Set `heads: 2` and print both heads' weights. Do both learn the diagonal, or does one do the work?

## Common mistakes and debugging

**Scoring every position.** Calling `model.loss(tokens, targets, 0)` scores positions 0 to 2 against the placeholder target 0. Nothing fails; the model learns to predict 0 at those positions, and the reported loss mixes in an easy, meaningless task. Pass `first = K`.

**Reusing a data seed.** If the training batches and the test set come from two generators created with the same seed, they produce the same sequences, so the test set repeats training batches and the test loss is no longer evidence. Drawing both from one continuing stream would not repeat them. The example uses seed 2 for training data and seed 3 for test data.

## Completion criteria

- [ ] `cargo test -p deriva-attention --test model` passes all 7 tests.
- [ ] My run reaches 1400/1400, and on macOS matches the output above.
- [ ] I can point to the diagonal three to the left in the printed weights and explain why it is there.
- [ ] I can explain why the no-positions model is better than guessing, and why matching an order-blind baseline means it did not need order.

## Next

Continue to [A Character Language Model](/course/part-10/implementation/05-character-language-model).

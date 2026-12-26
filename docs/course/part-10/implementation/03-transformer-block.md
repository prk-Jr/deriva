---
track: implementation
lesson: Part X · Implementation lesson 3
status: available
prerequisites:
  - text: The Transformer Block
    link: /course/part-10/theory/06-the-transformer-block
  - text: Attention
    link: /course/part-10/theory/03-attention
companions:
  - text: The Transformer Block
    link: /course/part-10/theory/06-the-transformer-block
---

# The Transformer Block

<LessonMeta />

Add layer normalization and the pre-norm transformer block: attention and a position-wise MLP, each behind a layer norm and inside a residual connection. The MLP is Part IV's `Linear`, unchanged. Continue in the workspace of [Scaled Dot-Product Attention](/course/part-10/implementation/02-scaled-dot-product-attention).

## Learning objective

Build a block that maps `[T, d]` to `[T, d]`, keeps the causal guarantee, is exactly the identity when its branches output zero, and whose gradients match finite differences for every input and parameter.

## Before you start

| Theory | Used for |
| --- | --- |
| [The whole block](/course/part-10/theory/06-the-transformer-block#block) | The order of operations in `forward`. |
| [Residual connections](/course/part-10/theory/06-the-transformer-block#residual) | The two `try_add`s and the identity test. |
| [Layer normalization](/course/part-10/theory/06-the-transformer-block#layer-norm) | `LayerNorm::forward`, epsilon, gain and shift. |
| [A square root from `exp` and `ln`](/course/part-10/theory/06-the-transformer-block#sqrt) | The inverse standard deviation. |
| [The position-wise MLP](/course/part-10/theory/06-the-transformer-block#mlp) and [counting parameters](/course/part-10/theory/06-the-transformer-block#parameters) | The two `Linear` layers and the parameter test. |

Tools: as before. The outputs were recorded with Rust 1.99.1 on an Apple M3 (macOS).

## What you will build

```text
crates/deriva-attention/
  src/norm.rs             LayerNorm
  src/block.rs            TransformerBlock
  src/lib.rs              (replaced)
  tests/block.rs
  examples/attn_block.rs
```

**Overview only:**

```rust
impl LayerNorm { pub fn new(dim: usize, epsilon: f64) -> Result<Self, NnError>; }
impl Layer for LayerNorm { /* [rows, dim] -> [rows, dim] */ }
impl TransformerBlock {
    pub fn new(dim: usize, heads: usize, hidden: usize, random: &mut Random) -> Result<Self, NnError>;
}
impl Layer for TransformerBlock { /* [T, dim] -> [T, dim] */ }
```

## Step 1 — src/norm.rs {#step-norm}

Each row is centred, divided by $\sqrt{\sigma^2+\varepsilon}$ and scaled and shifted by learned `[dim]` vectors. The division is a multiplication by $\exp(-\tfrac12\ln(\sigma^2+\varepsilon))$.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `sum_axis(1, true)` and `mul_scalar(1/d)` | Row means and variances as `[rows, 1]`, ready to broadcast. | [Reducing along an axis](/course/part-3/theory/07-reductions#axis) |
| `add_scalar`, `ln`, `mul_scalar(-0.5)`, `exp` | $1/\sqrt{v+\varepsilon}$ from existing operations; each has a tested backward rule. | [A square root from `exp` and `ln`](/course/part-10/theory/06-the-transformer-block#sqrt) |
| `try_mul(&self.gain)` with a `[dim]` gain | Broadcasting applies one gain per column to every row. | [The rule](/course/part-3/theory/05-broadcasting#rule) |
| `Tensor::ones` and `Tensor::zeros` | Gain 1 and shift 0: a freshly built norm only normalizes. | [Layer normalization](/course/part-10/theory/06-the-transformer-block#layer-norm) |
| `!(epsilon.is_finite() && epsilon > 0.0)` | Rejects zero, negative, infinite and NaN epsilon in one condition (NaN fails every comparison). | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |

**Alternatives not chosen.**

- *A `sqrt` operation in `deriva-tensor`.* One correctly rounded function instead of two, but a new differentiable operation in an earlier crate ([decision](/course/part-10/theory/02-embeddings#decision)).
- *`powf(-0.5)`.* `Var` has no power operation either; `exp` and `ln` do the same job.
- *Normalizing without gain and shift.* The block would lose the ability to choose a row scale per column; the two vectors cost $2d$ parameters.
- *Dividing the variance by $d-1$.* That estimates a population variance from a sample; layer norm describes the row itself, and the standard definition divides by $d$.

::: code-group

```rust [crates/deriva-attention/src/norm.rs]
//! Layer normalization: every row rescaled to mean 0 and variance 1.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

/// Normalizes each row of a `[rows, dim]` input over its `dim` columns, then
/// multiplies by a learned gain and adds a learned shift (both `[dim]`).
pub struct LayerNorm {
    gain: Var,
    shift: Var,
    epsilon: f64,
}

impl LayerNorm {
    /// Gain 1, shift 0 and the given epsilon, added to the variance.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] if `dim` is 0; [`NnError::InvalidSetting`] unless
    /// epsilon is positive and finite.
    pub fn new(dim: usize, epsilon: f64) -> Result<Self, NnError> {
        if dim == 0 {
            return Err(NnError::Zero { what: "columns" });
        }
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(NnError::InvalidSetting {
                name: "epsilon",
                value: epsilon,
            });
        }
        Ok(Self {
            gain: Var::new(Tensor::ones(&[dim])?),
            shift: Var::new(Tensor::zeros(&[dim])?),
            epsilon,
        })
    }
}

impl Layer for LayerNorm {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let dim = self.gain.shape()[0];
        let shape = input.shape();
        if shape.len() != 2 || shape[1] != dim {
            return Err(NnError::Shape {
                op: "layer norm input",
                expected: vec![shape.first().copied().unwrap_or(0), dim],
                actual: shape,
            });
        }
        let n = 1.0 / dim as f64;
        let mean = input.sum_axis(1, true)?.mul_scalar(n);
        let centered = input.try_sub(&mean)?;
        let variance = centered
            .try_mul(&centered)?
            .sum_axis(1, true)?
            .mul_scalar(n);
        // 1 / sqrt(v + eps) = exp(-0.5 * ln(v + eps)), from existing operations.
        let inverse_std = variance
            .add_scalar(self.epsilon)
            .ln()
            .mul_scalar(-0.5)
            .exp();
        let normalized = centered.try_mul(&inverse_std)?;
        Ok(normalized.try_mul(&self.gain)?.try_add(&self.shift)?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gain.clone(), self.shift.clone()]
    }

    fn describe(&self) -> String {
        format!("LayerNorm {}", self.gain.shape()[0])
    }
}
```

:::

## Step 2 — Declare the norm module {#step-lib-norm}

Save this as `crates/deriva-attention/src/lib.rs` to compile the new module; Step 5 replaces it.

::: code-group

```rust [crates/deriva-attention/src/lib.rs (milestone 1)]
//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::{Embedding, Vocabulary};
//! use deriva_tensor::Tensor;
//! let vocab = Vocabulary::from_text("abba");
//! let ids = vocab.encode("abba")?;
//! assert_eq!(ids, [0, 1, 1, 0]);
//! // Row 0 is the vector of 'a', row 1 that of 'b'.
//! let table = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let vectors = Embedding::from_tensor(table).forward(&ids)?;
//! assert_eq!(vectors.value().to_vec(), [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod attention;
pub mod embedding;
pub mod norm;
pub mod softmax;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 3 — First tests for layer normalization {#step-norm-tests}

This first version of `tests/block.rs` holds only the layer-norm tests; Step 6 gives the complete file with the block's tests added. The first test compares every output with the textbook formula computed with `f64::sqrt`, so it checks the `exp`/`ln` composition to $10^{-14}$.

::: code-group

```rust [crates/deriva-attention/tests/block.rs (milestone 1)]
//! Layer normalization. The block's tests follow later in the lesson.

mod support;

use deriva_attention::LayerNorm;
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn every_row_gets_mean_zero_and_variance_close_to_one() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    let x = matrix(&[1.0, 2.0, 3.0, 4.0, -10.0, 0.0, 10.0, 20.0], &[2, 4]);
    let y = norm.forward(&Var::constant(x.clone())).unwrap().value();
    for (row, input) in y.to_vec().chunks(4).zip(x.to_vec().chunks(4)) {
        let mean = input.iter().sum::<f64>() / 4.0;
        let variance = input.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        for (out, v) in row.iter().zip(input) {
            // The direct formula, with sqrt, as a reference.
            let expected = (v - mean) / (variance + 1e-5).sqrt();
            assert!((out - expected).abs() < 1e-14, "{out} vs {expected}");
        }
        assert!(row.iter().sum::<f64>().abs() < 1e-14);
    }
}

#[test]
fn gain_and_shift_are_applied_after_normalizing() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    norm.parameters()[0]
        .set_value(Tensor::vector(&[2.0, 3.0]))
        .unwrap();
    norm.parameters()[1]
        .set_value(Tensor::vector(&[10.0, 20.0]))
        .unwrap();
    let y = norm
        .forward(&Var::constant(matrix(&[1.0, 3.0], &[1, 2])))
        .unwrap();
    // Normalized row: [-1, 1] / sqrt(1 + 1e-5).
    let n = 1.0 / (1.0 + 1e-5_f64).sqrt();
    let expected = [10.0 - 2.0 * n, 20.0 + 3.0 * n];
    for (found, wanted) in y.value().to_vec().iter().zip(expected) {
        assert!((found - wanted).abs() < 1e-14);
    }
}

#[test]
fn a_constant_row_becomes_zeros_thanks_to_epsilon() {
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    let y = norm.forward(&Var::constant(matrix(&[7.0, 7.0, 7.0], &[1, 3])));
    assert_eq!(y.unwrap().value().to_vec(), [0.0, 0.0, 0.0]);
}

#[test]
fn layer_norm_gradients_match_finite_differences() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    norm.parameters()[0].set_value(mixed(&[4])).unwrap();
    let x = Var::new(mixed(&[3, 4]));
    let mut variables = vec![x.clone()];
    variables.extend(norm.parameters());
    check_gradients("layer norm", &variables, || {
        weighted_sum(&norm.forward(&x)?)
    });
}

#[test]
fn nan_stays_visible_in_layer_norm() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    let x = Var::new(matrix(&[f64::NAN, 1.0, 2.0, 3.0], &[2, 2]));
    let y = norm.forward(&x).unwrap();
    let values = y.value().to_vec();
    assert!(values[0].is_nan() && values[1].is_nan() && values[2].is_finite());
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    assert!(norm.parameters()[0].grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn bad_layer_norm_settings_and_inputs_are_reported() {
    assert_eq!(
        LayerNorm::new(0, 1e-5).err(),
        Some(NnError::Zero { what: "columns" })
    );
    for epsilon in [0.0, -1.0, f64::NAN] {
        assert!(LayerNorm::new(2, epsilon).is_err());
    }
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    assert_eq!(norm.describe(), "LayerNorm 3");
    let wrong = norm.forward(&Var::constant(mixed(&[2, 4]))).err();
    let expected = NnError::Shape {
        op: "layer norm input",
        expected: vec![2, 3],
        actual: vec![2, 4],
    };
    assert_eq!(wrong, Some(expected));
}
```

:::

### Milestone 1: layer normalization works {#milestone-norm}

```bash
cargo test -p deriva-attention --test block
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-attention --test block]

running 6 tests
test bad_layer_norm_settings_and_inputs_are_reported ... ok
test gain_and_shift_are_applied_after_normalizing ... ok
test a_constant_row_becomes_zeros_thanks_to_epsilon ... ok
test every_row_gets_mean_zero_and_variance_close_to_one ... ok
test nan_stays_visible_in_layer_norm ... ok
test layer_norm_gradients_match_finite_differences ... ok

test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

:::

## Step 4 — src/block.rs {#step-block}

`forward` follows the diagram of [Theory 6 §1](/course/part-10/theory/06-the-transformer-block#block) line by line: normalize, attend, add; normalize, expand, relu, contract, add.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `input.try_add(&mixed)` | The residual connections: same shape, no broadcasting. | [Residual connections](/course/part-10/theory/06-the-transformer-block#residual) |
| `deriva_nn::Linear` with `Init::He` then `Init::Xavier` | The position-wise MLP; He for the layer feeding relu, Xavier for the last. | [Xavier and He choices](/course/part-4/theory/09-weight-initialization#xavier-he) |
| `Var::relu` | The MLP's nonlinearity, with Part III's NaN-preserving slope. | [Piecewise functions and their kinks](/course/part-4/theory/03-activation-functions#relu) |
| `parameters()` concatenated with `extend` | One flat list for the optimizer, in a fixed order the tests rely on. | [Handles, snapshots and updates](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `attention_input` | The normalized input of attention, so the model can print attention weights. | [Attention weights](/course/part-10/theory/03-attention#formula) |

**Alternatives not chosen.**

- *Post-norm.* `LN(x + f(x))` is the original arrangement; pre-norm trains more easily at this depth and keeps the residual path a plain sum ([Theory 6 §7](/course/part-10/theory/06-the-transformer-block#pre-norm)).
- *`Sequential` for the MLP.* It would work, but the block needs the two `Linear` layers by name for `describe` and the identity test.
- *Dropout.* A regularizer common in transformers; it needs random masks during training and a separate evaluation mode. The overfitting it would address is measured, not hidden, in [Implementation lesson 5](/course/part-10/implementation/05-character-language-model).
- *A configurable epsilon.* $10^{-5}$ is the usual value; `LayerNorm::new` takes it as an argument for anyone who wants to experiment.

::: code-group

```rust [crates/deriva-attention/src/block.rs]
//! One transformer block: attention and an MLP, each behind a layer norm and
//! inside a residual connection.

use deriva_nn::{Init, Layer, Linear, NnError, Random};
use deriva_tensor::Var;

use crate::{LayerNorm, MultiHeadAttention};

/// `h = x + attention(norm1(x))`, then `y = h + mlp(norm2(h))`, where the MLP
/// is `Linear(dim, hidden)`, relu, `Linear(hidden, dim)`, applied to every
/// position separately. This is the "pre-norm" arrangement.
pub struct TransformerBlock {
    norm1: LayerNorm,
    attention: MultiHeadAttention,
    norm2: LayerNorm,
    expand: Linear,
    contract: Linear,
}

impl TransformerBlock {
    /// A causal block of width `dim` with `heads` heads and `hidden` MLP units.
    ///
    /// # Errors
    ///
    /// As [`MultiHeadAttention::new`] and [`Linear::new`].
    pub fn new(
        dim: usize,
        heads: usize,
        hidden: usize,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        Ok(Self {
            norm1: LayerNorm::new(dim, 1e-5)?,
            attention: MultiHeadAttention::new(dim, heads, true, random)?,
            norm2: LayerNorm::new(dim, 1e-5)?,
            expand: Linear::new(dim, hidden, Init::He, random)?,
            contract: Linear::new(hidden, dim, Init::Xavier, random)?,
        })
    }

    /// The attention layer, for inspecting its weights.
    pub fn attention(&self) -> &MultiHeadAttention {
        &self.attention
    }

    /// The input of the attention layer: `norm1(x)`.
    ///
    /// # Errors
    ///
    /// As [`LayerNorm`]'s `forward`.
    pub fn attention_input(&self, input: &Var) -> Result<Var, NnError> {
        self.norm1.forward(input)
    }
}

impl Layer for TransformerBlock {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let mixed = self.attention.forward(&self.norm1.forward(input)?)?;
        let h = input.try_add(&mixed)?;
        let hidden = self.expand.forward(&self.norm2.forward(&h)?)?.relu();
        Ok(h.try_add(&self.contract.forward(&hidden)?)?)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut all = self.norm1.parameters();
        all.extend(self.attention.parameters());
        all.extend(self.norm2.parameters());
        all.extend(self.expand.parameters());
        all.extend(self.contract.parameters());
        all
    }

    fn describe(&self) -> String {
        format!(
            "Block: {}, MLP {} -> {} -> {}",
            self.attention.describe(),
            self.expand.weight().shape()[0],
            self.expand.weight().shape()[1],
            self.contract.weight().shape()[1]
        )
    }
}
```

:::

## Step 5 — The crate root for this lesson {#step-lib}

Declare `block` and re-export `LayerNorm` and `TransformerBlock`. This replaces the milestone file.

::: code-group

```rust [crates/deriva-attention/src/lib.rs]
//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::{Embedding, Vocabulary};
//! use deriva_tensor::Tensor;
//! let vocab = Vocabulary::from_text("abba");
//! let ids = vocab.encode("abba")?;
//! assert_eq!(ids, [0, 1, 1, 0]);
//! // Row 0 is the vector of 'a', row 1 that of 'b'.
//! let table = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let vectors = Embedding::from_tensor(table).forward(&ids)?;
//! assert_eq!(vectors.value().to_vec(), [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod attention;
pub mod block;
pub mod embedding;
pub mod norm;
pub mod softmax;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use block::TransformerBlock;
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 6 — tests/block.rs, complete {#step-tests}

The complete file keeps the six layer-norm tests and adds five for the block:

- **Identity.** With the attention output projections (parameters 5 and 9: each head contributes query, key, value and output) and the MLP's last weight and bias set to zero, the block returns its input exactly ([Theory 6 §2](/course/part-10/theory/06-the-transformer-block#residual)).
- **Nonlinearity.** With attention silenced, layer norm is an odd function ($\operatorname{LN}(-x)=-\operatorname{LN}(x)$) and the MLP's biases start at zero, so a linear MLP would make the block's change odd too. The test checks that the changes for $x$ and $-x$ do not cancel: relu is really there. Without it every gradient check still passes.
- **Causality.** Changing the last row leaves the first two output rows bit-identical.
- **Gradients.** Every input entry and all 16 parameter tensors match finite differences.
- **Bookkeeping.** 156 parameters in 16 tensors, matching [the count in Theory 6 §6](/course/part-10/theory/06-the-transformer-block#parameters), and the description string.

::: code-group

```rust [crates/deriva-attention/tests/block.rs]
//! Layer normalization and the transformer block.

mod support;

use deriva_attention::{LayerNorm, TransformerBlock};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn every_row_gets_mean_zero_and_variance_close_to_one() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    let x = matrix(&[1.0, 2.0, 3.0, 4.0, -10.0, 0.0, 10.0, 20.0], &[2, 4]);
    let y = norm.forward(&Var::constant(x.clone())).unwrap().value();
    for (row, input) in y.to_vec().chunks(4).zip(x.to_vec().chunks(4)) {
        let mean = input.iter().sum::<f64>() / 4.0;
        let variance = input.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        for (out, v) in row.iter().zip(input) {
            // The direct formula, with sqrt, as a reference.
            let expected = (v - mean) / (variance + 1e-5).sqrt();
            assert!((out - expected).abs() < 1e-14, "{out} vs {expected}");
        }
        assert!(row.iter().sum::<f64>().abs() < 1e-14);
    }
}

#[test]
fn gain_and_shift_are_applied_after_normalizing() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    norm.parameters()[0]
        .set_value(Tensor::vector(&[2.0, 3.0]))
        .unwrap();
    norm.parameters()[1]
        .set_value(Tensor::vector(&[10.0, 20.0]))
        .unwrap();
    let y = norm
        .forward(&Var::constant(matrix(&[1.0, 3.0], &[1, 2])))
        .unwrap();
    // Normalized row: [-1, 1] / sqrt(1 + 1e-5).
    let n = 1.0 / (1.0 + 1e-5_f64).sqrt();
    let expected = [10.0 - 2.0 * n, 20.0 + 3.0 * n];
    for (found, wanted) in y.value().to_vec().iter().zip(expected) {
        assert!((found - wanted).abs() < 1e-14);
    }
}

#[test]
fn a_constant_row_becomes_zeros_thanks_to_epsilon() {
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    let y = norm.forward(&Var::constant(matrix(&[7.0, 7.0, 7.0], &[1, 3])));
    assert_eq!(y.unwrap().value().to_vec(), [0.0, 0.0, 0.0]);
}

#[test]
fn layer_norm_gradients_match_finite_differences() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    norm.parameters()[0].set_value(mixed(&[4])).unwrap();
    let x = Var::new(mixed(&[3, 4]));
    let mut variables = vec![x.clone()];
    variables.extend(norm.parameters());
    check_gradients("layer norm", &variables, || {
        weighted_sum(&norm.forward(&x)?)
    });
}

#[test]
fn nan_stays_visible_in_layer_norm() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    let x = Var::new(matrix(&[f64::NAN, 1.0, 2.0, 3.0], &[2, 2]));
    let y = norm.forward(&x).unwrap();
    let values = y.value().to_vec();
    assert!(values[0].is_nan() && values[1].is_nan() && values[2].is_finite());
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    assert!(norm.parameters()[0].grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn bad_layer_norm_settings_and_inputs_are_reported() {
    assert_eq!(
        LayerNorm::new(0, 1e-5).err(),
        Some(NnError::Zero { what: "columns" })
    );
    for epsilon in [0.0, -1.0, f64::NAN] {
        assert!(LayerNorm::new(2, epsilon).is_err());
    }
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    assert_eq!(norm.describe(), "LayerNorm 3");
    let wrong = norm.forward(&Var::constant(mixed(&[2, 4]))).err();
    let expected = NnError::Shape {
        op: "layer norm input",
        expected: vec![2, 3],
        actual: vec![2, 4],
    };
    assert_eq!(wrong, Some(expected));
}

fn block() -> TransformerBlock {
    TransformerBlock::new(4, 2, 8, &mut Random::new(3)).unwrap()
}

#[test]
fn with_both_branches_silenced_a_block_is_the_identity() {
    let block = block();
    // Zero the attention output projections and the MLP's last layer.
    let p = block.parameters();
    let silenced = [5, 9, p.len() - 2, p.len() - 1];
    for &i in &silenced {
        p[i].set_value(Tensor::zeros(&p[i].shape()).unwrap())
            .unwrap();
    }
    let x = mixed(&[3, 4]);
    let y = block.forward(&Var::constant(x.clone())).unwrap().value();
    assert_eq!(y, x);
}

#[test]
fn the_mlp_is_not_a_linear_map() {
    let block = block();
    // Silence attention; the MLP's biases start at zero.
    let p = block.parameters();
    for i in [5, 9] {
        p[i].set_value(Tensor::zeros(&p[i].shape()).unwrap())
            .unwrap();
    }
    let x = mixed(&[3, 4]);
    let change = |input: &Tensor| {
        let y = block
            .forward(&Var::constant(input.clone()))
            .unwrap()
            .value();
        y.try_sub(input).unwrap().to_vec()
    };
    // Layer norm is odd: LN(-x) = -LN(x). A linear MLP would make the change
    // odd too; relu must break that.
    let (plus, minus) = (change(&x), change(&x.mul_scalar(-1.0)));
    let gap = plus.iter().zip(&minus).map(|(a, b)| (a + b).abs());
    assert!(gap.fold(0.0, f64::max) > 1e-3);
}

#[test]
fn a_block_keeps_earlier_positions_independent_of_later_ones() {
    let block = block();
    let x = mixed(&[3, 4]);
    let mut changed = x.to_vec();
    changed[8..].copy_from_slice(&[5.0, -4.0, 3.0, -2.0]);
    let a = block.forward(&Var::constant(x)).unwrap().value().to_vec();
    let b = block
        .forward(&Var::constant(matrix(&changed, &[3, 4])))
        .unwrap();
    assert_eq!(a[..8], b.value().to_vec()[..8]);
}

#[test]
fn block_gradients_match_finite_differences() {
    let block = block();
    let x = Var::new(mixed(&[3, 4]));
    let mut variables = vec![x.clone()];
    variables.extend(block.parameters());
    check_gradients("block", &variables, || weighted_sum(&block.forward(&x)?));
}

#[test]
fn a_block_lists_its_parameters_and_describes_itself() {
    let block = block();
    // 2 norms x (4 + 4), 2 heads x (3 x 4 x 2 + 2 x 4), MLP 4x8 + 8 + 8x4 + 4.
    assert_eq!(block.parameter_count(), 16 + 64 + 76);
    assert_eq!(block.parameters().len(), 2 + 8 + 2 + 4);
    assert_eq!(
        block.describe(),
        "Block: Attention 4 wide, 2 heads, MLP 4 -> 8 -> 4"
    );
}
```

:::

```bash
cargo test -p deriva-attention --test block
```

The summary should read `test result: ok. 11 passed; 0 failed; 0 ignored`.

## Step 7 — Run and inspect {#block-run}

The example normalizes the two rows of [Theory 6's hand calculation](/course/part-10/theory/06-the-transformer-block#layer-norm), then runs a seeded block of width 8 with two heads on five rows of position codes, and checks causality directly.

::: code-group

```rust [crates/deriva-attention/examples/attn_block.rs]
//! Layer normalization by hand, then one transformer block end to end.
use deriva_attention::{LayerNorm, TransformerBlock, sinusoidal_positions};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

fn main() -> Result<(), NnError> {
    let norm = LayerNorm::new(4, 1e-5)?;
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, -10.0, 0.0, 10.0, 20.0], &[2, 4])?;
    let y = norm.forward(&Var::constant(x))?.value().to_vec();
    for row in y.chunks(4) {
        let mean = row.iter().sum::<f64>() / 4.0;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 4.0;
        println!("normalized {row:.4?}: mean {mean:.6}, variance {variance:.6}");
    }

    let block = TransformerBlock::new(8, 2, 32, &mut Random::new(7))?;
    println!("{}", block.describe());
    println!(
        "parameters: {} in {} tensors",
        block.parameter_count(),
        block.parameters().len()
    );
    let input = sinusoidal_positions(5, 8)?;
    let output = block.forward(&Var::constant(input.clone()))?.value();
    println!("input {:?} -> output {:?}", input.shape(), output.shape());
    // Change only the last position and compare the first four rows.
    let mut changed = input.to_vec();
    changed[32..].fill(3.0);
    let other = block
        .forward(&Var::constant(Tensor::from_vec(changed, &[5, 8])?))?
        .value();
    let same = output.to_vec()[..32] == other.to_vec()[..32];
    println!("rows 0-3 unchanged when row 4 changes: {same}");
    Ok(())
}
```

:::

```bash
cargo run --quiet --example attn_block
```

::: code-group

```text [Output of: cargo run --quiet --example attn_block]
normalized [-1.3416, -0.4472, 0.4472, 1.3416]: mean 0.000000, variance 0.999992
normalized [-1.3416, -0.4472, 0.4472, 1.3416]: mean 0.000000, variance 1.000000
Block: Attention 8 wide, 2 heads, MLP 8 -> 32 -> 8
parameters: 840 in 16 tensors
input [5, 8] -> output [5, 8]
rows 0-3 unchanged when row 4 changes: true
```

:::

**Read the output.** Both rows normalize to the same four numbers, because the second row is the first times 10 minus 20, and normalization removes scale and offset. The first row's variance is $1.25/(1.25+10^{-5})=0.999992$; the second's is $125/(125+10^{-5})$, which rounds to $1.000000$. The block has $4\cdot8+4\cdot8^2+2\cdot8\cdot32+32+8=840$ parameters in 16 tensors, maps `[5, 8]` to `[5, 8]`, and its first four rows do not change when only row 4 does.

## Experiments

1. **Drop a residual.** In `forward`, replace `let h = input.try_add(&mixed)?;` with `let h = mixed;`. Predict which block tests fail, then run them. Restore the line.
2. **Epsilon.** Build the example's norm with `LayerNorm::new(4, 1.0)` and predict the first row before running ([Theory 6 knowledge check](/course/part-10/theory/06-the-transformer-block#knowledge-check)).
3. **Depth.** Apply the same block three times to its own output in the example and print the largest absolute value of each output. Does the residual sum grow? Why does the layer norm *inside* the next block not stop it?

## Common mistakes and debugging

**Normalizing over the wrong axis.** Writing `input.sum_axis(0, true)` for the mean averages each *column* over the rows. It compiles, and nothing reports a shape error: the `[1, dim]` mean broadcasts over the rows just as the `[rows, 1]` mean did. Only the values are wrong. With that one change, `cargo test -p deriva-attention --test block` failed 5 of the 11 tests, among them `every_row_gets_mean_zero_and_variance_close_to_one`:

```text
1.582307735243905 vs -1.3416354199689269
```

`a_block_keeps_earlier_positions_independent_of_later_ones` failed too: column statistics mix later rows into earlier ones, so the change also broke causality. Restore axis 1.

## Completion criteria

- [ ] `cargo test -p deriva-attention --test block` passes all 11 tests.
- [ ] My `attn_block` output matches the one above.
- [ ] I can explain why zeroing two output layers makes the block the identity.
- [ ] I can explain why `exp(-0.5 * ln(v + eps))` has the gradient of $1/\sqrt{v+\varepsilon}$.

## Next

Continue to [The Transformer and the k-back Task](/course/part-10/implementation/04-transformer-and-k-back-task).

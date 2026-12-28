---
track: implementation
lesson: Part X · Implementation lesson 2
status: available
prerequisites:
  - text: Attention
    link: /course/part-10/theory/03-attention
  - text: Softmax Stability and Masking
    link: /course/part-10/theory/04-softmax-stability-and-masking
companions:
  - text: Attention
    link: /course/part-10/theory/03-attention
---

# Scaled Dot-Product Attention

<LessonMeta />

Add the masked softmax and attention itself: one head with query, key and value projections, and multi-head attention that adds its projected heads. Everything is composed from existing `Var` operations, so the gradient checks against finite differences are the whole proof of correctness. Continue in the workspace of [Tokens, Embeddings and Positions](/course/part-10/implementation/01-tokens-and-embeddings).

## Learning objective

Implement attention whose weights are exact for huge scores, exactly zero where masked, NaN wherever the input is broken, and whose gradients match finite differences.

## Before you start

| Theory | Used for |
| --- | --- |
| [Softmax ignores a shared shift](/course/part-10/theory/04-softmax-stability-and-masking#shift) and [why the shift can be a constant](/course/part-10/theory/04-softmax-stability-and-masking#constant-shift) | The constant row maximum. |
| [Four ways to mask](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods) | Why the mask multiplies before and after `exp`. |
| [NaN and infinity stay visible](/course/part-10/theory/04-softmax-stability-and-masking#nan) | What the NaN tests expect. |
| [Queries, keys and values](/course/part-10/theory/03-attention#qkv), [scaling](/course/part-10/theory/03-attention#scaling) and [the formula](/course/part-10/theory/03-attention#formula) | `Head::weights` and `Head::forward`. |
| [Several heads](/course/part-10/theory/03-attention#multi-head) | Adding projected heads instead of concatenating. |

Tools: as before. The outputs were recorded with Rust 1.99.1 on an Apple M3 (macOS); the printed values are rounded to four decimals and do not depend on the platform.

## What you will build

```text
crates/deriva-attention/
  src/softmax.rs          causal_mask, masked_softmax
  src/attention.rs        Head, MultiHeadAttention
  src/lib.rs              (replaced)
  tests/attention.rs
  examples/attn_weights.rs
```

**Overview only:**

```rust
pub fn causal_mask(len: usize) -> Result<Tensor, NnError>;
pub fn masked_softmax(scores: &Var, mask: &Tensor) -> Result<Var, NnError>;
impl Head {
    pub fn new(dim: usize, head_dim: usize, causal: bool, random: &mut Random) -> Result<Self, NnError>;
    pub fn weights(&self, input: &Var) -> Result<Var, NnError>;   // [T, T]
    pub fn forward(&self, input: &Var) -> Result<Var, NnError>;   // [T, head_dim]
}
impl Layer for MultiHeadAttention { /* forward: [T, dim] -> [T, dim] */ }
```

## Step 1 — src/softmax.rs {#step-softmax}

`masked_softmax` implements [Deriva's method](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods): a per-row maximum over allowed entries, computed from the values and held constant; the shifted scores multiplied by the mask before `exp`; the exponentials multiplied by the mask after it; division by the row sums.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Var::constant(allowed_maxima(...))` | The shift is a constant: it changes neither weights nor gradient. | [Why the shift can be a constant](/course/part-10/theory/04-softmax-stability-and-masking#constant-shift) |
| `try_sub`, `try_mul` with a `[rows, 1]` or `[T, T]` operand | Broadcasting subtracts each row's own maximum; the mask is a constant of the same shape. | [The rule](/course/part-3/theory/05-broadcasting#rule) |
| `exp`, `sum_axis(1, true)`, `try_div` | The softmax, row by row; `keep_dim` leaves `[rows, 1]` so the division broadcasts. | [Keeping the axis](/course/part-3/theory/07-reductions#keep-dim) |
| `chunks_exact` and a NaN-propagating maximum | Row maxima over allowed entries only, without hiding NaN. | [Rust used here](/course/part-10/theory/04-softmax-stability-and-masking#rust-softmax) |
| `NnError::InvalidSetting` and `NnError::Zero` | A non-binary mask, a row with nothing allowed, and no columns are errors before any arithmetic. | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |

**Alternatives not chosen.**

- *Additive $-\infty$ or $-10^9$, or masking only after `exp`.* Each fails on an input given in [Theory 4 §5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods).
- *Reusing Part IV's `log_softmax` and exponentiating.* It has no mask, and it rejects non-finite logits with an error, while attention must keep NaN visible in the values.
- *A boolean mask type.* A `Tensor` of 0.0 and 1.0 is what the multiplications need; validating it once is cheaper than converting every call.
- *Building the causal mask inside `masked_softmax`.* A separate `causal_mask` lets the tests and the checkpoint use other masks.

::: code-group

```rust [crates/deriva-attention/src/softmax.rs]
//! Row-wise softmax with a mask, stable for large scores.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// The `[len, len]` causal mask: 1 where column `j <= row i` (a position
/// may look at itself and earlier positions), 0 above the diagonal.
///
/// # Errors
///
/// [`NnError::Zero`] if `len` is 0.
pub fn causal_mask(len: usize) -> Result<Tensor, NnError> {
    if len == 0 {
        return Err(NnError::Zero { what: "positions" });
    }
    let values = (0..len * len).map(|k| if k % len <= k / len { 1.0 } else { 0.0 });
    Ok(Tensor::from_vec(values.collect(), &[len, len])?)
}

/// The largest allowed score of each row, as a `[rows, 1]` tensor. NaN if an
/// allowed score is NaN.
fn allowed_maxima(scores: &Tensor, mask: &Tensor, columns: usize) -> Result<Tensor, NnError> {
    let (values, allowed) = (scores.to_vec(), mask.to_vec());
    let mut maxima = Vec::with_capacity(values.len() / columns);
    for (row, keep) in values
        .chunks_exact(columns)
        .zip(allowed.chunks_exact(columns))
    {
        let mut best = f64::NEG_INFINITY;
        for (&score, &k) in row.iter().zip(keep) {
            if k == 1.0 && (score.is_nan() || score > best) {
                best = score;
            }
        }
        maxima.push(best);
    }
    let rows = maxima.len();
    Ok(Tensor::from_vec(maxima, &[rows, 1])?)
}

/// Softmax of every row of `scores` over the positions where `mask` is 1.
/// Masked positions get weight exactly 0, and their scores get gradient 0.
///
/// Each row is shifted by its largest allowed score, held as a constant, so
/// no exponential exceeds 1. The shift is multiplied by the mask *before*
/// the exponential, so a large masked score cannot overflow. A NaN or `+inf`
/// score anywhere in a row, or a masked infinity, makes the row NaN. An
/// allowed `-inf` gets weight 0, unless every allowed score of its row is
/// `-inf`.
///
/// # Errors
///
/// [`NnError::Shape`] unless `scores` is a matrix and `mask` has its shape;
/// [`NnError::Zero`] for no columns; [`NnError::InvalidSetting`] if a mask entry is not 0 or 1 or a row has
/// no allowed position.
pub fn masked_softmax(scores: &Var, mask: &Tensor) -> Result<Var, NnError> {
    let value = scores.value();
    let shape = value.shape().to_vec();
    if shape.len() != 2 || mask.shape() != shape.as_slice() {
        return Err(NnError::Shape {
            op: "masked_softmax mask",
            expected: shape,
            actual: mask.shape().to_vec(),
        });
    }
    if shape[1] == 0 {
        return Err(NnError::Zero { what: "columns" });
    }
    if let Some(&bad) = mask.to_vec().iter().find(|&&k| k != 0.0 && k != 1.0) {
        return Err(NnError::InvalidSetting {
            name: "a mask entry",
            value: bad,
        });
    }
    let row_totals = mask.sum_axis(1, false)?;
    if let Some(row) = row_totals.iter().position(|total| total == 0.0) {
        return Err(NnError::InvalidSetting {
            name: "the allowed positions in mask row",
            value: row as f64,
        });
    }
    let largest = Var::constant(allowed_maxima(&value, mask, shape[1])?);
    let keep = Var::constant(mask.clone());
    let shifted = scores.try_sub(&largest)?.try_mul(&keep)?;
    let exponentials = shifted.exp().try_mul(&keep)?;
    let totals = exponentials.sum_axis(1, true)?;
    Ok(exponentials.try_div(&totals)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_causal_mask_is_lower_triangular() {
        let mask = causal_mask(3).unwrap();
        assert_eq!(mask.to_vec(), [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(causal_mask(0), Err(NnError::Zero { what: "positions" }));
    }

    #[test]
    fn maxima_ignore_masked_scores_but_not_nan() {
        let scores = Tensor::from_vec(vec![1.0, 9.0, f64::NAN, 2.0], &[2, 2]).unwrap();
        let mask = Tensor::from_vec(vec![1.0, 0.0, 1.0, 1.0], &[2, 2]).unwrap();
        let maxima = allowed_maxima(&scores, &mask, 2).unwrap().to_vec();
        assert_eq!(maxima[0], 1.0);
        assert!(maxima[1].is_nan());
    }
}
```

:::

## Step 2 — Declare the softmax module {#step-lib-softmax}

Add `softmax` to the crate root so the new file compiles and its unit tests run. Save it as `crates/deriva-attention/src/lib.rs`; Step 4 replaces it.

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

pub mod embedding;
pub mod softmax;
pub mod vocab;

pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use softmax::{causal_mask, masked_softmax};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

### Milestone 1: the mask and the maxima {#milestone-softmax}

Run the two unit tests in `softmax.rs`; the four unit tests of Lesson 1 are filtered out:

```bash
cargo test -p deriva-attention --lib softmax
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-attention --lib softmax]

running 2 tests
test softmax::tests::the_causal_mask_is_lower_triangular ... ok
test softmax::tests::maxima_ignore_masked_scores_but_not_nan ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out; finished in 0.00s

```

:::

## Step 3 — src/attention.rs {#step-attention}

A `Head` holds three `[dim, head_dim]` projections. `weights` computes $\operatorname{softmax}(QK^{\mathsf T}/\sqrt{d_k})$ with a causal or all-ones mask; `forward` multiplies the weights by $V$. `MultiHeadAttention` gives each head its own `[head_dim, dim]` output matrix and adds the results ([Theory 3 §5](/course/part-10/theory/03-attention#multi-head)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `input.matmul(&self.query)` | One matrix product projects every position at once. | [Queries, keys and values](/course/part-10/theory/03-attention#qkv) |
| `keys.transpose(0, 1)` | $K^{\mathsf T}$ as a strided view; the product copies it into rows. | [Rust used here](/course/part-10/theory/03-attention#rust-attention) |
| `mul_scalar(1.0 / head_dim.sqrt())` | The $1/\sqrt{d_k}$ scaling; `f64::sqrt` on a constant needs no gradient. | [Why divide by the square root](/course/part-10/theory/03-attention#scaling) |
| `Init::Xavier.sample` | Projections whose outputs keep roughly the input's spread. | [Xavier and He choices](/course/part-4/theory/09-weight-initialization#xavier-he) |
| `Option<Var>` accumulator and `ok_or` | Sum the heads without a zero matrix to start from. | [Rust used here](/course/part-10/theory/03-attention#rust-attention) |
| `impl Layer` | The block will store attention beside `Linear` and call `forward` and `parameters` the same way. | [One interface, different layer types](/course/part-4/theory/04-layers-and-networks#rust-layers) |

**Alternatives not chosen.**

- *Concatenating heads.* `Var` has no concatenation, and adding projected heads is the same function ([Theory 3 §5](/course/part-10/theory/03-attention#multi-head)).
- *One big `[dim, dim]` projection split into heads.* That needs slicing a `Var` by columns, which does not exist either; separate matrices per head hold the same numbers.
- *Biases on the projections.* Many implementations add them; the layer norm before attention already supplies a learned shift, and fewer parameters keep the counts in the tests readable.
- *A `causal` argument to `forward`.* The mask is a property of how the head is used in a model; fixing it at construction stops a caller from forgetting it.

::: code-group

```rust [crates/deriva-attention/src/attention.rs]
//! Scaled dot-product attention, with one or several heads.

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

use crate::softmax::{causal_mask, masked_softmax};

/// One attention head: three projections of the input, to queries, keys and
/// values, each of shape `[dim, head_dim]`.
pub struct Head {
    query: Var,
    key: Var,
    value: Var,
    causal: bool,
}

impl Head {
    /// A head with the given projections. `causal` stops every position from
    /// looking at later positions.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] unless all three are matrices of the same shape.
    pub fn from_tensors(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        causal: bool,
    ) -> Result<Self, NnError> {
        let shape = query.shape().to_vec();
        for other in [&key, &value] {
            if shape.len() != 2 || other.shape() != shape.as_slice() {
                return Err(NnError::Shape {
                    op: "attention projection",
                    expected: shape,
                    actual: other.shape().to_vec(),
                });
            }
        }
        Ok(Self {
            query: Var::new(query),
            key: Var::new(key),
            value: Var::new(value),
            causal,
        })
    }

    /// A head with Xavier-initialized projections.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(
        dim: usize,
        head_dim: usize,
        causal: bool,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        let mut sample = || Init::Xavier.sample(dim, head_dim, random);
        Self::from_tensors(sample()?, sample()?, sample()?, causal)
    }

    /// The attention weights for an input of shape `[len, dim]`: row `i`
    /// says how much position `i` takes from each position. Shape
    /// `[len, len]`; every row sums to 1.
    ///
    /// # Errors
    ///
    /// If the input's width differs from the projections' input size.
    pub fn weights(&self, input: &Var) -> Result<Var, NnError> {
        let queries = input.matmul(&self.query)?;
        let keys = input.matmul(&self.key)?;
        let head_dim = self.query.shape()[1] as f64;
        let scores = queries
            .matmul(&keys.transpose(0, 1)?)?
            .mul_scalar(1.0 / head_dim.sqrt());
        let len = input.shape()[0];
        let mask = if self.causal {
            causal_mask(len)?
        } else {
            Tensor::ones(&[len, len])?
        };
        masked_softmax(&scores, &mask)
    }

    /// The head's output, shape `[len, head_dim]`: for each position, the
    /// weighted average of all value vectors it may look at.
    ///
    /// # Errors
    ///
    /// As [`Head::weights`].
    pub fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let values = input.matmul(&self.value)?;
        Ok(self.weights(input)?.matmul(&values)?)
    }

    /// Handles to the three projections.
    pub fn parameters(&self) -> Vec<Var> {
        vec![self.query.clone(), self.key.clone(), self.value.clone()]
    }
}

/// Several heads side by side. Each head's output is projected back to
/// `dim` by its own `[head_dim, dim]` matrix and the results are added,
/// which equals concatenating the heads and applying one `[dim, dim]`
/// projection.
pub struct MultiHeadAttention {
    heads: Vec<Head>,
    outputs: Vec<Var>,
}

impl MultiHeadAttention {
    /// `heads` heads of width `dim / heads` each.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no heads; [`NnError::InvalidSetting`] if `heads`
    /// does not divide `dim`.
    pub fn new(
        dim: usize,
        heads: usize,
        causal: bool,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if heads == 0 {
            return Err(NnError::Zero { what: "heads" });
        }
        if dim % heads != 0 {
            return Err(NnError::InvalidSetting {
                name: "the number of heads (it must divide the width)",
                value: heads as f64,
            });
        }
        let head_dim = dim / heads;
        let mut all = Vec::with_capacity(heads);
        let mut outputs = Vec::with_capacity(heads);
        for _ in 0..heads {
            all.push(Head::new(dim, head_dim, causal, random)?);
            outputs.push(Var::new(Init::Xavier.sample(head_dim, dim, random)?));
        }
        Ok(Self {
            heads: all,
            outputs,
        })
    }

    /// Attention from given heads and their `[head_dim, dim]` output
    /// projections, one per head.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no heads; [`NnError::LabelCount`] unless there is
    /// one projection per head.
    pub fn from_parts(heads: Vec<Head>, outputs: Vec<Tensor>) -> Result<Self, NnError> {
        if heads.is_empty() {
            return Err(NnError::Zero { what: "heads" });
        }
        if outputs.len() != heads.len() {
            return Err(NnError::LabelCount {
                examples: heads.len(),
                labels: outputs.len(),
            });
        }
        let outputs = outputs.into_iter().map(Var::new).collect();
        Ok(Self { heads, outputs })
    }

    /// The heads, for inspection.
    pub fn heads(&self) -> &[Head] {
        &self.heads
    }
}

impl Layer for MultiHeadAttention {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let mut total: Option<Var> = None;
        for (head, output) in self.heads.iter().zip(&self.outputs) {
            let part = head.forward(input)?.matmul(output)?;
            total = Some(match total {
                Some(sum) => sum.try_add(&part)?,
                None => part,
            });
        }
        total.ok_or(NnError::Zero { what: "heads" })
    }

    fn parameters(&self) -> Vec<Var> {
        let mut all = Vec::new();
        for (head, output) in self.heads.iter().zip(&self.outputs) {
            all.extend(head.parameters());
            all.push(output.clone());
        }
        all
    }

    fn describe(&self) -> String {
        let dim = self.outputs[0].shape()[1];
        format!("Attention {dim} wide, {} heads", self.heads.len())
    }
}
```

:::

## Step 4 — The crate root for this lesson {#step-lib}

Declare `attention` too and re-export `Head`, `MultiHeadAttention`, `causal_mask` and `masked_softmax`. This replaces the milestone file.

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
pub mod embedding;
pub mod softmax;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use softmax::{causal_mask, masked_softmax};
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 5 — tests/attention.rs {#step-tests}

What the tests pin down, each linked to the claim it checks:

- **Rows and zeros.** Every row sums to 1 within $10^{-15}$, masked weights are exactly `0.0`, and row 1 equals $1/(1+e^2)$ ([Theory 4 §4](/course/part-10/theory/04-softmax-stability-and-masking#causal-mask)).
- **Stability.** Shifting allowed scores by 1000 changes nothing, and a masked score of 1000 gives weights *bit-identical* to a masked score of 0 ([Theory 4 §5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods)).
- **Gradients.** `masked_softmax` matches finite differences, and the masked scores' gradients are exactly 0 ([Theory 4 §3](/course/part-10/theory/04-softmax-stability-and-masking#softmax-gradient)).
- **NaN.** An allowed or a masked NaN makes its row NaN, values and gradient, and leaves the other row finite ([Theory 4 §6](/course/part-10/theory/04-softmax-stability-and-masking#nan)).
- **Errors.** A wrong mask shape, a mask entry of 0.5 and an empty row are reported.
- **The formula.** A head's weights equal a direct computation of softmax of $XX^{\mathsf T}/\sqrt2$.
- **Causality.** Changing the last input row leaves the first two output rows bit-identical; without the mask they change.
- **Heads.** Head gradients (input and all three projections) match finite differences, and adding projected heads equals one projection of the concatenation, built by hand from `Tensor` values.

::: code-group

```rust [crates/deriva-attention/tests/attention.rs]
//! Masked softmax and attention heads.

mod support;

use deriva_attention::{Head, MultiHeadAttention, causal_mask, masked_softmax};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

fn softmax_of(scores: &[f64], shape: &[usize], mask: &Tensor) -> Vec<f64> {
    let scores = Var::constant(matrix(scores, shape));
    masked_softmax(&scores, mask).unwrap().value().to_vec()
}

#[test]
fn rows_sum_to_one_and_masked_weights_are_exactly_zero() {
    let mask = causal_mask(3).unwrap();
    let weights = softmax_of(
        &[0.5, 2.0, -1.0, 1.0, 3.0, 7.0, -2.0, 0.0, 2.0],
        &[3, 3],
        &mask,
    );
    assert_eq!(weights[..3], [1.0, 0.0, 0.0]);
    assert_eq!(weights[5], 0.0);
    for row in weights.chunks(3) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }
    // Row 1 is softmax([1, 3]) = [1, e^2] / (1 + e^2).
    let e2 = 2.0_f64.exp();
    assert!((weights[3] - 1.0 / (1.0 + e2)).abs() < 1e-15);
}

#[test]
fn huge_scores_do_not_overflow_and_shifts_change_nothing() {
    let mask = causal_mask(2).unwrap();
    let plain = softmax_of(&[0.0, 0.0, 1.0, 2.0], &[2, 2], &mask);
    let shifted = softmax_of(&[1000.0, 0.0, 1001.0, 1002.0], &[2, 2], &mask);
    for (a, b) in plain.iter().zip(&shifted) {
        assert!((a - b).abs() < 1e-15, "{plain:?} vs {shifted:?}");
    }
    // A huge score in a masked position is ignored completely.
    let future = softmax_of(&[0.0, 1000.0, 1.0, 2.0], &[2, 2], &mask);
    assert_eq!(future, plain);
}

#[test]
fn softmax_gradients_match_finite_differences_and_skip_masked_scores() {
    let scores = Var::new(mixed(&[3, 3]));
    let mask = causal_mask(3).unwrap();
    check_gradients("masked_softmax", std::slice::from_ref(&scores), || {
        weighted_sum(&masked_softmax(&scores, &mask)?)
    });
    let grad = scores.grad().unwrap().to_vec();
    assert_eq!([grad[1], grad[2], grad[5]], [0.0, 0.0, 0.0]);
}

#[test]
fn nan_anywhere_in_a_row_makes_that_row_nan() {
    let mask = causal_mask(2).unwrap();
    for position in [0, 1] {
        // Position 0 is allowed; position 1 is masked in row 0.
        let mut values = vec![0.5, 0.25, 1.0, 2.0];
        values[position] = f64::NAN;
        let scores = Var::new(matrix(&values, &[2, 2]));
        let weights = masked_softmax(&scores, &mask).unwrap();
        let w = weights.value().to_vec();
        assert!(w[0].is_nan() && w[1].is_nan(), "{w:?}");
        assert!(w[2].is_finite() && w[3].is_finite());
        weights.sum().backward().unwrap();
        assert!(scores.grad().unwrap().to_vec()[0].is_nan());
    }
}

#[test]
fn bad_masks_are_reported() {
    let scores = Var::constant(mixed(&[2, 2]));
    let wrong_shape = masked_softmax(&scores, &causal_mask(3).unwrap()).err();
    assert!(matches!(wrong_shape, Some(NnError::Shape { .. })));
    let not_binary = masked_softmax(&scores, &matrix(&[1.0, 0.5, 1.0, 1.0], &[2, 2]));
    let expected = NnError::InvalidSetting {
        name: "a mask entry",
        value: 0.5,
    };
    assert_eq!(not_binary.err(), Some(expected));
    let empty_row = masked_softmax(&scores, &matrix(&[1.0, 1.0, 0.0, 0.0], &[2, 2]));
    assert!(matches!(empty_row, Err(NnError::InvalidSetting { .. })));
}

/// A head whose queries and keys are the two input columns and whose values
/// are the input itself.
fn simple_head(causal: bool) -> Head {
    let identity = matrix(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    Head::from_tensors(identity.clone(), identity.clone(), identity, causal).unwrap()
}

#[test]
fn a_head_computes_softmax_of_scaled_dot_products() {
    let x = matrix(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0], &[3, 2]);
    let weights = simple_head(false)
        .weights(&Var::constant(x.clone()))
        .unwrap();
    // Scores are x x^T / sqrt(2); compare with a direct calculation.
    let scores = x.matmul(&x.transpose(0, 1).unwrap()).unwrap();
    for row in 0..3 {
        let s: Vec<f64> = (0..3)
            .map(|j| scores.get(&[row, j]).unwrap() / 2.0_f64.sqrt())
            .collect();
        let total: f64 = s.iter().map(|v| v.exp()).sum();
        for (j, score) in s.iter().enumerate() {
            let expected = score.exp() / total;
            let found = weights.value().get(&[row, j]).unwrap();
            assert!((found - expected).abs() < 1e-15, "[{row}, {j}]");
        }
    }
}

#[test]
fn a_causal_head_never_looks_ahead() {
    let head = simple_head(true);
    let before = matrix(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0], &[3, 2]);
    let after = matrix(&[1.0, 0.0, 0.0, 2.0, -5.0, 9.0], &[3, 2]);
    let a = head
        .forward(&Var::constant(before))
        .unwrap()
        .value()
        .to_vec();
    let b = head
        .forward(&Var::constant(after))
        .unwrap()
        .value()
        .to_vec();
    assert_eq!(a[..4], b[..4]); // rows 0 and 1 are bit-identical
    assert_ne!(a[4..], b[4..]);
    let open = simple_head(false);
    let c = open.forward(&Var::constant(matrix(
        &[1.0, 0.0, 0.0, 2.0, -5.0, 9.0],
        &[3, 2],
    )));
    assert_ne!(c.unwrap().value().to_vec()[..2], b[..2]);
}

#[test]
fn head_gradients_match_finite_differences() {
    let head = Head::from_tensors(
        mixed(&[3, 2]),
        mixed(&[3, 2]).mul_scalar(0.5),
        mixed(&[3, 2]),
        true,
    )
    .unwrap();
    let x = Var::new(mixed(&[4, 3]).mul_scalar(0.3));
    let mut variables = vec![x.clone()];
    variables.extend(head.parameters());
    check_gradients("head", &variables, || weighted_sum(&head.forward(&x)?));
}

#[test]
fn adding_projected_heads_equals_one_projection_of_their_concatenation() {
    let mut random = Random::new(4);
    let heads = vec![
        Head::new(4, 2, true, &mut random).unwrap(),
        Head::new(4, 2, true, &mut random).unwrap(),
    ];
    let (o1, o2) = (mixed(&[2, 4]), mixed(&[2, 4]).mul_scalar(-0.5));
    let x = Var::constant(mixed(&[3, 4]));
    let h1 = heads[0].forward(&x).unwrap().value().to_vec();
    let h2 = heads[1].forward(&x).unwrap().value().to_vec();
    // Concatenate the [3, 2] outputs into [3, 4] and stack o1 over o2.
    let rows: Vec<f64> = (0..3)
        .flat_map(|r| [h1[2 * r], h1[2 * r + 1], h2[2 * r], h2[2 * r + 1]])
        .collect();
    let concatenated = matrix(&rows, &[3, 4]);
    let stacked = matrix(&[o1.to_vec(), o2.to_vec()].concat(), &[4, 4]);
    let expected = concatenated.matmul(&stacked).unwrap().to_vec();
    let attention = MultiHeadAttention::from_parts(heads, vec![o1, o2]).unwrap();
    let found = attention.forward(&x).unwrap().value().to_vec();
    for (f, e) in found.iter().zip(&expected) {
        assert!((f - e).abs() < 1e-14, "{found:?} vs {expected:?}");
    }
    assert_eq!(attention.parameter_count(), 2 * (3 * 8 + 8));
}

#[test]
fn head_counts_must_divide_the_width() {
    let mut random = Random::new(1);
    assert!(MultiHeadAttention::new(6, 4, true, &mut random).is_err());
    let none = MultiHeadAttention::new(6, 0, true, &mut random).err();
    assert_eq!(none, Some(NnError::Zero { what: "heads" }));
    let attention = MultiHeadAttention::new(6, 3, true, &mut random).unwrap();
    assert_eq!(attention.describe(), "Attention 6 wide, 3 heads");
    assert_eq!(attention.heads().len(), 3);
}
```

:::

```bash
cargo test -p deriva-attention --test attention
```

The summary should read `test result: ok. 10 passed; 0 failed; 0 ignored`.

## Step 6 — Run and inspect {#step-run}

The example is [Theory 3's hand calculation](/course/part-10/theory/03-attention#formula): three positions, identity projections. It prints the input, the scaled scores, the weights and outputs without and with the causal mask, then three rows that show the masked softmax is stable.

::: code-group

```rust [crates/deriva-attention/examples/attn_weights.rs]
//! One attention head on three positions, small enough to check by hand.
use deriva_attention::{Head, causal_mask, masked_softmax};
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

fn show(name: &str, t: &Tensor) {
    let columns = t.shape()[1];
    for (r, row) in t.to_vec().chunks(columns).enumerate() {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:7.4}")).collect();
        let label = if r == 0 { name } else { "" };
        println!("{label:>9} [{}]", cells.join(", "));
    }
}

fn main() -> Result<(), NnError> {
    let x = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2])?;
    let identity = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2])?;
    show("input", &x);
    let scores = x
        .matmul(&x.transpose(0, 1)?)?
        .mul_scalar(1.0 / 2.0_f64.sqrt());
    show("scores", &scores);
    for causal in [false, true] {
        let head =
            Head::from_tensors(identity.clone(), identity.clone(), identity.clone(), causal)?;
        let input = Var::constant(x.clone());
        println!("causal: {causal}");
        show("weights", &head.weights(&input)?.value());
        show("output", &head.forward(&input)?.value());
    }
    // Stability: shifting every allowed score, or a huge masked score.
    let mask = causal_mask(2)?;
    for values in [
        [0.0, 0.0, 1.0, 2.0],
        [1000.0, 0.0, 1001.0, 1002.0],
        [0.0, 1000.0, 1.0, 2.0],
    ] {
        let scores = Var::constant(Tensor::from_vec(values.to_vec(), &[2, 2])?);
        let weights = masked_softmax(&scores, &mask)?.value().to_vec();
        println!("scores {values:?} -> weights {weights:.4?}");
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet --example attn_weights
```

::: code-group

```text [Output of: cargo run --quiet --example attn_weights]
    input [ 1.0000,  0.0000]
          [ 0.0000,  1.0000]
          [ 1.0000,  1.0000]
   scores [ 0.7071,  0.0000,  0.7071]
          [ 0.0000,  0.7071,  0.7071]
          [ 0.7071,  0.7071,  1.4142]
causal: false
  weights [ 0.4011,  0.1978,  0.4011]
          [ 0.1978,  0.4011,  0.4011]
          [ 0.2483,  0.2483,  0.5035]
   output [ 0.8022,  0.5989]
          [ 0.5989,  0.8022]
          [ 0.7517,  0.7517]
causal: true
  weights [ 1.0000,  0.0000,  0.0000]
          [ 0.3302,  0.6698,  0.0000]
          [ 0.2483,  0.2483,  0.5035]
   output [ 1.0000,  0.0000]
          [ 0.3302,  0.6698]
          [ 0.7517,  0.7517]
scores [0.0, 0.0, 1.0, 2.0] -> weights [1.0000, 0.0000, 0.2689, 0.7311]
scores [1000.0, 0.0, 1001.0, 1002.0] -> weights [1.0000, 0.0000, 0.2689, 0.7311]
scores [0.0, 1000.0, 1.0, 2.0] -> weights [1.0000, 0.0000, 0.2689, 0.7311]
```

:::

**Read the output.**

- **Scores.** $XX^{\mathsf T}/\sqrt2$: positions 0 and 2 share a 1 in column 0, so their score is $1/\sqrt2=0.7071$; position 2 with itself is $2/\sqrt2=1.4142$.
- **Unmasked weights.** Row 0 is $[0.4011, 0.1978, 0.4011]$, as computed by hand. The output is each row's weighted average of the input rows.
- **Causal weights.** Row 0 can see only itself, so its weight is exactly 1 and its output is its own value $[1, 0]$. Row 1 is softmax of $[0, 0.7071]$, which is $[0.3302, 0.6698]$. Row 2 sees everything in both cases, so its row is the same.
- **Stability.** All three score rows give the same weights. Shifting by 1000 changes nothing, and the masked 1000 in the last row is ignored without overflow.

## Experiments

Run the tests with `cargo test -p deriva-attention --no-fail-fast`, so a failing unit test does not hide the integration tests that also fail.

1. **Remove the scaling.** Change `1.0 / head_dim.sqrt()` to `1.0` in `Head::weights` and rerun. Predict whether the weights become more or less even. Then run the tests: which one fails, and why?
2. **Scale the queries.** Use `identity.mul_scalar(2.0)` as the query projection in the example. Predict row 0 of the unmasked weights ([Theory 3 knowledge check](/course/part-10/theory/03-attention#knowledge-check)).
3. **Break the mask method.** Take the maximum over *all* entries instead of allowed ones in `allowed_maxima` (drop the `k == 1.0 &&`). Predict which test fails and what the weights of the row `[0.0, 1000.0, 1.0, 2.0]` become.

## Common mistakes and debugging

**A missing transpose.** Writing `queries.matmul(&keys)?` instead of `queries.matmul(&keys.transpose(0, 1)?)?` multiplies $[T, d_k]$ by $[T, d_k]$, which only works if $T = d_k$. In the example $T=3$ and $d_k=2$, and `cargo run --quiet --example attn_weights` stops with:

> `Error: Tensor(ShapeMismatch { op: "matmul", left: [3, 2], right: [3, 2] })`

When $T$ happens to equal $d_k$ there is no error and the scores are wrong, which is why `a_head_computes_softmax_of_scaled_dot_products` compares with a direct calculation.

**Taking the maximum with `f64::max`.** `f64::max(NaN, 1.0)` is `1.0`, so a NaN score would be skipped by the shift. The row would still turn NaN through the multiplication, but only by luck of the formula. Keep the explicit `is_nan` rule.

## Completion criteria

- [ ] `cargo test -p deriva-attention --test attention` passes all 10 tests.
- [ ] My `attn_weights` output matches the one above.
- [ ] I can explain why the masked score of 1000 cannot overflow.
- [ ] I can explain why the multi-head sum equals concatenation.

## Next

Continue to [The Transformer Block](/course/part-10/implementation/03-transformer-block).

---
title: Part X Checkpoint
---

# Part X Checkpoint

Complete the [Attention and Transformer Exercises](/course/part-10/practice/exercises) and at least three of the [experiments](/course/part-10/practice/experiments). Attempt every task before opening its reference. This checkpoint tests explanation, independent implementation, debugging and architectural judgment.

## 1. Explain without opening the lessons

Explain, in your own words and with shapes: how a character becomes a row of the `[T, d]` input; what queries, keys and values are and why scores are divided by $\sqrt{d_k}$; how `masked_softmax` avoids overflow, gives exact zeros and keeps NaN visible; why attention needs position information and how the sinusoidal codes provide it; what the residual connections and layer norms of a pre-norm block do; and how one training step on a batch of sequences works. Then explain why the language model's validation loss rose after step 400.

::: details Reference points
A character's id selects a row of the embedding table through a one-hot product; the position code of its place is added. Each position projects its row to a query, a key and a value; scores are query-key dot products, which have variance $d_k$ at initialization, so dividing by $\sqrt{d_k}$ keeps softmax out of saturation. The shift is the row maximum over allowed entries, held constant: shift invariance makes its derivative irrelevant. Multiplying by the mask before `exp` stops masked scores from overflowing and after `exp` makes them exactly zero; NaN anywhere in a row survives the multiplications and makes the row NaN. Attention alone is permutation-equivariant; sinusoidal codes put each column pair on a circle, so offsets are fixed rotations. Residuals make each block start near the identity and give the gradient a direct path; layer norm keeps each sub-layer's input at a predictable scale. A training step clears gradients, runs one backward pass per sequence on its loss divided by the batch size, so gradients accumulate to the batch mean, then takes one Adam step. After step 400 the model memorizes its 5,338 training characters: batch loss falls, held-out loss rises.
:::

## 2. Implement a local causal mask independently

A **local** (sliding-window) causal mask lets position $i$ see only the last `window` positions, itself included:

$$M_{ij}=\begin{cases}1 & j\le i \text{ and } i-j<\text{window}\\ 0 & \text{otherwise.}\end{cases}$$

Such masks bound the cost of attention per position, and the k-back task with `window` smaller than $k+1$ becomes impossible. Write

```rust
pub fn local_causal_mask(len: usize, window: usize) -> Result<Tensor, NnError>
```

returning a `[len, len]` tensor of 0.0 and 1.0, with `NnError::Zero { what: "positions" }` for `len == 0` and `NnError::Zero { what: "window" }` for `window == 0`. Before coding, predict the mask for `len = 4, window = 2`, and what it equals when `window >= len`.

Save your function and your own tests as `crates/deriva-attention/tests/local_mask/mod.rs`. A file in a subfolder of `tests/` is not a test program of its own; the **acceptance test file** below declares it with `mod local_mask;`, calls your function and runs your tests with its own. It checks every entry against the definition, compares long windows with `causal_mask`, and checks with `masked_softmax` that scores outside the window change nothing, bit for bit. Save it and run:

::: code-group

```rust [crates/deriva-attention/tests/checkpoint_local_mask.rs]
//! Acceptance tests for the checkpoint's local causal mask.

mod local_mask;

use deriva_attention::{causal_mask, masked_softmax};
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};
use local_mask::local_causal_mask;

#[test]
fn every_entry_follows_the_definition() {
    for (len, window) in [(1, 1), (3, 1), (5, 2), (6, 4)] {
        let mask = local_causal_mask(len, window).unwrap();
        assert_eq!(mask.shape(), [len, len]);
        for i in 0..len {
            for j in 0..len {
                let allowed = j <= i && i < j + window;
                let expected = if allowed { 1.0 } else { 0.0 };
                assert_eq!(
                    mask.get(&[i, j]).unwrap(),
                    expected,
                    "len {len}, window {window}, [{i}, {j}]"
                );
            }
        }
    }
}

#[test]
fn a_window_as_long_as_the_sequence_is_the_causal_mask() {
    for window in [5, 6, 100] {
        assert_eq!(
            local_causal_mask(5, window).unwrap(),
            causal_mask(5).unwrap()
        );
    }
}

#[test]
fn scores_outside_the_window_change_nothing() {
    let len = 5;
    let mask = local_causal_mask(len, 2).unwrap();
    let scores: Vec<f64> = (0..len * len).map(|k| (k as f64 * 0.37).sin()).collect();
    let mut far = scores.clone();
    // Row 4 may see positions 3 and 4 only; change position 0 and 1 wildly.
    far[4 * len] = 1e6;
    far[4 * len + 1] = -1e6;
    let weights = |values: &[f64]| {
        let scores = Var::constant(Tensor::from_vec(values.to_vec(), &[len, len]).unwrap());
        masked_softmax(&scores, &mask).unwrap().value().to_vec()
    };
    let (a, b) = (weights(&scores), weights(&far));
    assert_eq!(a, b);
    // Each row sums to 1 over at most two positions.
    for row in a.chunks(len) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(row.iter().filter(|&&w| w > 0.0).count() <= 2);
    }
}

#[test]
fn empty_sizes_are_errors() {
    assert_eq!(
        local_causal_mask(0, 2).err(),
        Some(NnError::Zero { what: "positions" })
    );
    assert_eq!(
        local_causal_mask(3, 0).err(),
        Some(NnError::Zero { what: "window" })
    );
}
```

:::

```bash
cargo test -p deriva-attention --test checkpoint_local_mask
```

::::: details Reference solution

::: code-group

```rust [crates/deriva-attention/tests/local_mask/mod.rs]
//! Reference solution: a causal mask that sees only the last `window`
//! positions, itself included.

use deriva_nn::NnError;
use deriva_tensor::Tensor;

/// The `[len, len]` mask with a 1 where `j <= i` and `i - j < window`.
///
/// # Errors
///
/// [`NnError::Zero`] if `len` or `window` is 0.
pub fn local_causal_mask(len: usize, window: usize) -> Result<Tensor, NnError> {
    if len == 0 {
        return Err(NnError::Zero { what: "positions" });
    }
    if window == 0 {
        return Err(NnError::Zero { what: "window" });
    }
    let mut values = Vec::with_capacity(len * len);
    for i in 0..len {
        for j in 0..len {
            // `j <= i` is checked first, so `i - j` cannot underflow.
            let allowed = j <= i && i - j < window;
            values.push(if allowed { 1.0 } else { 0.0 });
        }
    }
    Ok(Tensor::from_vec(values, &[len, len])?)
}

#[test]
fn reference_mask_for_four_positions_and_window_two() {
    let mask = local_causal_mask(4, 2).unwrap().to_vec();
    #[rustfmt::skip]
    let expected = [
        1.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 0.0, 0.0,
        0.0, 1.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 1.0,
    ];
    assert_eq!(mask, expected);
}
```

:::

With the reference solution, the run printed (the order of the `test` lines and the timing vary between runs):

```text

running 5 tests
test empty_sizes_are_errors ... ok
test local_mask::reference_mask_for_four_positions_and_window_two ... ok
test a_window_as_long_as_the_sequence_is_the_causal_mask ... ok
test every_entry_follows_the_definition ... ok
test scores_outside_the_window_change_nothing ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

```

For `len = 4, window = 2` the rows are `[1,0,0,0]`, `[1,1,0,0]`, `[0,1,1,0]` and `[0,0,1,1]`. With `window >= len` the condition $i-j<\text{window}$ always holds for $j\le i$, so the mask is the causal mask. The order of the two conditions matters in Rust: `i - j` on `usize` would overflow for $j>i$ (a panic in debug builds), so `j <= i` is checked first and `&&` skips the subtraction.
:::::

## 3. Debug failures that were actually observed

Work on a scratch copy of your project. The failing sets below count the lessons' tests only: move your section 2 files (`tests/checkpoint_local_mask.rs` and `tests/local_mask/`) aside first, or expect a few extra failures in them. Make one change at a time, predict which tests fail, run `cargo test -p deriva-attention --no-fail-fast`, compare, then restore the original file. The failing sets below were observed and are rechecked in continuous integration (`npm run checkpoints:check`).

### A. The maximum over every entry

In `softmax.rs`, replace `if k == 1.0 && (score.is_nan() || score > best) {` with `if score.is_nan() || score > best {`.

::: details Observed failure and repair
Four tests failed: `softmax::tests::maxima_ignore_masked_scores_but_not_nan`, `huge_scores_do_not_overflow_and_shifts_change_nothing`, `a_causal_head_never_looks_ahead` and `scores_for_earlier_positions_ignore_later_tokens`. The masked score of 1000 became the shift, every allowed exponential underflowed and row 0 became $0/0$:

```text
  left: [NaN, NaN, 0.2689414213699951, 0.7310585786300049]
 right: [1.0, 0.0, 0.2689414213699951, 0.7310585786300049]
```

The causality test failed by one bit: with a later input changed, the shift of an earlier row changed, and rounding moved its output in the last digit (`0.055807219207169745` against `0.05580721920716974`). Shift invariance holds in exact arithmetic only; the bit-identical test sees the difference. Restore the allowed-only maximum.
:::

### B. No scaling

In `attention.rs`, replace `.mul_scalar(1.0 / head_dim.sqrt());` with `.mul_scalar(1.0);`.

::: details Observed failure and repair
Only `a_head_computes_softmax_of_scaled_dot_products` failed. Every gradient check still passed, because autograd differentiates the unscaled formula correctly; the short k-back training test also passed. Only a test that compares values with the formula catches a missing constant. [Experiment 4](/course/part-10/practice/experiments#no-scaling) shows what it does to training.
:::

### C. A transposed causal mask

In `softmax.rs`, replace `if k % len <= k / len { 1.0 } else { 0.0 }` with `if k % len >= k / len { 1.0 } else { 0.0 }`.

::: details Observed failure and repair
Ten tests failed, across four files: the mask's own unit test, four attention tests (`rows_sum_to_one_and_masked_weights_are_exactly_zero`, `huge_scores_do_not_overflow_and_shifts_change_nothing`, `softmax_gradients_match_finite_differences_and_skip_masked_scores`, `a_causal_head_never_looks_ahead`), the block's causality test, and in `tests/model.rs` `every_position_gets_one_score_per_token`, `scores_for_earlier_positions_ignore_later_tokens`, `without_position_codes_one_block_cannot_tell_the_order_apart` and `a_short_run_learns_the_k_back_task`. Every position now sees only the future, so the model can read its answers: the learning test fails because the k-back target, three places *back*, is invisible. Restore `<=`.
:::

### D. A missing residual connection

In `block.rs`, replace `let h = input.try_add(&mixed)?;` with `let h = mixed;`.

::: details Observed failure and repair
Two tests failed. `with_both_branches_silenced_a_block_is_the_identity` showed the silenced block returning zeros instead of its input:

```text
  left: Tensor { storage: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], shape: [3, 4], strides: [4, 1], offset: 0 }
 right: Tensor { storage: [0.4, -1.5900000000000003, 0.91, -2.1, 1.42, -0.74, 1.9300000000000002, -1.25, 0.5700000000000001, -1.7600000000000002, 1.08, -0.4], shape: [3, 4], strides: [4, 1], offset: 0 }
```

`the_mlp_is_not_a_linear_map` failed too, because it measures the block's change $Y-X$, which assumes the residual is there. The gradient checks pass (a block without a residual is still a differentiable function) and so does the short k-back training test. Restore the addition.
:::

### E. No epsilon

In `norm.rs`, delete the line `.add_scalar(self.epsilon)` from the `inverse_std` chain.

::: details Observed failure and repair
Three tests failed: `a_constant_row_becomes_zeros_thanks_to_epsilon` (a constant row now gives $0\cdot\infty$, NaN), `every_row_gets_mean_zero_and_variance_close_to_one` and `gain_and_shift_are_applied_after_normalizing`, which compare with the formula including $\varepsilon$ to $10^{-14}$. The compiler also warns that the field `epsilon` is never read. Restore the line.
:::

### F. Summing instead of averaging the batch

In `model.rs`, replace `let scale = 1.0 / batch.len() as f64;` with `let scale = 1.0;`.

::: details Observed failure and repair
Only `a_training_step_follows_the_gradient_of_the_mean_loss` failed, at its first check:

```text
assertion failed: (total.value().item().unwrap() - mean).abs() < 1e-15
```

The reported loss and every gradient are now $B$ times too large. With Adam the training test still passes, because Adam divides by the square root of the second moment and is almost insensitive to a constant gradient scale. With SGD the step would be $B$ times larger. Restore the average.
:::

## 4. Justify the architecture

Explain why Part X adds no new differentiable operation, and what that costs; why embeddings are a one-hot product; why multi-head attention adds projected heads; why masks multiply before and after `exp` instead of adding $-\infty$; why the course chose sinusoidal codes and pre-norm; why training runs one backward pass per sequence; and why the language model's outputs are recorded per platform.

::: details Reference reasoning
Composing existing `Var` operations leaves Part III's backward rules as the only differentiation code, so every new layer is checked against finite differences with nothing new to trust, and `deriva-tensor` and `deriva-nn` stay as their lessons printed them. The costs are multiplications by zero (the one-hot product), two transcendental functions instead of a square root, and more graph nodes. Block matrix multiplication makes the sum of projected heads equal to concatenation followed by one projection. Additive $-\infty$ gives NaN for an empty row, a large constant fails silently for large scores, and masking only after `exp` overflows or underflows; multiplying before and after uses no magic number and keeps NaN visible. Sinusoidal codes need no parameters or maximum length and have exact, testable offset properties; pre-norm keeps the residual path a plain sum and trains without warm-up at this depth. Part III's matrix product is 2-D, and gradient accumulation makes per-sequence backward passes equal to the batch mean. Training amplifies last-bit differences of `exp`, `ln`, `sin` and `cos` between maths libraries, so the exact numbers are compared on macOS only; the tests use thresholds with margins.
:::

## Completion criteria

- [ ] I can explain every part of a decoder-only transformer with its shapes, without notes.
- [ ] My `local_causal_mask` passes the acceptance tests, written before opening the reference.
- [ ] I predicted, observed and restored each of the six bugs, and `scripts/check.sh` passes afterwards.
- [ ] I can justify the no-new-operations decision and name its costs.

## Next {#next}

Use the k-back task and the language model as baselines for [Independent Research Projects](/course/part-8/research-projects/independent-research-projects): a learned position table, a key-value cache for generation, or a gather operation for embeddings, each measured against the reference implementation, are well-defined projects.

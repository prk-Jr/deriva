---
title: Part XII Checkpoint
---

# Part XII Checkpoint

Four tasks: explain, implement, debug and justify. Use your workspace after [Measuring the Techniques](../implementation/06-measuring-the-techniques). Do the first task without opening the lessons.

## 1. Explain without opening the lessons {#explain}

Answer in your own words, then compare with the reference points.

1. Why did Part XII reprint `ops.rs`, `autograd.rs` and `backward.rs` instead of adding a module, and why does that not change Part III or Part VII?
2. What gradient does each operand of `maximum` get at a tie, and what does each element of a lane get from `max_axis` when three elements tie? Why those rules?
3. What is the gradient of `gather` with repeated indices, and why must it add rather than write?
4. Why is scaling the step of Part IV's Adam by $f$ the same as using the rate $f\eta$? Why is it only exact up to rounding, and why does rescaling by $f = 1$ almost never change a value?
5. Why must gradient clipping come before Adam's step?
6. What does a forgotten mode switch do to dropout, in each direction?
7. How does batch normalization in training differ from evaluation, and why can it not train on one row?
8. Which predictions of lesson 6's four experiments held, and which did not?

::: details Reference points
1. The rules live in the crate-private `Op` enum, whose `match` no other crate can extend. Each part is built from the lessons up to that part, so Parts III and VII keep the files they print ([theory 1 §1](../theory/01-square-roots-maxima-and-gathers#t1-why)).
2. Half each at a tie. Each of three tied maxima gets $g/3$. The rules are symmetric and keep the total equal to $g$. Central differences agree for a two-way tie but give ½ for a three-way one, so no rule is uniquely right at a corner ([theory 1 §3–4](../theory/01-square-roots-maxima-and-gathers#t1-maximum)).
3. A scatter-add: each input slice gets the sum of the gradients of every position that chose it. Writing would keep only the last contribution ([theory 1 §5](../theory/01-square-roots-maxima-and-gathers#t1-gather)).
4. Adam's step is $-\eta u$, with $u$ and its moments computed without $\eta$. Subtracting the before and after values, scaling and adding back rounds, so the result is exact only up to rounding. With $f = 1$: when the step is no larger than the parameter, Fast2Sum makes `after - before` exact, so adding it back returns `after` exactly. The wrapper skips the rescale at $f = 1$ anyway, as a guarantee by construction ([theory 2 §4](../theory/02-learning-rate-schedules#t2-rescale)).
5. Adam stores the gradient in its moment averages. An unclipped huge gradient would inflate the second moment for many steps ([theory 3 §4](../theory/03-exploding-gradients-and-clipping#t3-order)).
6. Training while in evaluation mode: dropout never drops, with no error. Evaluating while in training mode: random predictions ([theory 4 §3](../theory/04-dropout-and-training-modes#t4-mode)).
7. Training uses the batch's statistics and updates running averages, and evaluation uses the running averages. One row has no variance ($B - 1 = 0$) ([theory 5 §4–5](../theory/05-batch-normalization#t5-running)).
8. **Held:**
   - E1: a higher training loss with dropout, and no help at unseen positions. Unpredicted: validation loss fell while accuracy fell too.
   - E3: cosine ended below the constant rate.

   **Only partly held:**
   - E2: the normalized networks tolerated high rates better, but only batch norm did. Layer norm collapsed at 0.3 in 7 of 10 seeds.
   - E4: on seed 7, clipping changed no outcome. Over ten seeds it prevented all four divergences at rate 1.0 and rescued three seeds at 0.3, but no clipped run at 1.0 learned ([lesson 6](../implementation/06-measuring-the-techniques)).
:::

## 2. Implement: an element-wise minimum {#implement}

Write `minimum(a: &Var, b: &Var) -> Result<Var, TensorError>`, the element-wise minimum with broadcasting, using only `Var` operations that exist. Then **derive** its gradient at a tie from the operations you used, and show by tests:

- values and gradients away from ties;
- the gradient at a tie, compared with Part I's `central_difference`;
- that a NaN on either side reaches both gradients;
- that a broadcast operand's gradient is summed back.

Put it in `crates/deriva-tensor/tests/checkpoint_minimum.rs`.

Hint: $\min(a, b) = -\max(-a, -b)$.

::::: details Reference solution (verified)
The solution passes `scripts/check.sh` on the lessons through Part XII (`npm run verify:practice` checks this page).

::: code-group

```rust [crates/deriva-tensor/tests/checkpoint_minimum.rs]
//! Checkpoint: an element-wise minimum built from `maximum`, with its tie
//! rule derived rather than chosen.

use deriva_core::central_difference;
use deriva_tensor::{Tensor, TensorError, Var};

/// `min(a, b) = -max(-a, -b)`, element by element, with broadcasting.
fn minimum(a: &Var, b: &Var) -> Result<Var, TensorError> {
    Ok(a.negate().maximum(&b.negate())?.negate())
}

#[test]
fn values_and_gradients_away_from_ties() {
    let a = Var::new(Tensor::vector(&[1.0, 5.0, -2.0]));
    let b = Var::new(Tensor::vector(&[3.0, 2.0, -4.0]));
    let m = minimum(&a, &b).unwrap();
    assert_eq!(m.value().to_vec(), [1.0, 2.0, -4.0]);
    m.sum().backward().unwrap();
    assert_eq!(a.grad().unwrap().to_vec(), [1.0, 0.0, 0.0]);
    assert_eq!(b.grad().unwrap().to_vec(), [0.0, 1.0, 1.0]);
}

#[test]
fn a_tie_gives_half_to_each_side_like_the_central_difference() {
    let a = Var::new(Tensor::vector(&[2.0]));
    let b = Var::new(Tensor::vector(&[2.0]));
    minimum(&a, &b).unwrap().sum().backward().unwrap();
    assert_eq!(a.grad().unwrap().to_vec(), [0.5]);
    assert_eq!(b.grad().unwrap().to_vec(), [0.5]);
    let f = |x: f64| x.min(2.0);
    assert_eq!(central_difference(f, 2.0, 0.25).unwrap(), 0.5);
}

#[test]
fn nan_reaches_both_sides_and_broadcasting_sums_back() {
    let a = Var::new(Tensor::vector(&[f64::NAN]));
    let b = Var::new(Tensor::vector(&[0.0]));
    let m = minimum(&a, &b).unwrap();
    assert!(m.value().item().unwrap().is_nan());
    m.sum().backward().unwrap();
    assert!(a.grad().unwrap().item().unwrap().is_nan());
    assert!(b.grad().unwrap().item().unwrap().is_nan());

    let rows = Var::new(Tensor::from_vec(vec![1.0, 4.0, 3.0, 0.0], &[2, 2]).unwrap());
    let cap = Var::new(Tensor::vector(&[2.0]));
    minimum(&rows, &cap).unwrap().sum().backward().unwrap();
    assert_eq!(rows.grad().unwrap().to_vec(), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        cap.grad().unwrap().to_vec(),
        [2.0],
        "two entries were capped"
    );
}
```

:::

**The tie rule is derived, not chosen.** At $a = b$, `maximum` sends half of the incoming gradient to each of $-a$ and $-b$, and the two negations pass it through with their signs restored. So $\min$ also gives half to each side. That equals the central difference of $\min(x, 2)$ at 2: $(2 - 1.75)/(2\cdot0.25) = 0.5$. With $h = 0.25$ every number is exact in binary, so the test compares with `==`.
:::::

## 3. Debug: which tests fail? {#debug}

Work on a scratch copy of your project. The answers count the lessons' tests only: move your section 2 file (`crates/deriva-tensor/tests/checkpoint_minimum.rs`) aside first, or expect extra failures in it (bug B also fails its `a_tie_gives_half_to_each_side_like_the_central_difference`). Each change below is one edit to the lesson code. For each one, predict which tests of `cargo test -p deriva-tensor -p deriva-train --no-fail-fast` fail, then make the change, run, and undo it. Without `--no-fail-fast`, Cargo stops at the first test binary with a failure and hides the rest of the answer. The answers list the failing tests the course recorded (`npm run checkpoints:check` re-checks them).

| Bug | File | Change |
| --- | --- | --- |
| A | `crates/deriva-tensor/src/ops.rs` | `*sum += extra;` becomes `*sum = extra;` |
| B | `crates/deriva-tensor/src/backward.rs` | In `share_of_maximum`, the tie returns `1.0` instead of `0.5` |
| C | `crates/deriva-tensor/src/backward.rs` | `g / (2.0 * y.abs())` becomes `g / (2.0 * y)` |
| D | `crates/deriva-train/src/schedule.rs` | `(step + 1) as f64 / self.warmup as f64` becomes `step as f64 / self.warmup as f64` |
| E | `crates/deriva-train/src/batch_norm.rs` | `.mul_scalar(n as f64 / (n - 1) as f64)` becomes `.mul_scalar(1.0)` |
| F | `crates/deriva-train/src/dropout.rs` | Survivors get `1.0` instead of `scale` |

::: details Answers
- **A** (scatter-add writes instead of adding): `ops::tests::gather_copies_slices_and_scatter_add_sums_them_back`, `gather_accumulates_repeated_indices_and_leaves_unused_rows_at_zero` and `gather_matches_finite_differences_with_repeated_indices`. A row chosen several times keeps only its last gradient.
- **B** (a tie sends everything to both sides): `maximum_splits_a_tie_in_half_and_keeps_nan_visible`. The finite-difference tests stay away from ties, so they cannot see it. That is why the exact tie test exists.
- **C** (no `abs` in the sqrt rule): `sqrt_slope_at_zero_is_infinite_for_both_zeros_and_nan_for_a_zero_gradient`. At `-0.0` the slope becomes `-inf`.
- **D** (warmup starts at 0): `warmup_rises_linearly_from_one_over_w_then_starts_the_schedule_at_zero` and `the_wrapper_counts_steps_and_reports_the_factor_and_norm`. The exactness tests still pass, because the hand-written optimizers use the same broken schedule.
- **E** (running variance without Bessel's correction): `running_statistics_move_by_the_momentum_with_an_unbiased_variance`. Nothing else reads the running variance's exact value.
- **F** (unscaled survivors): `training_keeps_scaled_survivors_and_zeros_and_the_gradient_follows_the_mask` and `the_mean_is_preserved_on_average`.
:::

## 4. Justify the design {#justify}

Write a paragraph for each, then compare.

1. Why a shared `Mode` handle rather than a `set_training` method on `Layer`, or a thread-local mode like Part VII's kernel scope?
2. Why does `Scheduled` rescale the inner optimizer's step instead of adding a rate setter to Part IV's optimizers?
3. Why does the shipped cross-entropy keep Part IV's constant maximum, now that `max_axis` exists?
4. Why are batch normalization's running statistics a separate handle with `snapshot` and `restore`, and not parameters?

::: details Reference points
1. `Sequential` hides its layers, and a `Box<dyn Layer>` cannot be asked whether it is a dropout layer, so a method could not be reached. A thread-local mode would make results depend on state that nothing in the call shows, and two networks on one thread could not differ. The handle is explicit and works through the unchanged `train_epoch` and `evaluate` ([theory 4 §4](../theory/04-dropout-and-training-modes#t4-design)).
2. A setter would reprint three published Part IV files. The rescale is exact for optimizers whose state never contains the rate, a promise the `RescalableRate` marker trait records ([theory 2 §4–5](../theory/02-learning-rate-schedules#t2-rescale)).
3. The gradient through the maximum cancels exactly. Differentiating it costs nodes and a mask and changes the gradient only by rounding ([theory 1 §6](../theory/01-square-roots-maxima-and-gathers#t1-logsumexp)).
4. Nothing differentiates them, so an optimizer would fail on their missing gradients. They still need saving and restoring around experiments, which the handle provides ([theory 5 §8](../theory/05-batch-normalization#t5-state)).
:::

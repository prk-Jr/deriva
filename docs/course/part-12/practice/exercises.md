---
title: Part XII Exercises
---

# Part XII Exercises

Exercises for [Training Better Networks](../theory/01-square-roots-maxima-and-gathers): work them by hand, predict and then run, explain, and program. Use your workspace after [Measuring the Techniques](../implementation/06-measuring-the-techniques). Answers are in the collapsed blocks. Try first.

## 1. By hand {#ex-hand}

1. Give the gradient of $\sum\sqrt x$ at $x = [9, 0.25, -0.0]$.
2. $a = [1, 4, 4, \text{NaN}]$ and $b = [2, 4, 3, 0]$. Give $\max(a, b)$ and the gradient each operand receives from $\sum\max(a, b)$.
3. Give the gradient of $\sum_i \max_j X_{ij}$ for $X = \begin{bmatrix}7&7&7\\-1&3&0\end{bmatrix}$.
4. A $[3, 2]$ table receives $G = \begin{bmatrix}1&0\\0&1\\2&2\end{bmatrix}$ at `gather(0, [2, 0, 2])`. Give the table's gradient.
5. Logits of shape $[3, 4]$ and labels $[1, 3, 0]$. Which flat positions does the cross-entropy pick gather?
6. Step decay with $s = 2$, $\gamma = 0.5$ after a warmup of $W = 2$. Give $f(0)$ to $f(5)$.
7. Gradients $[1, 2]$ and $[2]$, limit 1. Give the global norm and the clipped gradients.
8. Batch-normalize the column $[1, 3, 5]$ (neglect $\varepsilon$). Then update running statistics that start at 0 and 1, with momentum 0.1.
9. Show that inverted dropout with rate $p$ keeps the expected value of an element.

::: details Answers

1. $[1/6, 1, \infty]$. The `abs` in the rule makes $-0.0$ behave like $0$.
2. $\max = [2, 4, 4, \text{NaN}]$. $a$ gets $[0, 0.5, 1, \text{NaN}]$ and $b$ gets $[1, 0.5, 0, \text{NaN}]$.
3. $\begin{bmatrix}\tfrac13&\tfrac13&\tfrac13\\0&1&0\end{bmatrix}$.
4. Row 0 gets $[0, 1]$. Row 1 gets $[0, 0]$. Row 2 gets $[1, 0] + [2, 2] = [3, 2]$.
5. $0\cdot4 + 1 = 1$, $1\cdot4 + 3 = 7$, $2\cdot4 + 0 = 8$.
6. $f = [0.5, 1, 1, 1, 0.5, 0.5]$: the warmup gives $\tfrac12$ and 1, then step decay starts at its own step 0.
7. The norm is $\sqrt{1 + 4 + 4} = 3$. Each gradient is divided by 3: $[\tfrac13, \tfrac23]$ and $[\tfrac23]$.
8. $\mu = 3$ and $\sigma^2 = 8/3$, so the column becomes $[-1.2247, 0, 1.2247]$. The running mean becomes $0.3$, and the running variance becomes $0.9 + 0.1\cdot\tfrac32\cdot\tfrac83 = 1.3$.
9. $\mathbb E[m x/(1-p)] = (1-p)\cdot x/(1-p) + p\cdot 0 = x$.
:::

## 2. Predict, then run {#ex-predict}

1. **Part IV's `fit` and dropout.** In `train_dropout`, replace `fit_with_mode` with Part IV's `fit` (use `FitSettings` with `patience: None`). Leave the `Mode` in its default phase. Predict both result lines, then run.
2. **Batch norm and one row.** Call a `BatchNorm`'s `forward` on a single row inside `mode.training`, then inside `mode.evaluating`. Predict each result.
3. **Rescaling without the shortcut.** Delete the `if factor != 1.0` condition in `Scheduled::step` and run `cargo test -p deriva-train --test scheduled`. Predict whether any test fails.

::: details Answers

1. Both lines become the rate-0 line. With the handle in evaluation, dropout never drops, and the two runs are identical. No error is reported. `part_iv_fit_with_the_default_mode_silently_trains_without_dropout` shows this.
2. In training, `NotEnoughExamples { requested: 2, available: 1 }`. In evaluation, a normal output from the running statistics.
3. None fails, not even `a_constant_schedule_is_bit_identical_to_the_bare_optimizer`. When the step is no larger than the parameter, Fast2Sum makes `after - before` exact, so adding it back gives `after` exactly. A difference would need a step larger than the parameter and a rare rounding case. The shortcut is a guarantee by construction, not a fix you can observe ([theory 2 §4](../theory/02-learning-rate-schedules#t2-rescale)).
:::

## 3. Explain {#ex-explain}

1. Why is rescaling the step exact for Part IV's SGD and Adam, and why would it be wrong for an optimizer whose velocity stored $\eta g$ instead of $g$?
2. Why does detaching the maximum in log-sum-exp give the same gradient as differentiating through it?
3. Lesson 6 found that dropout lowered the validation loss of Part IX's MLP without raising its accuracy. Explain how both can be true.
4. Why must batch normalization's running statistics not be in `parameters()`?

::: details Answers

1. Both optimizers compute an update $u$ without $\eta$, keep state without $\eta$, and step by $-\eta u$, so scaling the step by $f$ equals rate $f\eta$ ([theory](../theory/02-learning-rate-schedules#t2-rescale)). If the velocity held $\eta g$, a changed rate would also have to change the stored velocity, and rescaling only this step's change would not do that.
2. The derivative of $m + \log\sum e^{x_j-m}$ with respect to $m$ is $1 - \sum e^{x_j - m}/\sum e^{x_j - m} = 0$.
3. Loss also measures confidence. A network can become less confident in its wrong answers (lower loss) while getting the same number right, or slightly fewer.
4. An optimizer would try to update them and fail on their missing gradients. They are averages of batch statistics, not values chosen by gradient descent.
:::

## 4. Program {#ex-program}

**Max pooling from a selection matrix.** Part IX's networks use average pooling. Its theory and its checkpoint build max pooling from existing operations, with a constant argmax mask. Now that `max_axis` exists, write `max_pool(images, window)` for one-channel images, one image per row:

1. take the patches with Part IX's `selection_matrix`;
2. reshape them to one window per row;
3. take `max_axis`.

Show that each window gives its largest pixel, and that a tie inside a window shares the gradient. Put it in `crates/deriva-train/tests/exercise_max_pool.rs`. `deriva-vision` is already a dev-dependency of `deriva-train`.

::::: details Reference solution (verified)
`npm run verify:practice` checks this file on the lessons through Part XII.

::: code-group

```rust [crates/deriva-train/tests/exercise_max_pool.rs]
//! Exercise: max pooling from Part IX's selection matrix and `max_axis`.

use deriva_tensor::{Tensor, TensorError, Var};
use deriva_vision::Window;
use deriva_vision::patches::selection_matrix;

/// Max pooling of a batch of one-channel images, one image per row: the
/// patches by Part IX's selection matrix, then the maximum of each window.
fn max_pool(images: &Var, window: &Window) -> Result<Var, Box<dyn std::error::Error>> {
    let rows = images.shape()[0];
    let select = Var::constant(selection_matrix(window)?);
    let patches = images.matmul(&select)?;
    let (positions, area) = (window.positions(), window.area());
    let per_window = patches.reshape(&[rows * positions, area])?;
    let largest: Result<Var, TensorError> = per_window.max_axis(1, false);
    Ok(largest?.reshape(&[rows, positions])?)
}

fn image() -> Var {
    let pixels = vec![
        1.0, 5.0, 2.0, 0.0, //
        3.0, 4.0, 7.0, 7.0, //
        0.0, 0.0, 1.0, 2.0, //
        9.0, 0.0, 3.0, 4.0,
    ];
    Var::new(Tensor::from_vec(pixels, &[1, 16]).unwrap())
}

#[test]
fn each_window_gives_its_largest_pixel() {
    let window = Window::new(4, 4, 2, 2, 0).unwrap();
    let pooled = max_pool(&image(), &window).unwrap();
    assert_eq!(pooled.value().to_vec(), [5.0, 7.0, 9.0, 4.0]);
}

#[test]
fn the_gradient_goes_to_the_largest_pixel_and_ties_share_it() {
    let x = image();
    let window = Window::new(4, 4, 2, 2, 0).unwrap();
    max_pool(&x, &window).unwrap().sum().backward().unwrap();
    let g = x.grad().unwrap().to_vec();
    // Window 2 has two 7s: each gets one half.
    let expected = [
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.5, 0.5, //
        0.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 1.0,
    ];
    assert_eq!(g, expected);
}
```

:::

Part IX's checkpoint built max pooling from a constant argmax mask. `max_axis` does the same selection inside the engine, and shares the gradient at ties instead of choosing one pixel.
:::::

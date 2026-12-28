---
title: Part IX Checkpoint
---

# Part IX Checkpoint

Complete [Convolution Exercises](/course/part-9/practice/exercises) and [Convolution Experiments](/course/part-9/practice/experiments) first. Attempt every task before opening its reference. The checkpoint tests explanation, independent implementation, debugging and architectural judgement.

## 1. Explain without opening the lessons {#explain}

Explain, in your own words and with a small example: what a filter computes at one position; the output-size formula; why deep-learning "convolution" is cross-correlation; how many parameters a convolutional layer has and why that number does not depend on the image size; why patch extraction is a matrix product; what the transposed selection does in the backward pass; the difference between translation equivariance and invariance; and what the capstone measured and what it does not show.

::: details Reference points
A filter multiplies each pixel of its window by a weight and adds them and a bias. Along an axis, $\lfloor (N + 2p - k)/s \rfloor + 1$ windows fit. Libraries do not flip the filter; for learned filters that makes no difference, because training finds the rotated filter. A layer has $(C k^2 + 1) F$ parameters, because the same filters are used at every position. Every patch entry is a pixel or a padding zero, so patch extraction is linear: a product with a constant 0/1 matrix, one column per window entry per position. Its transpose adds each patch entry's gradient back to the pixel it was copied from, so pixels in several windows accumulate several contributions. A step-1 convolution moves its output when the input moves (equivariance, away from borders); averaging over all positions removes the position (invariance); a flattened map with a dense head does neither. In the capstone, over ten model seeds, the CNN with global averaging scored 0.820 to 0.935 on shapes at unseen columns and the MLP and flattened-head CNN 0.200 to 0.365; this is one synthetic task with fixed data, not a general ranking.
:::

## 2. Implement max pooling from existing operations {#implement}

`Var` has no max operation. Build a max-pooling layer anyway, from operations it has, using the constant-mask method of [Max pooling](/course/part-9/theory/06-pooling-and-cnn-architecture#max-pooling):

1. Take the patches of every channel with the selection matrix, as `AvgPool2d` and `Conv2d` do, and reshape them to one window per row.
2. From the patch values, build a plain `Tensor` with a 1 at each row's first largest entry and 0 elsewhere. If a row contains NaN, put the 1 at its first NaN, so that NaN reaches the output.
3. Multiply the patches by that mask (as a `Var::constant`), sum each row with `sum_axis`, and reshape to one image per row.

Requirements: a `MaxPool2d` with `pub fn new(window: Window, channels: usize) -> Result<MaxPool2d, NnError>` that implements `Layer`, with no parameters. Reject zero channels, and reject padding (a padding zero would beat every negative pixel). Check the input's width before reshaping.

Before writing code, predict for the window $[0.2, 0.9, 0.9, -0.5]$ with output gradient 2: the output, and the gradient of each entry.

Save your implementation, with any tests of your own, as `crates/deriva-vision/tests/max_pool/mod.rs`. The **acceptance test file** below declares it with `mod max_pool;`. It compares outputs with a direct loop over overlapping and non-overlapping windows with one and two channels, checks that each window sends its gradient to its maximum, checks the tie rule, the errors and NaN. Save it next to the folder and run:

::: code-group

```rust [crates/deriva-vision/tests/checkpoint_max_pool.rs]
//! Acceptance tests for the Part IX checkpoint: max pooling built from
//! existing `Var` operations.
//!
//! Your solution goes in `tests/max_pool/mod.rs` and must define a
//! `MaxPool2d` with `pub fn new(window: Window, channels: usize) ->
//! Result<MaxPool2d, NnError>` that implements `Layer`. Values are compared
//! with a direct loop, and gradients with the position of each maximum.

mod max_pool;

use deriva_nn::Layer;
use deriva_tensor::{Tensor, Var};
use deriva_vision::Window;
use max_pool::MaxPool2d;

/// Distinct values of both signs, so every window has one maximum.
fn distinct(count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| ((i * 37) % 101) as f64 / 10.0 - 5.0)
        .collect()
}

/// The maximum of every window, and how often each pixel is a maximum.
fn by_loop(x: &[f64], batch: usize, channels: usize, w: &Window) -> (Vec<f64>, Vec<f64>) {
    let mut out = Vec::new();
    let mut counts = vec![0.0; x.len()];
    for image in 0..batch * channels {
        let base = image * w.pixels();
        for oy in 0..w.output_height() {
            for ox in 0..w.output_width() {
                let mut best = None::<usize>;
                for dy in 0..w.size() {
                    for dx in 0..w.size() {
                        let (y, xx) = w.source(oy, ox, dy, dx).unwrap();
                        let i = base + y * w.width() + xx;
                        if best.is_none_or(|b| x[i] > x[b]) {
                            best = Some(i);
                        }
                    }
                }
                let best = best.unwrap();
                out.push(x[best]);
                counts[best] += 1.0;
            }
        }
    }
    (out, counts)
}

/// (height, width, size, step, channels)
const CASES: [(usize, usize, usize, usize, usize); 3] =
    [(4, 4, 2, 2, 2), (5, 5, 3, 2, 1), (4, 6, 2, 1, 2)];

#[test]
fn outputs_are_the_largest_value_of_each_window() {
    for (h, w, k, s, c) in CASES {
        let window = Window::new(h, w, k, s, 0).unwrap();
        let pool = MaxPool2d::new(window, c).unwrap();
        let values = distinct(2 * c * h * w);
        let x = Var::constant(Tensor::from_vec(values.clone(), &[2, c * h * w]).unwrap());
        let y = pool.forward(&x).unwrap();
        assert_eq!(y.shape(), [2, c * window.positions()], "{h}x{w} k{k} s{s}");
        let (expected, _) = by_loop(&values, 2, c, &window);
        assert_eq!(y.value().to_vec(), expected, "{h}x{w} k{k} s{s}");
    }
}

#[test]
fn the_gradient_goes_to_each_maximum() {
    for (h, w, k, s, c) in CASES {
        let window = Window::new(h, w, k, s, 0).unwrap();
        let pool = MaxPool2d::new(window, c).unwrap();
        let values = distinct(2 * c * h * w);
        let x = Var::new(Tensor::from_vec(values.clone(), &[2, c * h * w]).unwrap());
        pool.forward(&x).unwrap().sum().backward().unwrap();
        let (_, counts) = by_loop(&values, 2, c, &window);
        assert_eq!(x.grad().unwrap().to_vec(), counts, "{h}x{w} k{k} s{s}");
    }
}

#[test]
fn a_tie_sends_the_gradient_to_the_first_maximum() {
    let pool = MaxPool2d::new(Window::new(2, 2, 2, 2, 0).unwrap(), 1).unwrap();
    let x = Var::new(Tensor::from_vec(vec![1.0, 3.0, 3.0, 2.0], &[1, 4]).unwrap());
    let y = pool.forward(&x).unwrap();
    assert_eq!(y.value().to_vec(), [3.0]);
    y.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.0, 1.0, 0.0, 0.0]);
}

#[test]
fn the_layer_has_no_parameters_and_checks_its_input() {
    let pool = MaxPool2d::new(Window::new(4, 4, 2, 2, 0).unwrap(), 3).unwrap();
    assert!(pool.parameters().is_empty());
    let wrong = Var::constant(Tensor::zeros(&[2, 16]).unwrap());
    assert!(pool.forward(&wrong).is_err());
    assert!(MaxPool2d::new(Window::new(4, 4, 2, 2, 0).unwrap(), 0).is_err());
    // Zeros from padding would beat negative pixels: refuse padding.
    assert!(MaxPool2d::new(Window::new(4, 4, 3, 1, 1).unwrap(), 1).is_err());
}

#[test]
fn nan_stays_visible_and_in_its_own_image() {
    let pool = MaxPool2d::new(Window::new(2, 2, 1, 1, 0).unwrap(), 1).unwrap();
    let values = vec![f64::NAN, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0];
    let x = Var::constant(Tensor::from_vec(values, &[2, 4]).unwrap());
    let y = pool.forward(&x).unwrap().value().to_vec();
    assert!(y[0].is_nan(), "{y:?}");
    assert_eq!(y[4..], [1.0, 2.0, 3.0, 4.0]);
}
```

:::

```bash
cargo test -p deriva-vision --test checkpoint_max_pool
```

:::: details Complete verified reference solution

Back up your own solution outside `crates/deriva-vision/tests/` before copying this reference to `crates/deriva-vision/tests/max_pool/mod.rs`. With the acceptance file in place, `cargo test -p deriva-vision --test checkpoint_max_pool` runs seven tests: five acceptance tests and the reference's two.

::: code-group

```rust [crates/deriva-vision/tests/max_pool/mod.rs]
//! Part IX checkpoint reference: max pooling from existing `Var` operations.
//!
//! `tests/checkpoint_max_pool.rs` declares this file with `mod max_pool;`.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{Window, selection_matrix};

/// The largest value of each window of each channel. The patches come from
/// the selection matrix; a constant mask with a 1 at each window's first
/// maximum then picks one value per window, so the gradient reaches only
/// that pixel.
pub struct MaxPool2d {
    window: Window,
    channels: usize,
    selection: Var,
}

impl MaxPool2d {
    /// Pools `channels` channels with the given window.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels, and [`NnError::InvalidSetting`]
    /// for padding: a padding zero would beat negative pixels.
    pub fn new(window: Window, channels: usize) -> Result<Self, NnError> {
        if channels == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        if window.padding() != 0 {
            let name = "max pooling padding";
            let value = window.padding() as f64;
            return Err(NnError::InvalidSetting { name, value });
        }
        let selection = Var::constant(selection_matrix(&window)?);
        Ok(Self {
            window,
            channels,
            selection,
        })
    }
}

/// A 1 at the first largest entry of every row, 0 elsewhere. A NaN counts
/// as the largest, so that it reaches the output.
fn first_maximum_mask(rows: &Tensor) -> Result<Tensor, NnError> {
    let &[count, width] = rows.shape() else {
        return Err(NnError::Zero { what: "patch rows" });
    };
    let values = rows.to_vec();
    let mut mask = vec![0.0; values.len()];
    for (row, entries) in values.chunks(width).enumerate() {
        let mut best = 0;
        for (i, &v) in entries.iter().enumerate() {
            if entries[best].is_nan() {
                break;
            }
            if v.is_nan() || v > entries[best] {
                best = i;
            }
        }
        mask[row * width + best] = 1.0;
    }
    Ok(Tensor::from_vec(mask, &[count, width])?)
}

impl Layer for MaxPool2d {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let width = self.channels * self.window.pixels();
        let &[batch, actual] = &input.shape()[..] else {
            return Err(NnError::Zero { what: "input axes" });
        };
        if actual != width {
            return Err(NnError::Shape {
                op: "max_pool2d input",
                expected: vec![batch, width],
                actual: vec![batch, actual],
            });
        }
        let rows = batch * self.channels * self.window.positions();
        let patches = input
            .reshape(&[batch * self.channels, self.window.pixels()])?
            .matmul(&self.selection)?
            .reshape(&[rows, self.window.area()])?;
        let mask = Var::constant(first_maximum_mask(&patches.value())?);
        let largest = patches.try_mul(&mask)?.sum_axis(1, false)?;
        Ok(largest.reshape(&[batch, self.channels * self.window.positions()])?)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        format!("MaxPool2d {}x{}", self.window.size(), self.window.size())
    }
}

#[test]
fn the_mask_marks_the_first_maximum_or_a_nan() {
    let rows = Tensor::from_vec(vec![1.0, 3.0, 3.0, f64::NAN, 2.0, 5.0], &[2, 3]).unwrap();
    let mask = first_maximum_mask(&rows).unwrap();
    assert_eq!(mask.to_vec(), [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
}

#[test]
fn a_known_window_by_hand() {
    let pool = MaxPool2d::new(Window::new(2, 4, 2, 2, 0).unwrap(), 1).unwrap();
    let x = Var::new(
        Tensor::from_vec(vec![0.2, 0.9, -1.0, -3.0, 0.9, -0.5, -2.0, -4.0], &[1, 8]).unwrap(),
    );
    let y = pool.forward(&x).unwrap();
    assert_eq!(y.value().to_vec(), [0.9, -1.0]);
    y.sum().backward().unwrap();
    assert_eq!(
        x.grad().unwrap().to_vec(),
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(pool.describe(), "MaxPool2d 2x2");
}
```

:::

For the prediction: the output is 0.9, and the gradient is $[0, 2, 0, 0]$: the first of the two maxima receives everything. The mask is computed from values, so it is a constant in the graph; `try_mul`'s backward rule multiplies the output gradient by it, which sends the gradient only to the marked entry, and the selection matrix's transpose carries it back to that pixel. Like the convolution, the layer inherits the dense selection matrix's NaN behaviour: one NaN pixel makes every window of its channel NaN, through $0 \times \text{NaN}$ in the patch product. The mask's NaN rule matters for a NaN that reaches the patches by other routes, and it keeps the rule explicit. This is a reference task, not a new library API: the course's network keeps average pooling.

::::

## 3. Debug failures that were actually observed {#debug}

Work on a scratch copy of your learner project. The failing sets below count the lessons' tests only: move your section 2 files (`tests/checkpoint_max_pool.rs` and `tests/max_pool/`) aside first, or expect a few extra failures in them. Make one change at a time, run the test command, predict which tests fail before reading the answer, and restore the original file before the next change. The test command for every bug is:

```bash
cargo test -p deriva-vision --no-fail-fast
```

### A. One position too few {#bug-a}

In `crates/deriva-vision/src/window.rs`, replace `Ok((padded - size) / step + 1)` with `Ok((padded - size) / step)`.

::: details Observed failure and repair
Sixteen tests failed, including the documentation test in `lib.rs`: every test that depends on an output size, from `window::tests::output_sizes_follow_the_formula` to the pooling, convolution and translation tests. Some fail an assertion (`a_new_layer_is_reproducible_and_describes_itself` saw output width 196 instead of 256: $7 \times 7$ positions instead of $8 \times 8$), others panic on a slice of the wrong length. The fourteen others are `a_nan_pixel_spoils_its_own_image_but_not_the_others`, `a_one_pixel_shift_is_not_seen_through_a_step_of_two`, `a_single_bright_pixel_shows_the_filter_flipped`, `channels_are_pooled_separately`, `each_window_becomes_its_mean`, `every_position_shares_the_same_filter`, `global_averaging_forgets_the_position`, `global_pooling_leaves_one_mean_per_channel`, `nan_stays_in_its_own_image`, `ones_sent_back_count_the_windows_covering_each_pixel`, `padding_counts_as_zero_and_overlaps_add_up`, `patches::tests::a_patch_lists_its_pixels_row_by_row`, `shifting_the_image_shifts_every_feature_map` and the documentation test. Tests that compare the layer with a loop built on the same `Window` (`outputs_match_a_direct_loop`, the selection tests) still passed: both sides used the wrong count. Restore the `+ 1`: there is a position at start 0 as well as at every step.
:::

### B. A missing transpose {#bug-b}

In `crates/deriva-vision/src/conv.rs`, delete the first `.transpose(1, 2)?` line in `forward` (the one after `.reshape(&[batch, c, positions, area])?`).

::: details Observed failure and repair
Only `outputs_match_a_direct_loop` failed, at its second case: `case 5x6 k3: -4.071500000000001 vs 0.23119999999999852`. The gradient check passed, because finite differences measure the same wrong function that autograd differentiates, and every one-channel test passed, because with one channel the transpose swaps an axis of length 1. Restore the transpose; only a value comparison with an independent implementation on several channels catches this bug.
:::

### C. Dividing by the wrong count {#bug-c}

In `crates/deriva-vision/src/pool.rs`, replace `let share = 1.0 / window.area() as f64;` with `let share = 1.0 / window.pixels() as f64;`.

::: details Observed failure and repair
Two tests failed: `each_window_becomes_its_mean` (`left: [0.875, 1.375, 2.875, 3.375]`, `right: [3.5, 5.5, 11.5, 13.5]`, a quarter of the right means, because the image has 16 pixels and the window 4) and `nan_stays_in_its_own_image`. The other tests passed for three different reasons. In `channels_are_pooled_separately`, `padding_counts_as_zero_and_overlaps_add_up`, `global_pooling_leaves_one_mean_per_channel` and the translation test `global_averaging_forgets_the_position`, the window is as large as the image (global pooling, and the $2 \times 2$ images with a $2 \times 2$ window), so the number of pixels equals the window's area and the bug changes nothing. `wrong_shapes_are_reported` and the documentation test in `lib.rs` check only errors and shapes, never values. The finite-difference test `gradients_match_finite_differences` (a $5 \times 4$ image, where the bug does change the values) passed for the reason given in bug B. Restore `area()`; a test whose window is smaller than its image is what exposes the difference.
:::

### D. Height and width swapped {#bug-d}

In `crates/deriva-vision/src/window.rs`, in `source`, replace `(y < self.height && x < self.width)` with `(y < self.width && x < self.height)`.

::: details Observed failure and repair
Six tests failed: `multiplying_by_the_selection_takes_the_patches`, `the_transpose_adds_patches_back_onto_their_pixels`, `autograd_sends_gradients_back_through_the_transpose`, `gradients_through_the_selection_match_finite_differences`, `outputs_match_a_direct_loop` and `every_position_shares_the_same_filter`. Each panicked in `selection_matrix` with an index out of bounds (for example `the len is 2430 but the index is 2491`). Every test on square images passed, including the translation tests, because the bug only matters when height and width differ. Two finite-difference tests on unequal sides passed as well, `gradients_match_finite_differences` in `conv.rs` ($4 \times 5$) and in `pool.rs` ($5 \times 4$), for the reason given in bug B: autograd and finite differences measure the same wrong function. Restore the comparison; test geometry with unequal sides.
:::

### E. No width check {#bug-e}

In `crates/deriva-vision/src/conv.rs`, in `check_rows`, replace `[batch, actual] if actual == width => Ok(batch),` with `[batch, _] => Ok(batch),`.

::: details Observed failure and repair
Only the two tests named `wrong_shapes_are_reported` failed, one in `tests/conv.rs` and one in `tests/pool.rs` (where the error became `ReshapeMismatch { from: [2, 16], to: [6, 16] }`). In `tests/conv.rs`, with two one-channel $4 \times 4$ images given to a two-channel layer, the error became `Tensor(ReshapeMismatch { from: [2, 16], to: [4, 16] })` instead of `Shape { op: "conv2d input", expected: [2, 32], actual: [2, 16] }`. The bad input was still refused, because the batch size comes from the first axis and the reshape's element count then cannot match; what was lost is an error that names the layer and the width it needs. Restore the check. Had the batch size been computed from the total number of elements, this bug would have let pairs of one-channel images through as two-channel images without any error.
:::

## 4. Justify the architecture {#justify}

Explain: why Part IX builds convolution from a constant selection matrix instead of adding a convolution operation to the engine; why the layers take one image per row in channels-first order; why `Conv2d` stores its selection matrix as a constant rather than a parameter; why the capstone uses global average pooling, raw pixels and two test sets; and what you would change first to train on $224 \times 224$ images.

::: details Reference reasoning
Every step of the selection-matrix construction is an operation whose backward rule Part III already verified, so the convolution's gradients need no new rule, no new tests of the engine and no change to `Op`; the price is memory and arithmetic that grow with the square of the pixel count, measured in Lesson 3. Rows keep the contract of `Linear`, the losses, `Dataset` and `fit`, so the new layers compose with all of them; channels-first order makes "one channel per row" a reshape without a copy, so one selection matrix serves every channel. The selection matrix must not change and has no gradient, so it is a constant; listing it as a parameter would make the optimizer fail on its missing gradient. Global averaging makes the classifier's input independent of the shape's position; raw pixels keep the same ink equal at every position; the seen-position set separates "did not learn" from "did not transfer". For $224 \times 224$ images the dense selection matrix would need about 181 GB, so the first change would be a patch-extraction (gather) operation with a scatter backward rule, or a direct convolution operation, each with its own gradient tests, which would be a change to the engine to record in a decision.
:::

## Completion criteria

- [ ] Explain the eight points of section 1 without notes.
- [ ] Implement max pooling before opening the reference, and pass all acceptance tests.
- [ ] Observe each deliberate failure, restore the original file, and run `scripts/check.sh`.
- [ ] Justify the part's design decisions, including what they cost.

## Next {#next}

Part IX ends here. Use the capstone as a baseline for an [independent research project](/course/part-8/research-projects/independent-research-projects): max pooling against average pooling over many seeds, a gather-based patch operation, or a dataset of your own.

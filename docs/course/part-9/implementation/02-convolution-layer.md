---
track: implementation
lesson: Part IX · Implementation lesson 2
status: available
prerequisites:
  - text: "Channels, Filters and Parameter Sharing"
    link: /course/part-9/theory/03-channels-filters-and-sharing
  - text: "Convolution as Matrix Multiplication"
    link: /course/part-9/theory/04-convolution-as-matrix-multiplication
  - text: "Backpropagation Through Convolution"
    link: /course/part-9/theory/05-backpropagation-through-convolution
companions:
  - text: "Channels, Filters and Parameter Sharing"
    link: /course/part-9/theory/03-channels-filters-and-sharing
---

# Convolution Layer

<LessonMeta />

Build `Conv2d`, a layer that fits Part IV's `Layer` trait: it takes a batch of channels-first image rows, takes their patches with the selection matrix, applies every filter with one matrix product, and returns channels-first rows again. It adds no autograd operation; its gradients come from `matmul`, `reshape`, `transpose` and `try_add`. Every titled file below is its complete replacement, not a fragment.

## Learning objective {#conv-objective}

Implement a multi-channel, multi-filter convolution with padding and a step, check it against an independent loop and finite differences, and inspect its gradients on an example small enough to compute by hand.

## Before you start {#conv-before}

| Prerequisite | Use here |
| --- | --- |
| [Many channels in, many filters out](/course/part-9/theory/03-channels-filters-and-sharing#filters-out) | The weight shape $[C k^2, F]$, one filter per column, and the row order. |
| [Regroup, then apply the filters](/course/part-9/theory/04-convolution-as-matrix-multiplication#regroup) | The ten-row shape trace that `forward` follows line by line. |
| [Three products, three rules](/course/part-9/theory/05-backpropagation-through-convolution#three-rules) | What the backward pass computes, and why nothing new is needed. |
| [NaN spreads through the zeros](/course/part-9/theory/05-backpropagation-through-convolution#nan) | What the NaN test expects. |

Finish [Patches as a Matrix](/course/part-9/implementation/01-patches-as-a-matrix) first.

## What you will build {#conv-build}

```text
crates/deriva-vision/
  src/conv.rs              new
  src/lib.rs               replaced
  tests/conv.rs            new
  examples/vision_conv.rs  new
```

**Overview only:**

```rust
impl Conv2d {
    pub fn new(window: Window, channels: usize, filters: usize, init: Init, random: &mut Random) -> Result<Conv2d, NnError>;
    pub fn from_tensors(window: Window, weight: Tensor, bias: Tensor) -> Result<Conv2d, NnError>;
    pub fn weight(&self) -> &Var;   // [channels·size·size, filters]
    pub fn bias(&self) -> &Var;     // [filters]
    pub fn input_width(&self) -> usize;
    pub fn output_width(&self) -> usize;
}
impl Layer for Conv2d { /* forward, parameters, describe */ }
```

## Step 1 — src/conv.rs {#conv-step-layer}

The layer stores its window, the number of input channels and filters, the selection matrix as a constant `Var`, and its two parameters. `forward` checks the input's width, then follows [the shape trace](/course/part-9/theory/04-convolution-as-matrix-multiplication#regroup) exactly: one channel per row, patches, regroup, filters and bias, back to one image per row.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Var::constant(selection_matrix(..))` stored in the layer | Built once per layer, not per batch; a constant has no gradient and is not a parameter. Cloning the `Var` for each product copies a pointer. | [Why no new operation is needed](/course/part-9/theory/05-backpropagation-through-convolution#no-new-op) |
| `reshape`, `transpose(1, 2)`, `matmul`, `try_add` on `Var` | Every step has a backward rule from Part III, so the layer needs none of its own. | [The backward rules](/course/part-3/theory/10-tensor-differentiation#rules) |
| `Init::sample(channels · area, filters)` | A `[C k^2, F]` matrix whose fan-in is the number of inputs to each filter, as He and Xavier expect. | [Rust: one interface, one more layer](/course/part-9/theory/03-channels-filters-and-sharing#rust-conv-layer) |
| `impl Layer for Conv2d` | `forward`, `parameters` and `describe`, so `Sequential`, the losses, `fit` and the optimizers accept the layer unchanged. | [Rust: one interface, different layer types](/course/part-4/theory/04-layers-and-networks#rust-layers) |
| `let &[rows, filters] = weight.shape() else { .. }` | A slice pattern that destructures a rank-2 shape or returns an error. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `pub(crate) fn check_rows` | The width check that pooling will reuse; visible inside the crate only. | [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

**Why check the width first.** The batch size is read from the input's first axis, so a wrong width still makes the first `reshape` fail, but with `ReshapeMismatch { from: [2, 16], to: [4, 16] }`, shapes that the caller never wrote. The check reports `NnError::Shape` with the layer's name and the row width it expected. It also protects against a tempting simplification: computing the batch size as "total numbers ÷ numbers per image" would make that reshape succeed for a wrong width (two one-channel $4 \times 4$ images have as many numbers as one two-channel image) and silently mix images.

**Alternatives not chosen.**

- *A rank-4 input `[B, C, H, W]`.* Natural in other libraries, but `Linear`, the losses and `Dataset` take rank-2 batches; rows keep the new layers composable with all of them ([storing a batch of images in rows](/course/part-9/theory/01-images-as-tensors#layout)).
- *Channels-last rows.* The reshape to one channel per row would then need a transpose (and a copy) before the selection product, in every layer.
- *A selection matrix over all channels at once.* No transposes would be needed for the patches, but the matrix would be $C^2$ times larger: 64 times for the capstone's second layer.

::: code-group

```rust [crates/deriva-vision/src/conv.rs]
//! The convolution layer: one small filter bank slid over every position.

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};

use crate::{Window, selection_matrix};

/// A 2-D convolution (strictly, a cross-correlation) over images stored one
/// per row, channel by channel: an input row holds `channels · height ·
/// width` numbers, and the output row holds `filters · output_height ·
/// output_width`.
///
/// The weight has shape `[channels · size · size, filters]`: column `f` is
/// filter `f`, listed channel by channel and row by row within the window.
/// The bias has one number per filter.
pub struct Conv2d {
    window: Window,
    channels: usize,
    filters: usize,
    selection: Var,
    weight: Var,
    bias: Var,
}

impl Conv2d {
    /// A layer with random weights and zero biases. `init` sees each filter
    /// as a layer with `channels · size · size` inputs.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels or filters, and errors from
    /// [`Init::sample`].
    pub fn new(
        window: Window,
        channels: usize,
        filters: usize,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if channels == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        let inputs = channels
            .checked_mul(window.area())
            .ok_or(TensorError::SizeOverflow {
                shape: vec![channels, window.area()],
            })?;
        let weight = init.sample(inputs, filters, random)?;
        Self::from_tensors(window, weight, Tensor::zeros(&[filters])?)
    }

    /// A layer with the given filters and biases.
    ///
    /// # Errors
    ///
    /// If the weight is not a matrix whose row count is a positive multiple
    /// of the window's area, or the bias does not have one number per filter.
    pub fn from_tensors(window: Window, weight: Tensor, bias: Tensor) -> Result<Self, NnError> {
        let &[rows, filters] = weight.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: weight.rank(),
            }));
        };
        if filters == 0 {
            return Err(NnError::Zero { what: "filters" });
        }
        if rows == 0 || rows % window.area() != 0 {
            return Err(NnError::Shape {
                op: "conv2d weight",
                expected: vec![window.area(), filters],
                actual: vec![rows, filters],
            });
        }
        if bias.shape() != [filters] {
            return Err(NnError::Shape {
                op: "conv2d bias",
                expected: vec![filters],
                actual: bias.shape().to_vec(),
            });
        }
        Ok(Self {
            window,
            channels: rows / window.area(),
            filters,
            selection: Var::constant(selection_matrix(&window)?),
            weight: Var::new(weight),
            bias: Var::new(bias),
        })
    }

    /// A handle to the filters, shape `[channels · size · size, filters]`.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// A handle to the biases, one per filter.
    pub fn bias(&self) -> &Var {
        &self.bias
    }

    /// Where the filters go.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Numbers in one input row: `channels · height · width`.
    pub fn input_width(&self) -> usize {
        self.channels * self.window.pixels()
    }

    /// Numbers in one output row: `filters · output_height · output_width`.
    pub fn output_width(&self) -> usize {
        self.filters * self.window.positions()
    }
}

impl Layer for Conv2d {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let batch = check_rows(input, self.input_width(), "conv2d input")?;
        let (c, f) = (self.channels, self.filters);
        let (pixels, positions, area) = (
            self.window.pixels(),
            self.window.positions(),
            self.window.area(),
        );
        // One image channel per row, then every patch of that channel.
        let patches = input
            .reshape(&[batch * c, pixels])?
            .matmul(&self.selection)?;
        // Regroup so that each row is one position, all channels side by side.
        let rows = patches
            .reshape(&[batch, c, positions, area])?
            .transpose(1, 2)?
            .reshape(&[batch * positions, c * area])?;
        // Every filter on every patch at once, plus its bias.
        let responses = rows.matmul(&self.weight)?.try_add(&self.bias)?;
        // Back to one image per row, filter by filter.
        Ok(responses
            .reshape(&[batch, positions, f])?
            .transpose(1, 2)?
            .reshape(&[batch, f * positions])?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn describe(&self) -> String {
        let w = &self.window;
        format!(
            "Conv2d {}x{}x{} -> {}x{}x{} ({}x{}, step {}, padding {})",
            self.channels,
            w.height(),
            w.width(),
            self.filters,
            w.output_height(),
            w.output_width(),
            w.size(),
            w.size(),
            w.step(),
            w.padding()
        )
    }
}

/// The number of rows of a batch whose rows must have exactly `width`
/// numbers. Checking before any reshape gives an error that names the layer
/// and the width it needs.
pub(crate) fn check_rows(input: &Var, width: usize, op: &'static str) -> Result<usize, NnError> {
    match input.shape()[..] {
        [batch, actual] if actual == width => Ok(batch),
        _ => Err(NnError::Shape {
            op,
            expected: vec![input.shape().first().copied().unwrap_or(0), width],
            actual: input.shape(),
        }),
    }
}
```

:::

## Step 2 — src/lib.rs {#conv-step-lib}

Declare the module and re-export `Conv2d`. The documentation test now runs a convolution on two images.

::: code-group

```rust [crates/deriva-vision/src/lib.rs]
//! Convolutional networks on the tensor engine, without new autograd
//! operations: patches are taken with a constant 0/1 matrix, so every
//! gradient comes from `matmul`, `reshape` and `transpose`.
//!
//! ```
//! use deriva_nn::{Init, Layer, Random};
//! use deriva_tensor::{Tensor, Var};
//! use deriva_vision::{Conv2d, Window};
//! // Two 8×8 one-channel images; 4 filters of 3×3 keep the size (padding 1).
//! let conv = Conv2d::new(Window::new(8, 8, 3, 1, 1)?, 1, 4, Init::He, &mut Random::new(1))?;
//! let images = Var::constant(Tensor::zeros(&[2, 64])?);
//! assert_eq!(conv.forward(&images)?.shape(), [2, 4 * 8 * 8]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod conv;
pub mod patches;
pub mod window;

pub use conv::Conv2d;
pub use patches::{extract_patches, selection_matrix};
pub use window::Window;
```

:::

## Step 3 — Run and inspect {#conv-step-run}

The example is the edge filter of [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#sliding). Before running it, compute the feature map, the filter gradient (the sum of the nine patches) and the image gradient (each pixel receives the filter weights of the windows that cover it) by hand, as [Backpropagation Through Convolution](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection) does.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `[..].repeat(5)` | Build the five identical rows of the image, and the filter's three identical rows, from one row. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Var::new` for the image | Only a variable that requires a gradient gets one; with `Var::constant` the image gradient would be `None`. | [Why no new operation is needed](/course/part-9/theory/05-backpropagation-through-convolution#no-new-op) |
| `output.sum().backward()` | Every output gets gradient 1, so the filter gradient is the sum of the patches and the bias gradient the number of positions. | [Parameter sharing](/course/part-9/theory/03-channels-filters-and-sharing#sharing) |

::: code-group

```rust [crates/deriva-vision/examples/vision_conv.rs]
//! A vertical-edge filter on a 5×5 image, and the gradients it receives.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{Conv2d, Window};
fn main() -> Result<(), NnError> {
    // Dark left half, bright right half: one vertical edge.
    let pixels = [0.0, 0.0, 1.0, 1.0, 1.0].repeat(5);
    let image = Var::new(Tensor::from_vec(pixels, &[1, 25])?);
    // Right column minus left column, in every row of the window.
    let filter = [-1.0, 0.0, 1.0].repeat(3);
    let layer = Conv2d::from_tensors(
        Window::new(5, 5, 3, 1, 0)?,
        Tensor::from_vec(filter, &[9, 1])?,
        Tensor::vector(&[0.0]),
    )?;
    let output = layer.forward(&image)?;
    println!("{}", layer.describe());
    println!("output:\n{}", output.value().reshape(&[3, 3])?);
    output.sum().backward()?;
    let weight_grad = layer.weight().grad().unwrap().reshape(&[3, 3])?;
    println!("weight gradient (sum of the 9 patches):\n{weight_grad}");
    println!("bias gradient: {:?}", layer.bias().grad().unwrap().to_vec());
    let image_grad = image.grad().unwrap().reshape(&[5, 5])?;
    println!("image gradient:\n{image_grad}");
    Ok(())
}
```

:::

```bash
cargo run --quiet --example vision_conv
```

::: code-group

```text [Output of: cargo run --quiet --example vision_conv]
Conv2d 1x5x5 -> 1x3x3 (3x3, step 1, padding 0)
output:
[[3, 3, 0],
 [3, 3, 0],
 [3, 3, 0]]
weight gradient (sum of the 9 patches):
[[3, 6, 9],
 [3, 6, 9],
 [3, 6, 9]]
bias gradient: [9.0]
image gradient:
[[-1, -1, 0, 1, 1],
 [-2, -2, 0, 2, 2],
 [-3, -3, 0, 3, 3],
 [-2, -2, 0, 2, 2],
 [-1, -1, 0, 1, 1]]
```

:::

The row sums of the image gradient's columns tell the same story as the filter: every window's left column pulls the loss down where the image gets brighter, and its right column pushes it up.

## Step 4 — The tests {#conv-step-tests}

`tests/conv.rs` compares the layer with a convolution written as seven nested loops, which shares only `Window::output_height` and `output_width` with the layer: the windows, padding and sums are its own. (A wrong output size in `Window` would therefore slip past it; the [checkpoint's bug A](/course/part-9/practice/checkpoint#bug-a) shows exactly that.) The geometries cover unequal sides, more than one channel, more filters than channels, a step of 2 with a remainder, and padding; the weights come from `mixed`, so no filter is symmetric and a flipped or transposed filter would be caught. The other tests check gradients by finite differences, the [single-bright-pixel test](/course/part-9/theory/02-convolution#flip), parameter sharing, reproducible initialisation, every error, and how NaN spreads.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| A direct loop in the test file | An independent implementation of the formula; index mistakes in the layer would have to be repeated exactly to pass. | [Many channels in](/course/part-9/theory/03-channels-filters-and-sharing#channels-in) |
| `check_gradients` on image, weight and bias | Finite differences of the whole composition, including both transposes. | [Gradient checking](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |
| `assert!(matches!(.., Err(NnError::Shape { op: "conv2d bias", .. })))` | Check the error's kind and the operation it names without spelling out every field. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `split_at(8)` on the output | The first image's 8 outputs and the second's, to show that NaN stays within its own image. | [NaN spreads through the zeros](/course/part-9/theory/05-backpropagation-through-convolution#nan) |

::: code-group

```rust [crates/deriva-vision/tests/conv.rs]
//! The convolution layer against a direct loop, finite differences and its
//! own error checks.

mod support;

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use deriva_vision::{Conv2d, Window};
use support::{check_gradients, mixed, weighted_sum};

/// Cross-correlation written out with loops, independently of the layer.
/// `x` is `[batch, c, h, w]`, `weight` is `[c·k·k, f]` and the result is
/// `[batch, f, oh, ow]`, all flattened.
fn direct(
    x: &[f64],
    batch: usize,
    c: usize,
    window: &Window,
    weight: &[f64],
    bias: &[f64],
) -> Vec<f64> {
    let (h, w, k) = (window.height(), window.width(), window.size());
    let (oh, ow, f) = (window.output_height(), window.output_width(), bias.len());
    let mut out = Vec::new();
    for b in 0..batch {
        for filter in 0..f {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = bias[filter];
                    for channel in 0..c {
                        for dy in 0..k {
                            for dx in 0..k {
                                let y =
                                    (oy * window.step() + dy) as isize - window.padding() as isize;
                                let xx =
                                    (ox * window.step() + dx) as isize - window.padding() as isize;
                                if y < 0 || xx < 0 || y >= h as isize || xx >= w as isize {
                                    continue;
                                }
                                let pixel =
                                    x[((b * c + channel) * h + y as usize) * w + xx as usize];
                                let row = (channel * k + dy) * k + dx;
                                sum += pixel * weight[row * f + filter];
                            }
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    out
}

/// (height, width, size, step, padding, channels, filters)
const CASES: [(usize, usize, usize, usize, usize, usize, usize); 4] = [
    (4, 4, 2, 1, 0, 1, 1),
    (5, 6, 3, 2, 1, 2, 3),
    (7, 5, 3, 1, 1, 3, 2),
    (6, 4, 2, 2, 0, 2, 4),
];

#[test]
fn outputs_match_a_direct_loop() {
    for (h, w, k, s, p, c, f) in CASES {
        let window = Window::new(h, w, k, s, p).unwrap();
        let weight = mixed(&[c * k * k, f]);
        let bias = Tensor::arange(f).mul_scalar(0.25);
        let layer = Conv2d::from_tensors(window, weight.clone(), bias.clone()).unwrap();
        let x = mixed(&[2, c * h * w]).add_scalar(0.1);
        let y = layer.forward(&Var::constant(x.clone())).unwrap();
        assert_eq!(y.shape(), [2, layer.output_width()]);
        let expected = direct(&x.to_vec(), 2, c, &window, &weight.to_vec(), &bias.to_vec());
        for (a, b) in y.value().to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "case {h}x{w} k{k}: {a} vs {b}");
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    let window = Window::new(4, 5, 3, 2, 1).unwrap();
    let layer = Conv2d::from_tensors(window, mixed(&[2 * 9, 3]), mixed(&[3])).unwrap();
    let x = Var::new(mixed(&[2, 2 * 4 * 5]));
    let variables = [x.clone(), layer.weight().clone(), layer.bias().clone()];
    check_gradients("conv2d", &variables, || weighted_sum(&layer.forward(&x)?));
}

#[test]
fn a_single_bright_pixel_shows_the_filter_flipped() {
    // Cross-correlation slides the filter without flipping it, so an impulse
    // comes out as the filter rotated by 180 degrees.
    let window = Window::new(3, 3, 3, 1, 1).unwrap();
    let filter = Tensor::from_vec((1..=9).map(f64::from).collect(), &[9, 1]).unwrap();
    let layer = Conv2d::from_tensors(window, filter, Tensor::zeros(&[1]).unwrap()).unwrap();
    let mut impulse = vec![0.0; 9];
    impulse[4] = 1.0;
    let x = Var::constant(Tensor::from_vec(impulse, &[1, 9]).unwrap());
    let y = layer.forward(&x).unwrap().value().to_vec();
    assert_eq!(y, [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
}

#[test]
fn every_position_shares_the_same_filter() {
    // A filter that picks the window's centre copies the image; its bias is
    // added at every position.
    let window = Window::new(3, 4, 3, 1, 1).unwrap();
    let mut centre = vec![0.0; 9];
    centre[4] = 1.0;
    let weight = Tensor::from_vec(centre, &[9, 1]).unwrap();
    let layer = Conv2d::from_tensors(window, weight, Tensor::vector(&[0.5])).unwrap();
    let x = mixed(&[1, 12]);
    let y = layer.forward(&Var::constant(x.clone())).unwrap();
    assert_eq!(y.value().to_vec(), x.add_scalar(0.5).to_vec());
    assert_eq!(layer.parameter_count(), 10);
}

#[test]
fn a_new_layer_is_reproducible_and_describes_itself() {
    let make = |seed| {
        let window = Window::new(8, 8, 3, 1, 1).unwrap();
        Conv2d::new(window, 2, 4, Init::He, &mut Random::new(seed)).unwrap()
    };
    let (a, b, c) = (make(3), make(3), make(4));
    assert_eq!(a.weight().value(), b.weight().value());
    assert_ne!(a.weight().value(), c.weight().value());
    assert_eq!(a.weight().shape(), [18, 4]);
    assert_eq!(a.bias().value().to_vec(), [0.0; 4]);
    assert_eq!((a.input_width(), a.output_width()), (128, 256));
    assert_eq!(a.parameter_count(), 18 * 4 + 4);
    assert_eq!(
        a.describe(),
        "Conv2d 2x8x8 -> 4x8x8 (3x3, step 1, padding 1)"
    );
}

#[test]
fn wrong_shapes_are_reported() {
    let window = Window::new(4, 4, 3, 1, 0).unwrap();
    let rank = Conv2d::from_tensors(window, Tensor::arange(9), Tensor::vector(&[0.0]));
    let expected = NnError::Tensor(TensorError::RankMismatch {
        expected: 2,
        actual: 1,
    });
    assert_eq!(rank.err(), Some(expected));
    let rows = Conv2d::from_tensors(window, mixed(&[10, 2]), mixed(&[2]));
    let expected = NnError::Shape {
        op: "conv2d weight",
        expected: vec![9, 2],
        actual: vec![10, 2],
    };
    assert_eq!(rows.err(), Some(expected));
    for shape in [&[1][..], &[1, 2]] {
        let bias = Conv2d::from_tensors(window, mixed(&[9, 2]), mixed(shape));
        assert!(matches!(
            bias,
            Err(NnError::Shape {
                op: "conv2d bias",
                ..
            })
        ));
    }
    let none = Conv2d::from_tensors(window, Tensor::zeros(&[9, 0]).unwrap(), mixed(&[0]));
    assert_eq!(none.err(), Some(NnError::Zero { what: "filters" }));
    let no_channels = Conv2d::new(window, 0, 2, Init::He, &mut Random::new(1));
    assert_eq!(no_channels.err(), Some(NnError::Zero { what: "channels" }));

    let layer = Conv2d::from_tensors(window, mixed(&[18, 2]), mixed(&[2])).unwrap();
    // 16 numbers would be one channel; this layer expects two (32 numbers).
    let width = layer.forward(&Var::constant(mixed(&[2, 16])));
    let expected = NnError::Shape {
        op: "conv2d input",
        expected: vec![2, 32],
        actual: vec![2, 16],
    };
    assert_eq!(width.err(), Some(expected));
    assert!(layer.forward(&Var::constant(mixed(&[64]))).is_err());
}

#[test]
fn a_nan_pixel_spoils_its_own_image_but_not_the_others() {
    // 0 × NaN is NaN, so the dense selection spreads one NaN pixel to every
    // patch of its image, even patches that do not contain it.
    let window = Window::new(4, 4, 2, 2, 0).unwrap();
    let layer = Conv2d::from_tensors(window, mixed(&[4, 2]), mixed(&[2])).unwrap();
    let mut values = mixed(&[2, 16]).to_vec();
    values[0] = f64::NAN;
    let x = Var::new(Tensor::from_vec(values, &[2, 16]).unwrap());
    let y = layer.forward(&x).unwrap();
    let values = y.value().to_vec();
    let (first, second) = values.split_at(8);
    assert!(first.iter().all(|v| v.is_nan()), "{first:?}");
    assert!(second.iter().all(|v| v.is_finite()), "{second:?}");
    y.sum().backward().unwrap();
    assert!(layer.weight().grad().unwrap().iter().all(f64::is_nan));
    assert!(layer.bias().grad().unwrap().iter().all(f64::is_finite));
}
```

:::

```bash
cargo test -p deriva-vision
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 5 passed; 0 failed; 0 ignored` |
| `tests/conv.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/patches.rs` | `test result: ok. 5 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments {#conv-experiments}

1. **Flip the filter.** Change the example's filter to `[1.0, 0.0, -1.0]` and predict the feature map and both gradients before running.
2. **Pad the image.** Use `Window::new(5, 5, 3, 1, 1)` and print the output as `[5, 5]`. Predict the output size and the values in the border rows and columns, where the window sees the padding's zeros. (Measured: the first and last rows read `[0, 2, 2, 0, -2]`, the others `[0, 3, 3, 0, -3]`. The top and bottom windows have only two image rows; the last column's windows see bright pixels then padding, a bright-to-dark edge the image does not contain.)
3. **Two filters.** Give the layer a `[9, 2]` weight whose second column detects horizontal edges (`[-1, -1, -1, 0, 0, 0, 1, 1, 1]`), with bias `[0.0, 0.0]`, and print `output.value()` and the weight gradient without their reshapes (they now have 18 numbers each). Predict the second feature map for this image, which has no horizontal edge, and the shape of the weight gradient.

Record each prediction before running. In Experiment 3, interleaving means that row $r$ of the weight holds entry $r$ of filter 0, then entry $r$ of filter 1; writing the two filters one after the other gives the wrong matrix.

## Common mistakes and debugging {#conv-mistakes}

**A forgotten transpose.** Remove the first `.transpose(1, 2)?` in `forward`. The code still compiles and runs, because the reshape after it has the right element count, but with more than one channel each "patch" row now mixes positions of one channel. Running the tests, only `outputs_match_a_direct_loop` failed. The gradient check passed: autograd differentiates the function you wrote, so it agrees with finite differences of the wrong function too. With one channel the transpose swaps an axis of length 1 and changes nothing, so every one-channel test passed as well. Only a comparison of values with an independent implementation, on more than one channel, catches this mistake.

**The wrong input width.** Give the example an image of 24 numbers (`[0.0, 0.0, 1.0, 1.0, 1.0].repeat(5)` with its last number removed, and shape `[1, 24]`). The layer stops before any reshape:

> `Error: Shape { op: "conv2d input", expected: [1, 25], actual: [1, 24] }`

**The weight in the wrong orientation.** A filter matrix of shape `[1, 9]` (one row) instead of `[9, 1]` is rejected by `from_tensors`:

> `Error: Shape { op: "conv2d weight", expected: [9, 9], actual: [1, 9] }`

The layer reads `[1, 9]` as 9 filters of one weight each, and 1 row is not a multiple of the window's 9 entries.

## Completion criteria {#conv-completion}

- [ ] `cargo test -p deriva-vision`, `cargo fmt` and `cargo clippy` pass, with the summaries above.
- [ ] My example prints the output above, and I computed it by hand first.
- [ ] I can point to the line of `forward` for every row of the shape trace.
- [ ] I can explain why the width check comes before any reshape.

## Next {#conv-next}

Continue to [Pooling](/course/part-9/implementation/03-pooling).

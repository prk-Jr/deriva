---
track: implementation
lesson: Part IX · Implementation lesson 3
status: available
prerequisites:
  - text: "Pooling and CNN Architecture"
    link: /course/part-9/theory/06-pooling-and-cnn-architecture
  - text: "Channels, Filters and Parameter Sharing"
    link: /course/part-9/theory/03-channels-filters-and-sharing
companions:
  - text: "Pooling and CNN Architecture"
    link: /course/part-9/theory/06-pooling-and-cnn-architecture
---

# Pooling

<LessonMeta />

Add `AvgPool2d`, an average-pooling layer built, like the convolution, from a constant matrix; test that convolution moves with its input and that global averaging forgets position; and measure what the dense selection matrix costs. Every titled file below is its complete replacement, not a fragment.

## Learning objective {#pool-objective}

Implement average and global average pooling as products with a constant matrix, verify translation equivariance and invariance where they hold and fail where they should, and measure the selection matrix's cost against a direct loop.

## Before you start {#pool-before}

| Prerequisite | Use here |
| --- | --- |
| [Pooling](/course/part-9/theory/06-pooling-and-cnn-architecture#pooling) and [global average pooling](/course/part-9/theory/06-pooling-and-cnn-architecture#global-pooling) | What the layer computes and its gradient. |
| [Average pooling is a matrix too](/course/part-9/theory/04-convolution-as-matrix-multiplication#pool-matrix) | The $[HW, P]$ averaging matrix. |
| [Translation equivariance](/course/part-9/theory/03-channels-filters-and-sharing#equivariance) and [invariance](/course/part-9/theory/03-channels-filters-and-sharing#invariance) | What `tests/translation.rs` asserts, and where. |
| [What the dense matrix costs](/course/part-9/theory/04-convolution-as-matrix-multiplication#cost) and [Rust used for measuring](/course/part-9/theory/04-convolution-as-matrix-multiplication#rust-measure) | How to read Step 6. |

Finish [Convolution Layer](/course/part-9/implementation/02-convolution-layer) first.

## What you will build {#pool-build}

```text
crates/deriva-vision/
  src/pool.rs              new
  src/lib.rs               replaced
  tests/pool.rs            new
  tests/translation.rs     new
  examples/vision_pool.rs  new
  examples/vision_cost.rs  new
```

**Overview only:**

```rust
impl AvgPool2d {
    pub fn new(window: Window, channels: usize) -> Result<AvgPool2d, NnError>;
    pub fn global(side: usize, columns: usize, channels: usize) -> Result<AvgPool2d, NnError>;
    pub fn input_width(&self) -> usize;
    pub fn output_width(&self) -> usize;
}
pub fn averaging_matrix(window: &Window) -> Result<Tensor, NnError>;
impl Layer for AvgPool2d { /* forward, parameters (none), describe */ }
```

## Step 1 — src/pool.rs {#pool-step-layer}

The averaging matrix has a column per window position and $1/k^2$ in the rows of the pixels inside it. `forward` reshapes to one channel per row, multiplies, and reshapes back; pooling never mixes channels, so no transpose is needed. `global` is a window as large as the image.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `averaging_matrix` with `Window::source` | The same window logic as the selection matrix; padding entries are skipped, so padding counts as zeros in the mean. | [Average pooling is a matrix too](/course/part-9/theory/04-convolution-as-matrix-multiplication#pool-matrix) |
| `flat_map` over `(dy, dx)` | Visit the $k^2$ window entries as one flat sequence. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `check_rows` from `conv.rs` | The same width check before reshaping, with the operation named `avg_pool2d input`. | [Convolution Layer, Step 1](/course/part-9/implementation/02-convolution-layer#conv-step-layer) |
| `parameters` returning `Vec::new()` | A pooling layer has nothing to train; `Sequential::parameters` simply gets nothing from it. | [Rust: one interface, one more layer](/course/part-9/theory/03-channels-filters-and-sharing#rust-conv-layer) |

**Alternatives not chosen.**

- *A loop over windows on `Tensor` values.* Correct for the forward pass, but it would leave the graph: no gradient would reach earlier layers.
- *`sum_axis` over a reshaped tensor.* For non-overlapping windows whose size divides the image, pooling could be reshapes, transposes and two sums. It would not handle padding or overlapping windows, and the matrix version reuses `Window` unchanged.
- *Max pooling.* There is no max operation on `Var`; [the theory](/course/part-9/theory/06-pooling-and-cnn-architecture#max-pooling) explains two ways to build it, and the checkpoint asks you to build one.
- *Rectangular global windows.* `Window` is square, so `global` rejects a non-square image instead of silently pooling part of it.

::: code-group

```rust [crates/deriva-vision/src/pool.rs]
//! Average pooling: the mean of each window, channel by channel.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

use crate::Window;
use crate::conv::check_rows;

/// Replaces every window of every channel by the mean of its pixels. Images
/// are stored one per row, channel by channel, as for
/// [`Conv2d`](crate::Conv2d).
///
/// The means are a matrix product with a constant `[pixels, positions]`
/// matrix that holds `1 / area` where a pixel lies in a window, so the
/// gradient needs no new operation. Padding counts as zeros in the mean.
pub struct AvgPool2d {
    window: Window,
    channels: usize,
    averaging: Var,
}

impl AvgPool2d {
    /// Pools `channels` channels with the given window.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels, and
    /// [`deriva_tensor::TensorError::SizeOverflow`] if the matrix cannot be
    /// stored.
    pub fn new(window: Window, channels: usize) -> Result<Self, NnError> {
        if channels == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        Ok(Self {
            window,
            channels,
            averaging: Var::constant(averaging_matrix(&window)?),
        })
    }

    /// Pools over the whole of each channel: one number per channel.
    ///
    /// # Errors
    ///
    /// As [`AvgPool2d::new`]; [`NnError::InvalidSetting`] unless the image
    /// is square, because windows are square.
    pub fn global(side: usize, columns: usize, channels: usize) -> Result<Self, NnError> {
        if side != columns {
            let name = "columns of a globally pooled image (must equal its rows)";
            return Err(NnError::InvalidSetting {
                name,
                value: columns as f64,
            });
        }
        Self::new(Window::new(side, side, side, 1, 0)?, channels)
    }

    /// Where the windows go.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Numbers in one input row: `channels · height · width`.
    pub fn input_width(&self) -> usize {
        self.channels * self.window.pixels()
    }

    /// Numbers in one output row: `channels · output_height · output_width`.
    pub fn output_width(&self) -> usize {
        self.channels * self.window.positions()
    }
}

/// The `[pixels, positions]` matrix whose column `p` holds `1 / area` at
/// every pixel inside window position `p`.
///
/// # Errors
///
/// [`deriva_tensor::TensorError::SizeOverflow`] if it cannot be stored.
pub fn averaging_matrix(window: &Window) -> Result<Tensor, NnError> {
    let (positions, size) = (window.positions(), window.size());
    let count = deriva_tensor::shape::element_count(&[window.pixels(), positions])?;
    let share = 1.0 / window.area() as f64;
    let mut data = vec![0.0; count];
    for p in 0..positions {
        let (oy, ox) = (p / window.output_width(), p % window.output_width());
        for (dy, dx) in (0..size).flat_map(|dy| (0..size).map(move |dx| (dy, dx))) {
            if let Some((y, x)) = window.source(oy, ox, dy, dx) {
                data[(y * window.width() + x) * positions + p] = share;
            }
        }
    }
    Ok(Tensor::from_vec(data, &[window.pixels(), positions])?)
}

impl Layer for AvgPool2d {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let batch = check_rows(input, self.input_width(), "avg_pool2d input")?;
        let c = self.channels;
        Ok(input
            .reshape(&[batch * c, self.window.pixels()])?
            .matmul(&self.averaging)?
            .reshape(&[batch, c * self.window.positions()])?)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        let w = &self.window;
        format!(
            "AvgPool2d {}x{}x{} -> {}x{}x{} ({}x{}, step {})",
            self.channels,
            w.height(),
            w.width(),
            self.channels,
            w.output_height(),
            w.output_width(),
            w.size(),
            w.size(),
            w.step()
        )
    }
}
```

:::

## Step 2 — src/lib.rs {#pool-step-lib}

Declare the module and re-export the layer and its matrix. The documentation test now chains a convolution and a pooling layer.

::: code-group

```rust [crates/deriva-vision/src/lib.rs]
//! Convolutional networks on the tensor engine, without new autograd
//! operations: patches are taken with a constant 0/1 matrix, so every
//! gradient comes from `matmul`, `reshape` and `transpose`.
//!
//! ```
//! use deriva_nn::{Init, Layer, Random};
//! use deriva_tensor::{Tensor, Var};
//! use deriva_vision::{AvgPool2d, Conv2d, Window};
//! // Two 8×8 one-channel images; 4 filters of 3×3 keep the size (padding 1).
//! let conv = Conv2d::new(Window::new(8, 8, 3, 1, 1)?, 1, 4, Init::He, &mut Random::new(1))?;
//! let pool = AvgPool2d::new(Window::new(8, 8, 2, 2, 0)?, 4)?;
//! let images = Var::constant(Tensor::zeros(&[2, 64])?);
//! assert_eq!(pool.forward(&conv.forward(&images)?)?.shape(), [2, 4 * 4 * 4]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod conv;
pub mod patches;
pub mod pool;
pub mod window;

pub use conv::Conv2d;
pub use patches::{extract_patches, selection_matrix};
pub use pool::{AvgPool2d, averaging_matrix};
pub use window::Window;
```

:::

## Step 3 — Run and inspect {#pool-step-run}

Channel 0 holds $1, \dots, 16$; channel 1 is 0 except for a bright third column. Before running, compute both pooled channels, the gradient each pixel of channel 0 receives, and the two global means.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `[first, second].concat()` | Join two channels into one channels-first row. | [Storing a batch of images in rows](/course/part-9/theory/01-images-as-tensors#layout) |
| `Tensor::narrow(1, start, len)` | View one channel's part of the output row, without copying. | [Views](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) |

::: code-group

```rust [crates/deriva-vision/examples/vision_pool.rs]
//! Average pooling of two channels, and where its gradient goes.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Window};
fn main() -> Result<(), NnError> {
    let pool = AvgPool2d::new(Window::new(4, 4, 2, 2, 0)?, 2)?;
    let first: Vec<f64> = (1..=16).map(f64::from).collect();
    let second = [0.0, 0.0, 4.0, 0.0].repeat(4);
    let x = Var::new(Tensor::from_vec([first, second].concat(), &[1, 32])?);
    let y = pool.forward(&x)?;
    println!("{}", pool.describe());
    println!(
        "channel 0:\n{}",
        y.value().narrow(1, 0, 4)?.reshape(&[2, 2])?
    );
    println!(
        "channel 1:\n{}",
        y.value().narrow(1, 4, 4)?.reshape(&[2, 2])?
    );
    y.sum().backward()?;
    let grad = x.grad().unwrap().narrow(1, 0, 16)?.reshape(&[4, 4])?;
    println!("gradient of channel 0:\n{grad}");
    let global = AvgPool2d::global(4, 4, 2)?;
    println!("global means: {:?}", global.forward(&x)?.value().to_vec());
    Ok(())
}
```

:::

```bash
cargo run --quiet --example vision_pool
```

::: code-group

```text [Output of: cargo run --quiet --example vision_pool]
AvgPool2d 2x4x4 -> 2x2x2 (2x2, step 2)
channel 0:
[[3.5, 5.5],
 [11.5, 13.5]]
channel 1:
[[0, 2],
 [0, 2]]
gradient of channel 0:
[[0.25, 0.25, 0.25, 0.25],
 [0.25, 0.25, 0.25, 0.25],
 [0.25, 0.25, 0.25, 0.25],
 [0.25, 0.25, 0.25, 0.25]]
global means: [8.5, 1.0]
```

:::

## Step 4 — Test pooling {#pool-step-tests}

`tests/pool.rs` checks values and gradients by hand for non-overlapping, overlapping and padded windows, separate channels, global pooling, finite differences, errors and NaN.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| A padded, overlapping case computed by hand | `+`-style accumulation and the treatment of padding are where a pooling matrix goes wrong. | [Pooling](/course/part-9/theory/06-pooling-and-cnn-architecture#pooling) |
| `std::slice::from_ref(&x)` | A one-element slice borrowed from `x`, without cloning the handle. | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

::: code-group

```rust [crates/deriva-vision/tests/pool.rs]
//! Average pooling by hand, by finite differences, and its errors.

mod support;

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Window, averaging_matrix};
use support::{check_gradients, mixed, weighted_sum};

fn row(values: &[f64]) -> Var {
    Var::new(Tensor::from_vec(values.to_vec(), &[1, values.len()]).unwrap())
}

#[test]
fn each_window_becomes_its_mean() {
    let pool = AvgPool2d::new(Window::new(4, 4, 2, 2, 0).unwrap(), 1).unwrap();
    let x = row(&(1..=16).map(f64::from).collect::<Vec<_>>());
    let y = pool.forward(&x).unwrap();
    assert_eq!(y.value().to_vec(), [3.5, 5.5, 11.5, 13.5]);
    y.sum().backward().unwrap();
    // Every pixel lies in exactly one window of 4 pixels.
    assert_eq!(x.grad().unwrap().to_vec(), [0.25; 16]);
}

#[test]
fn channels_are_pooled_separately() {
    let pool = AvgPool2d::new(Window::new(2, 2, 2, 2, 0).unwrap(), 2).unwrap();
    let x = row(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    assert_eq!(pool.forward(&x).unwrap().value().to_vec(), [2.5, 25.0]);
    assert_eq!((pool.input_width(), pool.output_width()), (8, 2));
    assert!(pool.parameters().is_empty());
    assert_eq!(pool.describe(), "AvgPool2d 2x2x2 -> 2x1x1 (2x2, step 2)");
}

#[test]
fn padding_counts_as_zero_and_overlaps_add_up() {
    let window = Window::new(2, 2, 2, 1, 1).unwrap();
    let a = averaging_matrix(&window).unwrap();
    assert_eq!(a.shape(), [4, 9]);
    let pool = AvgPool2d::new(window, 1).unwrap();
    let y = pool.forward(&row(&[4.0, 8.0, 12.0, 16.0])).unwrap();
    assert_eq!(
        y.value().to_vec(),
        [1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0]
    );
    // Every pixel is in 4 overlapping windows: its gradient is 4 × 1/4.
    let x = row(&[4.0, 8.0, 12.0, 16.0]);
    pool.forward(&x).unwrap().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [1.0; 4]);
}

#[test]
fn global_pooling_leaves_one_mean_per_channel() {
    let pool = AvgPool2d::global(3, 3, 2).unwrap();
    let x = row(&(0..18).map(f64::from).collect::<Vec<_>>());
    assert_eq!(pool.forward(&x).unwrap().value().to_vec(), [4.0, 13.0]);
    assert!(AvgPool2d::global(3, 4, 2).is_err());
}

#[test]
fn gradients_match_finite_differences() {
    let pool = AvgPool2d::new(Window::new(5, 4, 3, 2, 1).unwrap(), 2).unwrap();
    let x = Var::new(mixed(&[3, 2 * 5 * 4]));
    check_gradients("avg_pool2d", std::slice::from_ref(&x), || {
        weighted_sum(&pool.forward(&x)?)
    });
}

#[test]
fn wrong_shapes_are_reported() {
    let window = Window::new(4, 4, 2, 2, 0).unwrap();
    assert_eq!(
        AvgPool2d::new(window, 0).err(),
        Some(NnError::Zero { what: "channels" })
    );
    let pool = AvgPool2d::new(window, 3).unwrap();
    let error = pool.forward(&Var::constant(mixed(&[2, 16]))).err();
    let expected = NnError::Shape {
        op: "avg_pool2d input",
        expected: vec![2, 48],
        actual: vec![2, 16],
    };
    assert_eq!(error, Some(expected));
}

#[test]
fn nan_stays_in_its_own_image() {
    let pool = AvgPool2d::new(Window::new(2, 2, 1, 1, 0).unwrap(), 1).unwrap();
    let x = Var::new(
        Tensor::from_vec(vec![f64::NAN, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0], &[2, 4]).unwrap(),
    );
    let y = pool.forward(&x).unwrap().value().to_vec();
    assert!(y[..4].iter().all(|v| v.is_nan()));
    assert_eq!(y[4..], [1.0, 2.0, 3.0, 4.0]);
}
```

:::

## Step 5 — Test translation {#pool-step-translation}

`tests/translation.rs` puts a small blob in an otherwise empty image and moves it. A convolution with step 1 must move its output by the same amount, exactly, at the positions where both maps exist. With step 2, a one-pixel shift must not simply move the output. Convolution, relu and global averaging must give the same result for two interior positions, and a different one when the blob reaches the border.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `assert_eq!` on shifted outputs | Exact equality is justified: the same products are added in the same order, and the extra terms are exact zeros. | [Translation equivariance](/course/part-9/theory/03-channels-filters-and-sharing#equivariance) |
| A tolerance of `1e-12` for global averages | The same values are added in a different order, so the last bits may differ. | [Translation invariance](/course/part-9/theory/03-channels-filters-and-sharing#invariance) |
| `copy_within` | Build the "moved by one" version of a row inside the same vector. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

::: code-group

```rust [crates/deriva-vision/tests/translation.rs]
//! Moving the input moves a convolution's output (equivariance); averaging
//! over all positions then forgets where things were (invariance). Both hold
//! exactly only while nothing reaches the border.

use deriva_nn::{Activation, Init, Layer, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Conv2d, Window};

/// An 8×8 image that is 0 except for a 3×3 blob with its corner at `(top, left)`.
fn blob(top: usize, left: usize) -> Var {
    let mut pixels = vec![0.0; 64];
    for (i, value) in [0.3, -1.2, 0.7, 2.0, 0.1, -0.4, 1.1, 0.9, -0.8]
        .iter()
        .enumerate()
    {
        pixels[(top + i / 3) * 8 + left + i % 3] = *value;
    }
    Var::constant(Tensor::from_vec(pixels, &[1, 64]).unwrap())
}

fn conv(filters: usize, seed: u64) -> Conv2d {
    let window = Window::new(8, 8, 3, 1, 1).unwrap();
    Conv2d::new(window, 1, filters, Init::He, &mut Random::new(seed)).unwrap()
}

#[test]
fn shifting_the_image_shifts_every_feature_map() {
    let layer = conv(2, 5);
    let before = layer.forward(&blob(2, 1)).unwrap().value();
    let after = layer.forward(&blob(3, 3)).unwrap().value(); // 1 down, 2 right
    for f in 0..2 {
        for y in 1..8 {
            for x in 2..8 {
                let moved = after.get(&[0, f * 64 + y * 8 + x]).unwrap();
                let original = before.get(&[0, f * 64 + (y - 1) * 8 + x - 2]).unwrap();
                assert_eq!(moved, original, "filter {f} at ({y}, {x})");
            }
        }
    }
}

#[test]
fn a_one_pixel_shift_is_not_seen_through_a_step_of_two() {
    // With a step of 2 the windows sample every other position, so a shift
    // by one pixel does not simply move the output.
    let window = Window::new(8, 8, 3, 2, 1).unwrap();
    let layer = Conv2d::new(window, 1, 1, Init::He, &mut Random::new(5)).unwrap();
    let before = layer.forward(&blob(2, 2)).unwrap().value().to_vec();
    let after = layer.forward(&blob(2, 3)).unwrap().value().to_vec();
    let mut moved = before.clone();
    for y in 0..4 {
        moved.copy_within(y * 4..y * 4 + 3, y * 4 + 1);
    }
    assert_ne!(after, moved);
    assert_ne!(after, before);
}

#[test]
fn global_averaging_forgets_the_position() {
    let model = Sequential::new(vec![
        Box::new(conv(4, 9)),
        Box::new(Activation::Relu),
        Box::new(AvgPool2d::global(8, 8, 4).unwrap()),
    ]);
    let here = model.forward(&blob(1, 1)).unwrap().value().to_vec();
    let there = model.forward(&blob(4, 4)).unwrap().value().to_vec();
    for (a, b) in here.iter().zip(&there) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    // At the border the padding cuts the blob's windows short.
    let edge = model.forward(&blob(0, 5)).unwrap().value().to_vec();
    assert!(here.iter().zip(&edge).any(|(a, b)| (a - b).abs() > 1e-3));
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
| `tests/pool.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `tests/translation.rs` | `test result: ok. 3 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Step 6 — Measure the selection matrix {#step-cost}

`vision_cost` takes the patches of 64 channels with a $3 \times 3$ window, step 1 and padding 1, for square images of side 8 to 32, once with the selection matrix and once with `extract_patches`, and reports the median of five timings of each. It finally computes, without building it, the size of the matrix for a $224 \times 224$ image. Before running, use [the operation count](/course/part-9/theory/04-convolution-as-matrix-multiplication#cost) to predict how the ratio should grow with the side.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Instant::now`, `elapsed`, `as_secs_f64` | A monotonic clock for each timing. | [Rust used for measuring](/course/part-9/theory/04-convolution-as-matrix-multiplication#rust-measure) |
| `sort_by(f64::total_cmp)` and the middle element | The median of five, so one disturbed run does not decide the result. | [Rust data and comparison primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `std::hint::black_box` | Stops an optimising build from deleting work whose result is unused. | [Rust used for measuring](/course/part-9/theory/04-convolution-as-matrix-multiplication#rust-measure) |

**Alternatives not chosen.** Criterion, which Part V uses, would add warm-up, outlier analysis and confidence intervals. The claim here is only an order of magnitude, measured on one machine, so five repetitions and a median are enough, and the example needs no new dependency.

::: code-group

```rust [crates/deriva-vision/examples/vision_cost.rs]
//! What the dense selection matrix costs: its size, and the time to take
//! patches with it compared with a direct loop. Timings vary between runs
//! and machines; run with --release.
use std::time::Instant;

use deriva_nn::NnError;
use deriva_tensor::Tensor;
use deriva_vision::{Window, extract_patches, selection_matrix};

/// Image channels whose patches are taken at once (rows of the product).
const ROWS: usize = 64;
const REPEATS: usize = 5;

/// The median of `REPEATS` timings of `work`, in microseconds.
fn median_micros(mut work: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[REPEATS / 2]
}

fn main() -> Result<(), NnError> {
    println!("3x3 window, step 1, padding 1, {ROWS} channels; median of {REPEATS} runs");
    println!("side  selection entries  MiB   matmul us   loop us   ratio");
    for side in [8, 16, 24, 32] {
        let window = Window::new(side, side, 3, 1, 1)?;
        let s = selection_matrix(&window)?;
        let values: Vec<f64> = (0..ROWS * window.pixels())
            .map(|i| (i % 7) as f64)
            .collect();
        let images = Tensor::from_vec(values.clone(), &[ROWS, window.pixels()])?;
        let matmul = median_micros(|| {
            std::hint::black_box(images.matmul(&s).unwrap());
        });
        let direct = median_micros(|| {
            for image in values.chunks(window.pixels()) {
                std::hint::black_box(extract_patches(image, &window).unwrap());
            }
        });
        let mib = s.len() as f64 * 8.0 / (1024.0 * 1024.0);
        println!(
            "{side:>4}  {:>17}  {mib:>5.1}  {matmul:>10.0}  {direct:>8.0}  {:>6.0}",
            s.len(),
            matmul / direct
        );
    }
    // Not built: the size alone shows why libraries never store this matrix.
    let (pixels, columns) = (224_u64 * 224, 224_u64 * 224 * 9);
    let gb = (pixels * columns * 8) as f64 / 1e9;
    println!("224x224 would need {pixels} x {columns} entries: {gb:.0} GB");
    Ok(())
}
```

:::

Run it in a release build; a debug build measures the compiler's unoptimised code instead:

```bash
cargo run --release --quiet --example vision_cost
```

Three runs, measured on Apple Silicon (M-series), Rust 1.99.1; your numbers will differ:

```text
3x3 window, step 1, padding 1, 64 channels; median of 5 runs
side  selection entries  MiB   matmul us   loop us   ratio
run 1
   8              36864    0.3         480       103       5
  16             589824    4.5        5965       313      19
  24            2985984   22.8       26671       657      41
  32            9437184   72.0      106437      1156      92
run 2
   8              36864    0.3         479       103       5
  16             589824    4.5        6040       311      19
  24            2985984   22.8       26702       665      40
  32            9437184   72.0      122283      1267      97
run 3
   8              36864    0.3         354        80       4
  16             589824    4.5        5548       314      18
  24            2985984   22.8       28564       665      43
  32            9437184   72.0      112621      1216      93
224x224 would need 50176 x 451584 entries: 181 GB
```

The [cost section of the theory](/course/part-9/theory/04-convolution-as-matrix-multiplication#cost) reads these numbers: the ratio grows with the image, as the operation count predicts, but stays well below the number of pixels.

## Experiments {#pool-experiments}

1. **Overlapping windows.** Pool the example's channel 0 with `Window::new(4, 4, 2, 1, 0)`. The output is now $3 \times 3$ per channel, so also change the example's two printing calls to `narrow(1, 0, 9)?.reshape(&[3, 3])` and `narrow(1, 9, 9)?.reshape(&[3, 3])`; otherwise it prints the first four of nine values with no error. Predict the $3 \times 3$ output and the gradient of each pixel (corner pixels are in one window, central ones in four).
2. **Break invariance.** In `global_averaging_forgets_the_position`, replace the global pooling by `AvgPool2d::new(Window::new(8, 8, 2, 2, 0).unwrap(), 4).unwrap()` followed by nothing else (the test returns `()`, so `?` is not available; `Window` is already imported). Predict whether the two interior positions still give the same numbers, then run the test.
3. **Debug versus release.** Run `vision_cost` without `--release` and compare with your release run. Which column changes most?

## Common mistakes and debugging {#pool-mistakes}

**Pooling more channels than the input has.** `AvgPool2d::new(window, 8)` after a convolution with 4 filters is rejected at the first batch:

> `Error: Shape { op: "avg_pool2d input", expected: [2, 512], actual: [2, 256] }`

The pooling layer must be told the number of channels it receives, the previous layer's number of filters.

**Global pooling of a non-square map.** `AvgPool2d::global(4, 8, 16)` returns `InvalidSetting`, because windows are square. Pool the rows and columns of a rectangular map with an explicit `Window`, or keep maps square as the capstone does.

**Timing a debug build.** Without `--release`, one run on the same machine measured every timing 18 to 48 times slower than the release runs above, not by the same factor for both methods, and the ratios became 10, 37, 52 and 153. A debug timing describes the compiler's settings as much as the method.

## Completion criteria {#pool-completion}

- [ ] `cargo test -p deriva-vision`, `cargo fmt` and `cargo clippy` pass, with the summaries above.
- [ ] My pooling example prints the output above.
- [ ] I can explain where `tests/translation.rs` asserts exact equality, where a tolerance, and why.
- [ ] I have run `vision_cost` and can explain what its ratio does and does not show.

## Next {#pool-next}

Continue to [Synthetic Shape Images](/course/part-9/implementation/04-synthetic-shape-images).

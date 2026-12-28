---
track: implementation
lesson: Part IX · Implementation lesson 1
status: available
prerequisites:
  - text: "Convolution and Cross-Correlation"
    link: /course/part-9/theory/02-convolution
  - text: "Convolution as Matrix Multiplication"
    link: /course/part-9/theory/04-convolution-as-matrix-multiplication
companions:
  - text: "Convolution as Matrix Multiplication"
    link: /course/part-9/theory/04-convolution-as-matrix-multiplication
---

# Patches as a Matrix

<LessonMeta />

Start the `deriva-vision` crate: a `Window` type that knows where a sliding window lands, and the constant 0/1 matrix that copies every window's pixels out of an image with one matrix product. Every titled file below is its complete replacement, not a fragment. Work in your learner workspace, not this course repository.

## Learning objective {#patches-objective}

Compute output sizes for any window, build the selection matrix, and check that multiplying by it takes exactly the patches a direct loop takes, and that its transpose sends gradients back to the pixels they came from.

## Before you start {#patches-before}

| Prerequisite | Use here |
| --- | --- |
| [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#output-size) | The output-size formula, padding and the convolution stride (`step`). |
| [Rust used for windows](/course/part-9/theory/02-convolution#rust-window) | `checked_sub`, `?` on `Option`, `then_some`, private fields. |
| [The selection matrix](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection) | Row and column numbering, padding as a zero column. |
| [Backpropagation Through Convolution](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection) | Why the transpose adds patch values back. Read it before Step 6's tests, or come back to them. |

The crate depends only on Parts I to IV: `deriva-tensor` for `Tensor` and `Var`, `deriva-nn` for `NnError`, `Layer`, `Init`, `Random` and `Dataset`, and `deriva-core` in tests. It uses no part of the Part V to VIII crates, and none of their files change. If you have finished Part VIII, keep your workspace as it is; `crates/*` already discovers the new crate.

Tools: the existing Rust toolchain; no new registry crate. The outputs below were recorded with Rust 1.99.1 on Apple Silicon.

## What you will build {#patches-build}

```text
crates/deriva-vision/
  Cargo.toml
  src/lib.rs
  src/window.rs
  src/patches.rs
  tests/support/mod.rs
  tests/patches.rs
  examples/vision_patches.rs
```

**Overview only:**

```rust
impl Window {
    pub fn new(height: usize, width: usize, size: usize, step: usize, padding: usize) -> Result<Window, NnError>;
    pub fn output_height(&self) -> usize;  // also output_width, positions, pixels, area
    pub fn source(&self, oy: usize, ox: usize, dy: usize, dx: usize) -> Option<(usize, usize)>;
}
pub fn selection_matrix(window: &Window) -> Result<Tensor, NnError>;
pub fn extract_patches(image: &[f64], window: &Window) -> Result<Vec<f64>, NnError>;
```

## Step 1 — Start the crate root {#patches-step-root}

The crate root grows with every lesson of this part. Start with a version that declares only the `window` module, so that the crate builds and tests after Step 3. Save it as `crates/deriva-vision/src/lib.rs`; the `(milestone 1)` in the tab title only marks it as an intermediate version. Step 5 replaces it.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `//!` with a documentation test | Show the crate's first use, and check it, from the import path a user writes. | [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `pub mod`, `pub use` | Declare the module and re-export `Window` at the crate root. | [Visibility and documentation](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `# Ok::<(), deriva_nn::NnError>(())` | A hidden last line lets the documentation test use `?`. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

::: code-group

```rust [crates/deriva-vision/src/lib.rs (milestone 1)]
//! Convolutional networks on the tensor engine.
//!
//! ```
//! use deriva_vision::Window;
//! // A 3×3 window over a 4×4 image with one pixel of padding: 4×4 positions.
//! let window = Window::new(4, 4, 3, 1, 1)?;
//! assert_eq!((window.output_height(), window.output_width()), (4, 4));
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod window;

pub use window::Window;
```

:::

## Step 2 — Cargo.toml {#patches-step-manifest}

A separate crate keeps image-specific code out of the general neural-network crate, the same split as `deriva-cpu` and `deriva-gpu`. It depends on two of your crates and on nothing from a registry.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `deriva-tensor` | `Tensor` for the selection matrix; `Var` for the layers of the next lessons. | [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation) |
| `deriva-nn` | `NnError`, so convolution errors combine with layer, loss and training errors; `Layer`, `Init`, `Random` and `Dataset` from Lesson 2 on. | [Layers and Networks](/course/part-4/theory/04-layers-and-networks#rust-layers) |
| `[dev-dependencies]` `deriva-core` | Finite differences for gradient checks, needed only by tests. | [Gradient checking](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |
| `version.workspace` and `[lints] workspace = true` | Same version, edition, compiler floor and lints as every other crate. | [How Cargo organises code](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |

**Alternatives not chosen.** Adding the layers to `deriva-nn` would avoid a crate, but every user of dense layers would compile convolution code, and Part IV's lessons would no longer describe the whole of that crate. A dependency on an image or array library (for example `ndarray`) would bring convolution routines, but the point of the part is to build them from the engine you have.

::: code-group

```toml [crates/deriva-vision/Cargo.toml]
[package]
name = "deriva-vision"
description = "Convolutional layers, pooling and synthetic images for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }

# Tests compare gradients with the finite differences from Part I.
[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

## Step 3 — src/window.rs {#patches-step-window}

`Window` checks a window's sizes once, computes the output size with the formula from [How many positions fit](/course/part-9/theory/02-convolution#output-size), and answers the one question both the selection matrix and the pooling matrix need: which input pixel lies under window entry $(d_y, d_x)$ at output position $(o_y, o_x)$?

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Private fields, getters, `#[derive(Clone, Copy, PartialEq, Eq)]` | A `Window` can only come from `new`, so its output size always matches its other sizes. Copying seven `usize` fields (56 bytes on a 64-bit machine) is about as cheap as borrowing them. | [Rust used for windows](/course/part-9/theory/02-convolution#rust-window) |
| `checked_sub`, `?` on `Option`, `then_some` | `source` returns `None` for the top-left padding (a subtraction that would go below 0) and for the bottom-right padding (an index past the end). | [Rust used for windows](/course/part-9/theory/02-convolution#rust-window) |
| `checked_mul`, `checked_add` and `element_count` | Sizes come from callers; refuse a padding or a matrix size that does not fit in `usize` instead of wrapping around. | [`usize` and overflow](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize) |
| `NnError::Zero`, `NnError::InvalidSetting` | Report a zero size, a zero step, and a window larger than the padded image with Part IV's error type. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

**Alternatives not chosen.** Separate heights and widths for the window would allow rectangular filters; every network in this part uses square ones, so one `size` keeps every formula shorter. Signed arithmetic (`isize`) would make `source` read like the formula, at the cost of casts back to `usize` for indexing. Allowing a window larger than the padded image and returning zero positions would push the error into every layer that later builds an empty matrix.

::: code-group

```rust [crates/deriva-vision/src/window.rs]
//! Where a square window lands as it slides over an image.

use deriva_nn::NnError;
use deriva_tensor::TensorError;

/// A square window of `size × size` pixels sliding over a `height × width`
/// image. The image is surrounded by `padding` rows and columns of zeros,
/// and the window moves `step` pixels at a time (the convolution stride).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    height: usize,
    width: usize,
    size: usize,
    step: usize,
    padding: usize,
    output_height: usize,
    output_width: usize,
}

impl Window {
    /// Checks the sizes and computes where the window can go.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] if a size or the step is 0,
    /// [`NnError::InvalidSetting`] if the window is larger than the padded
    /// image, and [`TensorError::SizeOverflow`] for impossibly large sizes.
    pub fn new(
        height: usize,
        width: usize,
        size: usize,
        step: usize,
        padding: usize,
    ) -> Result<Self, NnError> {
        for (what, count) in [
            ("image rows", height),
            ("image columns", width),
            ("window rows", size),
            ("pixels per step", step),
        ] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        let output_height = positions(height, size, step, padding)?;
        let output_width = positions(width, size, step, padding)?;
        // The selection matrix has height·width rows and one column per
        // window pixel per position: refuse sizes it could never store.
        deriva_tensor::shape::element_count(&[
            height,
            width,
            output_height,
            output_width,
            size,
            size,
        ])?;
        Ok(Self {
            height,
            width,
            size,
            step,
            padding,
            output_height,
            output_width,
        })
    }

    /// Rows of the input image.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns of the input image.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows (and columns) of the window.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Pixels the window moves between neighbouring positions.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Rows and columns of zeros added on every side.
    pub fn padding(&self) -> usize {
        self.padding
    }

    /// Rows of the output: `(height + 2·padding − size) / step + 1`.
    pub fn output_height(&self) -> usize {
        self.output_height
    }

    /// Columns of the output: `(width + 2·padding − size) / step + 1`.
    pub fn output_width(&self) -> usize {
        self.output_width
    }

    /// Pixels in one channel of the input.
    pub fn pixels(&self) -> usize {
        self.height * self.width
    }

    /// Positions of the window: pixels in one channel of the output.
    pub fn positions(&self) -> usize {
        self.output_height * self.output_width
    }

    /// Pixels inside the window.
    pub fn area(&self) -> usize {
        self.size * self.size
    }

    /// The input pixel under window pixel `(dy, dx)` when the window is at
    /// output position `(oy, ox)`, or `None` if it falls on the padding.
    pub fn source(&self, oy: usize, ox: usize, dy: usize, dx: usize) -> Option<(usize, usize)> {
        let y = (oy * self.step + dy).checked_sub(self.padding)?;
        let x = (ox * self.step + dx).checked_sub(self.padding)?;
        (y < self.height && x < self.width).then_some((y, x))
    }
}

/// How many window positions fit along one axis of `length` pixels.
fn positions(length: usize, size: usize, step: usize, padding: usize) -> Result<usize, NnError> {
    let padded = padding
        .checked_mul(2)
        .and_then(|both| both.checked_add(length))
        .ok_or(TensorError::SizeOverflow {
            shape: vec![length, padding],
        })?;
    if size > padded {
        let name = "window size larger than the padded image";
        return Err(NnError::InvalidSetting {
            name,
            value: size as f64,
        });
    }
    Ok((padded - size) / step + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_sizes_follow_the_formula() {
        let same = Window::new(8, 8, 3, 1, 1).unwrap();
        assert_eq!((same.output_height(), same.output_width()), (8, 8));
        let valid = Window::new(5, 7, 3, 1, 0).unwrap();
        assert_eq!((valid.output_height(), valid.output_width()), (3, 5));
        // (7 + 2 - 3) / 2 + 1 = 4, and (6 + 2 - 3) / 2 + 1 = 3 with a remainder.
        let strided = Window::new(7, 6, 3, 2, 1).unwrap();
        assert_eq!((strided.output_height(), strided.output_width()), (4, 3));
        assert_eq!(
            (strided.pixels(), strided.positions(), strided.area()),
            (42, 12, 9)
        );
    }

    #[test]
    fn sources_skip_the_padding() {
        let w = Window::new(4, 4, 3, 1, 1).unwrap();
        assert_eq!(w.source(0, 0, 0, 0), None);
        assert_eq!(w.source(0, 0, 1, 1), Some((0, 0)));
        assert_eq!(w.source(3, 3, 1, 1), Some((3, 3)));
        assert_eq!(w.source(3, 3, 2, 1), None);
        let strided = Window::new(5, 5, 2, 2, 0).unwrap();
        assert_eq!(strided.source(1, 2, 1, 0), Some((3, 4)));
    }

    #[test]
    fn impossible_windows_are_errors() {
        assert_eq!(
            Window::new(0, 4, 3, 1, 0),
            Err(NnError::Zero { what: "image rows" })
        );
        assert_eq!(
            Window::new(4, 4, 3, 0, 0),
            Err(NnError::Zero {
                what: "pixels per step"
            })
        );
        assert!(matches!(
            Window::new(4, 2, 3, 1, 0),
            Err(NnError::InvalidSetting { value, .. }) if value == 3.0
        ));
        assert!(Window::new(2, 2, 3, 1, 1).is_ok());
        assert!(matches!(
            Window::new(4, 4, 3, 1, usize::MAX),
            Err(NnError::Tensor(TensorError::SizeOverflow { .. }))
        ));
        // Each side fits, but the selection matrix never could.
        assert!(matches!(
            Window::new(1 << 20, 1 << 20, 1, 1, 0),
            Err(NnError::Tensor(TensorError::SizeOverflow { .. }))
        ));
    }
}
```

:::

### Milestone 1: build and test the new crate {#patches-milestone-1}

The crate now has a manifest, the intermediate root and one module. Run its tests: three unit tests in `window.rs` and the documentation test in `lib.rs`. The `test` lines may come in another order and the timings will differ:

```bash
cargo test -p deriva-vision
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-vision]

running 3 tests
test window::tests::impossible_windows_are_errors ... ok
test window::tests::output_sizes_follow_the_formula ... ok
test window::tests::sources_skip_the_padding ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test crates/deriva-vision/src/lib.rs - (line 3) ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

all doctests ran in 0.52s; merged doctests compilation took 0.23s
```

:::

## Step 4 — src/patches.rs {#patches-step-patches}

Two functions take the patches of one channel, one with a matrix and one with a loop. `selection_matrix` is what the layers use; `extract_patches` is the obvious implementation, kept as the reference that the matrix is tested against and that [Pooling](/course/part-9/implementation/03-pooling#step-cost) times.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `vec![0.0; count]` then `Tensor::from_vec` | Build the dense matrix as a plain vector of zeros and set the ones; the tensor takes ownership without another copy. | [The selection matrix](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection) |
| `impl Iterator<Item = (usize, usize, usize, usize, usize)>` | `columns_of` lists every column with its position and window entry once, so the matrix and the loop cannot number columns differently. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `move` closure | The iterator outlives `columns_of`'s local variables, so it must own copies of `size` and `ow`. | [Closures](/course/theory/08-rust-building-blocks#_2-closures-functions-you-write-inline) |
| `if let Some((y, x)) = window.source(..)` | Padding entries are skipped, which leaves a zero column in the matrix and a zero in the loop's output. | [Rust used for windows](/course/part-9/theory/02-convolution#rust-window) |

**Alternatives not chosen.**

- *Columns per position, ordered channel first.* The matrix deliberately ignores channels: the same matrix serves every channel row ([one selection matrix for every channel](/course/part-9/theory/04-convolution-as-matrix-multiplication#shared-selection)). A matrix over all channels would be $C^2$ times larger.
- *A sparse matrix.* Only one entry per column is nonzero, so a sparse format would store far less. Deriva's `Tensor` and `Var` are dense; a sparse product would need a new operation and a new backward rule, which this part avoids on purpose.
- *Patches as a new `Var` operation.* A gather operation with a scatter backward rule is how libraries do it ([how libraries avoid it](/course/part-9/theory/04-convolution-as-matrix-multiplication#real-kernels)). It would change the Part III engine; see the part's decision record.

::: code-group

```rust [crates/deriva-vision/src/patches.rs]
//! Patch extraction ("im2col") as multiplication by a constant 0/1 matrix.

use deriva_nn::NnError;
use deriva_tensor::Tensor;

use crate::Window;

/// The 0/1 matrix that copies every window position's pixels out of one
/// channel of an image.
///
/// It has one row per input pixel (`y·width + x`) and one column per window
/// pixel per position (`position·area + dy·size + dx`, where `position` is
/// `oy·output_width + ox`). A column holds a single 1 in the row of the pixel
/// under that window pixel, or no 1 at all if the pixel is padding. A row
/// vector of pixels times this matrix is therefore the row of all patches.
///
/// # Errors
///
/// [`deriva_tensor::TensorError::SizeOverflow`] if the matrix cannot be stored.
pub fn selection_matrix(window: &Window) -> Result<Tensor, NnError> {
    let columns = window.positions() * window.area();
    let count = deriva_tensor::shape::element_count(&[window.pixels(), columns])?;
    let mut data = vec![0.0; count];
    for (oy, ox, dy, dx, column) in columns_of(window) {
        if let Some((y, x)) = window.source(oy, ox, dy, dx) {
            data[(y * window.width() + x) * columns + column] = 1.0;
        }
    }
    Ok(Tensor::from_vec(data, &[window.pixels(), columns])?)
}

/// The same patches as [`selection_matrix`], copied directly with loops:
/// one channel of `height·width` pixels in, `positions·area` values out.
///
/// # Errors
///
/// [`NnError::Shape`] if `image` does not hold one channel of the window's
/// image.
pub fn extract_patches(image: &[f64], window: &Window) -> Result<Vec<f64>, NnError> {
    if image.len() != window.pixels() {
        return Err(NnError::Shape {
            op: "extract_patches image",
            expected: vec![window.height(), window.width()],
            actual: vec![image.len()],
        });
    }
    let mut patches = vec![0.0; window.positions() * window.area()];
    for (oy, ox, dy, dx, column) in columns_of(window) {
        if let Some((y, x)) = window.source(oy, ox, dy, dx) {
            patches[column] = image[y * window.width() + x];
        }
    }
    Ok(patches)
}

/// Every (output row, output column, window row, window column) in column
/// order, with its column number.
fn columns_of(window: &Window) -> impl Iterator<Item = (usize, usize, usize, usize, usize)> {
    let (size, ow) = (window.size(), window.output_width());
    (0..window.positions() * window.area()).map(move |column| {
        let (position, inside) = (column / (size * size), column % (size * size));
        (
            position / ow,
            position % ow,
            inside / size,
            inside % size,
            column,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_column_selects_at_most_one_pixel() {
        let window = Window::new(4, 5, 3, 2, 1).unwrap();
        let s = selection_matrix(&window).unwrap();
        assert_eq!(s.shape(), [20, window.positions() * 9]);
        let columns = s.shape()[1];
        let values = s.to_vec();
        for column in 0..columns {
            let ones: f64 = (0..20).map(|row| values[row * columns + column]).sum();
            assert!(ones == 0.0 || ones == 1.0, "column {column} sums to {ones}");
        }
        assert!(values.iter().all(|&v| v == 0.0 || v == 1.0));
    }

    #[test]
    fn a_patch_lists_its_pixels_row_by_row() {
        let window = Window::new(3, 3, 2, 1, 0).unwrap();
        let image: Vec<f64> = (1..=9).map(f64::from).collect();
        let patches = extract_patches(&image, &window).unwrap();
        assert_eq!(
            patches,
            [
                1.0, 2.0, 4.0, 5.0, 2.0, 3.0, 5.0, 6.0, 4.0, 5.0, 7.0, 8.0, 5.0, 6.0, 8.0, 9.0
            ]
        );
        assert!(extract_patches(&image[..8], &window).is_err());
        assert!(extract_patches(&[image.clone(), image].concat(), &window).is_err());
    }
}
```

:::

## Step 5 — src/lib.rs {#patches-step-lib}

Replace the intermediate crate root with this version, which declares both modules and re-exports the two functions. Its documentation test also checks the selection matrix's shape.

::: code-group

```rust [crates/deriva-vision/src/lib.rs]
//! Convolutional networks on the tensor engine.
//!
//! ```
//! use deriva_vision::{Window, selection_matrix};
//! // A 3×3 window over a 4×4 image with one pixel of padding: 4×4 positions.
//! let window = Window::new(4, 4, 3, 1, 1)?;
//! assert_eq!((window.output_height(), window.output_width()), (4, 4));
//! // One row per pixel, one column per window pixel per position.
//! assert_eq!(selection_matrix(&window)?.shape(), [16, 16 * 9]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod patches;
pub mod window;

pub use patches::{extract_patches, selection_matrix};
pub use window::Window;
```

:::

## Step 6 — The tests {#patches-step-tests}

`tests/support/mod.rs` is the gradient-check helper from Part IV's tests, unchanged, in this crate's own `tests/` folder: each crate's integration tests can only use files in that crate. `tests/patches.rs` checks four things on windows with unequal sides, steps that leave a remainder, and padding wider than one pixel:

- the product with $S$ equals the loop's patches, number for number;
- the product with $S^\top$ equals a loop that adds each patch value back to its pixel ([the transposed selection](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection));
- sending back ones counts the windows covering each pixel;
- `Var::matmul`'s backward pass computes the same scatter, and agrees with finite differences.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `mod support;` and `tests/support/mod.rs` | Share helpers between test files without making them a test program of their own. | [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |
| `check_gradients`, `weighted_sum`, `mixed` | Finite differences from Part I; weights that stop errors at different positions from cancelling; values of both signs. | [Gradient checking](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |
| `as isize` in the test's `scatter` | The reference is written independently of `Window::source`, with signed arithmetic, so a shared mistake is unlikely. | [`usize` and overflow](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize) |
| `Var::constant` for $S$, `Var::new` for the image | Only the image needs a gradient; a constant image would give $X S$ no history at all. | [Why no new operation is needed](/course/part-9/theory/05-backpropagation-through-convolution#no-new-op) |

::: code-group

```rust [crates/deriva-vision/tests/support/mod.rs]
//! Compares gradients with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

/// Runs `loss` and checks every element of every variable's gradient.
pub fn check_gradients(name: &str, variables: &[Var], loss: impl Fn() -> Result<Var, NnError>) {
    for v in variables {
        v.zero_grad();
    }
    loss().unwrap().backward().unwrap();
    for (which, variable) in variables.iter().enumerate() {
        let grad = variable.grad().expect("every variable affects the loss");
        assert_eq!(grad.shape(), variable.shape(), "{name}: variable {which}");
        let original = variable.value();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let loss_at = |x: f64| {
                let mut values = original.to_vec();
                values[position] = x;
                let changed = Tensor::from_vec(values, original.shape()).unwrap();
                variable.set_value(changed).unwrap();
                loss().unwrap().value().item().unwrap()
            };
            let at = original.to_vec()[position];
            let estimate = central_difference(loss_at, at, H).unwrap();
            variable.set_value(original.clone()).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: variable {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// Reduces any output to one number, weighting each element differently so
/// that errors in position cannot cancel.
pub fn weighted_sum(output: &Var) -> Result<Var, NnError> {
    let weights = Tensor::arange(output.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&output.shape())?;
    Ok(output.try_mul(&Var::constant(weights))?.sum())
}

/// Values of both signs, away from 0.
pub fn mixed(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| {
        let size = 0.4 + (i * 7 % 11) as f64 * 0.17;
        if i % 2 == 0 { size } else { -size }
    });
    Tensor::from_vec(values.collect(), shape).unwrap()
}
```

:::

::: code-group

```rust [crates/deriva-vision/tests/patches.rs]
//! The selection matrix takes the same patches as a loop, and its transpose
//! adds patch values back onto the pixels they came from.

mod support;

use deriva_tensor::{Tensor, Var};
use deriva_vision::{Window, extract_patches, selection_matrix};
use support::{check_gradients, mixed, weighted_sum};

/// Windows with unequal sides, steps that leave a remainder, and padding.
fn windows() -> Vec<Window> {
    [
        (4, 4, 3, 1, 0),
        (5, 6, 3, 2, 1),
        (7, 5, 2, 2, 0),
        (3, 4, 3, 1, 2),
        (6, 6, 1, 3, 0),
    ]
    .iter()
    .map(|&(h, w, k, s, p)| Window::new(h, w, k, s, p).unwrap())
    .collect()
}

/// Adds every patch value back onto its source pixel, with plain loops.
fn scatter(patches: &[f64], window: &Window) -> Vec<f64> {
    let mut image = vec![0.0; window.pixels()];
    let k = window.size();
    for oy in 0..window.output_height() {
        for ox in 0..window.output_width() {
            for dy in 0..k {
                for dx in 0..k {
                    let y = (oy * window.step() + dy) as isize - window.padding() as isize;
                    let x = (ox * window.step() + dx) as isize - window.padding() as isize;
                    let inside = (0..window.height() as isize).contains(&y)
                        && (0..window.width() as isize).contains(&x);
                    if inside {
                        let column = (oy * window.output_width() + ox) * k * k + dy * k + dx;
                        image[y as usize * window.width() + x as usize] += patches[column];
                    }
                }
            }
        }
    }
    image
}

#[test]
fn multiplying_by_the_selection_takes_the_patches() {
    for window in windows() {
        let image = mixed(&[1, window.pixels()]);
        let s = selection_matrix(&window).unwrap();
        let by_matrix = image.matmul(&s).unwrap().to_vec();
        let by_loop = extract_patches(&image.to_vec(), &window).unwrap();
        assert_eq!(by_matrix, by_loop, "{window:?}");
    }
}

#[test]
fn the_transpose_adds_patches_back_onto_their_pixels() {
    for window in windows() {
        let s = selection_matrix(&window).unwrap();
        let patches = mixed(&[1, s.shape()[1]]);
        let back = patches.matmul(&s.transpose(0, 1).unwrap()).unwrap();
        let expected = scatter(&patches.to_vec(), &window);
        for (a, b) in back.to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "{window:?}: {a} vs {b}");
        }
    }
}

#[test]
fn ones_sent_back_count_the_windows_covering_each_pixel() {
    let window = Window::new(4, 4, 3, 1, 0).unwrap();
    let s = selection_matrix(&window).unwrap();
    let ones = Tensor::ones(&[1, s.shape()[1]]).unwrap();
    let counts = ones.matmul(&s.transpose(0, 1).unwrap()).unwrap();
    let expected = [
        1.0, 2.0, 2.0, 1.0, 2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0, 2.0, 1.0, 2.0, 2.0, 1.0,
    ];
    assert_eq!(counts.to_vec(), expected);
}

#[test]
fn autograd_sends_gradients_back_through_the_transpose() {
    for window in windows() {
        let s = Var::constant(selection_matrix(&window).unwrap());
        let image = Var::new(mixed(&[1, window.pixels()]));
        let patches = image.matmul(&s).unwrap();
        let weights = mixed(&patches.shape());
        let loss = patches
            .try_mul(&Var::constant(weights.clone()))
            .unwrap()
            .sum();
        loss.backward().unwrap();
        let expected = scatter(&weights.to_vec(), &window);
        for (a, b) in image.grad().unwrap().to_vec().iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "{window:?}: {a} vs {b}");
        }
    }
}

#[test]
fn gradients_through_the_selection_match_finite_differences() {
    let window = Window::new(5, 6, 3, 2, 1).unwrap();
    let s = Var::constant(selection_matrix(&window).unwrap());
    let image = Var::new(mixed(&[2, window.pixels()]));
    let variables = [image.clone()];
    check_gradients("selection", &variables, || weighted_sum(&image.matmul(&s)?));
}
```

:::

```bash
cargo test -p deriva-vision
```

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 5 passed; 0 failed; 0 ignored` |
| `tests/patches.rs` | `test result: ok. 5 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Step 7 — Run and inspect {#patches-step-run}

Before running, compute the four output sizes of the table with $\lfloor (N + 2p - k)/s \rfloor + 1$, and write down the patch at the bottom-right position of the image $1, \dots, 16$ under a $3 \times 3$ window.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Tensor::from_vec(.., &[1, 16])` | One image as a one-row matrix, the shape a channel row has inside the layer. | [Storing a batch of images in rows](/course/part-9/theory/01-images-as-tensors#layout) |
| `iter().filter(..).count()` | Count the ones: one per window entry that lands on a pixel. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `reshape(&[positions, area])` and `{}` | Show the long row of patches as one row per position. | [Reshaping](/course/part-3/theory/02-tensor-shapes-and-dimensions#reshape) |

::: code-group

```rust [crates/deriva-vision/examples/vision_patches.rs]
//! Output sizes, and the patches of a 4×4 image taken two ways.
use deriva_nn::NnError;
use deriva_tensor::Tensor;
use deriva_vision::{Window, extract_patches, selection_matrix};
fn main() -> Result<(), NnError> {
    println!("height width size step padding -> output");
    for (h, w, k, s, p) in [
        (4, 4, 3, 1, 0),
        (4, 4, 3, 1, 1),
        (7, 6, 3, 2, 1),
        (8, 8, 2, 2, 0),
    ] {
        let window = Window::new(h, w, k, s, p)?;
        println!(
            "{h:>6} {w:>5} {k:>4} {s:>4} {p:>7} -> {}x{}",
            window.output_height(),
            window.output_width()
        );
    }
    let window = Window::new(4, 4, 3, 1, 0)?;
    let image = Tensor::from_vec((1..=16).map(f64::from).collect(), &[1, 16])?;
    let s = selection_matrix(&window)?;
    let ones = s.iter().filter(|&v| v == 1.0).count();
    println!(
        "selection: {:?}, {ones} ones in {} entries",
        s.shape(),
        s.len()
    );
    let by_matrix = image
        .matmul(&s)?
        .reshape(&[window.positions(), window.area()])?;
    println!("patches (one row per position):\n{by_matrix}");
    let by_loop = extract_patches(&image.to_vec(), &window)?;
    println!("same as the loop: {}", by_matrix.to_vec() == by_loop);
    Ok(())
}
```

:::

```bash
cargo run --quiet --example vision_patches
```

::: code-group

```text [Output of: cargo run --quiet --example vision_patches]
height width size step padding -> output
     4     4    3    1       0 -> 2x2
     4     4    3    1       1 -> 4x4
     7     6    3    2       1 -> 4x3
     8     8    2    2       0 -> 4x4
selection: [16, 36], 36 ones in 576 entries
patches (one row per position):
[[1, 2, 3, 5, 6, 7, 9, 10, 11],
 [2, 3, 4, 6, 7, 8, 10, 11, 12],
 [5, 6, 7, 9, 10, 11, 13, 14, 15],
 [6, 7, 8, 10, 11, 12, 14, 15, 16]]
same as the loop: true
```

:::

With no padding every column selects a pixel, so the matrix has exactly $4 \cdot 9 = 36$ ones among $16 \cdot 36 = 576$ entries.

## Experiments {#patches-experiments}

1. Change the example's window to `Window::new(4, 4, 3, 1, 1)`. Predict the selection matrix's shape and its number of ones (count, for each of the 16 positions, how many window entries fall on the image), then run.
2. Add a window with step 3, such as `(7, 7, 3, 3, 0)`, to the table. Predict the output, then check which pixels no window covers.
3. Print `selection_matrix(&Window::new(3, 3, 2, 1, 0)?)?` and find the 1 in each column by hand.

Record the question, prediction, change, command and result in your journal. For Experiment 1: 16 positions × 9 entries give 144 columns; the corner positions have 4 entries on the image, the other edge positions 6, the 4 central positions 9, so there are $4 \cdot 4 + 8 \cdot 6 + 4 \cdot 9 = 100$ ones.

## Common mistakes and debugging {#patches-mistakes}

**Using the window before Step 5.** With the milestone root still in place, building the example fails because `patches` is not declared:

> `` error[E0432]: unresolved imports `deriva_vision::extract_patches`, `deriva_vision::selection_matrix` ``

Replace `lib.rs` with the Step 5 version.

**A window that does not fit.** `Window::new(4, 4, 5, 1, 0)` in the example's table makes the program stop with:

> `Error: InvalidSetting { name: "window size larger than the padded image", value: 5.0 }`

A $5 \times 5$ window needs at least padding 1 on a $4 \times 4$ image.

**Swapped row and column in a hand-written reference.** If a check of your own computes the pixel index as `x * width + y`, square images hide the mistake. The tests use $5 \times 6$ and $7 \times 5$ images for this reason.

## Completion criteria {#patches-completion}

- [ ] `cargo test -p deriva-vision` passes, with the summaries above.
- [ ] My example prints the output above.
- [ ] I can explain every column of the selection matrix and why padding needs no special case.
- [ ] I can explain why the test's `scatter` is the transposed selection.

## Next {#patches-next}

Continue to [Convolution Layer](/course/part-9/implementation/02-convolution-layer).

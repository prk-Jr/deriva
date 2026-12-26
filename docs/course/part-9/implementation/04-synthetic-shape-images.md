---
track: implementation
lesson: Part IX · Implementation lesson 4
status: available
prerequisites:
  - text: "Images as Tensors"
    link: /course/part-9/theory/01-images-as-tensors
  - text: "Training and Evaluation"
    link: /course/part-4/theory/07-training-and-evaluation
companions:
  - text: "Images as Tensors"
    link: /course/part-9/theory/01-images-as-tensors
---

# Synthetic Shape Images

<LessonMeta />

Generate the data for the capstone in code: $8 \times 8$ images, each holding one of four $3 \times 3$ shapes at a random place, with noise. A seed fixes every image, nothing is downloaded, and no licence is involved. A range of allowed columns controls where shapes may appear, which is what lets the capstone test positions the models never saw. Every titled file below is its complete replacement, not a fragment.

## Learning objective {#shapes-objective}

Build a seeded generator whose classes cannot be told apart by brightness and whose shape positions are controlled, test its guarantees, and inspect its images.

## Before you start {#shapes-before}

| Prerequisite | Use here |
| --- | --- |
| [Pixels and channels](/course/part-9/theory/01-images-as-tensors#pixels) and [the capstone question](/course/part-9/theory/01-images-as-tensors#question) | What the images look like and why positions are controlled. |
| [Rust used to draw images](/course/part-9/theory/01-images-as-tensors#rust-images) | `[&'static str; 3]`, `bytes`, byte literals, `RangeInclusive`, `match` guards. |
| [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) | The caller's `Random` decides every row, column and noise value. |
| [Three data roles](/course/part-4/theory/07-training-and-evaluation#data-splits) | Training and test images come from separate seeds. |

Finish [Pooling](/course/part-9/implementation/03-pooling) first.

## What you will build {#shapes-build}

```text
crates/deriva-vision/
  src/shapes.rs              new
  src/lib.rs                 replaced (final version)
  tests/shapes.rs            new
  examples/vision_shapes.rs  new
```

**Overview only:**

```rust
pub const SIDE: usize = 8;
pub enum Shape { Plus, Cross, Ell, Tee }
pub fn draw(shape: Shape, top: usize, left: usize, noise: f64, random: &mut Random) -> Result<Vec<f64>, NnError>;
pub fn shape_images(per_class: usize, columns: RangeInclusive<usize>, noise: f64, random: &mut Random) -> Result<Dataset, NnError>;
pub fn render(pixels: &[f64], columns: usize) -> String;
```

## Step 1 — src/shapes.rs {#shapes-step-module}

The four shapes are `+`, `×`, `L` and `T`, each covering exactly 5 of its 9 pixels. The total brightness of a clean image is therefore 5 whatever its class, so a model cannot classify by counting ink. `shape_images` draws each shape's top row uniformly from the six rows where it fits and its left column uniformly from the given range, then adds normal noise to every pixel.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum Shape` with `ALL` and `pattern` | Four classes with fixed label order; the pattern is readable text, not a table of indices. | [Rust used to draw images](/course/part-9/theory/01-images-as-tensors#rust-images) |
| `row.bytes()` and `b'#'` | Walk an ASCII pattern byte by byte. | [Rust used to draw images](/course/part-9/theory/01-images-as-tensors#rust-images) |
| `RangeInclusive<usize>`, `start()`, `end()` | "Left columns 0 to 2" as one argument; checked before any image is drawn. | [Rust used to draw images](/course/part-9/theory/01-images-as-tensors#rust-images) |
| `Random::below` and `Random::normal` | Seeded positions and noise from Part IV's generator; the same seed gives the same images. | [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) |
| `Dataset::new` | The images become Part IV's dataset type, so `train_epoch`, `evaluate` and `subset` accept them. | [Rust data and comparison primitives](/course/part-4/theory/07-training-and-evaluation#rust-data) |

**Alternatives not chosen.**

- *A real dataset such as handwritten digits.* It would need a download, a file format and a licence check, and its digits are not placed at controlled positions, so the translation test would need extra work. Synthetic shapes make the one property under study, position, a setting.
- *Strokes of different lengths.* Classes with different amounts of ink could be separated by total brightness, which any model learns easily and which says nothing about shape.
- *Noise-free images.* With no noise the task is too easy to show a difference at seen positions, and a model can memorise exact pixel values.
- *Shuffling inside the generator.* The images come class by class; `train_epoch` shuffles every epoch, and keeping the generator simple makes the label test exact.

::: code-group

```rust [crates/deriva-vision/src/shapes.rs]
//! Small synthetic images: one of four shapes at a random place, plus noise.

use std::ops::RangeInclusive;

use deriva_nn::{Dataset, NnError, Random};
use deriva_tensor::Tensor;

/// Rows and columns of every image.
pub const SIDE: usize = 8;

/// Rows and columns of every shape.
pub const SHAPE_SIDE: usize = 3;

/// The four classes. Each shape covers exactly 5 of its 9 pixels, so the
/// total brightness of an image says nothing about its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// `+`
    Plus,
    /// `×`
    Cross,
    /// `L`
    Ell,
    /// `T`
    Tee,
}

impl Shape {
    /// Every class, in label order.
    pub const ALL: [Shape; 4] = [Shape::Plus, Shape::Cross, Shape::Ell, Shape::Tee];

    /// The shape's pixels, row by row: `#` is ink, `.` is background.
    pub fn pattern(self) -> [&'static str; SHAPE_SIDE] {
        match self {
            Shape::Plus => [".#.", "###", ".#."],
            Shape::Cross => ["#.#", ".#.", "#.#"],
            Shape::Ell => ["#..", "#..", "###"],
            Shape::Tee => ["###", ".#.", ".#."],
        }
    }
}

/// One `SIDE × SIDE` image, row by row: the shape with its top-left corner
/// at `(top, left)` drawn with value 1 on a background of 0, then normal
/// noise of standard deviation `noise` added to every pixel.
///
/// # Errors
///
/// [`NnError::InvalidSetting`] if the shape does not fit inside the image,
/// or the noise is negative or not finite.
pub fn draw(
    shape: Shape,
    top: usize,
    left: usize,
    noise: f64,
    random: &mut Random,
) -> Result<Vec<f64>, NnError> {
    let last = SIDE - SHAPE_SIDE;
    for (name, corner) in [
        ("top row of a shape", top),
        ("left column of a shape", left),
    ] {
        if corner > last {
            let value = corner as f64;
            return Err(NnError::InvalidSetting { name, value });
        }
    }
    if !(noise.is_finite() && noise >= 0.0) {
        let name = "noise";
        return Err(NnError::InvalidSetting { name, value: noise });
    }
    let mut pixels = vec![0.0; SIDE * SIDE];
    for (dy, row) in shape.pattern().iter().enumerate() {
        for (dx, mark) in row.bytes().enumerate() {
            if mark == b'#' {
                pixels[(top + dy) * SIDE + left + dx] = 1.0;
            }
        }
    }
    for pixel in &mut pixels {
        *pixel += noise * random.normal();
    }
    Ok(pixels)
}

/// `per_class` images of every shape, class by class. Each shape's top row
/// is drawn uniformly from all rows where it fits, and its left column
/// uniformly from `columns`, so `columns` controls where shapes may appear.
///
/// # Errors
///
/// [`NnError::Zero`] for no images, [`NnError::InvalidSetting`] if `columns`
/// is empty or lets a shape leave the image, and errors from [`draw`].
pub fn shape_images(
    per_class: usize,
    columns: RangeInclusive<usize>,
    noise: f64,
    random: &mut Random,
) -> Result<Dataset, NnError> {
    if per_class == 0 {
        return Err(NnError::Zero {
            what: "images per class",
        });
    }
    let (first, last) = (*columns.start(), *columns.end());
    if first > last {
        let name = "first left column (after the last)";
        let value = first as f64;
        return Err(NnError::InvalidSetting { name, value });
    }
    if last > SIDE - SHAPE_SIDE {
        let name = "last left column (the shape would leave the image)";
        let value = last as f64;
        return Err(NnError::InvalidSetting { name, value });
    }
    let count = deriva_tensor::shape::element_count(&[per_class, Shape::ALL.len(), SIDE, SIDE])?;
    let mut data = Vec::with_capacity(count);
    let mut labels = Vec::with_capacity(per_class * Shape::ALL.len());
    for (label, &shape) in Shape::ALL.iter().enumerate() {
        for _ in 0..per_class {
            let top = random.below(SIDE - SHAPE_SIDE + 1);
            let left = first + random.below(last - first + 1);
            data.extend(draw(shape, top, left, noise, random)?);
            labels.push(label);
        }
    }
    let features = Tensor::from_vec(data, &[labels.len(), SIDE * SIDE])?;
    Dataset::new(features, labels, Shape::ALL.len())
}

/// The image as text, one line per row: `#` above 0.5, `+` above 0.25, `.`
/// otherwise.
pub fn render(pixels: &[f64], columns: usize) -> String {
    let mark = |&v: &f64| match v {
        v if v > 0.5 => '#',
        v if v > 0.25 => '+',
        _ => '.',
    };
    let rows: Vec<String> = pixels
        .chunks(columns.max(1))
        .map(|row| row.iter().map(mark).collect())
        .collect();
    rows.join("\n")
}
```

:::

## Step 2 — src/lib.rs {#shapes-step-lib}

The final crate root declares the `shapes` module. Its documentation test is unchanged.

::: code-group

```rust [crates/deriva-vision/src/lib.rs]
//! Convolutional networks on the tensor engine, without new autograd
//! operations: patches are taken with a constant 0/1 matrix, so every
//! gradient comes from `matmul`, `reshape` and `transpose`. The `shapes`
//! module draws the small synthetic images the experiments use.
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
pub mod shapes;
pub mod window;

pub use conv::Conv2d;
pub use patches::{extract_patches, selection_matrix};
pub use pool::{AvgPool2d, averaging_matrix};
pub use window::Window;
```

:::

## Step 3 — The tests {#shapes-step-tests}

`tests/shapes.rs` checks each guarantee: five pixels of ink per shape, four different patterns, exact placement without noise, every allowed column and every row used and nothing outside, class order and counts, reproducibility from a seed, the noise's standard deviation, and every error.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `BTreeSet` of left columns and top rows | Collect the distinct positions used, in sorted order, to compare with the full allowed set. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| A multi-line string with `\` line continuations | The expected rendering, one image row per source line. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `#[allow(clippy::reversed_empty_ranges)]` | `3..=2` is deliberately empty; the lint would otherwise reject the test. | [Three kinds of tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

::: code-group

```rust [crates/deriva-vision/tests/shapes.rs]
//! The synthetic shape images: classes, positions, noise and errors.

use deriva_nn::{NnError, Random};
use deriva_vision::shapes::{SIDE, Shape, draw, render, shape_images};

#[test]
fn every_shape_has_five_pixels_of_ink() {
    for shape in Shape::ALL {
        let ink: usize = shape.pattern().iter().map(|r| r.matches('#').count()).sum();
        assert_eq!(ink, 5, "{shape:?}");
    }
}

#[test]
fn the_four_patterns_differ() {
    for (i, a) in Shape::ALL.iter().enumerate() {
        for b in &Shape::ALL[i + 1..] {
            assert_ne!(a.pattern(), b.pattern(), "{a:?} and {b:?}");
        }
    }
}

#[test]
fn without_noise_a_shape_is_drawn_exactly_where_asked() {
    let pixels = draw(Shape::Ell, 5, 4, 0.0, &mut Random::new(1)).unwrap();
    let expected = "........\n\
                    ........\n\
                    ........\n\
                    ........\n\
                    ........\n\
                    ....#...\n\
                    ....#...\n\
                    ....###.";
    assert_eq!(render(&pixels, SIDE), expected);
    assert_eq!(pixels.iter().sum::<f64>(), 5.0);
}

#[test]
fn shapes_stay_inside_the_allowed_columns() {
    let data = shape_images(30, 3..=5, 0.0, &mut Random::new(2)).unwrap();
    assert_eq!(
        (data.examples(), data.width(), data.classes()),
        (120, 64, 4)
    );
    let mut lefts = std::collections::BTreeSet::new();
    for image in data.features().to_vec().chunks(64) {
        let columns: Vec<usize> = (0..64).filter(|&i| image[i] > 0.0).map(|i| i % 8).collect();
        let left = *columns.iter().min().unwrap();
        assert!(columns.iter().all(|&c| c >= 3));
        lefts.insert(left);
    }
    // Every allowed left column was used, and only those.
    assert_eq!(lefts.into_iter().collect::<Vec<_>>(), [3, 4, 5]);
    // Every row where a shape fits was used as its top row.
    let tops: std::collections::BTreeSet<usize> = data
        .features()
        .to_vec()
        .chunks(64)
        .map(|image| (0..64).find(|&i| image[i] > 0.0).unwrap() / 8)
        .collect();
    assert_eq!(tops.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
}

#[test]
fn classes_come_in_order_with_equal_counts() {
    let data = shape_images(5, 0..=2, 0.25, &mut Random::new(3)).unwrap();
    assert_eq!(
        data.labels(),
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    );
}

#[test]
fn the_same_seed_gives_the_same_images() {
    let make = |seed| shape_images(4, 0..=5, 0.3, &mut Random::new(seed)).unwrap();
    assert_eq!(make(4), make(4));
    assert_ne!(make(4), make(5));
}

#[test]
fn noise_has_roughly_the_requested_spread() {
    let clean = shape_images(50, 0..=2, 0.0, &mut Random::new(6)).unwrap();
    let noisy = shape_images(50, 0..=2, 0.25, &mut Random::new(6)).unwrap();
    let noise = noisy.features().try_sub(clean.features()).unwrap();
    let variance = noise.map(|v| v * v).mean().unwrap();
    assert!(
        (variance.sqrt() - 0.25).abs() < 0.01,
        "std {}",
        variance.sqrt()
    );
}

#[test]
fn impossible_requests_are_errors() {
    let mut random = Random::new(7);
    assert!(matches!(
        draw(Shape::Plus, 6, 0, 0.0, &mut random),
        Err(NnError::InvalidSetting { value, .. }) if value == 6.0
    ));
    assert!(draw(Shape::Plus, 0, 6, 0.0, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, -1.0, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, f64::NAN, &mut random).is_err());
    assert!(draw(Shape::Plus, 0, 0, f64::INFINITY, &mut random).is_err());
    assert_eq!(
        shape_images(0, 0..=2, 0.0, &mut random).err(),
        Some(NnError::Zero {
            what: "images per class"
        })
    );
    assert!(shape_images(1, 0..=6, 0.0, &mut random).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let backwards = shape_images(1, 3..=2, 0.0, &mut random);
    assert!(backwards.is_err());
}
```

:::

## Step 4 — Run and inspect {#shapes-step-run}

The example draws one clean image of each shape at row 2, column 2, a noisy `T` at the top-right corner, and then the 600 training images of the capstone with their mean pixel per class.

::: code-group

```rust [crates/deriva-vision/examples/vision_shapes.rs]
//! One clean example of every shape, then the dataset the capstone uses.
use deriva_nn::{NnError, Random};
use deriva_vision::shapes::{SIDE, Shape, draw, render, shape_images};
fn main() -> Result<(), NnError> {
    let mut random = Random::new(1);
    for shape in Shape::ALL {
        let clean = draw(shape, 2, 2, 0.0, &mut random)?;
        println!("{shape:?}:\n{}\n", render(&clean, SIDE));
    }
    let noisy = draw(Shape::Tee, 0, 5, 0.25, &mut random)?;
    println!(
        "Tee at row 0, column 5, noise 0.25:\n{}\n",
        render(&noisy, SIDE)
    );
    let data = shape_images(150, 0..=2, 0.25, &mut Random::new(1))?;
    let x = data.features();
    println!("dataset: {:?}, classes {}", x.shape(), data.classes());
    // Mean brightness per class: nearly equal, because every shape has 5 pixels.
    for (label, shape) in Shape::ALL.iter().enumerate() {
        let rows: Vec<usize> = (0..data.examples())
            .filter(|&r| data.labels()[r] == label)
            .collect();
        let mean = data.subset(&rows)?.features().mean()?;
        println!("{shape:?}: {} images, mean pixel {mean:.3}", rows.len());
    }
    Ok(())
}
```

:::

```bash
cargo test -p deriva-vision
cargo run --quiet --example vision_shapes
```

::: code-group

```text [Output of (macOS): cargo run --quiet --example vision_shapes]
Plus:
........
........
...#....
..###...
...#....
........
........
........

Cross:
........
........
..#.#...
...#....
..#.#...
........
........
........

Ell:
........
........
..#.....
..#.....
..###...
........
........
........

Tee:
........
........
..###...
...#....
...#....
........
........
........

Tee at row 0, column 5, noise 0.25:
..+..###
+..+.+#.
...+..#.
..+....+
........
...#....
.+......
....+...

dataset: [600, 64], classes 4
Plus: 150 images, mean pixel 0.076
Cross: 150 images, mean pixel 0.077
Ell: 150 images, mean pixel 0.077
Tee: 150 images, mean pixel 0.080
```

:::

The noise comes from `Random::normal`, which uses `ln`, `cos` and `sqrt`; their last bits can differ between platforms' maths libraries, so this output is compared exactly only on macOS.

| Test binary | Expected summary |
| --- | --- |
| `tests/shapes.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |

The other test binaries are unchanged from [Pooling](/course/part-9/implementation/03-pooling#pool-step-translation).

Read the noisy image carefully: the `#` in row 5 is a background pixel whose noise exceeded 0.5, and several `+` marks are noise above 0.25. The class means are close (0.076 to 0.080), as five pixels of ink in 64 predict ($5/64 \approx 0.078$); the differences come from the noise, which has mean 0.

## Experiments {#shapes-experiments}

1. **Noise levels.** Render a `Plus` with noise 0.1, 0.25 and 0.5 (change the noisy `draw` call). At which level can you no longer find the shape by eye?
2. **Where can shapes go?** Generate `shape_images(1, 3..=5, 0.0, ..)` and render all four images. Which columns can never hold ink in the capstone's training images (columns 0 to 2), and which never hold ink in its unseen-position images?
3. **Seeds.** Print the first training image for seeds 1 and 2. Predict which parts of the output change.

## Common mistakes and debugging {#shapes-mistakes}

**A column range that lets shapes leave the image.** `shape_images(150, 0..=6, 0.25, ..)` is rejected before any image is drawn:

> `Error: InvalidSetting { name: "last left column (the shape would leave the image)", value: 6.0 }`

A $3 \times 3$ shape in an 8-column image can start at most at column 5.

**A single shape placed out of bounds.** `draw(Shape::Tee, 0, 6, 0.25, ..)` reports:

> `Error: InvalidSetting { name: "left column of a shape", value: 6.0 }`

**Standardizing the images.** Part IV's `Standardizer` would scale every pixel position by its own spread. In the capstone's training images, columns 5 to 7 hold only noise, so standardization would divide them by about 0.25 and multiply any ink that appears there at test time by about four, while ink in the central columns would be scaled differently. Use the raw pixels; the reasons are in [Designing a fair comparison](/course/part-9/theory/06-pooling-and-cnn-architecture#fair-comparison).

## Completion criteria {#shapes-completion}

- [ ] `cargo test -p deriva-vision` passes, with eight tests in `tests/shapes.rs`.
- [ ] My example prints the output above.
- [ ] I can explain why every shape has five pixels and why the column range is a setting.
- [ ] I can explain why the capstone does not standardize these images.

## Next {#shapes-next}

Continue to [Capstone: MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn).

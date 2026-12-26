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

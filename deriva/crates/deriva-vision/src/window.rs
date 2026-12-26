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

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

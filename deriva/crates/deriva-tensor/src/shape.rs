//! Arithmetic on shapes: element counts and row-major strides.

use crate::TensorError;

/// Number of elements in a tensor of this shape (the product of its sizes).
///
/// The empty shape `[]` has one element: the empty product is 1.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`] if the product does not fit in `usize`, or
/// if that many `f64` values would need more than `isize::MAX` bytes.
pub fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1_usize, |count, &size| count.checked_mul(size))
        .filter(|&count| count <= MAX_ELEMENTS)
        .ok_or_else(|| TensorError::SizeOverflow {
            shape: shape.to_vec(),
        })
}

/// The most `f64` values one allocation can hold: Rust limits every
/// allocation to `isize::MAX` bytes.
const MAX_ELEMENTS: usize = isize::MAX as usize / size_of::<f64>();

/// Row-major strides: how many elements apart neighbours on each axis are.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`], as for [`element_count`].
pub fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, TensorError> {
    let mut strides = vec![0; shape.len()];
    if element_count(shape)? == 0 {
        return Ok(strides); // no element exists, so no step is ever taken
    }
    let mut step = 1;
    for axis in (0..shape.len()).rev() {
        strides[axis] = step;
        step *= shape[axis];
    }
    Ok(strides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_count_is_the_product_of_sizes() {
        assert_eq!(element_count(&[2, 3, 4]), Ok(24));
        assert_eq!(element_count(&[5]), Ok(5));
    }

    #[test]
    fn the_empty_shape_has_one_element() {
        assert_eq!(element_count(&[]), Ok(1));
    }

    #[test]
    fn a_zero_sized_axis_means_no_elements() {
        assert_eq!(element_count(&[3, 0, 4]), Ok(0));
        assert_eq!(element_count(&[usize::MAX, 2, 0]), Ok(0));
    }

    #[test]
    fn an_overflowing_product_is_an_error() {
        let shape = vec![usize::MAX, 2];
        assert_eq!(
            element_count(&shape),
            Err(TensorError::SizeOverflow { shape })
        );
        // A count that fits in usize can still be too large to allocate.
        assert_eq!(element_count(&[MAX_ELEMENTS]), Ok(MAX_ELEMENTS));
        let shape = vec![MAX_ELEMENTS + 1];
        assert_eq!(
            element_count(&shape),
            Err(TensorError::SizeOverflow { shape })
        );
    }

    #[test]
    fn strides_grow_from_the_last_axis() {
        assert_eq!(row_major_strides(&[2, 3]), Ok(vec![3, 1]));
        assert_eq!(row_major_strides(&[2, 3, 4]), Ok(vec![12, 4, 1]));
        assert_eq!(row_major_strides(&[]), Ok(vec![]));
        assert_eq!(row_major_strides(&[2, 0]), Ok(vec![0, 0]));
    }
}

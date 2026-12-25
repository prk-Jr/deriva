//! Arithmetic on shapes: element counts and row-major strides.

use crate::TensorError;

/// Number of elements in a tensor of this shape (the product of its sizes).
///
/// The empty shape `[]` has one element: the empty product is 1.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`] if the product does not fit in `usize`.
pub fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1_usize, |count, &size| count.checked_mul(size))
        .ok_or_else(|| TensorError::SizeOverflow {
            shape: shape.to_vec(),
        })
}

/// Row-major strides: how many elements apart neighbours on each axis are.
///
/// # Errors
///
/// [`TensorError::SizeOverflow`] if the element count does not fit in `usize`.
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
    }

    #[test]
    fn strides_grow_from_the_last_axis() {
        assert_eq!(row_major_strides(&[2, 3]), Ok(vec![3, 1]));
        assert_eq!(row_major_strides(&[2, 3, 4]), Ok(vec![12, 4, 1]));
        assert_eq!(row_major_strides(&[]), Ok(vec![]));
        assert_eq!(row_major_strides(&[2, 0]), Ok(vec![0, 0]));
    }
}

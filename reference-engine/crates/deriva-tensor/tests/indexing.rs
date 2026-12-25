//! Integration tests for reading elements and making views.

use deriva_tensor::{Tensor, TensorError};

fn cube() -> Tensor {
    Tensor::arange(24).reshape(&[2, 3, 4]).unwrap()
}

#[test]
fn every_element_is_where_the_stride_formula_says() {
    let t = cube();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                let expected = (12 * i + 4 * j + k) as f64;
                assert_eq!(t.get(&[i, j, k]), Ok(expected));
            }
        }
    }
}

#[test]
fn bad_indices_are_reported() {
    let t = cube();
    assert_eq!(
        t.get(&[0, 1]),
        Err(TensorError::RankMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        t.get(&[0, 3, 0]),
        Err(TensorError::IndexOutOfBounds {
            axis: 1,
            index: 3,
            size: 3
        })
    );
    assert!(t.transpose(0, 3).is_err());
    assert!(t.permute(&[0, 0, 1]).is_err());
    assert!(t.narrow(2, 3, 2).is_err());
    assert!(t.narrow(2, usize::MAX, 2).is_err());
    assert!(t.select(0, 2).is_err());
    assert!(t.reshape(&[5, 5]).is_err());
}

#[test]
fn permute_moves_indices_with_their_axes() {
    let t = cube();
    let p = t.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), &[4, 2, 3]);
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(p.get(&[k, i, j]), t.get(&[i, j, k]));
            }
        }
    }
}

#[test]
fn transposing_twice_changes_nothing() {
    for (a, b) in [(0, 1), (0, 2), (1, 2), (1, 1)] {
        let t = cube();
        let back = t.transpose(a, b).unwrap().transpose(a, b).unwrap();
        assert_eq!(back, t);
        assert!(back.is_contiguous());
    }
}

#[test]
fn views_compose() {
    // Rows 1..3 of the second 3x4 matrix, then column 2.
    let view = cube().select(0, 1).unwrap().narrow(0, 1, 2).unwrap();
    assert_eq!(view.select(1, 2).unwrap().to_vec(), [18.0, 22.0]);
}

#[test]
fn equality_ignores_layout() {
    let view = cube().transpose(0, 2).unwrap();
    let copy = view.to_contiguous();
    assert!(!copy.shares_storage_with(&view));
    assert_eq!(view, copy);
    assert_ne!(view, cube());
}

#[test]
fn the_iterator_knows_its_length() {
    let view = cube().narrow(1, 0, 2).unwrap();
    assert_eq!(view.iter().len(), 16);
    assert_eq!(view.iter().count(), 16);
    assert_eq!(Tensor::scalar(3.0).iter().collect::<Vec<_>>(), [3.0]);
}

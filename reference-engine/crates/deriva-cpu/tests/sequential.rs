//! The reference itself is checked against deriva-tensor.

mod support;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::sequential;
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const SIZES: [usize; 7] = [0, 1, 31, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK + 77];

#[test]
fn map_and_zip_match_the_tensor_methods() {
    let mut random = Random(1);
    for n in SIZES {
        let (a, b) = (random.tensor(&[n]), random.tensor(&[n]));
        assert_same(&sequential::map(&a, f64::tanh), &a.map(f64::tanh));
        let product = sequential::zip_with(&a, &b, "mul", |x, y| x * y).unwrap();
        assert_same(&product, &a.try_mul(&b).unwrap());
    }
}

#[test]
fn views_and_broadcasts_match_too() {
    let mut random = Random(2);
    let a = random.tensor(&[7, 5]).transpose(0, 1).unwrap();
    let row = random.tensor(&[7]);
    assert_same(&sequential::map(&a, f64::exp), &a.map(f64::exp));
    let shifted = sequential::zip_with(&a, &row, "sub", |x, y| x - y).unwrap();
    assert_same(&shifted, &a.try_sub(&row).unwrap());
    assert!(matches!(
        sequential::zip_with(&a, &Tensor::arange(4), "sub", |x, y| x - y),
        Err(TensorError::ShapeMismatch { op: "sub", .. })
    ));
}

#[test]
fn sums_stay_within_the_rounding_bound_of_the_tensor_sum() {
    let mut random = Random(3);
    for n in SIZES {
        let t = random.tensor(&[n]);
        let magnitude: f64 = t.iter().map(f64::abs).sum();
        // Each sum makes fewer than 64 roundings per element.
        let bound = 64.0 * f64::EPSILON * magnitude;
        assert!((sequential::sum(&t) - t.sum()).abs() <= bound);
    }
}

#[test]
fn means_and_maxima() {
    let mut random = Random(4);
    let t = random.tensor(&[CHUNK + 5]);
    assert_eq!(
        sequential::mean(&t).unwrap(),
        sequential::sum(&t) / t.len() as f64
    );
    assert_eq!(sequential::max(&t), t.max());
    let view = random.tensor(&[3, 4]).transpose(0, 1).unwrap();
    assert_eq!(sequential::max(&view), view.max());
    assert_eq!(
        sequential::sum(&view),
        sequential::sum(&view.to_contiguous())
    );
}

#[test]
fn axis_sums_match_on_every_axis() {
    let t = Random(5).tensor(&[3, 4, 5]);
    for view in [t.clone(), t.permute(&[2, 0, 1]).unwrap()] {
        for axis in 0..3 {
            let expected = view.sum_axis(axis, false).unwrap();
            assert_same(&sequential::sum_axis(&view, axis).unwrap(), &expected);
        }
    }
}

#[test]
fn axis_sums_of_unusual_shapes() {
    for shape in [vec![2, 0], vec![0, 2], vec![0, 3, 0], vec![4]] {
        let t = Tensor::ones(&shape).unwrap();
        for axis in 0..shape.len() {
            let expected = t.sum_axis(axis, false).unwrap();
            assert_same(&sequential::sum_axis(&t, axis).unwrap(), &expected);
        }
    }
    assert!(matches!(
        sequential::sum_axis(&Tensor::scalar(1.0), 0),
        Err(TensorError::AxisOutOfRange { axis: 0, rank: 0 })
    ));
    let huge = Tensor::zeros(&[usize::MAX, 0, 2]).unwrap();
    assert!(matches!(
        sequential::sum_axis(&huge, 1),
        Err(TensorError::SizeOverflow { .. })
    ));
    // The result's count fits in usize, but its f64s would not fit in memory.
    let wide = Tensor::zeros(&[0, usize::MAX / 8]).unwrap();
    assert!(matches!(
        sequential::sum_axis(&wide, 0),
        Err(TensorError::SizeOverflow { .. })
    ));
}

#[test]
fn nan_survives_every_operation_at_every_chunk_boundary() {
    let n = 2 * CHUNK + 3;
    for at in [0, CHUNK - 1, CHUNK, 2 * CHUNK, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        assert!(sequential::sum(&t).is_nan());
        assert!(sequential::mean(&t).unwrap().is_nan());
        assert!(sequential::max(&t).unwrap().is_nan());
        assert!(
            sequential::map(&t, |x| x * 2.0)
                .get(&[at])
                .unwrap()
                .is_nan()
        );
        assert!(
            sequential::sum_axis(&t, 0)
                .unwrap()
                .item()
                .unwrap()
                .is_nan()
        );
    }
}

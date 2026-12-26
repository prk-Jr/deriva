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

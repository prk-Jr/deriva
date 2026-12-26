//! Property-style tests: rules that must hold for many generated tensors.

mod support;

use deriva_tensor::{Tensor, TensorError};
use support::Random;

const CASES: usize = 200;

/// Calls `check` with many random tensors of rank 3, half of them permuted
/// so that strided (non-contiguous) inputs are covered too.
fn for_many(seed: u64, mut check: impl FnMut(&Tensor, &mut Random)) {
    let mut random = Random(seed);
    for case in 0..CASES {
        let shape = [random.size(4), random.size(4), random.size(4)];
        let t = random.tensor(&shape);
        let t = if case % 2 == 0 {
            t
        } else {
            t.permute(&[2, 0, 1]).unwrap()
        };
        check(&t, &mut random);
    }
}

#[test]
fn addition_and_multiplication_commute() {
    for_many(1, |a, random| {
        let b = random.tensor(a.shape());
        assert_eq!(a + &b, &b + a);
        assert_eq!(a * &b, &b * a);
    });
}

#[test]
fn multiplication_distributes_over_addition() {
    for_many(2, |a, random| {
        let (b, c) = (random.tensor(a.shape()), random.tensor(a.shape()));
        assert_eq!(a * &(&b + &c), &(a * &b) + &(a * &c));
    });
}

#[test]
fn subtracting_a_tensor_from_itself_gives_zeros() {
    for_many(3, |a, _| {
        assert_eq!(a - a, Tensor::zeros(a.shape()).unwrap());
        assert_eq!(a + &-a, Tensor::zeros(a.shape()).unwrap());
    });
}

#[test]
fn layout_never_changes_a_result() {
    for_many(4, |a, _| {
        let copy = a.to_contiguous();
        assert_eq!(a.relu(), copy.relu());
        assert_eq!(a.sum(), copy.sum());
        for axis in 0..3 {
            assert_eq!(a.sum_axis(axis, false), copy.sum_axis(axis, false));
            assert_eq!(a.max_axis(axis, true), copy.max_axis(axis, true));
        }
    });
}

#[test]
fn summing_axis_by_axis_gives_the_total() {
    for_many(5, |a, _| {
        for axis in 0..3 {
            assert_eq!(a.sum_axis(axis, true).unwrap().sum(), a.sum());
        }
        let total = a.sum_axis(0, false).unwrap().sum_axis(0, false).unwrap();
        assert_eq!(total.sum_axis(0, false).unwrap().item(), Some(a.sum()));
    });
}

#[test]
fn the_maximum_is_an_element_and_bounds_every_element() {
    for_many(6, |a, _| {
        let max = a.max().unwrap();
        assert!(a.iter().any(|x| x == max));
        assert!(a.iter().all(|x| x <= max));
    });
}

#[test]
fn incompatible_shapes_are_an_error_naming_the_operation() {
    let result = Tensor::arange(2).try_mul(&Tensor::arange(3));
    assert_eq!(
        result,
        Err(TensorError::ShapeMismatch {
            op: "mul",
            left: vec![2],
            right: vec![3]
        })
    );
}

//! Losses: values, gradients, extremes, NaN and errors.

mod support;

use deriva_nn::{NnError, cross_entropy, log_softmax, mean_squared_error};
use deriva_tensor::{Tensor, TensorError, Var};
use support::{check_gradients, mixed, weighted_sum};

fn row(values: &[f64]) -> Var {
    Var::new(Tensor::from_vec(values.to_vec(), &[1, values.len()]).unwrap())
}

fn number(v: &Var) -> f64 {
    v.value().item().unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn squared_error_is_the_mean_over_all_elements() {
    let prediction = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap());
    let target = Tensor::from_vec(vec![1.0, 0.0, 6.0, 4.0], &[2, 2]).unwrap();
    let loss = mean_squared_error(&prediction, &target).unwrap();
    assert_eq!(number(&loss), 3.25); // (0 + 4 + 9 + 0) / 4
}

#[test]
fn squared_error_refuses_to_broadcast() {
    let prediction = Var::new(mixed(&[4, 1]));
    let error = mean_squared_error(&prediction, &mixed(&[4])).err();
    let expected = NnError::Shape {
        op: "mean_squared_error target",
        expected: vec![4, 1],
        actual: vec![4],
    };
    assert_eq!(error, Some(expected));
}

#[test]
fn gradients_match_finite_differences() {
    let z = Var::new(mixed(&[3, 4]));
    let variables = [z.clone()];
    let target = mixed(&[4, 3]).transpose(0, 1).unwrap();
    check_gradients("mean_squared_error", &variables, || {
        mean_squared_error(&z, &target)
    });
    check_gradients("log_softmax", &variables, || {
        weighted_sum(&log_softmax(&z)?)
    });
    check_gradients("cross_entropy", &variables, || {
        cross_entropy(&z, &[2, 0, 3])
    });
}

#[test]
fn the_gradient_of_cross_entropy_is_probability_minus_one_hot() {
    let z = row(&[0.0, 1.0, 3.0]);
    cross_entropy(&z, &[1]).unwrap().backward().unwrap();
    let total: f64 = [0.0_f64, 1.0, 3.0].iter().map(|z| z.exp()).sum();
    let expected = [1.0 / total, 1_f64.exp() / total - 1.0, 3_f64.exp() / total];
    let grad = z.grad().unwrap().to_vec();
    assert!(grad.iter().zip(expected).all(|(&a, b)| close(a, b)));
}

#[test]
fn equal_logits_give_the_log_of_the_number_of_classes() {
    let loss = cross_entropy(&Var::new(Tensor::zeros(&[2, 5]).unwrap()), &[0, 3]);
    assert!(close(number(&loss.unwrap()), 5_f64.ln()));
}

#[test]
fn log_softmax_is_the_log_of_probabilities_that_add_to_one() {
    let z = Var::new(mixed(&[3, 4]));
    let log_p = log_softmax(&z).unwrap();
    let sums = log_p.value().exp().sum_axis(1, false).unwrap().to_vec();
    assert!(sums.iter().all(|&s| close(s, 1.0)));
    let direct = z.value().exp();
    let totals = direct.sum_axis(1, true).unwrap();
    let direct = direct.try_div(&totals).unwrap().ln().to_vec();
    let found = log_p.value().to_vec();
    assert!(found.iter().zip(direct).all(|(&a, b)| close(a, b)));
}

#[test]
fn adding_a_constant_to_a_row_changes_nothing() {
    let a = log_softmax(&row(&[1.0, 2.0, 4.0]))
        .unwrap()
        .value()
        .to_vec();
    let b = log_softmax(&row(&[101.0, 102.0, 104.0])).unwrap();
    assert!(a.iter().zip(b.value().to_vec()).all(|(&a, b)| close(a, b)));
}

#[test]
fn extreme_logits_neither_overflow_nor_lose_the_loss() {
    for (logits, label, expected) in [
        ([1000.0, 0.0], 0, 0.0),
        ([1000.0, 0.0], 1, 1000.0),
        ([-1000.0, -2000.0], 1, 1000.0),
        ([-1e300, 0.0], 0, 1e300),
    ] {
        let z = row(&logits);
        let loss = cross_entropy(&z, &[label]).unwrap();
        assert_eq!(number(&loss), expected, "{logits:?}");
        loss.backward().unwrap();
        let grad = z.grad().unwrap().to_vec();
        assert!(grad.iter().all(|g| g.is_finite()), "{logits:?}: {grad:?}");
    }
}

#[test]
fn nan_stays_visible_in_values_and_gradients() {
    for values in [[f64::NAN, 1.0], [1.0, f64::NAN]] {
        for label in [0, 1] {
            let z = row(&values);
            assert!(cross_entropy(&z, &[label]).is_err());
        }
        let z = row(&values);
        let target = Tensor::zeros(&[1, 2]).unwrap();
        let loss = mean_squared_error(&z, &target).unwrap();
        assert!(number(&loss).is_nan());
        loss.backward().unwrap();
        let grad = z.grad().unwrap().to_vec();
        assert_eq!(grad[0].is_nan(), values[0].is_nan());
        assert_eq!(grad[1].is_nan(), values[1].is_nan());
    }
    // An infinite logit has no meaningful loss: it must not look like a number.
    assert!(cross_entropy(&row(&[f64::INFINITY, 0.0]), &[0]).is_err());
}

#[test]
fn unusable_input_is_reported() {
    let z = Var::new(mixed(&[2, 3]));
    let out_of_range = NnError::LabelOutOfRange {
        label: 3,
        classes: 3,
    };
    assert_eq!(cross_entropy(&z, &[0, 3]).err(), Some(out_of_range));
    let count = NnError::LabelCount {
        examples: 2,
        labels: 1,
    };
    assert_eq!(cross_entropy(&z, &[0]).err(), Some(count));
    let empty = Var::new(Tensor::zeros(&[0, 3]).unwrap());
    let no_examples = NnError::Zero { what: "examples" };
    assert_eq!(cross_entropy(&empty, &[]).err(), Some(no_examples));
    let vector = Var::new(Tensor::zeros(&[3]).unwrap());
    let rank = NnError::Tensor(TensorError::RankMismatch {
        expected: 2,
        actual: 1,
    });
    assert_eq!(log_softmax(&vector).err(), Some(rank));
    let no_classes = Var::new(Tensor::zeros(&[2, 0]).unwrap());
    assert!(cross_entropy(&no_classes, &[0, 0]).is_err());
    let empty = Tensor::zeros(&[0, 1]).unwrap();
    assert!(mean_squared_error(&Var::new(empty.clone()), &empty).is_err());
}

#[test]
fn unrepresentable_shifted_logits_are_reported() {
    let z = row(&[1e308, -1e308]);
    for label in [0, 1] {
        assert!(cross_entropy(&z, &[label]).is_err());
    }
}

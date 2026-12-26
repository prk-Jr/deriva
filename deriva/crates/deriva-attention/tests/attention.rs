//! Masked softmax and attention heads.

mod support;

use deriva_attention::{Head, MultiHeadAttention, causal_mask, masked_softmax};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

fn softmax_of(scores: &[f64], shape: &[usize], mask: &Tensor) -> Vec<f64> {
    let scores = Var::constant(matrix(scores, shape));
    masked_softmax(&scores, mask).unwrap().value().to_vec()
}

#[test]
fn rows_sum_to_one_and_masked_weights_are_exactly_zero() {
    let mask = causal_mask(3).unwrap();
    let weights = softmax_of(
        &[0.5, 2.0, -1.0, 1.0, 3.0, 7.0, -2.0, 0.0, 2.0],
        &[3, 3],
        &mask,
    );
    assert_eq!(weights[..3], [1.0, 0.0, 0.0]);
    assert_eq!(weights[5], 0.0);
    for row in weights.chunks(3) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }
    // Row 1 is softmax([1, 3]) = [1, e^2] / (1 + e^2).
    let e2 = 2.0_f64.exp();
    assert!((weights[3] - 1.0 / (1.0 + e2)).abs() < 1e-15);
}

#[test]
fn huge_scores_do_not_overflow_and_shifts_change_nothing() {
    let mask = causal_mask(2).unwrap();
    let plain = softmax_of(&[0.0, 0.0, 1.0, 2.0], &[2, 2], &mask);
    let shifted = softmax_of(&[1000.0, 0.0, 1001.0, 1002.0], &[2, 2], &mask);
    for (a, b) in plain.iter().zip(&shifted) {
        assert!((a - b).abs() < 1e-15, "{plain:?} vs {shifted:?}");
    }
    // A huge score in a masked position is ignored completely.
    let future = softmax_of(&[0.0, 1000.0, 1.0, 2.0], &[2, 2], &mask);
    assert_eq!(future, plain);
}

#[test]
fn softmax_gradients_match_finite_differences_and_skip_masked_scores() {
    let scores = Var::new(mixed(&[3, 3]));
    let mask = causal_mask(3).unwrap();
    check_gradients("masked_softmax", std::slice::from_ref(&scores), || {
        weighted_sum(&masked_softmax(&scores, &mask)?)
    });
    let grad = scores.grad().unwrap().to_vec();
    assert_eq!([grad[1], grad[2], grad[5]], [0.0, 0.0, 0.0]);
}

#[test]
fn nan_anywhere_in_a_row_makes_that_row_nan() {
    let mask = causal_mask(2).unwrap();
    for position in [0, 1] {
        // Position 0 is allowed; position 1 is masked in row 0.
        let mut values = vec![0.5, 0.25, 1.0, 2.0];
        values[position] = f64::NAN;
        let scores = Var::new(matrix(&values, &[2, 2]));
        let weights = masked_softmax(&scores, &mask).unwrap();
        let w = weights.value().to_vec();
        assert!(w[0].is_nan() && w[1].is_nan(), "{w:?}");
        assert!(w[2].is_finite() && w[3].is_finite());
        weights.sum().backward().unwrap();
        assert!(scores.grad().unwrap().to_vec()[0].is_nan());
    }
}

#[test]
fn bad_masks_are_reported() {
    let scores = Var::constant(mixed(&[2, 2]));
    let wrong_shape = masked_softmax(&scores, &causal_mask(3).unwrap()).err();
    assert!(matches!(wrong_shape, Some(NnError::Shape { .. })));
    let not_binary = masked_softmax(&scores, &matrix(&[1.0, 0.5, 1.0, 1.0], &[2, 2]));
    let expected = NnError::InvalidSetting {
        name: "a mask entry",
        value: 0.5,
    };
    assert_eq!(not_binary.err(), Some(expected));
    let empty_row = masked_softmax(&scores, &matrix(&[1.0, 1.0, 0.0, 0.0], &[2, 2]));
    assert!(matches!(empty_row, Err(NnError::InvalidSetting { .. })));
}

/// A head whose queries and keys are the two input columns and whose values
/// are the input itself.
fn simple_head(causal: bool) -> Head {
    let identity = matrix(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    Head::from_tensors(identity.clone(), identity.clone(), identity, causal).unwrap()
}

#[test]
fn a_head_computes_softmax_of_scaled_dot_products() {
    let x = matrix(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0], &[3, 2]);
    let weights = simple_head(false)
        .weights(&Var::constant(x.clone()))
        .unwrap();
    // Scores are x x^T / sqrt(2); compare with a direct calculation.
    let scores = x.matmul(&x.transpose(0, 1).unwrap()).unwrap();
    for row in 0..3 {
        let s: Vec<f64> = (0..3)
            .map(|j| scores.get(&[row, j]).unwrap() / 2.0_f64.sqrt())
            .collect();
        let total: f64 = s.iter().map(|v| v.exp()).sum();
        for (j, score) in s.iter().enumerate() {
            let expected = score.exp() / total;
            let found = weights.value().get(&[row, j]).unwrap();
            assert!((found - expected).abs() < 1e-15, "[{row}, {j}]");
        }
    }
}

#[test]
fn a_causal_head_never_looks_ahead() {
    let head = simple_head(true);
    let before = matrix(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0], &[3, 2]);
    let after = matrix(&[1.0, 0.0, 0.0, 2.0, -5.0, 9.0], &[3, 2]);
    let a = head
        .forward(&Var::constant(before))
        .unwrap()
        .value()
        .to_vec();
    let b = head
        .forward(&Var::constant(after))
        .unwrap()
        .value()
        .to_vec();
    assert_eq!(a[..4], b[..4]); // rows 0 and 1 are bit-identical
    assert_ne!(a[4..], b[4..]);
    let open = simple_head(false);
    let c = open.forward(&Var::constant(matrix(
        &[1.0, 0.0, 0.0, 2.0, -5.0, 9.0],
        &[3, 2],
    )));
    assert_ne!(c.unwrap().value().to_vec()[..2], b[..2]);
}

#[test]
fn head_gradients_match_finite_differences() {
    let head = Head::from_tensors(
        mixed(&[3, 2]),
        mixed(&[3, 2]).mul_scalar(0.5),
        mixed(&[3, 2]),
        true,
    )
    .unwrap();
    let x = Var::new(mixed(&[4, 3]).mul_scalar(0.3));
    let mut variables = vec![x.clone()];
    variables.extend(head.parameters());
    check_gradients("head", &variables, || weighted_sum(&head.forward(&x)?));
}

#[test]
fn adding_projected_heads_equals_one_projection_of_their_concatenation() {
    let mut random = Random::new(4);
    let heads = vec![
        Head::new(4, 2, true, &mut random).unwrap(),
        Head::new(4, 2, true, &mut random).unwrap(),
    ];
    let (o1, o2) = (mixed(&[2, 4]), mixed(&[2, 4]).mul_scalar(-0.5));
    let x = Var::constant(mixed(&[3, 4]));
    let h1 = heads[0].forward(&x).unwrap().value().to_vec();
    let h2 = heads[1].forward(&x).unwrap().value().to_vec();
    // Concatenate the [3, 2] outputs into [3, 4] and stack o1 over o2.
    let rows: Vec<f64> = (0..3)
        .flat_map(|r| [h1[2 * r], h1[2 * r + 1], h2[2 * r], h2[2 * r + 1]])
        .collect();
    let concatenated = matrix(&rows, &[3, 4]);
    let stacked = matrix(&[o1.to_vec(), o2.to_vec()].concat(), &[4, 4]);
    let expected = concatenated.matmul(&stacked).unwrap().to_vec();
    let attention = MultiHeadAttention::from_parts(heads, vec![o1, o2]).unwrap();
    let found = attention.forward(&x).unwrap().value().to_vec();
    for (f, e) in found.iter().zip(&expected) {
        assert!((f - e).abs() < 1e-14, "{found:?} vs {expected:?}");
    }
    assert_eq!(attention.parameter_count(), 2 * (3 * 8 + 8));
}

#[test]
fn head_counts_must_divide_the_width() {
    let mut random = Random::new(1);
    assert!(MultiHeadAttention::new(6, 4, true, &mut random).is_err());
    let none = MultiHeadAttention::new(6, 0, true, &mut random).err();
    assert_eq!(none, Some(NnError::Zero { what: "heads" }));
    let attention = MultiHeadAttention::new(6, 3, true, &mut random).unwrap();
    assert_eq!(attention.describe(), "Attention 6 wide, 3 heads");
    assert_eq!(attention.heads().len(), 3);
}

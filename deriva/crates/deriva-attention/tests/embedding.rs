//! Row selection, embeddings and position codes.

mod support;

use deriva_attention::{Embedding, select_rows, sinusoidal_positions};
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn table() -> Tensor {
    Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap()
}

#[test]
fn rows_come_out_in_the_order_asked() {
    let rows = select_rows(&Var::constant(table()), &[2, 0, 2]).unwrap();
    assert_eq!(rows.shape(), [3, 2]);
    assert_eq!(rows.value().to_vec(), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
}

#[test]
fn a_repeated_token_collects_the_gradient_of_every_copy() {
    let embedding = Embedding::from_tensor(table());
    embedding
        .forward(&[2, 0, 2])
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    // Row 2 was used twice, row 0 once, row 1 never.
    let grad = embedding.table().grad().unwrap().to_vec();
    assert_eq!(grad, [1.0, 1.0, 0.0, 0.0, 2.0, 2.0]);
}

#[test]
fn selection_gradients_match_finite_differences() {
    let matrix = Var::new(mixed(&[4, 3]));
    check_gradients("select_rows", std::slice::from_ref(&matrix), || {
        weighted_sum(&select_rows(&matrix, &[3, 1, 3, 0])?)
    });
}

#[test]
fn bad_tokens_and_shapes_are_reported() {
    let embedding = Embedding::from_tensor(table());
    let out_of_range = embedding.forward(&[0, 3]).err();
    let expected = NnError::LabelOutOfRange {
        label: 3,
        classes: 3,
    };
    assert_eq!(out_of_range, Some(expected));
    assert_eq!(
        embedding.forward(&[]).err(),
        Some(NnError::Zero { what: "rows" })
    );
    let vector = select_rows(&Var::constant(Tensor::vector(&[1.0])), &[0]).err();
    assert!(matches!(vector, Some(NnError::Shape { .. })));
}

#[test]
fn nan_in_a_chosen_row_stays_visible() {
    let values = vec![f64::NAN, 1.0, 2.0, 3.0];
    let matrix = Var::new(Tensor::from_vec(values, &[2, 2]).unwrap());
    let rows = select_rows(&matrix, &[0, 1]).unwrap();
    assert!(rows.value().to_vec()[0].is_nan());
    rows.try_mul(&rows).unwrap().sum().backward().unwrap();
    assert!(matrix.grad().unwrap().to_vec()[0].is_nan());
}

#[test]
fn position_codes_have_constant_length_and_offset_dot_products() {
    let dim = 8;
    let codes = sinusoidal_positions(20, dim).unwrap();
    let row = |p: usize| codes.select(0, p).unwrap().to_vec();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for p in 0..20 {
        // sin^2 + cos^2 = 1 for each of the dim / 2 pairs.
        assert!((dot(&row(p), &row(p)) - (dim / 2) as f64).abs() < 1e-12);
    }
    // The dot product of two codes depends only on how far apart they are.
    for offset in [1, 3] {
        let first = dot(&row(0), &row(offset));
        for p in 1..(20 - offset) {
            assert!((dot(&row(p), &row(p + offset)) - first).abs() < 1e-12);
        }
    }
}

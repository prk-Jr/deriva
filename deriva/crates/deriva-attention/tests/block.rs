//! Layer normalization and the transformer block.

mod support;

use deriva_attention::{LayerNorm, TransformerBlock};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn every_row_gets_mean_zero_and_variance_close_to_one() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    let x = matrix(&[1.0, 2.0, 3.0, 4.0, -10.0, 0.0, 10.0, 20.0], &[2, 4]);
    let y = norm.forward(&Var::constant(x.clone())).unwrap().value();
    for (row, input) in y.to_vec().chunks(4).zip(x.to_vec().chunks(4)) {
        let mean = input.iter().sum::<f64>() / 4.0;
        let variance = input.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        for (out, v) in row.iter().zip(input) {
            // The direct formula, with sqrt, as a reference.
            let expected = (v - mean) / (variance + 1e-5).sqrt();
            assert!((out - expected).abs() < 1e-14, "{out} vs {expected}");
        }
        assert!(row.iter().sum::<f64>().abs() < 1e-14);
    }
}

#[test]
fn gain_and_shift_are_applied_after_normalizing() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    norm.parameters()[0]
        .set_value(Tensor::vector(&[2.0, 3.0]))
        .unwrap();
    norm.parameters()[1]
        .set_value(Tensor::vector(&[10.0, 20.0]))
        .unwrap();
    let y = norm
        .forward(&Var::constant(matrix(&[1.0, 3.0], &[1, 2])))
        .unwrap();
    // Normalized row: [-1, 1] / sqrt(1 + 1e-5).
    let n = 1.0 / (1.0 + 1e-5_f64).sqrt();
    let expected = [10.0 - 2.0 * n, 20.0 + 3.0 * n];
    for (found, wanted) in y.value().to_vec().iter().zip(expected) {
        assert!((found - wanted).abs() < 1e-14);
    }
}

#[test]
fn a_constant_row_becomes_zeros_thanks_to_epsilon() {
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    let y = norm.forward(&Var::constant(matrix(&[7.0, 7.0, 7.0], &[1, 3])));
    assert_eq!(y.unwrap().value().to_vec(), [0.0, 0.0, 0.0]);
}

#[test]
fn layer_norm_gradients_match_finite_differences() {
    let norm = LayerNorm::new(4, 1e-5).unwrap();
    norm.parameters()[0].set_value(mixed(&[4])).unwrap();
    let x = Var::new(mixed(&[3, 4]));
    let mut variables = vec![x.clone()];
    variables.extend(norm.parameters());
    check_gradients("layer norm", &variables, || {
        weighted_sum(&norm.forward(&x)?)
    });
}

#[test]
fn nan_stays_visible_in_layer_norm() {
    let norm = LayerNorm::new(2, 1e-5).unwrap();
    let x = Var::new(matrix(&[f64::NAN, 1.0, 2.0, 3.0], &[2, 2]));
    let y = norm.forward(&x).unwrap();
    let values = y.value().to_vec();
    assert!(values[0].is_nan() && values[1].is_nan() && values[2].is_finite());
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    assert!(norm.parameters()[0].grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn bad_layer_norm_settings_and_inputs_are_reported() {
    assert_eq!(
        LayerNorm::new(0, 1e-5).err(),
        Some(NnError::Zero { what: "columns" })
    );
    for epsilon in [0.0, -1.0, f64::NAN] {
        assert!(LayerNorm::new(2, epsilon).is_err());
    }
    let norm = LayerNorm::new(3, 1e-5).unwrap();
    assert_eq!(norm.describe(), "LayerNorm 3");
    let wrong = norm.forward(&Var::constant(mixed(&[2, 4]))).err();
    let expected = NnError::Shape {
        op: "layer norm input",
        expected: vec![2, 3],
        actual: vec![2, 4],
    };
    assert_eq!(wrong, Some(expected));
}

fn block() -> TransformerBlock {
    TransformerBlock::new(4, 2, 8, &mut Random::new(3)).unwrap()
}

#[test]
fn with_both_branches_silenced_a_block_is_the_identity() {
    let block = block();
    // Zero the attention output projections and the MLP's last layer.
    let p = block.parameters();
    let silenced = [5, 9, p.len() - 2, p.len() - 1];
    for &i in &silenced {
        p[i].set_value(Tensor::zeros(&p[i].shape()).unwrap())
            .unwrap();
    }
    let x = mixed(&[3, 4]);
    let y = block.forward(&Var::constant(x.clone())).unwrap().value();
    assert_eq!(y, x);
}

#[test]
fn the_mlp_is_not_a_linear_map() {
    let block = block();
    // Silence attention; the MLP's biases start at zero.
    let p = block.parameters();
    for i in [5, 9] {
        p[i].set_value(Tensor::zeros(&p[i].shape()).unwrap())
            .unwrap();
    }
    let x = mixed(&[3, 4]);
    let change = |input: &Tensor| {
        let y = block
            .forward(&Var::constant(input.clone()))
            .unwrap()
            .value();
        y.try_sub(input).unwrap().to_vec()
    };
    // Layer norm is odd: LN(-x) = -LN(x). A linear MLP would make the change
    // odd too; relu must break that.
    let (plus, minus) = (change(&x), change(&x.mul_scalar(-1.0)));
    let gap = plus.iter().zip(&minus).map(|(a, b)| (a + b).abs());
    assert!(gap.fold(0.0, f64::max) > 1e-3);
}

#[test]
fn a_block_keeps_earlier_positions_independent_of_later_ones() {
    let block = block();
    let x = mixed(&[3, 4]);
    let mut changed = x.to_vec();
    changed[8..].copy_from_slice(&[5.0, -4.0, 3.0, -2.0]);
    let a = block.forward(&Var::constant(x)).unwrap().value().to_vec();
    let b = block
        .forward(&Var::constant(matrix(&changed, &[3, 4])))
        .unwrap();
    assert_eq!(a[..8], b.value().to_vec()[..8]);
}

#[test]
fn block_gradients_match_finite_differences() {
    let block = block();
    let x = Var::new(mixed(&[3, 4]));
    let mut variables = vec![x.clone()];
    variables.extend(block.parameters());
    check_gradients("block", &variables, || weighted_sum(&block.forward(&x)?));
}

#[test]
fn a_block_lists_its_parameters_and_describes_itself() {
    let block = block();
    // 2 norms x (4 + 4), 2 heads x (3 x 4 x 2 + 2 x 4), MLP 4x8 + 8 + 8x4 + 4.
    assert_eq!(block.parameter_count(), 16 + 64 + 76);
    assert_eq!(block.parameters().len(), 2 + 8 + 2 + 4);
    assert_eq!(
        block.describe(),
        "Block: Attention 4 wide, 2 heads, MLP 4 -> 8 -> 4"
    );
}

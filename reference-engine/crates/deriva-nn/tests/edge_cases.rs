//! Regression coverage for validation at API boundaries.
use deriva_nn::{Adam, AdamSettings, Init, Linear, NnError, Random, Sgd, SgdSettings};
use deriva_tensor::{Tensor, TensorError, Var};

#[test]
fn initializer_reports_size_overflow_before_sampling() {
    let error = Init::He.sample(usize::MAX, 2, &mut Random::new(1)).err();
    assert!(matches!(
        error,
        Some(NnError::Tensor(TensorError::SizeOverflow { .. }))
    ));
}

#[test]
fn explicit_layers_refuse_empty_dimensions() {
    for shape in [[0, 2], [2, 0]] {
        assert!(
            Linear::from_tensors(
                Tensor::zeros(&shape).unwrap(),
                Tensor::zeros(&[shape[1]]).unwrap()
            )
            .is_err()
        );
    }
}

#[test]
fn optimizers_refuse_computed_parameters_before_updating_anything() {
    let leaf = Var::new(Tensor::scalar(2.0));
    let computed = leaf.mul_scalar(2.0);
    assert!(Sgd::new(vec![leaf.clone(), computed.clone()], SgdSettings::default()).is_err());
    assert!(Adam::new(vec![leaf.clone(), computed], AdamSettings::default()).is_err());
    assert_eq!(leaf.value().item(), Some(2.0));
}

#[test]
fn one_hot_reports_shape_overflow() {
    assert!(deriva_nn::loss::one_hot(&[0, 0], usize::MAX).is_err());
    // The count fits in usize, but that many f64s would not fit in memory.
    assert!(matches!(
        deriva_nn::loss::one_hot(&[0], usize::MAX / 8),
        Err(NnError::Tensor(TensorError::SizeOverflow { .. }))
    ));
}

#[test]
fn splitting_reports_count_overflow() {
    let data = deriva_nn::Dataset::new(Tensor::zeros(&[1, 1]).unwrap(), vec![0], 1).unwrap();
    assert!(data.split(&[usize::MAX, 1], &mut Random::new(1)).is_err());
}

#[test]
fn synthetic_data_reports_shape_overflow() {
    assert!(deriva_nn::synthetic::spirals(usize::MAX, 2, 0.0, &mut Random::new(1)).is_err());
}

#[test]
fn overflowing_standardization_does_not_turn_huge_features_into_zero() {
    let x = Tensor::from_vec(vec![1e308, -1e308], &[2, 1]).unwrap();
    let data = deriva_nn::Dataset::new(x, vec![0, 1], 2).unwrap();
    assert!(deriva_nn::Standardizer::fit(&data).is_err());
}

//! Public model format and inference tests.

use deriva_engine::model::{HiddenActivation, Model, ModelError};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};

fn fixture() -> Model {
    Model::new(
        &[2, 3, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )
    .unwrap()
}

fn bits(model: &Model) -> Vec<Vec<u64>> {
    model
        .parameters()
        .iter()
        .map(|p| p.value().iter().map(f64::to_bits).collect())
        .collect()
}

#[test]
fn round_trip_keeps_bits_and_outputs() {
    let model = fixture();
    let weight = &model.parameters()[0];
    let mut data = weight.value().to_vec();
    data[0] = -0.0;
    weight
        .set_value(Tensor::from_vec(data, &[2, 3]).unwrap())
        .unwrap();
    let encoded = model.to_bytes().unwrap();
    let decoded = Model::from_bytes(&encoded).unwrap();
    assert_eq!(bits(&model), bits(&decoded));
    assert_eq!(decoded.to_bytes().unwrap(), encoded);
    let input = Var::constant(Tensor::from_vec(vec![0.1, 0.2, 0.3, -0.4], &[2, 2]).unwrap());
    let expected = model.forward(&input).unwrap().value();
    let actual = decoded.forward(&input).unwrap().value();
    assert_eq!(actual.shape(), &[2, 2]);
    assert_eq!(actual.to_vec(), expected.to_vec());
}

#[test]
fn v1_header_and_first_weight_have_defined_offsets() {
    let model = fixture();
    let weight = &model.parameters()[0];
    let mut values = weight.value().to_vec();
    values[0] = 1.5;
    weight
        .set_value(Tensor::from_vec(values, &[2, 3]).unwrap())
        .unwrap();
    let bytes = model.to_bytes().unwrap();
    assert_eq!(&bytes[..11], b"DRVAMDL\0\x01\x02\x03");
    assert_eq!(&bytes[11..23], &[2, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(&bytes[23..31], &[0, 0, 0, 0, 0, 0, 248, 63]);
}

#[test]
fn every_activation_round_trips() {
    for activation in [
        HiddenActivation::Identity,
        HiddenActivation::Relu,
        HiddenActivation::Tanh,
        HiddenActivation::Sigmoid,
    ] {
        let model = Model::new(&[1, 2, 2], activation, Init::Xavier, &mut Random::new(8)).unwrap();
        let input = Var::constant(Tensor::from_vec(vec![0.25], &[1, 1]).unwrap());
        let restored = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
        assert_eq!(
            model.forward(&input).unwrap().value(),
            restored.forward(&input).unwrap().value()
        );
    }
}

#[test]
fn invalid_header_version_and_activation_fail_closed() {
    let bytes = fixture().to_bytes().unwrap();
    let mut corrupt = bytes.clone();
    corrupt[0] = b'X';
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::BadHeader)
    ));
    // The magic's last byte counts too.
    corrupt = bytes.clone();
    corrupt[7] = b'X';
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::BadHeader)
    ));
    corrupt = bytes.clone();
    corrupt[8] = 2;
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::UnsupportedVersion(2))
    ));
    corrupt = bytes;
    corrupt[9] = 255;
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::InvalidArchitecture)
    ));
}

#[test]
fn malformed_lengths_and_widths_are_rejected() {
    let bytes = fixture().to_bytes().unwrap();
    for end in 0..bytes.len() {
        assert!(
            Model::from_bytes(&bytes[..end]).is_err(),
            "accepted truncated input at {end}"
        );
    }
    let mut corrupt = bytes.clone();
    corrupt.push(0);
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::Length)
    ));
    for width in [0, u32::MAX, 1 << 20] {
        corrupt = bytes.clone();
        corrupt[11..15].copy_from_slice(&width.to_le_bytes());
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    for count in [1, 18, 255] {
        corrupt = bytes.clone();
        corrupt[10] = count;
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    for width in [usize::MAX, 1 << (usize::BITS - 1)] {
        assert!(matches!(
            Model::new(
                &[width, 2],
                HiddenActivation::Identity,
                Init::Zeros,
                &mut Random::new(0)
            ),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    // The limits themselves are allowed: 17 widths, and exactly 2^20
    // parameters (2^19 weights and 2^19 biases); one more output is not.
    let build = |widths: &[usize]| {
        Model::new(
            widths,
            HiddenActivation::Identity,
            Init::Zeros,
            &mut Random::new(0),
        )
    };
    assert!(build(&[1; 17]).is_ok());
    assert!(build(&[1, 1 << 19]).is_ok());
    assert!(matches!(
        build(&[1, (1 << 19) + 1]),
        Err(ModelError::InvalidArchitecture)
    ));
}

#[test]
fn nonfinite_weights_are_rejected_on_both_sides() {
    let model = fixture();
    let clean = model.to_bytes().unwrap();
    let weight = &model.parameters()[0];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut corrupt = clean.clone();
        corrupt[23..31].copy_from_slice(&value.to_le_bytes());
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::NonFinite)
        ));
        weight
            .set_value(Tensor::full(&[2, 3], value).unwrap())
            .unwrap();
        assert!(matches!(model.to_bytes(), Err(ModelError::NonFinite)));
    }
}

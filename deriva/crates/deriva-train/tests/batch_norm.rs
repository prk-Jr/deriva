//! Batch normalization: batch statistics, running statistics and channels.

use deriva_core::central_difference;
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{BatchNorm, BatchNormSettings, Mode, Phase};

fn matrix(values: &[f64], rows: usize) -> Tensor {
    Tensor::from_vec(values.to_vec(), &[rows, values.len() / rows]).unwrap()
}

fn training() -> Mode {
    let mode = Mode::new();
    mode.set(Phase::Train);
    mode
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{x} vs {y}");
    }
}

const BATCH: [f64; 8] = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];

#[test]
fn training_normalizes_each_column_with_the_batch_statistics() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let y = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    // Column 1: mean 2.5, variance 1.25; column 2 is ten times column 1.
    let first = 1.5 / (1.25_f64 + 1e-5).sqrt();
    let second = 15.0 / (125.0_f64 + 1e-5).sqrt();
    close(
        &y,
        &[
            -first,
            -second,
            -first / 3.0,
            -second / 3.0,
            first / 3.0,
            second / 3.0,
            first,
            second,
        ],
        1e-15,
    );
}

#[test]
fn running_statistics_move_by_the_momentum_with_an_unbiased_variance() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    norm.forward(&Var::new(matrix(&BATCH, 4))).unwrap();
    let stats = norm.stats();
    // 0.9 * 0 + 0.1 * mean; 0.9 * 1 + 0.1 * variance * 4 / 3.
    close(&stats.mean().to_vec(), &[0.25, 2.5], 1e-15);
    close(
        &stats.variance().to_vec(),
        &[0.9 + 0.1 * 1.25 * 4.0 / 3.0, 0.9 + 0.1 * 125.0 * 4.0 / 3.0],
        1e-13,
    );
}

#[test]
fn evaluation_uses_only_the_running_statistics_and_changes_nothing() {
    let mode = Mode::new();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default()).unwrap();
    let before = norm.stats().snapshot();
    let whole = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    let alone = norm
        .forward(&Var::new(matrix(&BATCH[..2], 1)))
        .unwrap()
        .value()
        .to_vec();
    // Mean 0, variance 1: the output is the input over sqrt(1 + eps).
    let scale = (1.0_f64 + 1e-5).sqrt();
    close(&whole[..2], &[1.0 / scale, 10.0 / scale], 1e-15);
    assert_eq!(
        whole[..2],
        alone[..],
        "independent of the rest of the batch"
    );
    assert_eq!(norm.stats().snapshot(), before);
}

#[test]
fn training_outputs_depend_on_the_other_examples() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let whole = norm
        .forward(&Var::new(matrix(&BATCH, 4)))
        .unwrap()
        .value()
        .to_vec();
    let half = norm
        .forward(&Var::new(matrix(&BATCH[..4], 2)))
        .unwrap()
        .value()
        .to_vec();
    assert_ne!(whole[..2], half[..2]);
}

#[test]
fn gradients_through_the_batch_statistics_match_finite_differences() {
    let x = matrix(
        &[
            0.3, -1.2, 2.0, 0.7, -0.4, 1.1, 1.6, 0.2, -0.9, 0.5, 0.8, -1.5,
        ],
        4,
    );
    let weights = matrix(
        &[
            1.0, -2.0, 0.5, 3.0, 1.5, -1.0, 2.0, 0.25, -0.5, 1.0, -3.0, 0.75,
        ],
        4,
    );
    let mode = training();
    let norm = BatchNorm::new(3, &mode, BatchNormSettings::default()).unwrap();
    // The training-mode output never reads the running statistics, so the
    // updates made by every call below do not disturb the check.
    let loss = |t: &Tensor| {
        let y = norm.forward(&Var::new(t.clone())).unwrap();
        y.try_mul(&Var::constant(weights.clone()))
            .unwrap()
            .sum()
            .value()
            .item()
            .unwrap()
    };
    let v = Var::new(x.clone());
    let y = norm.forward(&v).unwrap();
    y.try_mul(&Var::constant(weights.clone()))
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    let values = x.to_vec();
    for (i, &computed) in v.grad().unwrap().to_vec().iter().enumerate() {
        let at = |s: f64| {
            let mut changed = values.clone();
            changed[i] = s;
            loss(&matrix(&changed, 4))
        };
        let estimate = central_difference(at, values[i], 1e-5).unwrap();
        assert!(
            (computed - estimate).abs() < 1e-7,
            "{i}: {computed} vs {estimate}"
        );
    }
    // Each column's gradients sum to 0: shifting a column changes nothing.
    let g = v.grad().unwrap();
    for sum in g.sum_axis(0, false).unwrap().iter() {
        assert!(sum.abs() < 1e-12);
    }
    assert!(norm.gain().grad().is_some() && norm.shift().grad().is_some());
}

#[test]
fn the_channel_layout_equals_normalizing_each_channel_separately() {
    // 2 images, 2 channels of 3 positions each, channels first.
    let rows = [
        1.0, 2.0, 3.0, 10.0, 0.0, -10.0, 4.0, 5.0, 9.0, 20.0, 30.0, 5.0,
    ];
    let norm = BatchNorm::channels(2, 3, &training(), BatchNormSettings::default()).unwrap();
    let y = norm
        .forward(&Var::new(matrix(&rows, 2)))
        .unwrap()
        .value()
        .to_vec();
    for channel in 0..2 {
        let mut values = Vec::new();
        for image in 0..2 {
            values.extend_from_slice(&rows[image * 6 + channel * 3..image * 6 + channel * 3 + 3]);
        }
        let mean = values.iter().sum::<f64>() / 6.0;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 6.0;
        for image in 0..2 {
            for p in 0..3 {
                let at = image * 6 + channel * 3 + p;
                let expected = (rows[at] - mean) / (variance + 1e-5).sqrt();
                assert!(
                    (y[at] - expected).abs() < 1e-14,
                    "image {image}, channel {channel}"
                );
            }
        }
    }
    assert_eq!(norm.describe(), "BatchNorm 2 channels x 3");
}

#[test]
fn one_value_per_channel_in_training_is_an_error() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    assert_eq!(
        norm.forward(&Var::new(matrix(&[1.0, 2.0], 1))).err(),
        Some(NnError::NotEnoughExamples {
            requested: 2,
            available: 1
        })
    );
    let image = BatchNorm::channels(1, 4, &training(), BatchNormSettings::default()).unwrap();
    assert!(
        image
            .forward(&Var::new(matrix(&[1.0, 2.0, 3.0, 4.0], 1)))
            .is_ok()
    );
}

#[test]
fn one_nan_spoils_its_channel_for_every_example_and_the_running_mean() {
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let mut values = BATCH;
    values[2] = f64::NAN;
    let y = norm
        .forward(&Var::new(matrix(&values, 4)))
        .unwrap()
        .value()
        .to_vec();
    assert!(
        y.iter().step_by(2).all(|v| v.is_nan()),
        "column 1 in every row"
    );
    assert!(y.iter().skip(1).step_by(2).all(|v| v.is_finite()));
    assert!(norm.stats().mean().to_vec()[0].is_nan());
}

#[test]
fn the_sqrt_path_agrees_with_part_x_exp_ln_construction() {
    let x = matrix(&[0.3, -1.2, 2.0, 0.7, -0.4, 1.1], 3);
    let norm = BatchNorm::new(2, &training(), BatchNormSettings::default()).unwrap();
    let y = norm.forward(&Var::new(x.clone())).unwrap().value().to_vec();
    let v = Var::constant(x);
    let mean = v.sum_axis(0, true).unwrap().mul_scalar(1.0 / 3.0);
    let centered = v.try_sub(&mean).unwrap();
    let variance = centered
        .try_mul(&centered)
        .unwrap()
        .sum_axis(0, true)
        .unwrap()
        .mul_scalar(1.0 / 3.0);
    let inverse = variance.add_scalar(1e-5).ln().mul_scalar(-0.5).exp();
    let other = centered.try_mul(&inverse).unwrap().value().to_vec();
    close(&y, &other, 1e-14);
}

#[test]
fn invalid_settings_shapes_and_snapshots_are_rejected() {
    let mode = Mode::new();
    let s = BatchNormSettings::default();
    assert!(matches!(
        BatchNorm::new(0, &mode, s),
        Err(NnError::Zero { .. })
    ));
    assert!(matches!(
        BatchNorm::channels(1, 0, &mode, s),
        Err(NnError::Zero { .. })
    ));
    // channels * positions overflows: an error now, not a panic in forward.
    assert!(matches!(
        BatchNorm::channels(2, usize::MAX / 2 + 2, &mode, s),
        Err(NnError::Tensor(
            deriva_tensor::TensorError::SizeOverflow { .. }
        ))
    ));
    for (epsilon, momentum) in [(0.0, 0.1), (f64::NAN, 0.1), (1e-5, 0.0), (1e-5, 1.5)] {
        let bad = BatchNormSettings { epsilon, momentum };
        assert!(matches!(
            BatchNorm::new(2, &mode, bad),
            Err(NnError::InvalidSetting { .. })
        ));
    }
    let norm = BatchNorm::new(2, &mode, s).unwrap();
    assert!(matches!(
        norm.forward(&Var::new(Tensor::zeros(&[2, 3]).unwrap())),
        Err(NnError::Shape {
            op: "batch norm input",
            ..
        })
    ));
    let wrong = (Tensor::zeros(&[3]).unwrap(), Tensor::ones(&[3]).unwrap());
    assert!(matches!(
        norm.stats().restore(wrong),
        Err(NnError::Shape { .. })
    ));
    assert_eq!(norm.parameters().len(), 2);
    assert_eq!(norm.parameter_count(), 4);
}

#[test]
fn a_snapshot_restores_the_running_statistics() {
    let mode = training();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default()).unwrap();
    let saved = norm.stats().snapshot();
    norm.forward(&Var::new(matrix(&BATCH, 4))).unwrap();
    assert_ne!(norm.stats().snapshot(), saved);
    norm.stats().restore(saved.clone()).unwrap();
    assert_eq!(norm.stats().snapshot(), saved);
}

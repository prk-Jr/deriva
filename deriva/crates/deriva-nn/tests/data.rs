//! Datasets: validation, splitting without leaks, and standardizing.

use std::collections::HashSet;

use deriva_nn::synthetic::spirals;
use deriva_nn::{Dataset, NnError, Random, Standardizer};
use deriva_tensor::Tensor;

/// Row `i` is `[i, 2i]` with label `i % 3`.
fn numbered(n: usize) -> Dataset {
    let data = (0..n).flat_map(|i| [i as f64, 2.0 * i as f64]).collect();
    let features = Tensor::from_vec(data, &[n, 2]).unwrap();
    Dataset::new(features, (0..n).map(|i| i % 3).collect(), 3).unwrap()
}

#[test]
fn a_subset_keeps_rows_and_labels_together() {
    let part = numbered(5).subset(&[4, 1, 1]).unwrap();
    assert_eq!(part.features().to_vec(), [4.0, 8.0, 1.0, 2.0, 1.0, 2.0]);
    assert_eq!(part.labels(), [1, 1, 1]);
    assert_eq!((part.examples(), part.width(), part.classes()), (3, 2, 3));
}

#[test]
fn a_split_shuffles_and_shares_no_row() {
    let data = numbered(30);
    let parts = data.split(&[20, 6, 4], &mut Random::new(1)).unwrap();
    let mut seen = Vec::new();
    for (part, size) in parts.iter().zip([20, 6, 4]) {
        assert_eq!(part.examples(), size);
        for row in 0..size {
            let id = part.features().get(&[row, 0]).unwrap();
            assert_eq!(part.labels()[row], id as usize % 3);
            seen.push(id as usize);
        }
    }
    assert_eq!(seen.iter().collect::<HashSet<_>>().len(), 30);
    assert_ne!(seen, (0..30).collect::<Vec<_>>());
    let again = data.split(&[20, 6, 4], &mut Random::new(1)).unwrap();
    assert_eq!(parts, again);
}

#[test]
fn views_are_accepted_as_features() {
    let features = Tensor::arange(6).reshape(&[2, 3]).unwrap();
    let features = features.transpose(0, 1).unwrap();
    let data = Dataset::new(features, vec![0, 1, 0], 2).unwrap();
    assert_eq!(data.subset(&[1]).unwrap().features().to_vec(), [1.0, 4.0]);
}

#[test]
fn unusable_data_is_refused() {
    let make = |shape: &[usize], labels: Vec<usize>, fill: f64| {
        Dataset::new(Tensor::full(shape, fill).unwrap(), labels, 2).err()
    };
    assert!(make(&[2, 1], vec![0, 1], 0.0).is_none());
    assert!(make(&[2], vec![0, 1], 0.0).is_some());
    let empty = NnError::Zero { what: "examples" };
    assert_eq!(make(&[0, 1], vec![], 0.0), Some(empty));
    let count = NnError::LabelCount {
        examples: 2,
        labels: 1,
    };
    assert_eq!(make(&[2, 1], vec![0], 0.0), Some(count));
    let range = NnError::LabelOutOfRange {
        label: 2,
        classes: 2,
    };
    assert_eq!(make(&[2, 1], vec![0, 2], 0.0), Some(range));
    for bad in [f64::NAN, f64::INFINITY] {
        let not_finite = NnError::NotFinite { what: "a feature" };
        assert_eq!(make(&[2, 1], vec![0, 1], bad), Some(not_finite));
    }
    let data = numbered(3);
    assert!(data.subset(&[3]).is_err());
    assert!(data.subset(&[usize::MAX]).is_err());
    assert!(data.subset(&[]).is_err());
    assert!(data.split(&[2, 2], &mut Random::new(1)).is_err());
    assert!(data.split(&[3, 0], &mut Random::new(1)).is_err());
}

#[test]
fn a_standardizer_uses_only_what_it_was_fitted_on() {
    let train = numbered(5);
    let scaler = Standardizer::fit(&train).unwrap();
    let x = scaler.apply(&train).unwrap().features().clone();
    let mean = x.mean_axis(0, false).unwrap().to_vec();
    let variance = x.map(|v| v * v).mean_axis(0, false).unwrap().to_vec();
    assert!(mean.iter().all(|m| m.abs() < 1e-12));
    assert!(variance.iter().all(|v| (v - 1.0).abs() < 1e-12));
    // Training mean 2 and variance 2 for the first feature.
    let other = Dataset::new(Tensor::full(&[1, 2], 12.0).unwrap(), vec![0], 3).unwrap();
    let scaled = scaler.apply(&other).unwrap().features().to_vec();
    assert!((scaled[0] - 10.0 / 2_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn a_constant_feature_becomes_zero_and_not_nan() {
    let data = Dataset::new(Tensor::full(&[7, 1], 0.1).unwrap(), vec![0; 7], 1).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    assert!(scaled.features().iter().all(|x| x.abs() < 1e-12));
    // A tiny spread around a mean of zero is still a spread, not a constant.
    let tiny = Tensor::from_vec(vec![1e-13, -1e-13], &[2, 1]).unwrap();
    let data = Dataset::new(tiny, vec![0, 1], 2).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    assert_eq!(scaled.features().to_vec(), [1.0, -1.0]);
    // A small spread around a large mean is a spread too.
    let offset = Tensor::from_vec(vec![1000.0, 1000.5, 999.5], &[3, 1]).unwrap();
    let data = Dataset::new(offset, vec![0; 3], 1).unwrap();
    let scaled = Standardizer::fit(&data).unwrap().apply(&data).unwrap();
    let variance = scaled.features().map(|x| x * x).mean().unwrap();
    assert!((variance - 1.0).abs() < 1e-12, "{variance}");
    let wide = numbered(2);
    assert!(Standardizer::fit(&data).unwrap().apply(&wide).is_err());
}

#[test]
fn spirals_are_balanced_and_lie_on_their_arms() {
    let data = spirals(10, 3, 0.0, &mut Random::new(1)).unwrap();
    assert_eq!((data.examples(), data.width(), data.classes()), (30, 2, 3));
    for class in 0..3 {
        assert_eq!(data.labels().iter().filter(|&&l| l == class).count(), 10);
    }
    // Point 0 of arm 0: radius 0.05 at angle 0.2.
    let first = data.subset(&[0]).unwrap().features().to_vec();
    assert!((first[0] - 0.05 * 0.2_f64.cos()).abs() < 1e-12);
    assert!((first[1] - 0.05 * 0.2_f64.sin()).abs() < 1e-12);
    // The last point of arm 1 has radius 0.95 and starts a third of a turn on.
    let last = data.subset(&[19]).unwrap().features().to_vec();
    let angle = std::f64::consts::TAU / 3.0 + 4.0 * 0.95;
    assert!((last[0] - 0.95 * angle.cos()).abs() < 1e-12);
    assert!((last[1] - 0.95 * angle.sin()).abs() < 1e-12);
}

#[test]
fn noise_moves_points_by_about_its_size() {
    let make = |noise| spirals(1000, 2, noise, &mut Random::new(1)).unwrap();
    let moved = make(0.1).features().try_sub(make(0.0).features()).unwrap();
    let variance = moved.map(|x| x * x).mean().unwrap();
    assert!((variance - 0.01).abs() < 0.001, "variance {variance}");
    assert!(spirals(0, 2, 0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 0, 0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 2, -0.1, &mut Random::new(1)).is_err());
    assert!(spirals(5, 2, f64::NAN, &mut Random::new(1)).is_err());
}

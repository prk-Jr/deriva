//! The tabular model file: scaler, classes and the Part VII archive.

mod support;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::{Scaler, TabularModel};
use deriva_nn::{Dataset, Init, NnError, Random, Standardizer};
use deriva_tensor::Tensor;
use support::{bits, every_prefix_fails, names};

fn data() -> Dataset {
    let values = vec![
        5.1, 3.5, 1.4, 7.0, 3.2, 4.7, 6.3, 3.3, 6.0, 4.9, 3.0, 1.4, 5.8, 2.7, 5.1,
    ];
    let features = Tensor::from_vec(values, &[5, 3]).unwrap();
    Dataset::new(features, vec![0, 1, 2, 0, 2], 3).unwrap()
}

fn model() -> TabularModel {
    let scaler = Scaler::fit(&data()).unwrap();
    let mut random = Random::new(7);
    let mlp = Model::new(
        &[3, 4, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut random,
    )
    .unwrap();
    TabularModel::new(names(&["a", "b", "c"]), scaler, mlp).unwrap()
}

#[test]
fn the_scaler_matches_part_four_bit_for_bit() {
    let mut features = data().features().to_vec();
    features[2] = 1e-3; // an awkward column
    let with_constant: Vec<f64> = features
        .chunks(3)
        .flat_map(|row| [row[0], row[1], 2.5])
        .collect();
    for values in [features, with_constant] {
        let set = Dataset::new(Tensor::from_vec(values, &[5, 3]).unwrap(), vec![0; 5], 1).unwrap();
        let ours = Scaler::fit(&set).unwrap().apply(&set).unwrap();
        let theirs = Standardizer::fit(&set).unwrap().apply(&set).unwrap();
        assert_eq!(bits(ours.features()), bits(theirs.features()));
    }
}

#[test]
fn saved_statistics_rebuild_the_same_scaler() {
    let scaler = Scaler::fit(&data()).unwrap();
    let rebuilt = Scaler::from_parts(scaler.mean(), scaler.std()).unwrap();
    assert_eq!(rebuilt, scaler);
    assert_eq!(scaler.width(), 3);
    let wrong = Tensor::zeros(&[2, 4]).unwrap();
    assert!(matches!(
        scaler.apply_features(&wrong),
        Err(NnError::Shape { .. })
    ));
    assert!(matches!(
        scaler.apply_features(&Tensor::zeros(&[3]).unwrap()),
        Err(NnError::Shape { .. })
    ));
}

#[test]
fn bad_statistics_are_refused() {
    let cases = [
        (vec![], vec![]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![f64::NAN], vec![1.0]),
        (vec![0.0], vec![f64::INFINITY]),
        (vec![0.0], vec![0.0]),
        (vec![0.0], vec![-1.0]),
    ];
    for (mean, std) in cases {
        assert!(
            Scaler::from_parts(mean.clone(), std.clone()).is_err(),
            "{mean:?} {std:?}"
        );
    }
    assert!(Scaler::from_parts(vec![0.0], vec![1e-300]).is_ok());
    for (mean, std) in [(vec![0.0, 1.0], vec![1.0]), (vec![0.0], vec![1.0, 1.0])] {
        assert!(matches!(
            Scaler::from_parts(mean, std),
            Err(NnError::Shape { .. })
        ));
    }
}

#[test]
fn a_reloaded_model_gives_bit_identical_scores() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let loaded = TabularModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.classes(), original.classes());
    assert_eq!(loaded.scaler(), original.scaler());
    let rows = data().features().clone();
    let (before, after) = (
        original.scores(&rows).unwrap(),
        loaded.scores(&rows).unwrap(),
    );
    assert_eq!(before.shape(), [5, 3]);
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(
        original.predict(&rows).unwrap(),
        loaded.predict(&rows).unwrap()
    );
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
}

#[test]
fn the_part_seven_archive_is_stored_unchanged() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let archive = original.model().to_bytes().unwrap();
    assert!(bytes.ends_with(&archive));
    // Header, three short class names, three means and deviations, the
    // archive's length and the archive.
    let classes = 4 + 3 * (4 + 1);
    let scaler = 4 + 2 * 3 * 8;
    assert_eq!(bytes.len(), 11 + classes + scaler + 4 + archive.len());
}

#[test]
fn damaged_files_are_refused() {
    let bytes = model().to_bytes().unwrap();
    every_prefix_fails(&bytes, TabularModel::from_bytes);
    let mut long = bytes.clone();
    long.push(0);
    assert!(matches!(
        TabularModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(1))
    ));
    let mut image = bytes.clone();
    image[10] = 2;
    assert!(matches!(
        TabularModel::from_bytes(&image),
        Err(ArchiveError::WrongKind { .. })
    ));
    // The first mean is the eight bytes after the class names and count.
    let first_mean = 11 + 4 + 3 * 5 + 4;
    let mut nan = bytes.clone();
    nan[first_mean..first_mean + 8].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(matches!(
        TabularModel::from_bytes(&nan),
        Err(ArchiveError::NonFinite { .. })
    ));
    let mut negative = bytes.clone();
    let first_std = first_mean + 3 * 8;
    negative[first_std..first_std + 8].copy_from_slice(&(-1.0_f64).to_le_bytes());
    assert!(matches!(
        TabularModel::from_bytes(&negative),
        Err(ArchiveError::Network(NnError::InvalidSetting { .. }))
    ));
    let mut archive = bytes.clone();
    let magic_of_archive = bytes.len() - model().model().to_bytes().unwrap().len();
    archive[magic_of_archive] = b'X';
    assert!(matches!(
        TabularModel::from_bytes(&archive),
        Err(ArchiveError::Model(_))
    ));
}

#[test]
fn pieces_that_do_not_fit_are_refused() {
    let scaler = Scaler::fit(&data()).unwrap();
    let mut random = Random::new(1);
    let mut mlp = |widths: &[usize]| {
        Model::new(widths, HiddenActivation::Relu, Init::He, &mut random).unwrap()
    };
    let error = TabularModel::new(names(&["a", "b", "c"]), scaler.clone(), mlp(&[4, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "the network takes 4 inputs, the scaler has 3 features"
    );
    let error = TabularModel::new(names(&["a", "b"]), scaler.clone(), mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "the network gives 3 scores for 2 classes"
    );
    let error = TabularModel::new(names(&["a", "a", "c"]), scaler.clone(), mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "class name \"a\" is empty or repeated"
    );
    let error = TabularModel::new(names(&["a", "", "c"]), scaler.clone(), mlp(&[3, 3])).err();
    assert!(error.is_some());
    let error = TabularModel::new(vec![], scaler, mlp(&[3, 3])).err();
    assert_eq!(
        error.unwrap().to_string(),
        "0 classes; a model needs between 1 and 4096"
    );
}

#[test]
fn a_file_with_no_features_is_refused() {
    let mut writer = Writer::new(Kind::Tabular);
    writer.size("classes", 1).unwrap();
    writer.text("a class name", "a").unwrap();
    writer.size("features", 0).unwrap();
    let error = TabularModel::from_bytes(&writer.finish()).err().unwrap();
    assert_eq!(error.to_string(), "a scaler without features");
}

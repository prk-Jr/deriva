//! Iris capstone: the parser, the split and the saved-model round trip.

#[path = "../examples/support/iris.rs"]
mod iris;

use std::fs;
use std::path::PathBuf;

use deriva_engine::model::{HiddenActivation, Model, ModelError};
use deriva_nn::{Dataset, Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};
use iris::{DataError, StoreError};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const ROW: &str = "5.1,3.5,1.4,0.2,Iris-setosa";

fn error(text: &str) -> DataError {
    iris::parse(text).expect_err("the text has an invalid row")
}

#[test]
fn the_shipped_file_has_150_rows_in_three_equal_classes() {
    let data = iris::parse(&fs::read_to_string(DATA).unwrap()).unwrap();
    assert_eq!(data.examples(), 150);
    assert_eq!(data.width(), 4);
    assert_eq!(iris::class_counts(&data), [50, 50, 50]);
    assert_eq!(data.features().to_vec()[..4], [5.1, 3.5, 1.4, 0.2]);
    assert_eq!(data.labels()[0], 0);
    assert_eq!(data.labels()[149], 2);
}

#[test]
fn accepts_windows_line_endings_and_trailing_blank_lines() {
    let text = format!("{ROW}\r\n6.3,3.3,6.0,2.5,Iris-virginica\r\n\r\n\n");
    let data = iris::parse(&text).unwrap();
    assert_eq!(data.labels(), [0, 2]);
    assert_eq!(iris::parse(ROW).unwrap().examples(), 1);
}

#[test]
fn rejects_a_row_with_a_missing_or_extra_field() {
    let missing = format!("{ROW}\n4.9,3.0,1.4,Iris-setosa\n");
    assert_eq!(error(&missing), DataError::Fields { line: 2, found: 4 });
    assert_eq!(
        error(&missing).to_string(),
        "line 2: expected 5 fields, found 4"
    );
    let extra = format!("{ROW},1.0\n");
    assert_eq!(error(&extra), DataError::Fields { line: 1, found: 6 });
    // Empty fields count too: a trailing or doubled comma is not ignored.
    let trailing = format!("{ROW},");
    assert_eq!(error(&trailing), DataError::Fields { line: 1, found: 6 });
    let doubled = "5.1,3.5,,1.4,0.2,Iris-setosa";
    assert_eq!(error(doubled), DataError::Fields { line: 1, found: 6 });
}

#[test]
fn rejects_a_measurement_that_is_not_a_number() {
    let text = format!("{ROW}\n{ROW}\n4.9,3.0,x,0.2,Iris-setosa\n");
    let expected = DataError::Number {
        line: 3,
        field: 3,
        text: "x".into(),
    };
    assert_eq!(error(&text), expected);
    let spaced = DataError::Number {
        line: 1,
        field: 2,
        text: " 3.5".into(),
    };
    assert_eq!(error("5.1, 3.5,1.4,0.2,Iris-setosa"), spaced);
}

#[test]
fn rejects_nan_and_infinite_measurements() {
    let nan = "NaN,3.5,1.4,0.2,Iris-setosa";
    assert_eq!(error(nan), DataError::NotFinite { line: 1, field: 1 });
    let infinite = format!("{ROW}\n5.1,3.5,1.4,inf,Iris-setosa");
    assert_eq!(error(&infinite), DataError::NotFinite { line: 2, field: 4 });
}

#[test]
fn rejects_an_unknown_species() {
    let text = "5.1,3.5,1.4,0.2,setosa";
    let expected = DataError::Species {
        line: 1,
        name: "setosa".into(),
    };
    assert_eq!(error(text), expected);
    // Names match exactly: no case folding, no trimming.
    let spaced = DataError::Species {
        line: 1,
        name: "Iris-setosa ".into(),
    };
    assert_eq!(error("5.1,3.5,1.4,0.2,Iris-setosa "), spaced);
    assert!(matches!(
        error("5.1,3.5,1.4,0.2,iris-setosa"),
        DataError::Species { .. }
    ));
}

#[test]
fn rejects_a_header_a_blank_line_between_rows_and_empty_text() {
    let header = format!("sepal_length,sepal_width,petal_length,petal_width,species\n{ROW}");
    let expected = DataError::Number {
        line: 1,
        field: 1,
        text: "sepal_length".into(),
    };
    assert_eq!(error(&header), expected);
    assert_eq!(
        error(&format!("{ROW}\n\n{ROW}")),
        DataError::BlankLine { line: 2 }
    );
    assert_eq!(error(&format!("\n{ROW}")), DataError::BlankLine { line: 1 });
    assert_eq!(error(""), DataError::Empty);
    assert_eq!(error("\n\n"), DataError::Empty);
}

/// Twenty rows whose only feature is the row's own index.
fn tagged() -> Dataset {
    let tags = (0..20).map(f64::from).collect();
    let labels = (0..20).map(|row| row % 3).collect();
    Dataset::new(Tensor::from_vec(tags, &[20, 1]).unwrap(), labels, 3).unwrap()
}

fn tags(data: &Dataset) -> Vec<usize> {
    data.features().iter().map(|tag| tag as usize).collect()
}

#[test]
fn the_split_is_disjoint_complete_and_repeatable() {
    let data = tagged();
    let (train, validation) = iris::split(&data, 5, 1936).unwrap();
    assert_eq!((train.examples(), validation.examples()), (15, 5));
    let mut all = [tags(&train), tags(&validation)].concat();
    all.sort_unstable();
    assert_eq!(all, (0..20).collect::<Vec<_>>());

    let (again, repeated) = iris::split(&data, 5, 1936).unwrap();
    assert_eq!(
        (tags(&again), tags(&repeated)),
        (tags(&train), tags(&validation))
    );
    let (_, other) = iris::split(&data, 5, 1937).unwrap();
    assert_ne!(tags(&other), tags(&validation));
}

#[test]
fn the_split_rejects_impossible_sizes() {
    let data = tagged();
    let too_many = iris::split(&data, 21, 1).unwrap_err();
    let expected = NnError::NotEnoughExamples {
        requested: 21,
        available: 20,
    };
    assert_eq!(too_many.to_string(), expected.to_string());
    assert!(matches!(
        iris::split(&data, 20, 1),
        Err(NnError::Zero { .. })
    ));
    assert!(matches!(
        iris::split(&data, 0, 1),
        Err(NnError::Zero { .. })
    ));
}

/// A file name no other test or process uses.
fn temporary(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("deriva-iris-test-{}-{name}", std::process::id()))
}

#[test]
fn a_saved_model_reloads_with_the_same_bytes_and_logits() {
    let model = Model::new(
        &[4, 8, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )
    .unwrap();
    let path = temporary("round-trip");
    let size = iris::save(&model, &path).unwrap();
    let loaded = iris::load(&path);
    fs::remove_file(&path).unwrap();
    let loaded = loaded.unwrap();

    assert_eq!(size, 11 + 4 * 3 + 8 * (4 * 8 + 8 + 8 * 3 + 3));
    assert_eq!(loaded.to_bytes().unwrap(), model.to_bytes().unwrap());
    let data = iris::parse(&fs::read_to_string(DATA).unwrap()).unwrap();
    let input = Var::constant(data.features().clone());
    let bits = |model: &Model| -> Vec<u64> {
        let logits = model.forward(&input).unwrap().value();
        logits.iter().map(f64::to_bits).collect()
    };
    assert_eq!(bits(&loaded), bits(&model));
}

#[test]
fn loading_reports_a_missing_file_and_a_corrupt_archive() {
    let missing = temporary("missing");
    assert!(matches!(iris::load(&missing), Err(StoreError::Io(_))));

    let corrupt = temporary("corrupt");
    fs::write(&corrupt, b"not a model").unwrap();
    let result = iris::load(&corrupt);
    fs::remove_file(&corrupt).unwrap();
    assert!(matches!(
        result,
        Err(StoreError::Model(ModelError::BadHeader))
    ));
}

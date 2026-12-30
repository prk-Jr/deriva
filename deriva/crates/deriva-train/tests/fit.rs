//! Why a training loop must switch the mode, and `fit_with_mode`.

use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Linear, Random, Sequential,
    fit,
};
use deriva_train::{Dropout, Mode, Phase, RunSettings, fit_with_mode};

fn data() -> Dataset {
    deriva_nn::synthetic::spirals(20, 3, 0.1, &mut Random::new(1)).unwrap()
}

/// A small MLP, optionally with dropout after its hidden layer.
fn model(mode: &Mode, rate: Option<f64>) -> Sequential {
    let mut random = Random::new(5);
    let mut layers: Vec<Box<dyn Layer>> = vec![
        Box::new(Linear::new(2, 16, Init::He, &mut random).unwrap()),
        Box::new(Activation::Relu),
    ];
    if let Some(rate) = rate {
        layers.push(Box::new(Dropout::new(rate, mode, 11).unwrap()));
    }
    layers.push(Box::new(Linear::new(16, 3, Init::He, &mut random).unwrap()));
    Sequential::new(layers)
}

fn adam(model: &Sequential) -> Adam {
    Adam::new(model.parameters(), AdamSettings::default()).unwrap()
}

const SETTINGS: FitSettings = FitSettings {
    epochs: 3,
    batch_size: 10,
    patience: None,
};

#[test]
fn part_iv_fit_with_the_default_mode_silently_trains_without_dropout() {
    let data = data();
    let mode = Mode::new();
    let (with, without) = (model(&mode, Some(0.5)), model(&mode, None));
    let a = fit(
        &with,
        &mut adam(&with),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    let b = fit(
        &without,
        &mut adam(&without),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    // The dropout layer never dropped anything: identical runs, no error.
    assert_eq!(a, b);
}

#[test]
fn part_iv_fit_with_the_mode_set_to_train_also_evaluates_with_dropout() {
    let data = data();
    let mode = Mode::new();
    mode.set(Phase::Train);
    let net = model(&mode, Some(0.5));
    fit(
        &net,
        &mut adam(&net),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    let first = deriva_nn::evaluate(&net, &data).unwrap();
    let second = deriva_nn::evaluate(&net, &data).unwrap();
    assert_ne!(first, second, "every evaluation draws new masks");
}

#[test]
fn fit_with_mode_trains_with_dropout_and_evaluates_without() {
    let data = data();
    let mode = Mode::new();
    let (with, without) = (model(&mode, Some(0.5)), model(&mode, None));
    let settings = RunSettings {
        epochs: 3,
        batch_size: 10,
    };
    let a = fit_with_mode(
        &with,
        &mut adam(&with),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    )
    .unwrap();
    let b = fit_with_mode(
        &without,
        &mut adam(&without),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    )
    .unwrap();
    assert_eq!(a.len(), 3);
    assert_ne!(
        a[0].train_loss, b[0].train_loss,
        "dropout acted in training"
    );
    assert_eq!(mode.phase(), Phase::Eval);
    // Evaluation after training is deterministic, and it is what the last
    // record reports: the record was measured in evaluation mode too.
    let once = deriva_nn::evaluate(&with, &data).unwrap();
    assert_eq!(once, deriva_nn::evaluate(&with, &data).unwrap());
    assert_eq!(a[2].validation, once);
}

#[test]
fn an_enormous_epoch_count_is_not_allocated_up_front() {
    let data = data();
    let mode = Mode::new();
    let net = model(&mode, None);
    // Batch size 0 stops the first epoch; usize::MAX epochs must not panic
    // by reserving room for that many records first.
    let settings = RunSettings {
        epochs: usize::MAX,
        batch_size: 0,
    };
    let result = fit_with_mode(
        &net,
        &mut adam(&net),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    );
    assert!(matches!(result, Err(deriva_nn::NnError::Zero { .. })));
}

#[test]
fn fit_with_mode_restores_the_phase_after_an_error() {
    let data = data();
    let mode = Mode::new();
    let net = model(&mode, Some(0.5));
    let settings = RunSettings {
        epochs: 1,
        batch_size: 0,
    };
    assert!(
        fit_with_mode(
            &net,
            &mut adam(&net),
            &mode,
            &data,
            &data,
            settings,
            &mut Random::new(2)
        )
        .is_err()
    );
    assert_eq!(mode.phase(), Phase::Eval);
}

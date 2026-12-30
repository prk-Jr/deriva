//! Modes and inverted dropout.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{Dropout, Mode, Phase};

fn ones(rows: usize, columns: usize) -> Var {
    Var::new(Tensor::ones(&[rows, columns]).unwrap())
}

#[test]
fn a_new_mode_evaluates_and_scopes_restore_the_previous_phase() {
    let mode = Mode::new();
    assert_eq!(mode.phase(), Phase::Eval);
    let seen = mode.training(|| mode.phase());
    assert_eq!((seen, mode.phase()), (Phase::Train, Phase::Eval));
    mode.set(Phase::Train);
    let inner = mode.evaluating(|| mode.training(|| mode.phase()));
    assert_eq!((inner, mode.phase()), (Phase::Train, Phase::Train));
}

#[test]
fn the_phase_is_restored_after_an_error_and_after_a_panic() {
    let mode = Mode::new();
    let result: Result<(), &str> = mode.training(|| Err("stopped early"));
    assert!(result.is_err());
    assert_eq!(mode.phase(), Phase::Eval);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        mode.training(|| panic!("inside training"))
    }));
    assert!(panicked.is_err());
    assert_eq!(mode.phase(), Phase::Eval);
}

#[test]
fn clones_share_one_phase() {
    let mode = Mode::new();
    let layer_copy = mode.clone();
    mode.set(Phase::Train);
    assert_eq!(layer_copy.phase(), Phase::Train);
}

#[test]
fn evaluation_and_rate_zero_return_the_input_node_itself() {
    let mode = Mode::new();
    let x = ones(2, 3);
    let dropout = Dropout::new(0.5, &mode, 1).unwrap();
    let y = dropout.forward(&x).unwrap();
    assert!(y.is_leaf() && y.value() == x.value());
    let none = Dropout::new(0.0, &mode, 1).unwrap();
    mode.set(Phase::Train);
    assert_eq!(none.forward(&x).unwrap().value(), x.value());
}

#[test]
fn training_keeps_scaled_survivors_and_zeros_and_the_gradient_follows_the_mask() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.5, &mode, 3).unwrap();
    let x = ones(4, 6);
    let y = dropout.forward(&x).unwrap();
    let values = y.value().to_vec();
    assert!(values.iter().all(|&v| v == 0.0 || v == 2.0));
    assert!(values.contains(&0.0) && values.contains(&2.0));
    y.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), values, "d(x * mask)/dx = mask");
}

#[test]
fn the_mean_is_preserved_on_average() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.3, &mode, 7).unwrap();
    let y = dropout.forward(&ones(200, 100)).unwrap();
    let mean = y.value().mean().unwrap();
    // 20,000 elements of variance 0.3 / 0.7: standard error about 0.0046.
    assert!((mean - 1.0).abs() < 0.02, "mean {mean}");
}

#[test]
fn the_same_seed_gives_the_same_masks_and_calls_give_new_ones() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let (a, b) = (
        Dropout::new(0.5, &mode, 9).unwrap(),
        Dropout::new(0.5, &mode, 9).unwrap(),
    );
    let x = ones(3, 5);
    let first = a.forward(&x).unwrap().value();
    assert_eq!(first, b.forward(&x).unwrap().value());
    assert_ne!(first, a.forward(&x).unwrap().value());
}

#[test]
fn nan_stays_visible_whether_kept_or_dropped() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.5, &mode, 3).unwrap();
    let x = Var::new(Tensor::full(&[4, 6], f64::NAN).unwrap());
    assert!(dropout.forward(&x).unwrap().value().iter().all(f64::is_nan));
}

#[test]
fn invalid_rates_are_rejected_and_dropout_has_no_parameters() {
    let mode = Mode::new();
    for rate in [1.0, -0.1, f64::NAN] {
        assert!(matches!(
            Dropout::new(rate, &mode, 1),
            Err(NnError::InvalidSetting { .. })
        ));
    }
    let dropout = Dropout::new(0.25, &mode, 1).unwrap();
    assert!(dropout.parameters().is_empty());
    assert_eq!(dropout.describe(), "Dropout 0.25");
}

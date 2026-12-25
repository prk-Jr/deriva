//! Metrics, batches, evaluation, early stopping and failures.

use std::cell::{Cell, RefCell};

use deriva_nn::metrics::{accuracy, confusion_matrix, predictions};
use deriva_nn::{
    Activation, Dataset, FitSettings, Init, Layer, Linear, NnError, Optimizer, Random, Sequential,
    Sgd, SgdSettings, evaluate, fit, train_epoch,
};
use deriva_tensor::{Tensor, Var};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

/// One feature; class 1 exactly when it is positive.
fn signs(n: usize) -> Dataset {
    let xs: Vec<f64> = (0..n).map(|i| i as f64 - n as f64 / 2.0 + 0.5).collect();
    let labels = xs.iter().map(|&x| usize::from(x > 0.0)).collect();
    Dataset::new(matrix(&xs, &[n, 1]), labels, 2).unwrap()
}

fn sgd(model: &dyn Layer, learning_rate: f64) -> Sgd {
    let settings = SgdSettings {
        learning_rate,
        ..SgdSettings::default()
    };
    Sgd::new(model.parameters(), settings).unwrap()
}

fn zero_model() -> Linear {
    let zeros = |shape: &[usize]| Tensor::zeros(shape).unwrap();
    Linear::from_tensors(zeros(&[1, 2]), zeros(&[2])).unwrap()
}

/// Counts updates and passes them on.
struct Counting<'a> {
    inner: Sgd,
    steps: &'a Cell<usize>,
}

impl Optimizer for Counting<'_> {
    fn parameters(&self) -> &[Var] {
        self.inner.parameters()
    }

    fn step(&mut self) -> Result<(), NnError> {
        self.steps.set(self.steps.get() + 1);
        self.inner.step()
    }
}

/// Remembers every batch it is given.
struct Recording {
    inner: Linear,
    batches: RefCell<Vec<Vec<f64>>>,
}

impl Layer for Recording {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.batches.borrow_mut().push(input.value().to_vec());
        self.inner.forward(input)
    }

    fn parameters(&self) -> Vec<Var> {
        self.inner.parameters()
    }

    fn describe(&self) -> String {
        "Recording".into()
    }
}

#[test]
fn predictions_pick_the_largest_score() {
    let scores = matrix(&[1.0, 3.0, 2.0, -5.0, -9.0, -5.0], &[2, 3]);
    assert_eq!(predictions(&scores).unwrap(), [1, 0]); // a tie goes to the first
    for nan_at in 0..3 {
        let mut values = [1.0, 2.0, 3.0];
        values[nan_at] = f64::NAN;
        assert!(predictions(&matrix(&values, &[1, 3])).is_err());
    }
    assert!(predictions(&Tensor::vector(&[1.0])).is_err());
    assert!(predictions(&Tensor::zeros(&[2, 0]).unwrap()).is_err());
}

#[test]
fn accuracy_and_confusion_count_the_same_mistakes() {
    let (predicted, labels) = ([0, 1, 1, 2], [0, 1, 2, 2]);
    assert_eq!(accuracy(&predicted, &labels).unwrap(), 0.75);
    let counts = confusion_matrix(&predicted, &labels, 3).unwrap();
    assert_eq!(counts, [[1, 0, 0], [0, 1, 0], [0, 1, 1]]);
    assert!(confusion_matrix(&predicted, &labels, 2).is_err());
    assert!(accuracy(&[0], &[0, 1]).is_err());
    assert!(accuracy(&[], &[]).is_err());
}

#[test]
fn an_epoch_uses_every_example_once_in_shuffled_batches() {
    let model = Recording {
        inner: zero_model(),
        batches: RefCell::new(Vec::new()),
    };
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let data = signs(10);
    let mut random = Random::new(1);
    train_epoch(&model, &mut optimizer, &data, 4, &mut random).unwrap();
    let first = model.batches.take();
    assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), [4, 4, 2]);
    assert_eq!(steps.get(), 3);
    let order = first.concat();
    let mut sorted = order.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(sorted, data.features().to_vec());
    assert_ne!(order, sorted);
    train_epoch(&model, &mut optimizer, &data, 4, &mut random).unwrap();
    assert_ne!(model.batches.take().concat(), order);
}

#[test]
fn the_epoch_loss_weights_batches_by_their_size() {
    // With a tiny rate the model barely changes, so the epoch's loss must
    // equal the loss of the whole set, even with batches of 4, 4 and 2.
    let w = Tensor::from_vec(vec![0.3, -0.2], &[1, 2]).unwrap();
    let model = Linear::from_tensors(w, Tensor::vector(&[0.5, 0.0])).unwrap();
    let data = signs(10);
    let expected = evaluate(&model, &data).unwrap().loss;
    let mut optimizer = sgd(&model, 1e-12);
    let loss = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    assert!((loss - expected).abs() < 1e-9, "{loss} {expected}");
}

#[test]
fn a_full_batch_epoch_is_one_step_of_gradient_descent() {
    let data = signs(4); // -1.5, -0.5, 0.5, 1.5
    let model = zero_model();
    let mut optimizer = sgd(&model, 0.1);
    // Stale gradients must not count.
    model
        .forward(&Var::constant(data.features().clone()))
        .unwrap()
        .sum()
        .backward()
        .unwrap();
    let loss = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    assert!((loss - 2_f64.ln()).abs() < 1e-12);
    // p = 1/2 everywhere, so each |x| contributes |x| / 2: mean 0.5.
    let w = model.weight().value().to_vec();
    assert!((w[0] + 0.05).abs() < 1e-12 && (w[1] - 0.05).abs() < 1e-12);
}

#[test]
fn evaluation_reports_loss_and_accuracy_and_changes_nothing() {
    let w = matrix(&[0.0, 2.0], &[1, 2]);
    let model = Linear::from_tensors(w.clone(), Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = Dataset::new(matrix(&[1.0, -1.0, 3.0], &[3, 1]), vec![1, 0, 0], 2).unwrap();
    let result = evaluate(&model, &data).unwrap();
    assert!((result.accuracy - 2.0 / 3.0).abs() < 1e-12);
    let expected = [-2.0, -2.0, 6.0].map(|z: f64| (1.0 + z.exp()).ln());
    assert!((result.loss - expected.iter().sum::<f64>() / 3.0).abs() < 1e-12);
    assert_eq!(model.weight().value(), w);
    assert!(model.parameters().iter().all(|p| p.grad().is_none()));
}

#[test]
fn training_learns_and_repeats_exactly() {
    let run = || {
        let mut random = Random::new(3);
        let sizes = [1, 4, 2];
        let model = Sequential::mlp(&sizes, Activation::Tanh, Init::Xavier, &mut random).unwrap();
        let data = signs(20);
        let mut optimizer = sgd(&model, 0.1);
        let settings = FitSettings {
            epochs: 30,
            batch_size: 5,
            patience: None,
        };
        fit(&model, &mut optimizer, &data, &data, settings, &mut random).unwrap()
    };
    let records = run();
    assert_eq!(records.len(), 30);
    assert_eq!((records[0].epoch, records[29].epoch), (1, 30));
    assert!(records[29].train_loss < 0.2 * records[0].train_loss);
    assert_eq!(records[29].validation.accuracy, 1.0);
    assert_eq!(records, run());
}

/// The validation labels contradict the training labels, so every update
/// makes the validation loss worse.
fn contradicting() -> (Dataset, Dataset) {
    let train = signs(6);
    let flipped = train.labels().iter().map(|l| 1 - l).collect();
    let validation = Dataset::new(train.features().clone(), flipped, 2).unwrap();
    (train, validation)
}

#[test]
fn early_stopping_restores_the_best_parameters() {
    let (train, validation) = contradicting();
    let model = zero_model();
    let settings = FitSettings {
        epochs: 50,
        batch_size: 6,
        patience: Some(3),
    };
    let mut optimizer = sgd(&model, 0.01);
    let mut random = Random::new(1);
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )
    .unwrap();
    // Epoch 1 is the best there is; epochs 2, 3 and 4 bring nothing better.
    assert_eq!(records.len(), 4);
    let restored = evaluate(&model, &validation).unwrap().loss;
    assert_eq!(restored, records[0].validation.loss);

    // A tie is not an improvement: with zero features every loss is equal, so
    // patience counts from the first epoch and training stops after epoch 3.
    let flat = Dataset::new(matrix(&[0.0, 0.0], &[2, 1]), vec![0, 1], 2).unwrap();
    let model = Linear::from_tensors(
        Tensor::zeros(&[1, 2]).unwrap(),
        Tensor::zeros(&[2]).unwrap(),
    )
    .unwrap();
    let mut optimizer = sgd(&model, 0.1);
    let settings = FitSettings {
        epochs: 10,
        batch_size: 2,
        patience: Some(2),
    };
    let records = fit(
        &model,
        &mut optimizer,
        &flat,
        &flat,
        settings,
        &mut Random::new(1),
    )
    .unwrap();
    assert_eq!(records.len(), 3);
}

#[test]
fn without_patience_every_epoch_runs_and_the_last_parameters_stay() {
    let (train, validation) = contradicting();
    let model = zero_model();
    let settings = FitSettings {
        epochs: 8,
        batch_size: 6,
        patience: None,
    };
    let mut optimizer = sgd(&model, 0.01);
    let mut random = Random::new(1);
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )
    .unwrap();
    assert_eq!(records.len(), 8);
    let now = evaluate(&model, &validation).unwrap().loss;
    assert_eq!(now, records[7].validation.loss);
}

#[test]
fn a_loss_that_is_not_finite_stops_training_before_the_update() {
    let weight = matrix(&[f64::NAN, 0.0], &[1, 2]);
    let model = Linear::from_tensors(weight, Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = signs(4);
    let not_finite = NnError::NotFinite {
        what: "shifted logits",
    };
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let result = train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1));
    assert_eq!(result, Err(not_finite));
    assert_eq!(steps.get(), 0);
    assert_eq!(model.bias().value().to_vec(), [0.0, 0.0]);
    assert!(evaluate(&model, &data).is_err());

    // Finite logits can still give a loss that overflows when the examples are
    // summed: each loss here is 1.7e308.
    let weight = matrix(&[0.0, -1.7e308], &[1, 2]);
    let model = Linear::from_tensors(weight, Tensor::zeros(&[2]).unwrap()).unwrap();
    let data = Dataset::new(matrix(&[1.0, 1.0], &[2, 1]), vec![1, 1], 2).unwrap();
    let steps = Cell::new(0);
    let mut optimizer = Counting {
        inner: sgd(&model, 0.1),
        steps: &steps,
    };
    let result = train_epoch(&model, &mut optimizer, &data, 2, &mut Random::new(1));
    assert_eq!(result, Err(NnError::NotFinite { what: "the loss" }));
    assert_eq!(steps.get(), 0);
}

#[test]
fn impossible_settings_are_reported() {
    let (model, data) = (zero_model(), signs(4));
    let mut optimizer = sgd(&model, 0.1);
    let mut random = Random::new(1);
    assert!(train_epoch(&model, &mut optimizer, &data, 0, &mut random).is_err());
    let settings = FitSettings {
        epochs: 1,
        batch_size: 2,
        patience: Some(0),
    };
    let result = fit(&model, &mut optimizer, &data, &data, settings, &mut random);
    assert_eq!(result.err(), Some(NnError::Zero { what: "patience" }));
}

#[test]
fn every_batch_clears_the_previous_batchs_gradient() {
    let model = zero_model();
    let data = signs(4);
    let mut optimizer = sgd(&model, 0.1);
    train_epoch(&model, &mut optimizer, &data, 4, &mut Random::new(1)).unwrap();
    // Carry a deliberately enormous stale gradient into a second epoch.
    model.weight().mul_scalar(1000.0).sum().backward().unwrap();
    let original = model.weight().value();
    let reference = Linear::from_tensors(original, model.bias().value()).unwrap();
    let mut clean_optimizer = sgd(&reference, 0.1);
    train_epoch(
        &reference,
        &mut clean_optimizer,
        &data,
        2,
        &mut Random::new(9),
    )
    .unwrap();
    train_epoch(&model, &mut optimizer, &data, 2, &mut Random::new(9)).unwrap();
    assert_eq!(model.weight().value(), reference.weight().value());
    assert_eq!(model.bias().value(), reference.bias().value());
}

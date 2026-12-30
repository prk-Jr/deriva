//! Part XII through the umbrella: the training crate's layers and optimizer
//! wrapper fit the Part IV types reached through the same prelude.

use deriva::prelude::*;

#[test]
fn dropout_and_batch_norm_sit_in_a_sequential_network() {
    let mode = Mode::new();
    let mut random = Random::new(1);
    let model = Sequential::new(vec![
        Box::new(Linear::new(2, 4, Init::He, &mut random).unwrap()),
        Box::new(BatchNorm::new(4, &mode, BatchNormSettings::default()).unwrap()),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(0.5, &mode, 2).unwrap()),
        Box::new(Linear::new(4, 3, Init::He, &mut random).unwrap()),
    ]);
    let batch = Var::constant(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap());
    let trained = mode.training(|| model.forward(&batch)).unwrap();
    assert_eq!(trained.shape(), [2, 3]);
    assert_eq!(mode.phase(), Phase::Eval);
    let first = model.forward(&batch).unwrap().value();
    assert_eq!(first, model.forward(&batch).unwrap().value());
}

#[test]
fn a_scheduled_adam_is_an_optimizer() {
    let p = Var::new(Tensor::vector(&[1.0]));
    let adam = Adam::new(vec![p.clone()], AdamSettings::default()).unwrap();
    let schedule = LrSchedule::new(2, Schedule::Constant).unwrap();
    let mut optimizer = Scheduled::new(adam, schedule).with_clipping(1.0).unwrap();
    p.try_mul(&p).unwrap().sum().backward().unwrap();
    optimizer.step().unwrap();
    assert_eq!(optimizer.last_factor(), Some(0.5));
    assert!(deriva::train::gradient_norm(optimizer.parameters()).is_ok());
    let _: fn(&[Var], f64) -> Result<f64, NnError> = clip_gradient_norm;
}

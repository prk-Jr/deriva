//! Dropout in training and evaluation, then a short training run with and
//! without it.
use deriva_nn::{Activation, Adam, AdamSettings, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_train::{Dropout, Mode, RunSettings, fit_with_mode};

fn print_rows(title: &str, t: &Tensor) {
    println!("{title}");
    for row in t.to_vec().chunks(t.shape()[1]) {
        let cells: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        println!("  {}", cells.join(" "));
    }
}

/// A 2-32-3 MLP with dropout after the hidden layer when `rate` is above 0.
fn mlp(mode: &Mode, rate: f64) -> Result<Sequential, NnError> {
    let mut random = Random::new(7);
    Ok(Sequential::new(vec![
        Box::new(Linear::new(2, 32, Init::He, &mut random)?),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(rate, mode, 11)?),
        Box::new(Linear::new(32, 3, Init::He, &mut random)?),
    ]))
}

fn main() -> Result<(), NnError> {
    let mode = Mode::new();
    let dropout = Dropout::new(0.5, &mode, 3)?;
    let ones = Var::constant(Tensor::ones(&[4, 6])?);
    let trained = mode.training(|| dropout.forward(&ones))?;
    print_rows(
        "training, rate 0.5 (survivors scaled by 2):",
        &trained.value(),
    );
    print_rows("evaluation:", &dropout.forward(&ones)?.value());

    let train = deriva_nn::synthetic::spirals(30, 3, 0.2, &mut Random::new(1))?;
    let validation = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(2))?;
    let settings = RunSettings {
        epochs: 200,
        batch_size: 30,
    };
    println!(
        "spirals: train {}, validation {}",
        train.examples(),
        validation.examples()
    );
    for rate in [0.0, 0.5] {
        let model = mlp(&mode, rate)?;
        let adam_settings = AdamSettings {
            learning_rate: 0.01,
            ..AdamSettings::default()
        };
        let mut adam = Adam::new(model.parameters(), adam_settings)?;
        let records = fit_with_mode(
            &model,
            &mut adam,
            &mode,
            &train,
            &validation,
            settings,
            &mut Random::new(3),
        )?;
        let last = records.last().unwrap();
        println!(
            "rate {rate}: epoch {}, train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
            last.epoch, last.train_loss, last.validation.loss, last.validation.accuracy
        );
    }
    Ok(())
}

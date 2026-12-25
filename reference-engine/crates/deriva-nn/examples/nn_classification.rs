//! A reproducible three-class experiment with untouched test data.
use deriva_nn::metrics::{confusion_matrix, predictions};
use deriva_nn::synthetic::spirals;
use deriva_nn::{
    Activation, Adam, AdamSettings, FitSettings, Init, Layer, NnError, Random, Sequential,
    Standardizer, evaluate, fit,
};
use deriva_tensor::Var;
fn main() -> Result<(), NnError> {
    let data = spirals(60, 3, 0.03, &mut Random::new(11))?;
    let parts = data.split(&[108, 36, 36], &mut Random::new(12))?;
    let scaler = Standardizer::fit(&parts[0])?;
    let train = scaler.apply(&parts[0])?;
    let validation = scaler.apply(&parts[1])?;
    let test = scaler.apply(&parts[2])?;
    let mut random = Random::new(13);
    let model = Sequential::mlp(&[2, 16, 16, 3], Activation::Tanh, Init::Xavier, &mut random)?;
    let mut optimizer = Adam::new(
        model.parameters(),
        AdamSettings {
            learning_rate: 0.02,
            ..AdamSettings::default()
        },
    )?;
    let settings = FitSettings {
        epochs: 120,
        batch_size: 27,
        patience: Some(20),
    };
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut random,
    )?;
    let best = records
        .iter()
        .min_by(|a, b| a.validation.loss.total_cmp(&b.validation.loss))
        .unwrap();
    println!(
        "rows: train {}, validation {}, test {}",
        train.examples(),
        validation.examples(),
        test.examples()
    );
    println!("epochs: {}; best epoch: {}", records.len(), best.epoch);
    for (name, dataset) in [
        ("train", &train),
        ("validation", &validation),
        ("test", &test),
    ] {
        let result = evaluate(&model, dataset)?;
        println!(
            "{name}: loss {:.6}; accuracy {:.3}",
            result.loss, result.accuracy
        );
    }
    let logits = model.forward(&Var::constant(test.features().clone()))?;
    let predicted = predictions(&logits.value())?;
    println!(
        "test confusion: {:?}",
        confusion_matrix(&predicted, test.labels(), test.classes())?
    );
    Ok(())
}

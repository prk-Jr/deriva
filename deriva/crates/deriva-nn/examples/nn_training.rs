//! A full training loop, with a separate validation set.
use deriva_nn::{
    Dataset, FitSettings, Layer, Linear, NnError, Random, Sgd, SgdSettings, evaluate, fit,
};
use deriva_tensor::Tensor;
fn data(values: &[f64]) -> Result<Dataset, NnError> {
    let labels = values.iter().map(|&v| usize::from(v > 0.0)).collect();
    Dataset::new(
        Tensor::from_vec(values.to_vec(), &[values.len(), 1])?,
        labels,
        2,
    )
}
fn main() -> Result<(), NnError> {
    let train = data(&[-2.0, -1.0, 1.0, 2.0])?;
    let validation = data(&[-1.5, -0.5, 0.5, 1.5])?;
    let model = Linear::from_tensors(Tensor::zeros(&[1, 2])?, Tensor::zeros(&[2])?)?;
    let mut optimizer = Sgd::new(model.parameters(), SgdSettings::default())?;
    println!("before: {:.6}", evaluate(&model, &validation)?.loss);
    let settings = FitSettings {
        epochs: 40,
        batch_size: 3,
        patience: None,
    };
    let records = fit(
        &model,
        &mut optimizer,
        &train,
        &validation,
        settings,
        &mut Random::new(3),
    )?;
    let updates_per_epoch = train.examples().div_ceil(settings.batch_size);
    println!(
        "epochs: {}; updates per epoch: {updates_per_epoch}",
        records.len()
    );
    let result = evaluate(&model, &validation)?;
    println!(
        "validation loss: {:.6}; accuracy: {:.3}",
        result.loss, result.accuracy
    );
    Ok(())
}

//! Compares CPU training runs and shows model-only reload semantics.

use std::error::Error;

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, evaluate};
use deriva_tensor::Tensor;

fn step(
    backend: CpuBackend,
    model: &Model,
    optimizer: &mut Adam,
    data: &Dataset,
) -> Result<Vec<(u64, u64)>, Box<dyn Error>> {
    let settings = FitSettings {
        epochs: 1,
        batch_size: data.examples(),
        patience: None,
    };
    let history = fit_with_backend(
        backend,
        model,
        optimizer,
        data,
        data,
        settings,
        &mut Random::new(31),
    )?;
    Ok(history
        .iter()
        .map(|e| (e.train_loss.to_bits(), e.validation.loss.to_bits()))
        .collect())
}

fn model() -> Result<Model, Box<dyn Error>> {
    Ok(Model::new(
        &[2, 3, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(9),
    )?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = Dataset::new(
        Tensor::from_vec(vec![-1.0, 0.3, -0.2, -0.7, 0.5, 0.8, 0.1, -0.4], &[4, 2])?,
        vec![0, 0, 1, 1],
        2,
    )?;

    let original = model()?;
    let mut uninterrupted = Adam::new(original.parameters(), AdamSettings::default())?;
    let losses = step(CpuBackend::Reference, &original, &mut uninterrupted, &data)?;
    let archive = original.to_bytes()?;
    let mut agree = 0;
    for method in Method::ALL {
        let other = model()?;
        let mut optimizer = Adam::new(other.parameters(), AdamSettings::default())?;
        let other_losses = step(CpuBackend::PartV(method), &other, &mut optimizer, &data)?;
        agree += usize::from(other_losses == losses && other.to_bytes()? == archive);
    }

    let resumed = Model::from_bytes(&archive)?;
    let same_before =
        resumed.to_bytes()? == archive && evaluate(&resumed, &data)? == evaluate(&original, &data)?;
    let mut fresh = Adam::new(resumed.parameters(), AdamSettings::default())?;
    step(CpuBackend::Reference, &original, &mut uninterrupted, &data)?;
    step(CpuBackend::Reference, &resumed, &mut fresh, &data)?;
    println!("Part V methods matching the CPU reference: {agree}");
    println!("same model immediately after load: {same_before}");
    println!(
        "same weights after one further update: {}",
        resumed.to_bytes()? == original.to_bytes()?
    );
    Ok(())
}

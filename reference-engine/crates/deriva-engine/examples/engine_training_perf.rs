//! Exploratory host-wall timing of the same CPU training run with two kernels.

use std::error::Error;
use std::time::{Duration, Instant};

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random};
use deriva_tensor::Tensor;

const ROWS: usize = 768;
const WIDTH: usize = 96;
const TRIALS: usize = 7;

#[derive(PartialEq, Eq)]
struct Check {
    history: Vec<(u64, u64, u64)>,
    model_bytes: Vec<u8>,
}

fn run(backend: CpuBackend, data: &Dataset) -> Result<(Duration, Check), Box<dyn Error>> {
    let mut rng = Random::new(13);
    let model = Model::new(
        &[WIDTH, WIDTH, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut rng,
    )?;
    let mut opt = Adam::new(model.parameters(), AdamSettings::default())?;
    let settings = FitSettings {
        epochs: 2,
        batch_size: 192,
        patience: None,
    };

    let start = Instant::now();
    let records = fit_with_backend(backend, &model, &mut opt, data, data, settings, &mut rng)?;
    let elapsed = start.elapsed();

    let history = records
        .iter()
        .map(|r| {
            (
                r.train_loss.to_bits(),
                r.validation.loss.to_bits(),
                r.validation.accuracy.to_bits(),
            )
        })
        .collect();
    Ok((
        elapsed,
        Check {
            history,
            model_bytes: model.to_bytes()?,
        },
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = Random::new(17);
    let values: Vec<_> = (0..ROWS * WIDTH)
        .map(|_| 2.0 * rng.uniform() - 1.0)
        .collect();
    let labels = values
        .chunks_exact(WIDTH)
        .map(|row| usize::from(row[0] + row[1] > 0.0))
        .collect();
    let data = Dataset::new(Tensor::from_vec(values, &[ROWS, WIDTH])?, labels, 2)?;
    let reference = CpuBackend::Reference;
    let parallel = CpuBackend::PartV(Method::ParallelPacked);

    // Warm up both choices and save an independent CPU reference.
    let (_, expected) = run(reference, &data)?;
    assert!(run(parallel, &data)?.1 == expected);

    println!("trial,order,reference_ms,parallel_packed_ms");
    for trial in 0..TRIALS {
        let (a, b, order) = if trial % 2 == 0 {
            let a = run(reference, &data)?;
            let b = run(parallel, &data)?;
            (a, b, "reference first")
        } else {
            let b = run(parallel, &data)?;
            let a = run(reference, &data)?;
            (a, b, "parallel first")
        };
        assert!(a.1 == expected && b.1 == expected);
        println!(
            "{},{},{:.3},{:.3}",
            trial + 1,
            order,
            a.0.as_secs_f64() * 1e3,
            b.0.as_secs_f64() * 1e3
        );
    }
    Ok(())
}

//! Batch normalization by hand-checkable numbers: training mode, running
//! statistics, evaluation mode and a channel of an image.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{BatchNorm, BatchNormSettings, Mode};

fn rows(t: &Tensor) -> String {
    let cells: Vec<String> = t
        .to_vec()
        .chunks(t.shape()[1])
        .map(|row| {
            let numbers: Vec<String> = row.iter().map(|x| format!("{x:.4}")).collect();
            format!("[{}]", numbers.join(", "))
        })
        .collect();
    cells.join(" ")
}

fn vector(t: &Tensor) -> String {
    let numbers: Vec<String> = t.iter().map(|x| format!("{x:.4}")).collect();
    format!("[{}]", numbers.join(", "))
}

fn main() -> Result<(), NnError> {
    let batch = Var::constant(Tensor::from_vec(
        vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        &[4, 2],
    )?);
    let mode = Mode::new();
    let norm = BatchNorm::new(2, &mode, BatchNormSettings::default())?;
    let stats = norm.stats();
    println!(
        "start: running mean {}, variance {}",
        vector(&stats.mean()),
        vector(&stats.variance())
    );
    for update in 1..=3 {
        let y = mode.training(|| norm.forward(&batch))?;
        if update == 1 {
            println!("training output: {}", rows(&y.value()));
        }
        println!(
            "after update {update}: running mean {}, variance {}",
            vector(&stats.mean()),
            vector(&stats.variance())
        );
    }
    println!(
        "evaluation output: {}",
        rows(&norm.forward(&batch)?.value())
    );
    let first = batch.value().narrow(0, 0, 1)?;
    let alone = norm.forward(&Var::constant(first))?;
    println!("first row alone:   {}", rows(&alone.value()));
    let one_row = mode.training(|| norm.forward(&Var::constant(batch.value().narrow(0, 0, 1)?)));
    println!("first row alone in training: {}", one_row.err().unwrap());

    // Two images of one channel with 2 x 2 pixels: one mean over all 8 pixels.
    let images = Var::constant(Tensor::from_vec(
        vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0],
        &[2, 4],
    )?);
    let channel = BatchNorm::channels(1, 4, &mode, BatchNormSettings::default())?;
    let y = mode.training(|| channel.forward(&images))?;
    println!("one channel, 2 images of 4 pixels: {}", rows(&y.value()));
    Ok(())
}

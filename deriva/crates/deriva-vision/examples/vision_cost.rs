//! What the dense selection matrix costs: its size, and the time to take
//! patches with it compared with a direct loop. Timings vary between runs
//! and machines; run with --release.
use std::time::Instant;

use deriva_nn::NnError;
use deriva_tensor::Tensor;
use deriva_vision::{Window, extract_patches, selection_matrix};

/// Image channels whose patches are taken at once (rows of the product).
const ROWS: usize = 64;
const REPEATS: usize = 5;

/// The median of `REPEATS` timings of `work`, in microseconds.
fn median_micros(mut work: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[REPEATS / 2]
}

fn main() -> Result<(), NnError> {
    println!("3x3 window, step 1, padding 1, {ROWS} channels; median of {REPEATS} runs");
    println!("side  selection entries  MiB   matmul us   loop us   ratio");
    for side in [8, 16, 24, 32] {
        let window = Window::new(side, side, 3, 1, 1)?;
        let s = selection_matrix(&window)?;
        let values: Vec<f64> = (0..ROWS * window.pixels())
            .map(|i| (i % 7) as f64)
            .collect();
        let images = Tensor::from_vec(values.clone(), &[ROWS, window.pixels()])?;
        let matmul = median_micros(|| {
            std::hint::black_box(images.matmul(&s).unwrap());
        });
        let direct = median_micros(|| {
            for image in values.chunks(window.pixels()) {
                std::hint::black_box(extract_patches(image, &window).unwrap());
            }
        });
        let mib = s.len() as f64 * 8.0 / (1024.0 * 1024.0);
        println!(
            "{side:>4}  {:>17}  {mib:>5.1}  {matmul:>10.0}  {direct:>8.0}  {:>6.0}",
            s.len(),
            matmul / direct
        );
    }
    // Not built: the size alone shows why libraries never store this matrix.
    let (pixels, columns) = (224_u64 * 224, 224_u64 * 224 * 9);
    let gb = (pixels * columns * 8) as f64 / 1e9;
    println!("224x224 would need {pixels} x {columns} entries: {gb:.0} GB");
    Ok(())
}

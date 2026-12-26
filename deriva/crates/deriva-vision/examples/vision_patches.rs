//! Output sizes, and the patches of a 4×4 image taken two ways.
use deriva_nn::NnError;
use deriva_tensor::Tensor;
use deriva_vision::{Window, extract_patches, selection_matrix};
fn main() -> Result<(), NnError> {
    println!("height width size step padding -> output");
    for (h, w, k, s, p) in [
        (4, 4, 3, 1, 0),
        (4, 4, 3, 1, 1),
        (7, 6, 3, 2, 1),
        (8, 8, 2, 2, 0),
    ] {
        let window = Window::new(h, w, k, s, p)?;
        println!(
            "{h:>6} {w:>5} {k:>4} {s:>4} {p:>7} -> {}x{}",
            window.output_height(),
            window.output_width()
        );
    }
    let window = Window::new(4, 4, 3, 1, 0)?;
    let image = Tensor::from_vec((1..=16).map(f64::from).collect(), &[1, 16])?;
    let s = selection_matrix(&window)?;
    let ones = s.iter().filter(|&v| v == 1.0).count();
    println!(
        "selection: {:?}, {ones} ones in {} entries",
        s.shape(),
        s.len()
    );
    let by_matrix = image
        .matmul(&s)?
        .reshape(&[window.positions(), window.area()])?;
    println!("patches (one row per position):\n{by_matrix}");
    let by_loop = extract_patches(&image.to_vec(), &window)?;
    println!("same as the loop: {}", by_matrix.to_vec() == by_loop);
    Ok(())
}

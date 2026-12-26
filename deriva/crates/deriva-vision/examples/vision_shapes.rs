//! One clean example of every shape, then the dataset the capstone uses.
use deriva_nn::{NnError, Random};
use deriva_vision::shapes::{SIDE, Shape, draw, render, shape_images};
fn main() -> Result<(), NnError> {
    let mut random = Random::new(1);
    for shape in Shape::ALL {
        let clean = draw(shape, 2, 2, 0.0, &mut random)?;
        println!("{shape:?}:\n{}\n", render(&clean, SIDE));
    }
    let noisy = draw(Shape::Tee, 0, 5, 0.25, &mut random)?;
    println!(
        "Tee at row 0, column 5, noise 0.25:\n{}\n",
        render(&noisy, SIDE)
    );
    let data = shape_images(150, 0..=2, 0.25, &mut Random::new(1))?;
    let x = data.features();
    println!("dataset: {:?}, classes {}", x.shape(), data.classes());
    // Mean brightness per class: nearly equal, because every shape has 5 pixels.
    for (label, shape) in Shape::ALL.iter().enumerate() {
        let rows: Vec<usize> = (0..data.examples())
            .filter(|&r| data.labels()[r] == label)
            .collect();
        let mean = data.subset(&rows)?.features().mean()?;
        println!("{shape:?}: {} images, mean pixel {mean:.3}", rows.len());
    }
    Ok(())
}

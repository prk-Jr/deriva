//! A vertical-edge filter on a 5×5 image, and the gradients it receives.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{Conv2d, Window};
fn main() -> Result<(), NnError> {
    // Dark left half, bright right half: one vertical edge.
    let pixels = [0.0, 0.0, 1.0, 1.0, 1.0].repeat(5);
    let image = Var::new(Tensor::from_vec(pixels, &[1, 25])?);
    // Right column minus left column, in every row of the window.
    let filter = [-1.0, 0.0, 1.0].repeat(3);
    let layer = Conv2d::from_tensors(
        Window::new(5, 5, 3, 1, 0)?,
        Tensor::from_vec(filter, &[9, 1])?,
        Tensor::vector(&[0.0]),
    )?;
    let output = layer.forward(&image)?;
    println!("{}", layer.describe());
    println!("output:\n{}", output.value().reshape(&[3, 3])?);
    output.sum().backward()?;
    let weight_grad = layer.weight().grad().unwrap().reshape(&[3, 3])?;
    println!("weight gradient (sum of the 9 patches):\n{weight_grad}");
    println!("bias gradient: {:?}", layer.bias().grad().unwrap().to_vec());
    let image_grad = image.grad().unwrap().reshape(&[5, 5])?;
    println!("image gradient:\n{image_grad}");
    Ok(())
}

//! Inspect a two-example linear layer and its accumulated bias gradient.
use deriva_nn::{Layer, Linear, NnError};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let layer = Linear::from_tensors(
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?,
        Tensor::vector(&[0.5, -0.5]),
    )?;
    let x = Var::new(Tensor::from_vec(vec![1.0, 2.0, -1.0, 0.0], &[2, 2])?);
    let y = layer.forward(&x)?;
    println!("shape: {:?}; values: {:?}", y.shape(), y.value().to_vec());
    y.sum().backward()?;
    println!(
        "weight gradient: {:?}",
        layer.weight().grad().unwrap().to_vec()
    );
    println!("bias gradient: {:?}", layer.bias().grad().unwrap().to_vec());
    println!("input gradient: {:?}", x.grad().unwrap().to_vec());
    println!("parameters: {}", layer.parameter_count());
    Ok(())
}

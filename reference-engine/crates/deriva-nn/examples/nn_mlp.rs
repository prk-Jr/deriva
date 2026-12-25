//! Inspect layer shapes before training.
use deriva_nn::{Activation, Init, Layer, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let model = Sequential::mlp(
        &[2, 4, 3],
        Activation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )?;
    println!("{}", model.describe());
    println!("parameters: {}", model.parameter_count());
    let input = Var::constant(Tensor::zeros(&[5, 2])?);
    for (index, output) in model.forward_all(&input)?.iter().enumerate() {
        println!("layer {}: {:?}", index + 1, output.shape());
    }
    Ok(())
}

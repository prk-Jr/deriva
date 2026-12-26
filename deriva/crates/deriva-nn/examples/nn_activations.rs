//! Inspect activation outputs and local slopes.
use deriva_nn::{Activation, NnError};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    for activation in [
        Activation::Relu,
        Activation::LeakyRelu(0.1),
        Activation::Tanh,
        Activation::Sigmoid,
    ] {
        let x = Var::new(Tensor::vector(&[-2.0, 0.0, 2.0]));
        let y = activation.apply(&x)?;
        y.sum().backward()?;
        let values: Vec<_> = y.value().iter().map(|v| format!("{v:.4}")).collect();
        let slopes: Vec<_> = x
            .grad()
            .unwrap()
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect();
        println!(
            "{activation:?}: {} ; slopes {}",
            values.join(", "),
            slopes.join(", ")
        );
    }
    Ok(())
}

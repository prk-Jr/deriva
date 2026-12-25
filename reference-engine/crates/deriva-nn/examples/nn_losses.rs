//! Stable loss computation and the cross-entropy gradient.
use deriva_nn::{NnError, cross_entropy, mean_squared_error};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let prediction = Var::new(Tensor::vector(&[1.0, 3.0]));
    let loss = mean_squared_error(&prediction, &Tensor::vector(&[0.0, 1.0]))?;
    loss.backward()?;
    println!(
        "MSE: {:.6}; gradient: {:?}",
        loss.value().item().unwrap(),
        prediction.grad().unwrap().to_vec()
    );
    let logits = Var::new(Tensor::from_vec(vec![1000.0, 0.0], &[1, 2])?);
    let loss = cross_entropy(&logits, &[1])?;
    loss.backward()?;
    println!(
        "cross-entropy: {:.6}; gradient: {:?}",
        loss.value().item().unwrap(),
        logits.grad().unwrap().to_vec()
    );
    Ok(())
}

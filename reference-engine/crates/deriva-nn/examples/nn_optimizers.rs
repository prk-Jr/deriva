//! Inspect two steps with deliberately changing gradients.
use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    for kind in ["SGD", "Adam"] {
        let p = Var::new(Tensor::scalar(1.0));
        let mut optimizer: Box<dyn Optimizer> = if kind == "SGD" {
            Box::new(Sgd::new(
                vec![p.clone()],
                SgdSettings {
                    learning_rate: 0.1,
                    momentum: 0.5,
                    weight_decay: 0.0,
                },
            )?)
        } else {
            Box::new(Adam::new(
                vec![p.clone()],
                AdamSettings {
                    learning_rate: 0.1,
                    ..AdamSettings::default()
                },
            )?)
        };
        for (index, gradient) in [2.0, -1.0].into_iter().enumerate() {
            optimizer.zero_grad();
            p.mul_scalar(gradient).backward()?;
            optimizer.step()?;
            println!(
                "{kind} step {}: {:.6}",
                index + 1,
                p.value().item().unwrap()
            );
        }
    }
    Ok(())
}

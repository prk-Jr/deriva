//! Average pooling of two channels, and where its gradient goes.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Window};
fn main() -> Result<(), NnError> {
    let pool = AvgPool2d::new(Window::new(4, 4, 2, 2, 0)?, 2)?;
    let first: Vec<f64> = (1..=16).map(f64::from).collect();
    let second = [0.0, 0.0, 4.0, 0.0].repeat(4);
    let x = Var::new(Tensor::from_vec([first, second].concat(), &[1, 32])?);
    let y = pool.forward(&x)?;
    println!("{}", pool.describe());
    println!(
        "channel 0:\n{}",
        y.value().narrow(1, 0, 4)?.reshape(&[2, 2])?
    );
    println!(
        "channel 1:\n{}",
        y.value().narrow(1, 4, 4)?.reshape(&[2, 2])?
    );
    y.sum().backward()?;
    let grad = x.grad().unwrap().narrow(1, 0, 16)?.reshape(&[4, 4])?;
    println!("gradient of channel 0:\n{grad}");
    let global = AvgPool2d::global(4, 4, 2)?;
    println!("global means: {:?}", global.forward(&x)?.value().to_vec());
    Ok(())
}

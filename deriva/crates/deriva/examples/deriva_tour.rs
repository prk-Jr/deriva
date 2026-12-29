//! One small result from each part of the course, all reached through the
//! single dependency `deriva`.

use std::error::Error;

use deriva::autograd::Value;
use deriva::numerical::central_difference;
use deriva::prelude::*;

fn main() -> Result<(), Box<dyn Error>> {
    // Part I: a finite-difference slope of x² at 3.
    let slope = central_difference(|x| x * x, 3.0, 1e-3)?;
    println!("numerical  d(x²)/dx at 3 ≈ {slope:.6}");

    // Part II: the exact derivative of x² + x by automatic differentiation.
    let x = Value::new(3.0);
    let y = &(&x * &x) + &x;
    y.backward();
    println!("autograd   d(x² + x)/dx at 3 = {}", x.grad());

    // Part III: a matrix product.
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    println!(
        "tensor     [[1, 2], [3, 4]]² = {:?}",
        a.matmul(&a)?.to_vec()
    );

    // Part IV: a linear layer with chosen weights.
    let layer = Linear::from_tensors(a.clone(), Tensor::vector(&[0.5, -0.5]))?;
    let out = layer.forward(&Var::constant(Tensor::from_vec(vec![1.0, 1.0], &[1, 2])?))?;
    println!("nn         [1, 1] · W + b = {:?}", out.value().to_vec());

    // Part IX: the size of a convolution layer.
    let conv = Conv2d::new(
        Window::new(8, 8, 3, 1, 1)?,
        1,
        8,
        Init::He,
        &mut Random::new(1),
    )?;
    println!(
        "vision     3×3 convolution, 8 filters: {} parameters",
        conv.parameter_count()
    );

    // Part X: the size of the character model, from its configuration.
    let config = TransformerConfig {
        vocab: 60,
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let count = deriva::io::text_model::parameter_count(&config).ok_or("too large")?;
    println!("attention  the Part X character model: {count} parameters");

    // Part XI: a table read from text.
    let table = parse_table("1,2,b\n3,4,a\n", false, Columns::Labeled)?;
    println!(
        "io         classes {:?}, {} rows",
        table.classes(),
        table.rows()
    );
    Ok(())
}

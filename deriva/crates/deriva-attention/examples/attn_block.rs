//! Layer normalization by hand, then one transformer block end to end.
use deriva_attention::{LayerNorm, TransformerBlock, sinusoidal_positions};
use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

fn main() -> Result<(), NnError> {
    let norm = LayerNorm::new(4, 1e-5)?;
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, -10.0, 0.0, 10.0, 20.0], &[2, 4])?;
    let y = norm.forward(&Var::constant(x))?.value().to_vec();
    for row in y.chunks(4) {
        let mean = row.iter().sum::<f64>() / 4.0;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 4.0;
        println!("normalized {row:.4?}: mean {mean:.6}, variance {variance:.6}");
    }

    let block = TransformerBlock::new(8, 2, 32, &mut Random::new(7))?;
    println!("{}", block.describe());
    println!(
        "parameters: {} in {} tensors",
        block.parameter_count(),
        block.parameters().len()
    );
    let input = sinusoidal_positions(5, 8)?;
    let output = block.forward(&Var::constant(input.clone()))?.value();
    println!("input {:?} -> output {:?}", input.shape(), output.shape());
    // Change only the last position and compare the first four rows.
    let mut changed = input.to_vec();
    changed[32..].fill(3.0);
    let other = block
        .forward(&Var::constant(Tensor::from_vec(changed, &[5, 8])?))?
        .value();
    let same = output.to_vec()[..32] == other.to_vec()[..32];
    println!("rows 0-3 unchanged when row 4 changes: {same}");
    Ok(())
}

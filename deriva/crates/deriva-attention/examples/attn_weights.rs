//! One attention head on three positions, small enough to check by hand.
use deriva_attention::{Head, causal_mask, masked_softmax};
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

fn show(name: &str, t: &Tensor) {
    let columns = t.shape()[1];
    for (r, row) in t.to_vec().chunks(columns).enumerate() {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:7.4}")).collect();
        let label = if r == 0 { name } else { "" };
        println!("{label:>9} [{}]", cells.join(", "));
    }
}

fn main() -> Result<(), NnError> {
    let x = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2])?;
    let identity = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2])?;
    show("input", &x);
    let scores = x
        .matmul(&x.transpose(0, 1)?)?
        .mul_scalar(1.0 / 2.0_f64.sqrt());
    show("scores", &scores);
    for causal in [false, true] {
        let head =
            Head::from_tensors(identity.clone(), identity.clone(), identity.clone(), causal)?;
        let input = Var::constant(x.clone());
        println!("causal: {causal}");
        show("weights", &head.weights(&input)?.value());
        show("output", &head.forward(&input)?.value());
    }
    // Stability: shifting every allowed score, or a huge masked score.
    let mask = causal_mask(2)?;
    for values in [
        [0.0, 0.0, 1.0, 2.0],
        [1000.0, 0.0, 1001.0, 1002.0],
        [0.0, 1000.0, 1.0, 2.0],
    ] {
        let scores = Var::constant(Tensor::from_vec(values.to_vec(), &[2, 2])?);
        let weights = masked_softmax(&scores, &mask)?.value().to_vec();
        println!("scores {values:?} -> weights {weights:.4?}");
    }
    Ok(())
}

//! Cross-entropy picked by `gather` against Part IV's one-hot product, and
//! an embedding lookup by `gather` against a one-hot matrix product.
use deriva_nn::{NnError, Random};
use deriva_tensor::{Tensor, Var};
use deriva_train::cross_entropy;

fn main() -> Result<(), NnError> {
    let mut random = Random::new(1);
    let values = (0..40).map(|_| 3.0 * random.normal()).collect();
    let logits = Tensor::from_vec(values, &[8, 5])?;
    let labels = [0, 4, 2, 2, 1, 3, 0, 4];

    let (a, b) = (Var::new(logits.clone()), Var::new(logits));
    let picked = cross_entropy(&a, &labels)?;
    let one_hot = deriva_nn::cross_entropy(&b, &labels)?;
    picked.backward()?;
    one_hot.backward()?;
    let (x, y) = (
        picked.value().item().unwrap(),
        one_hot.value().item().unwrap(),
    );
    let ulps = (x.to_bits() as i64 - y.to_bits() as i64).abs();
    println!("cross-entropy of 8 rows, 5 classes");
    // Different summation orders may round the last bits differently.
    println!(
        "  values agree within 4 units in the last place: {}",
        ulps <= 4
    );
    println!("  gradients identical: {}", a.grad() == b.grad());

    // A table of 5 vectors of width 3; look up tokens 4, 1, 4.
    let table = Tensor::from_vec((0..15).map(f64::from).collect(), &[5, 3])?;
    let tokens = [4, 1, 4];
    let (t1, t2) = (Var::new(table.clone()), Var::new(table));
    let by_gather = t1.gather(0, &tokens)?;
    let chooser = Var::constant(deriva_nn::loss::one_hot(&tokens, 5)?);
    let by_product = chooser.matmul(&t2)?;
    let weights = Var::constant(Tensor::from_vec((1..=9).map(f64::from).collect(), &[3, 3])?);
    by_gather.try_mul(&weights)?.sum().backward()?;
    by_product.try_mul(&weights)?.sum().backward()?;
    println!("embedding lookup of tokens {tokens:?}");
    println!("  rows: {:?}", by_gather.value().to_vec());
    println!("  same values: {}", by_gather.value() == by_product.value());
    println!("  table gradient: {:?}", t1.grad().unwrap().to_vec());
    println!("  same gradient: {}", t1.grad() == t2.grad());
    Ok(())
}

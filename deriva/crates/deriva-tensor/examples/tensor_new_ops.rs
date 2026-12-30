//! The new operations of Part XII, with their values and gradients.
use deriva_tensor::{Tensor, TensorError, Var};

fn show(name: &str, values: &Tensor) {
    let numbers: Vec<String> = values.iter().map(|x| format!("{x}")).collect();
    println!("{name:<28} [{}]", numbers.join(", "));
}

fn main() -> Result<(), TensorError> {
    // sqrt: the slope 1 / (2 sqrt(x)) grows without bound near 0.
    let x = Var::new(Tensor::vector(&[4.0, 9.0, 0.25, 0.0]));
    let y = x.sqrt();
    y.sum().backward()?;
    show("sqrt(x)", &y.value());
    show("d/dx sum sqrt(x)", &x.grad().unwrap());

    // maximum: the larger side gets the gradient; a tie splits it.
    let a = Var::new(Tensor::vector(&[1.0, 3.0, 2.0]));
    let b = Var::new(Tensor::vector(&[2.0, 3.0, 1.0]));
    let m = a.maximum(&b)?;
    m.sum().backward()?;
    show("maximum(a, b)", &m.value());
    show("gradient to a", &a.grad().unwrap());
    show("gradient to b", &b.grad().unwrap());

    // max_axis: per row, the largest element; two tied 4s share.
    let rows = Var::new(Tensor::from_vec(
        vec![4.0, 1.0, 4.0, 0.5, 2.0, 7.0],
        &[2, 3],
    )?);
    let largest = rows.max_axis(1, false)?;
    largest.sum().backward()?;
    show("max_axis(rows, 1)", &largest.value());
    show("gradient to rows", &rows.grad().unwrap());

    // gather: rows 2, 0, 2 of a table; row 2's gradient adds up twice.
    let table = Var::new(Tensor::from_vec((0..8).map(f64::from).collect(), &[4, 2])?);
    let chosen = table.gather(0, &[2, 0, 2])?;
    chosen.sum().backward()?;
    show("gather(table, 0, [2, 0, 2])", &chosen.value());
    show("gradient to table", &table.grad().unwrap());

    // The cross-entropy pick, two ways: one entry per row.
    let logits = Tensor::from_vec(vec![0.5, -1.25, 2.0, 3.0, 0.0, -0.5], &[2, 3])?;
    let labels = [2, 0];
    let positions: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(row, &c)| row * 3 + c)
        .collect();
    let by_gather = Var::new(logits.clone())
        .reshape(&[6])?
        .gather(0, &positions)?;
    let mut mask = vec![0.0; 6];
    for &p in &positions {
        mask[p] = 1.0;
    }
    let one_hot = Var::constant(Tensor::from_vec(mask, &[2, 3])?);
    let by_product = Var::new(logits).try_mul(&one_hot)?.sum_axis(1, false)?;
    show("picked by gather", &by_gather.value());
    show("picked by one-hot product", &by_product.value());
    Ok(())
}

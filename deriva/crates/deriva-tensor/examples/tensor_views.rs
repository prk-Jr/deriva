//! Shows that views share storage and when a copy becomes necessary.
//!
//! Theory: Part III theory lessons 3 and 4.
//! Run with: `cargo run --example tensor_views`
//! Experiment: add a `permute` and predict its strides and contiguity.

use deriva_tensor::{Tensor, TensorError};

fn report(name: &str, t: &Tensor, original: &Tensor) {
    println!(
        "{name}: shape {:?}, strides {:?}, offset {}, contiguous {}, shared {}",
        t.shape(),
        t.strides(),
        t.offset(),
        t.is_contiguous(),
        t.shares_storage_with(original)
    );
    println!("{t}\n");
}

fn main() -> Result<(), TensorError> {
    let a = Tensor::arange(12).reshape(&[3, 4])?;
    report("a", &a, &a);
    report("transpose", &a.transpose(0, 1)?, &a);
    report("row 1", &a.select(0, 1)?, &a);
    report("column 1", &a.select(1, 1)?, &a);
    report("middle block", &a.narrow(0, 1, 2)?.narrow(1, 1, 2)?, &a);
    report("reshape a", &a.reshape(&[2, 6])?, &a);
    report(
        "reshape transpose",
        &a.transpose(0, 1)?.reshape(&[2, 6])?,
        &a,
    );

    println!("a[2, 3] = {}", a.get(&[2, 3])?);
    if let Err(error) = a.get(&[3, 0]) {
        println!("a[3, 0]: {error}");
    }
    Ok(())
}

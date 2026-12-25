//! Packing made visible, and six methods compared bit for bit.
//!
//! Theory: Part V theory lessons 3, 5 and 11.
//! Run with: `cargo run --example cpu_matmul`
//! Experiment: change the shapes; do all methods still agree?

use deriva_cpu::matmul::{KC, MC, Method, matmul_with};
use deriva_cpu::packing::{MR, NR, pack_columns, pack_rows};
use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    println!("kernel {MR} x {NR}, blocks MC = {MC}, KC = {KC}");

    let a = Tensor::arange(12).reshape(&[6, 2])?;
    let mut strips = Vec::new();
    pack_rows(&mut strips, &a.to_vec(), 2, 6, 2);
    println!("a =\n{a}\npacked in strips of {MR} rows:");
    for strip in strips.chunks(MR * 2) {
        println!("  {strip:?}");
    }

    let b = Tensor::arange(20).reshape(&[2, 10])?;
    pack_columns(&mut strips, &b.to_vec(), 2, 10);
    println!("b =\n{b}\npacked in strips of {NR} columns:");
    for strip in strips.chunks(NR * 2) {
        println!("  {strip:?}");
    }

    // Values that really round: sevenths are not exact in binary.
    let (m, k, n) = (150, 300, 70);
    let left = Tensor::arange(m * k).map(|x| x / 7.0).reshape(&[m, k])?;
    let right = Tensor::arange(k * n)
        .map(|x| 1.0 / (x + 1.0))
        .reshape(&[k, n])?;
    let reference = left.matmul(&right)?;
    println!("[{m}, {k}] by [{k}, {n}], compared with deriva-tensor:");
    for method in Method::ALL {
        let product = matmul_with(method, &left, &right)?;
        let mut pairs = product.iter().zip(reference.iter());
        let same = pairs.all(|(x, y)| x.to_bits() == y.to_bits());
        println!("  {:<15} same bits: {same}", format!("{method:?}"));
    }
    Ok(())
}

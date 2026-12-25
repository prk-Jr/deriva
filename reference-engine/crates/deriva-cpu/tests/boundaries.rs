//! Public boundaries, nonfinite classification and signed zeros.
use deriva_cpu::{kernels, parallel, reductions, sequential};
use deriva_tensor::Tensor;
#[test]
#[should_panic]
fn map_rejects_zero_chunk_even_when_empty() {
    parallel::map_into(&mut [], &[], 0, |x| x);
}
#[test]
#[should_panic]
fn zip_rejects_zero_chunk_even_when_empty() {
    parallel::zip_into(&mut [], &[], &[], 0, |x, y| x + y);
}
#[test]
fn elementwise_nonfinite_and_signed_zero_are_not_sanitized() {
    let t = Tensor::vector(&[-0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    let mut out = [0.0; 5];
    parallel::map_into(&mut out, &t.to_vec(), 2, |x| x);
    assert_eq!(out[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(out[1].to_bits(), 0.0f64.to_bits());
    assert_eq!(out[2], f64::INFINITY);
    assert_eq!(out[3], f64::NEG_INFINITY);
    assert!(out[4].is_nan());
    assert_eq!(
        sequential::sum(&Tensor::vector(&[-0.0])).to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(
        reductions::sum(&Tensor::zeros(&[0]).unwrap()).to_bits(),
        0.0f64.to_bits()
    );
    assert!(kernels::sum_lanes(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
}

//! Reproducible data whose sums and products really round.

use deriva_tensor::Tensor;

/// SplitMix64: a small generator that always repeats the same sequence.
pub struct Random(pub u64);

impl Random {
    /// The next 64 pseudo-random bits.
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Values in -1..1 multiplied by powers of two from 2^-8 to 2^7.
    pub fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                let unit = (self.bits() >> 11) as f64 / (1u64 << 53) as f64;
                let exponent = (self.bits() % 16) as i32 - 8;
                (2.0 * unit - 1.0) * 2f64.powi(exponent)
            })
            .collect()
    }

    /// A tensor of such values.
    pub fn tensor(&mut self, shape: &[usize]) -> Tensor {
        let count = shape.iter().product();
        Tensor::from_vec(self.values(count), shape).unwrap()
    }
}

/// Asserts the same shape and the same bits; any NaN equals any NaN.
#[track_caller]
pub fn assert_same(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (x, y)) in actual.iter().zip(expected.iter()).enumerate() {
        let same = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        assert!(same, "element {i}: {x:e} is not {y:e}");
    }
}

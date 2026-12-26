//! Reproducible pseudo-random tensors for property-style tests.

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

    /// A whole number in `1..=max`.
    pub fn size(&mut self, max: u64) -> usize {
        (self.bits() % max + 1) as usize
    }

    /// A tensor of small whole numbers, so that sums and products are exact.
    pub fn tensor(&mut self, shape: &[usize]) -> Tensor {
        let count = shape.iter().product();
        let values = (0..count)
            .map(|_| (self.bits() % 19) as f64 - 9.0)
            .collect();
        Tensor::from_vec(values, shape).unwrap()
    }
}

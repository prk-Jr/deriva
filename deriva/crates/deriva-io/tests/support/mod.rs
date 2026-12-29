//! Helpers shared by the model-file tests.

use deriva_tensor::Tensor;

/// The bit pattern of every number, so that equal means identical.
pub fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor.iter().map(f64::to_bits).collect()
}

/// Every proper prefix of `bytes` must be rejected.
pub fn every_prefix_fails<T, E>(bytes: &[u8], load: impl Fn(&[u8]) -> Result<T, E>) {
    for end in 0..bytes.len() {
        assert!(
            load(&bytes[..end]).is_err(),
            "a prefix of {end} bytes loaded"
        );
    }
}

/// Owned names from string literals. The text-model tests do not need it.
#[allow(dead_code)]
pub fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}

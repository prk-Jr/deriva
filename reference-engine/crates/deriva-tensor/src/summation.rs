//! Three ways to add a list of numbers, with different rounding error.

/// Below this many values, pairwise summation adds them one by one.
const BLOCK: usize = 32;

/// Adds from left to right. The error bound grows with the number of values.
pub fn naive_sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |sum, &x| sum + x)
}

/// Adds the two halves separately, then their sums.
///
/// The error bound grows with the logarithm of the number of values.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    if values.len() <= BLOCK {
        return naive_sum(values);
    }
    let (left, right) = values.split_at(values.len() / 2);
    pairwise_sum(left) + pairwise_sum(right)
}

/// Kahan's compensated sum: measures each rounding error and feeds it back.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut lost = 0.0; // what rounding added too much, so far uncorrected
    for &x in values {
        let corrected = x - lost;
        let next = sum + corrected;
        lost = (next - sum) - corrected;
        sum = next;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_agree_when_nothing_is_rounded() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        for sum in [naive_sum, pairwise_sum, kahan_sum] {
            assert_eq!(sum(&values), 5050.0);
            assert_eq!(sum(&[]), 0.0);
            assert_eq!(sum(&[2.5]), 2.5);
        }
    }

    #[test]
    fn kahan_recovers_digits_the_naive_sum_drops() {
        // Neighbouring f64 values near 1e16 are 2 apart, so 1e16 + 1 is a tie
        // that rounds back to 1e16.
        let values = [1e16, 1.0, 1.0];
        assert_eq!(naive_sum(&values), 1e16);
        assert_eq!(kahan_sum(&values), 1e16 + 2.0);
    }

    #[test]
    fn pairwise_beats_naive_on_a_million_tenths() {
        let values = vec![0.1; 1_000_000];
        let error = |sum: f64| (sum - 100_000.0).abs();
        assert!(error(pairwise_sum(&values)) < error(naive_sum(&values)) / 1000.0);
        assert!(error(kahan_sum(&values)) <= error(pairwise_sum(&values)));
    }
}

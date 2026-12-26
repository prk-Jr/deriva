//! A synthetic task that only attention can solve.

use deriva_nn::{NnError, Random};

/// One sequence of `len` tokens drawn uniformly from `vocab`, with the
/// targets of the "k back" task: `targets[t] = tokens[t - k]`. Positions
/// before `k` have no defined target and get 0; score from `k` on.
///
/// # Errors
///
/// [`NnError::Zero`] if `vocab` is 0, [`NnError::InvalidSetting`] unless
/// `k < len`.
pub fn k_back(
    random: &mut Random,
    len: usize,
    vocab: usize,
    k: usize,
) -> Result<(Vec<usize>, Vec<usize>), NnError> {
    if vocab == 0 {
        return Err(NnError::Zero { what: "tokens" });
    }
    if k >= len {
        return Err(NnError::InvalidSetting {
            name: "k (it must be below the length)",
            value: k as f64,
        });
    }
    let tokens: Vec<usize> = (0..len).map(|_| random.below(vocab)).collect();
    let targets = (0..len)
        .map(|t| if t < k { 0 } else { tokens[t - k] })
        .collect();
    Ok((tokens, targets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_repeat_the_token_k_steps_back() {
        let (tokens, targets) = k_back(&mut Random::new(7), 6, 4, 2).unwrap();
        assert_eq!(targets[..2], [0, 0]);
        assert_eq!(targets[2..], tokens[..4]);
        assert!(tokens.iter().all(|&t| t < 4));
        assert!(k_back(&mut Random::new(7), 3, 4, 3).is_err());
        assert!(k_back(&mut Random::new(7), 3, 0, 1).is_err());
    }
}

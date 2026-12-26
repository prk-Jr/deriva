//! Language modelling: next-token windows of a text, and generation.

use deriva_nn::{NnError, Random};

use crate::Transformer;

/// The window of `len` tokens starting at `start`, and as targets the same
/// window shifted one token later: each position predicts the next token.
///
/// # Errors
///
/// [`NnError::NotEnoughExamples`] if the text ends before `start + len + 1`,
/// [`NnError::Zero`] if `len` is 0.
pub fn next_token_window(
    ids: &[usize],
    start: usize,
    len: usize,
) -> Result<(Vec<usize>, Vec<usize>), NnError> {
    if len == 0 {
        return Err(NnError::Zero { what: "positions" });
    }
    let end = start.saturating_add(len).saturating_add(1);
    if end > ids.len() {
        return Err(NnError::NotEnoughExamples {
            requested: end,
            available: ids.len(),
        });
    }
    Ok((ids[start..end - 1].to_vec(), ids[start + 1..end].to_vec()))
}

/// How [`generate`] turns a row of scores into the next token.
#[derive(Debug, Clone)]
pub enum Decoding {
    /// Always the highest score; ties go to the first.
    Greedy,
    /// A random token, drawn with probability softmax(scores / temperature).
    Sample {
        /// Above 1 flattens the distribution, below 1 sharpens it.
        temperature: f64,
        /// The seeded generator to draw from.
        random: Random,
    },
}

impl Decoding {
    /// Picks one token id from a row of scores.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no scores, [`NnError::NotFinite`] if a score is
    /// not finite, [`NnError::InvalidSetting`] unless the temperature is
    /// positive and finite.
    pub fn choose(&mut self, scores: &[f64]) -> Result<usize, NnError> {
        if scores.is_empty() {
            return Err(NnError::Zero { what: "scores" });
        }
        if !scores.iter().all(|s| s.is_finite()) {
            return Err(NnError::NotFinite { what: "a score" });
        }
        let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        let Self::Sample {
            temperature,
            random,
        } = self
        else {
            return Ok(best);
        };
        let t = *temperature;
        if !(t.is_finite() && t > 0.0) {
            return Err(NnError::InvalidSetting {
                name: "the temperature",
                value: t,
            });
        }
        // Shifted by the largest score, so the largest weight is exactly 1.
        let weights: Vec<f64> = scores
            .iter()
            .map(|s| ((s - scores[best]) / t).exp())
            .collect();
        let mut remaining = random.uniform() * weights.iter().sum::<f64>();
        for (id, &w) in weights.iter().enumerate() {
            if remaining < w {
                return Ok(id);
            }
            remaining -= w;
        }
        Ok(best) // reached only if rounding leaves a sliver at the end
    }
}

/// Extends `prompt` by `count` tokens, one at a time. Each is chosen from the
/// scores of the last position, computed from at most the last `context`
/// tokens.
///
/// # Errors
///
/// [`NnError::Zero`] for an empty prompt or a context of 0, or as
/// [`Transformer::forward`] and [`Decoding::choose`].
pub fn generate(
    model: &Transformer,
    prompt: &[usize],
    count: usize,
    context: usize,
    decoding: &mut Decoding,
) -> Result<Vec<usize>, NnError> {
    if context == 0 {
        return Err(NnError::Zero { what: "context" });
    }
    if prompt.is_empty() {
        return Err(NnError::Zero {
            what: "prompt tokens",
        });
    }
    let mut tokens = prompt.to_vec();
    for _ in 0..count {
        let start = tokens.len().saturating_sub(context);
        let logits = model.forward(&tokens[start..])?.value();
        let last = logits.select(0, logits.shape()[0] - 1)?.to_vec();
        tokens.push(decoding.choose(&last)?);
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_predict_the_next_token() {
        let ids = [10, 11, 12, 13, 14];
        let (x, y) = next_token_window(&ids, 1, 3).unwrap();
        assert_eq!((x, y), (vec![11, 12, 13], vec![12, 13, 14]));
        let error = next_token_window(&ids, 2, 3).unwrap_err();
        let expected = NnError::NotEnoughExamples {
            requested: 6,
            available: 5,
        };
        assert_eq!(error, expected);
        assert!(next_token_window(&ids, 0, 0).is_err());
    }

    #[test]
    fn greedy_takes_the_first_largest_score() {
        assert_eq!(Decoding::Greedy.choose(&[1.0, 3.0, 3.0]), Ok(1));
        assert_eq!(
            Decoding::Greedy.choose(&[1.0, f64::NAN]),
            Err(NnError::NotFinite { what: "a score" })
        );
        assert_eq!(
            Decoding::Greedy.choose(&[]),
            Err(NnError::Zero { what: "scores" })
        );
    }
}

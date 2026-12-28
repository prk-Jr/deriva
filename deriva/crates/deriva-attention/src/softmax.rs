//! Row-wise softmax with a mask, stable for large scores.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// The `[len, len]` causal mask: 1 where column `j <= row i` (a position
/// may look at itself and earlier positions), 0 above the diagonal.
///
/// # Errors
///
/// [`NnError::Zero`] if `len` is 0.
pub fn causal_mask(len: usize) -> Result<Tensor, NnError> {
    if len == 0 {
        return Err(NnError::Zero { what: "positions" });
    }
    let values = (0..len * len).map(|k| if k % len <= k / len { 1.0 } else { 0.0 });
    Ok(Tensor::from_vec(values.collect(), &[len, len])?)
}

/// The largest allowed score of each row, as a `[rows, 1]` tensor. NaN if an
/// allowed score is NaN.
fn allowed_maxima(scores: &Tensor, mask: &Tensor, columns: usize) -> Result<Tensor, NnError> {
    let (values, allowed) = (scores.to_vec(), mask.to_vec());
    let mut maxima = Vec::with_capacity(values.len() / columns);
    for (row, keep) in values
        .chunks_exact(columns)
        .zip(allowed.chunks_exact(columns))
    {
        let mut best = f64::NEG_INFINITY;
        for (&score, &k) in row.iter().zip(keep) {
            if k == 1.0 && (score.is_nan() || score > best) {
                best = score;
            }
        }
        maxima.push(best);
    }
    let rows = maxima.len();
    Ok(Tensor::from_vec(maxima, &[rows, 1])?)
}

/// Softmax of every row of `scores` over the positions where `mask` is 1.
/// Masked positions get weight exactly 0, and their scores get gradient 0.
///
/// Each row is shifted by its largest allowed score, held as a constant, so
/// no exponential exceeds 1. The shift is multiplied by the mask *before*
/// the exponential, so a large masked score cannot overflow. A NaN or `+inf`
/// score anywhere in a row, or a masked infinity, makes the row NaN. An
/// allowed `-inf` gets weight 0, unless every allowed score of its row is
/// `-inf`.
///
/// # Errors
///
/// [`NnError::Shape`] unless `scores` is a matrix and `mask` has its shape;
/// [`NnError::Zero`] for no columns; [`NnError::InvalidSetting`] if a mask entry is not 0 or 1 or a row has
/// no allowed position.
pub fn masked_softmax(scores: &Var, mask: &Tensor) -> Result<Var, NnError> {
    let value = scores.value();
    let shape = value.shape().to_vec();
    if shape.len() != 2 || mask.shape() != shape.as_slice() {
        return Err(NnError::Shape {
            op: "masked_softmax mask",
            expected: shape,
            actual: mask.shape().to_vec(),
        });
    }
    if shape[1] == 0 {
        return Err(NnError::Zero { what: "columns" });
    }
    if let Some(&bad) = mask.to_vec().iter().find(|&&k| k != 0.0 && k != 1.0) {
        return Err(NnError::InvalidSetting {
            name: "a mask entry",
            value: bad,
        });
    }
    let row_totals = mask.sum_axis(1, false)?;
    if let Some(row) = row_totals.iter().position(|total| total == 0.0) {
        return Err(NnError::InvalidSetting {
            name: "the allowed positions in mask row",
            value: row as f64,
        });
    }
    let largest = Var::constant(allowed_maxima(&value, mask, shape[1])?);
    let keep = Var::constant(mask.clone());
    let shifted = scores.try_sub(&largest)?.try_mul(&keep)?;
    let exponentials = shifted.exp().try_mul(&keep)?;
    let totals = exponentials.sum_axis(1, true)?;
    Ok(exponentials.try_div(&totals)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_causal_mask_is_lower_triangular() {
        let mask = causal_mask(3).unwrap();
        assert_eq!(mask.to_vec(), [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(causal_mask(0), Err(NnError::Zero { what: "positions" }));
    }

    #[test]
    fn maxima_ignore_masked_scores_but_not_nan() {
        let scores = Tensor::from_vec(vec![1.0, 9.0, f64::NAN, 2.0], &[2, 2]).unwrap();
        let mask = Tensor::from_vec(vec![1.0, 0.0, 1.0, 1.0], &[2, 2]).unwrap();
        let maxima = allowed_maxima(&scores, &mask, 2).unwrap().to_vec();
        assert_eq!(maxima[0], 1.0);
        assert!(maxima[1].is_nan());
    }
}

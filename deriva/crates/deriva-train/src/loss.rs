//! Softmax cross-entropy that picks each row's correct log-probability with
//! `gather` instead of multiplying by a one-hot matrix.

use deriva_nn::{NnError, log_softmax};
use deriva_tensor::Var;

/// The mean over the rows of minus the log of the probability given to the
/// correct class. The same function as [`deriva_nn::cross_entropy`], with the
/// same errors in the same order; only the pick differs.
///
/// The row maximum is subtracted as a constant inside
/// [`deriva_nn::log_softmax`]. Keeping it in the graph (with
/// `Var::max_axis`) would give the same gradient at a higher cost.
///
/// # Errors
///
/// If the logits are not a matrix, a logit is not finite, the number of
/// labels differs from the number of rows or is 0, or a label is out of range.
pub fn cross_entropy(logits: &Var, labels: &[usize]) -> Result<Var, NnError> {
    let log_p = log_softmax(logits)?;
    let shape = log_p.shape();
    let (rows, classes) = (shape[0], shape[1]);
    if rows != labels.len() {
        return Err(NnError::LabelCount {
            examples: rows,
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    let mut positions = Vec::with_capacity(rows);
    for (row, &label) in labels.iter().enumerate() {
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        positions.push(row * classes + label);
    }
    // One axis of rows * classes entries, so one index picks one entry.
    let chosen = log_p.reshape(&[rows * classes])?.gather(0, &positions)?;
    Ok(chosen.sum().mul_scalar(-1.0 / rows as f64))
}

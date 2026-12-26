//! Single numbers that say how wrong predictions are.

use deriva_tensor::{Tensor, TensorError, Var};

use crate::NnError;

/// The mean of the squared differences over all elements.
///
/// # Errors
///
/// [`NnError::Shape`] unless both shapes are equal: broadcasting here would
/// silently compare the wrong numbers. An empty batch has no mean.
pub fn mean_squared_error(prediction: &Var, target: &Tensor) -> Result<Var, NnError> {
    let shape = prediction.shape();
    if shape != target.shape() {
        return Err(NnError::Shape {
            op: "mean_squared_error target",
            expected: shape,
            actual: target.shape().to_vec(),
        });
    }
    let error = prediction.try_sub(&Var::constant(target.clone()))?;
    Ok(error.try_mul(&error)?.mean()?)
}

/// `ln` of the softmax of every row, shifting before exponentiation.
///
/// Each row is shifted so that its largest value is 0 before exponentials are
/// taken. The shift is a constant: it changes neither result nor gradient.
///
/// # Errors
///
/// If the logits are not a matrix with at least one column, and
/// [`NnError::NotFinite`] if a logit is not finite or a row's shifted logits
/// are not representable (for example `[1e308, -1e308]`).
pub fn log_softmax(logits: &Var) -> Result<Var, NnError> {
    let value = logits.value();
    if value.rank() != 2 {
        return Err(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: value.rank(),
        }));
    }
    let largest = Var::constant(value.max_axis(1, true)?);
    let shifted = logits.try_sub(&largest)?;
    if !shifted.value().iter().all(f64::is_finite) {
        return Err(NnError::NotFinite {
            what: "shifted logits",
        });
    }
    let log_total = shifted.exp().sum_axis(1, true)?.ln();
    Ok(shifted.try_sub(&log_total)?)
}

/// A matrix with a 1 in each row at the column of its label, otherwise 0.
///
/// # Errors
///
/// [`NnError::LabelOutOfRange`], or [`TensorError::SizeOverflow`] (inside
/// [`NnError::Tensor`]) before anything is allocated if the matrix is too
/// large to store.
pub fn one_hot(labels: &[usize], classes: usize) -> Result<Tensor, NnError> {
    let count = deriva_tensor::shape::element_count(&[labels.len(), classes])?;
    let mut data = vec![0.0; count];
    for (row, &label) in labels.iter().enumerate() {
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        data[row * classes + label] = 1.0;
    }
    Ok(Tensor::from_vec(data, &[labels.len(), classes])?)
}

/// Softmax cross-entropy: the mean over the rows of minus the log of the
/// probability given to the correct class. Takes logits, not probabilities,
/// and needs them to be finite.
///
/// # Errors
///
/// If the logits are not a matrix, the number of labels differs from the
/// number of rows or is 0, or a label is out of range. [`NnError::NotFinite`]
/// as for [`log_softmax`].
pub fn cross_entropy(logits: &Var, labels: &[usize]) -> Result<Var, NnError> {
    let log_p = log_softmax(logits)?;
    let shape = log_p.shape();
    if shape[0] != labels.len() {
        return Err(NnError::LabelCount {
            examples: shape[0],
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    let chosen = log_p.try_mul(&Var::constant(one_hot(labels, shape[1])?))?;
    Ok(chosen.sum().mul_scalar(-1.0 / labels.len() as f64))
}

//! Numbers for people: how often predictions are right, and how they fail.

use deriva_tensor::{Tensor, TensorError};

use crate::NnError;

/// The column of the largest score in each row. Ties go to the first.
///
/// # Errors
///
/// If the scores are not a matrix with at least one column, or a score is NaN.
pub fn predictions(scores: &Tensor) -> Result<Vec<usize>, NnError> {
    let &[_, classes] = scores.shape() else {
        return Err(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: scores.rank(),
        }));
    };
    if classes == 0 {
        return Err(NnError::Zero { what: "classes" });
    }
    if scores.iter().any(f64::is_nan) {
        return Err(NnError::NotFinite { what: "a score" });
    }
    let values = scores.to_vec();
    let best = |row: &[f64]| {
        let mut best = 0;
        for (column, &score) in row.iter().enumerate() {
            if score > row[best] {
                best = column;
            }
        }
        best
    };
    Ok(values.chunks_exact(classes).map(best).collect())
}

/// The fraction of predictions equal to their label.
///
/// # Errors
///
/// If the lengths differ or are 0.
pub fn accuracy(predicted: &[usize], labels: &[usize]) -> Result<f64, NnError> {
    check_lengths(predicted, labels)?;
    let right = predicted.iter().zip(labels).filter(|(p, l)| p == l).count();
    Ok(right as f64 / labels.len() as f64)
}

/// Counts by class: row = true class, column = predicted class.
///
/// # Errors
///
/// If the lengths differ or are 0, or a class is out of range.
pub fn confusion_matrix(
    predicted: &[usize],
    labels: &[usize],
    classes: usize,
) -> Result<Vec<Vec<usize>>, NnError> {
    check_lengths(predicted, labels)?;
    let mut counts = vec![vec![0; classes]; classes];
    for (&p, &l) in predicted.iter().zip(labels) {
        let label = p.max(l);
        if label >= classes {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        counts[l][p] += 1;
    }
    Ok(counts)
}

fn check_lengths(predicted: &[usize], labels: &[usize]) -> Result<(), NnError> {
    if predicted.len() != labels.len() {
        return Err(NnError::LabelCount {
            examples: predicted.len(),
            labels: labels.len(),
        });
    }
    if labels.is_empty() {
        return Err(NnError::Zero { what: "examples" });
    }
    Ok(())
}

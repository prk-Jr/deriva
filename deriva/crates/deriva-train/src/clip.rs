//! The size of all gradients together, and clipping it.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Every parameter's gradient, or the position of the first one missing.
pub(crate) fn gradients(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .enumerate()
        .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
        .collect()
}

/// The Euclidean norm of the gradients of all parameters taken as one long
/// vector: the square root of the sum of every squared element.
///
/// Elements are divided by the largest magnitude before squaring, so
/// gradients near `1e200` do not overflow.
///
/// # Errors
///
/// [`NnError::MissingGradient`], or [`NnError::NotFinite`] if an element or
/// the norm itself is not finite.
pub fn gradient_norm(parameters: &[Var]) -> Result<f64, NnError> {
    norm_of(&gradients(parameters)?)
}

fn norm_of(grads: &[Tensor]) -> Result<f64, NnError> {
    let mut largest = 0.0_f64;
    for x in grads.iter().flat_map(Tensor::iter) {
        if !x.is_finite() {
            return Err(NnError::NotFinite { what: "a gradient" });
        }
        largest = largest.max(x.abs());
    }
    if largest == 0.0 {
        return Ok(0.0);
    }
    let scaled_squares: f64 = grads
        .iter()
        .map(|g| g.map(|x| (x / largest) * (x / largest)).sum())
        .sum();
    let norm = largest * scaled_squares.sqrt();
    if norm.is_finite() {
        Ok(norm)
    } else {
        Err(NnError::NotFinite {
            what: "the gradient norm",
        })
    }
}

/// Scales every gradient by the same factor so that their joint norm is at
/// most `max_norm`, up to rounding. Gradients already within the limit are
/// left untouched. Returns the norm before clipping.
///
/// # Errors
///
/// [`NnError::InvalidSetting`] unless `max_norm` is positive and finite, and
/// as [`gradient_norm`]; on any error no gradient changes.
pub fn clip_gradient_norm(parameters: &[Var], max_norm: f64) -> Result<f64, NnError> {
    if !(max_norm.is_finite() && max_norm > 0.0) {
        let name = "the maximum gradient norm";
        return Err(NnError::InvalidSetting {
            name,
            value: max_norm,
        });
    }
    let grads = gradients(parameters)?;
    let norm = norm_of(&grads)?;
    if norm > max_norm {
        // x / norm is at most 1 in size, so neither step can overflow, and
        // a finite gradient never becomes 0 unless its true value underflows.
        // (A precomputed norm / max_norm could overflow to infinity.)
        for (p, g) in parameters.iter().zip(grads) {
            p.set_grad(g.map(|x| x / norm * max_norm))?;
        }
    }
    Ok(norm)
}

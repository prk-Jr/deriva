//! CPU-only training with a chosen matrix product.

use deriva_nn::{Dataset, EpochRecord, FitSettings, Layer, NnError, Optimizer, Random, fit};
use deriva_tensor::Var;

use crate::CpuBackend;

/// Runs the existing trainer with one CPU kernel for autograd matrix products.
///
/// This scope covers training and validation. Every matrix-product node
/// retains the chosen function for its two backward products.
///
/// # Errors
///
/// As fit.
pub fn fit_with_backend(
    backend: CpuBackend,
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    train: &Dataset,
    validation: &Dataset,
    settings: FitSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    Var::with_matmul_kernel(backend.kernel(), || {
        fit(model, optimizer, train, validation, settings, random)
    })
}

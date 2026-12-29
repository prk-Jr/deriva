//! Standardization whose statistics can be saved with a model.
//!
//! Part IV's `Standardizer` keeps its means and standard deviations private,
//! so a saved model could not carry them. `Scaler` computes them with the
//! same tensor operations, in the same order, so it gives bit-identical
//! results, and it lets you read them and rebuild it from them.

use deriva_nn::{Dataset, NnError};
use deriva_tensor::Tensor;

/// Shifts and scales each feature to mean 0 and variance 1, using statistics
/// measured on the training rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaler {
    mean: Tensor,
    std: Tensor,
}

impl Scaler {
    /// Measures the mean and standard deviation of each feature. A constant
    /// feature is divided by 1, as in Part IV.
    ///
    /// # Errors
    ///
    /// [`NnError::NotFinite`] if a statistic overflows.
    pub fn fit(data: &Dataset) -> Result<Self, NnError> {
        let x = data.features();
        let mean = x.mean_axis(0, true)?;
        let spread = x.try_sub(&mean)?;
        let variance = spread.try_mul(&spread)?.mean_axis(0, true)?;
        if !mean.iter().chain(variance.iter()).all(f64::is_finite) {
            return Err(NnError::NotFinite {
                what: "standardization statistics",
            });
        }
        let std = variance.zip_with(&mean, "standardize", |variance, mean| {
            let std = variance.sqrt();
            if std <= 1e-12 * mean.abs() { 1.0 } else { std }
        })?;
        Ok(Self { mean, std })
    }

    /// A scaler from saved statistics.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no features, [`NnError::Shape`] if the lists
    /// differ in length, [`NnError::NotFinite`] for a non-finite statistic,
    /// and [`NnError::InvalidSetting`] for a standard deviation that is not
    /// positive.
    pub fn from_parts(mean: Vec<f64>, std: Vec<f64>) -> Result<Self, NnError> {
        if mean.is_empty() {
            return Err(NnError::Zero { what: "features" });
        }
        if mean.len() != std.len() {
            return Err(NnError::Shape {
                op: "scaler statistics",
                expected: vec![mean.len()],
                actual: vec![std.len()],
            });
        }
        if !mean.iter().chain(&std).all(|v| v.is_finite()) {
            return Err(NnError::NotFinite {
                what: "a standardization statistic",
            });
        }
        if let Some(&value) = std.iter().find(|&&s| s <= 0.0) {
            let name = "a standard deviation";
            return Err(NnError::InvalidSetting { name, value });
        }
        let width = mean.len();
        Ok(Self {
            mean: Tensor::from_vec(mean, &[1, width])?,
            std: Tensor::from_vec(std, &[1, width])?,
        })
    }

    /// The number of features.
    pub fn width(&self) -> usize {
        self.mean.len()
    }

    /// The mean of each feature.
    pub fn mean(&self) -> Vec<f64> {
        self.mean.to_vec()
    }

    /// The standard deviation of each feature (1 for a constant one).
    pub fn std(&self) -> Vec<f64> {
        self.std.to_vec()
    }

    /// Scales a `[rows, width]` matrix.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for another width.
    pub fn apply_features(&self, features: &Tensor) -> Result<Tensor, NnError> {
        if features.rank() != 2 || features.shape()[1] != self.width() {
            return Err(NnError::Shape {
                op: "standardize",
                expected: vec![features.shape().first().copied().unwrap_or(0), self.width()],
                actual: features.shape().to_vec(),
            });
        }
        Ok(features.try_sub(&self.mean)?.try_div(&self.std)?)
    }

    /// The dataset with every feature scaled.
    ///
    /// # Errors
    ///
    /// As [`Scaler::apply_features`], and [`NnError::NotFinite`] if a scaled
    /// value overflows.
    pub fn apply(&self, data: &Dataset) -> Result<Dataset, NnError> {
        let scaled = self.apply_features(data.features())?;
        Dataset::new(scaled, data.labels().to_vec(), data.classes())
    }
}

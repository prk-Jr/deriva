//! Labelled examples, and how to divide and scale them.

use deriva_tensor::{Tensor, TensorError};

use crate::{NnError, Random};

/// Examples as the rows of a matrix, with one class label per row.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    features: Tensor,
    labels: Vec<usize>,
    classes: usize,
}

impl Dataset {
    /// A dataset of labelled rows.
    ///
    /// # Errors
    ///
    /// If the features are not a matrix, there are no examples, the number of
    /// labels differs from the number of rows, a label is not below
    /// `classes`, or a feature is not finite.
    pub fn new(features: Tensor, labels: Vec<usize>, classes: usize) -> Result<Self, NnError> {
        let &[examples, _] = features.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: features.rank(),
            }));
        };
        if examples == 0 {
            return Err(NnError::Zero { what: "examples" });
        }
        if examples != labels.len() {
            let labels = labels.len();
            return Err(NnError::LabelCount { examples, labels });
        }
        if let Some(&label) = labels.iter().find(|&&label| label >= classes) {
            return Err(NnError::LabelOutOfRange { label, classes });
        }
        if !features.iter().all(f64::is_finite) {
            return Err(NnError::NotFinite { what: "a feature" });
        }
        Ok(Self {
            features: features.to_contiguous(),
            labels,
            classes,
        })
    }

    /// The examples, one per row.
    pub fn features(&self) -> &Tensor {
        &self.features
    }

    /// The class of each example.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// The number of classes.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The number of examples.
    pub fn examples(&self) -> usize {
        self.labels.len()
    }

    /// The number of features of each example.
    pub fn width(&self) -> usize {
        self.features.shape()[1]
    }

    /// The chosen rows, in the given order.
    ///
    /// # Errors
    ///
    /// [`NnError::NotEnoughExamples`] for a row that does not exist, and
    /// [`NnError::Zero`] if no rows are chosen.
    pub fn subset(&self, rows: &[usize]) -> Result<Self, NnError> {
        let (available, width) = (self.examples(), self.width());
        let values = self.features.to_vec();
        let count = deriva_tensor::shape::element_count(&[rows.len(), width])?;
        let mut data = Vec::with_capacity(count);
        let mut labels = Vec::with_capacity(rows.len());
        for &row in rows {
            let requested = row.saturating_add(1);
            let label = *self.labels.get(row).ok_or(NnError::NotEnoughExamples {
                requested,
                available,
            })?;
            labels.push(label);
            data.extend_from_slice(&values[row * width..requested * width]);
        }
        let features = Tensor::from_vec(data, &[rows.len(), width])?;
        Self::new(features, labels, self.classes)
    }

    /// Shuffles the rows and deals them into parts that share no row.
    ///
    /// # Errors
    ///
    /// [`NnError::NotEnoughExamples`] if the sizes add to more rows than there
    /// are, and [`NnError::Zero`] if a size is 0.
    pub fn split(&self, sizes: &[usize], random: &mut Random) -> Result<Vec<Self>, NnError> {
        let available = self.examples();
        let requested = sizes
            .iter()
            .try_fold(0_usize, |sum, &size| sum.checked_add(size))
            .ok_or(NnError::NotEnoughExamples {
                requested: usize::MAX,
                available,
            })?;
        if requested > available {
            return Err(NnError::NotEnoughExamples {
                requested,
                available,
            });
        }
        let mut order: Vec<usize> = (0..available).collect();
        random.shuffle(&mut order);
        let mut start = 0;
        let mut parts = Vec::new();
        for size in sizes {
            parts.push(self.subset(&order[start..start + size])?);
            start += size;
        }
        Ok(parts)
    }
}

/// Shifts and scales each feature to mean 0 and variance 1.
///
/// Fit it on the training set only, then apply it to every set.
#[derive(Debug, Clone, PartialEq)]
pub struct Standardizer {
    mean: Tensor,
    std: Tensor,
}

impl Standardizer {
    /// Measures the mean and standard deviation of each feature.
    ///
    /// # Errors
    ///
    /// If a tensor operation fails, and [`NnError::NotFinite`] if a mean or
    /// variance overflows (for example for features of ±1e200).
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
        // A constant feature has no spread beyond rounding: divide it by 1.
        let std = variance.zip_with(&mean, "standardize", |variance, mean| {
            let std = variance.sqrt();
            if std <= 1e-12 * mean.abs() { 1.0 } else { std }
        })?;
        Ok(Self { mean, std })
    }

    /// The dataset with every feature shifted and scaled.
    ///
    /// # Errors
    ///
    /// If the dataset has another number of features, and
    /// [`NnError::NotFinite`] if a standardized feature is not finite.
    pub fn apply(&self, data: &Dataset) -> Result<Dataset, NnError> {
        if data.width() != self.mean.len() {
            return Err(NnError::Shape {
                op: "standardize",
                expected: vec![data.examples(), self.mean.len()],
                actual: data.features().shape().to_vec(),
            });
        }
        let scaled = data.features().try_sub(&self.mean)?.try_div(&self.std)?;
        Dataset::new(scaled, data.labels().to_vec(), data.classes())
    }
}

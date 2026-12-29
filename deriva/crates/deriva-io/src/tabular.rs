//! A saved classifier for rows of numbers: class names, the scaler fitted on
//! the training rows, and the Part VII model archive of the MLP.
//!
//! Payload of a tabular file (after the header in [`crate::archive`]):
//! class count and names; feature count, means and standard deviations;
//! the length of the Part VII archive and its bytes, unchanged.

use deriva_engine::model::Model;
use deriva_nn::metrics::predictions;
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

use crate::Scaler;
use crate::archive::{
    ArchiveError, Kind, Reader, Writer, check_classes, read_classes, write_classes,
};
use crate::csv::MAX_FEATURES;

/// Everything needed to classify a raw row: scale it, run the MLP, name the
/// class with the largest score.
pub struct TabularModel {
    classes: Vec<String>,
    scaler: Scaler,
    model: Model,
}

impl TabularModel {
    /// Puts the pieces together.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] unless the model takes one input per scaled
    /// feature and gives one score per class, and the class names are
    /// non-empty and distinct.
    pub fn new(classes: Vec<String>, scaler: Scaler, model: Model) -> Result<Self, ArchiveError> {
        let parameters = model.parameters();
        let (first, last) = match (parameters.first(), parameters.last()) {
            (Some(first), Some(last)) => (first.shape(), last.shape()),
            _ => return Err(ArchiveError::Invalid("a model without layers".into())),
        };
        if first[0] != scaler.width() {
            let (inputs, features) = (first[0], scaler.width());
            return Err(ArchiveError::Invalid(format!(
                "the network takes {inputs} inputs, the scaler has {features} features"
            )));
        }
        check_classes(&classes, Some(last[0]))?;
        Ok(Self {
            classes,
            scaler,
            model,
        })
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The statistics applied before the network.
    pub fn scaler(&self) -> &Scaler {
        &self.scaler
    }

    /// The network.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// One row of class scores (logits) per row of raw features.
    ///
    /// # Errors
    ///
    /// [`NnError::Shape`] for another number of features.
    pub fn scores(&self, features: &Tensor) -> Result<Tensor, NnError> {
        let scaled = self.scaler.apply_features(features)?;
        Ok(self.model.forward(&Var::constant(scaled))?.value())
    }

    /// The label with the largest score for each row.
    ///
    /// # Errors
    ///
    /// As [`TabularModel::scores`].
    pub fn predict(&self, features: &Tensor) -> Result<Vec<usize>, NnError> {
        predictions(&self.scores(features)?)
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter or statistic is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let mut writer = Writer::new(Kind::Tabular);
        write_classes(&mut writer, &self.classes)?;
        writer.size("features", self.scaler.width())?;
        for value in self.scaler.mean() {
            writer.number("a feature mean", value)?;
        }
        for value in self.scaler.std() {
            writer.number("a feature standard deviation", value)?;
        }
        let archive = self.model.to_bytes().map_err(ArchiveError::Model)?;
        writer.blob("the model archive", &archive)?;
        Ok(writer.finish())
    }

    /// Reads and checks a tabular file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]: wrong header or kind, truncation, trailing
    /// bytes, non-finite numbers, or pieces that do not fit together.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Tabular)?;
        let classes = read_classes(&mut reader)?;
        let width = reader.size("features", MAX_FEATURES)?;
        if width == 0 {
            return Err(ArchiveError::Invalid("a scaler without features".into()));
        }
        let mut read = |what| (0..width).map(|_| reader.number(what)).collect();
        let mean: Result<Vec<f64>, _> = read("a feature mean");
        let mean = mean?;
        let std: Result<Vec<f64>, _> = read("a feature standard deviation");
        let scaler = Scaler::from_parts(mean, std?)?;
        let archive = reader.blob("the model archive", u32::MAX as usize)?;
        let model = Model::from_bytes(archive).map_err(ArchiveError::Model)?;
        reader.finish()?;
        Self::new(classes, scaler, model)
    }
}

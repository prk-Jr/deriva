//! Builds one model of each kind, saves it to bytes, loads it back and
//! checks that the loaded model computes exactly the same numbers.

use std::error::Error;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_engine::model::{HiddenActivation, Model};
use deriva_io::{CnnSpec, ImageModel, Scaler, TabularModel, TextModel, kind_of};
use deriva_nn::{Dataset, Init, Random};
use deriva_tensor::Tensor;

fn same_bits(a: &Tensor, b: &Tensor) -> bool {
    a.shape() == b.shape()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn report(bytes: &[u8], same: bool) -> Result<(), Box<dyn Error>> {
    let kind = kind_of(bytes)?;
    println!(
        "{:<7} {:>6} bytes; reloaded output bit-identical: {same}",
        kind.name(),
        bytes.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut random = Random::new(7);
    let rows: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.5).collect();
    let rows = Tensor::from_vec(rows, &[3, 4])?;
    let data = Dataset::new(rows.clone(), vec![0, 1, 2], 3)?;
    let mlp = Model::new(
        &[4, 8, 3],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut random,
    )?;
    let classes = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let tabular = TabularModel::new(classes, Scaler::fit(&data)?, mlp)?;
    let bytes = tabular.to_bytes()?;
    let loaded = TabularModel::from_bytes(&bytes)?;
    report(
        &bytes,
        same_bits(&tabular.scores(&rows)?, &loaded.scores(&rows)?),
    )?;

    let shapes = ["plus", "cross", "ell", "tee"].map(String::from).to_vec();
    let cnn = ImageModel::new(CnnSpec::part_nine(8, 8, 4), shapes, &mut random)?;
    let images = Tensor::from_vec((0..128).map(|i| f64::from(i % 5)).collect(), &[2, 64])?;
    let bytes = cnn.to_bytes()?;
    let loaded = ImageModel::from_bytes(&bytes)?;
    report(
        &bytes,
        same_bits(&cnn.scores(&images)?, &loaded.scores(&images)?),
    )?;

    let vocabulary = Vocabulary::from_text("to be or not to be");
    let config = TransformerConfig {
        vocab: vocabulary.len(),
        dim: 16,
        heads: 2,
        layers: 1,
        hidden: 32,
        positions: true,
    };
    let text = TextModel::new(vocabulary, 8, Transformer::new(config, &mut random)?)?;
    let tokens = text.vocabulary().encode("not to")?;
    let bytes = text.to_bytes()?;
    let loaded = TextModel::from_bytes(&bytes)?;
    let (a, b) = (
        text.model().forward(&tokens)?.value(),
        loaded.model().forward(&tokens)?.value(),
    );
    report(&bytes, same_bits(&a, &b))?;

    let mut damaged = bytes.clone();
    damaged.truncate(bytes.len() - 1);
    if let Err(error) = TextModel::from_bytes(&damaged) {
        println!("one byte short: {error}");
    }
    if let Err(error) = ImageModel::from_bytes(&bytes) {
        println!("text file read as an image model: {error}");
    }
    Ok(())
}

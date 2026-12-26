//! Characters become token ids, ids become vectors, positions become codes.
use deriva_attention::{Embedding, Vocabulary, sinusoidal_positions};
use deriva_nn::NnError;
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = "to be or not to be";
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    println!(
        "vocabulary: {:?} ({} tokens)",
        vocab.decode(&(0..vocab.len()).collect::<Vec<_>>()),
        vocab.len()
    );
    println!("ids: {ids:?}");
    println!("decoded: {:?}", vocab.decode(&ids));

    // A table with 2 numbers per token: row k is [k, 10k], easy to recognize.
    let rows: Vec<f64> = (0..vocab.len())
        .flat_map(|k| [k as f64, 10.0 * k as f64])
        .collect();
    let embedding = Embedding::from_tensor(Tensor::from_vec(rows, &[vocab.len(), 2])?);
    let first = embedding.forward(&ids[..5])?; // "to be"
    println!("vectors for \"to be\": {:?}", first.value().to_vec());
    let vectors = embedding.forward(&ids)?;
    println!("whole text: shape {:?}", vectors.shape());
    vectors.sum().backward()?;
    let grad = embedding
        .table()
        .grad()
        .ok_or(NnError::MissingGradient { parameter: 0 })?;
    let counts: Vec<f64> = grad.to_vec().chunks(2).map(|row| row[0]).collect();
    println!("table gradient, first column (uses of each token): {counts:?}");

    let codes = sinusoidal_positions(4, 4)?;
    for p in 0..4 {
        let row: Vec<String> = codes
            .select(0, p)?
            .iter()
            .map(|v| format!("{v:7.4}"))
            .collect();
        println!("position {p}: [{}]", row.join(", "));
    }
    Ok(())
}

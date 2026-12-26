//! Train a one-block transformer to repeat the token it saw K steps earlier.
//!
//! Run with `-- no-positions` to train the same model without position codes.
use deriva_attention::{Transformer, TransformerConfig, k_back, select_rows};
use deriva_nn::metrics::predictions;
use deriva_nn::{Adam, AdamSettings, NnError, Random};

const LEN: usize = 10;
const VOCAB: usize = 8;
const K: usize = 3;
const STEPS: usize = 300;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

fn sequences(random: &mut Random, count: usize) -> Result<Batch, NnError> {
    (0..count).map(|_| k_back(random, LEN, VOCAB, K)).collect()
}

/// Correct predictions at the scored positions, and how many there were.
fn accuracy(model: &Transformer, data: &Batch) -> Result<(usize, usize), NnError> {
    let scored: Vec<usize> = (K..LEN).collect();
    let mut correct = 0;
    for (tokens, targets) in data {
        let logits = select_rows(&model.forward(tokens)?, &scored)?.value();
        let predicted = predictions(&logits)?;
        let hits = predicted.iter().zip(&targets[K..]).filter(|(p, t)| p == t);
        correct += hits.count();
    }
    Ok((correct, data.len() * scored.len()))
}

fn main() -> Result<(), NnError> {
    let positions = std::env::args().nth(1).as_deref() != Some("no-positions");
    let config = TransformerConfig {
        vocab: VOCAB,
        dim: 16,
        heads: 1,
        layers: 1,
        hidden: 32,
        positions,
    };
    let model = Transformer::new(config, &mut Random::new(1))?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), settings)?;
    let test = sequences(&mut Random::new(3), 200)?;
    println!("task: predict the token {K} steps back; {VOCAB} tokens, length {LEN}");
    println!(
        "position codes: {positions}; guessing gives ln {VOCAB} = {:.4}",
        (VOCAB as f64).ln()
    );
    println!("step   0: test loss {:.4}", model.mean_loss(&test, K)?);
    let mut data = Random::new(2);
    for step in 1..=STEPS {
        let batch = sequences(&mut data, BATCH)?;
        let train = model.train_step(&mut adam, &batch, K)?;
        if step % 50 == 0 {
            let test_loss = model.mean_loss(&test, K)?;
            println!("step {step:3}: batch loss {train:.4}, test loss {test_loss:.4}");
        }
    }
    let (correct, total) = accuracy(&model, &test)?;
    println!("test accuracy: {correct}/{total}");
    let (tokens, _) = &test[0];
    println!("attention weights for tokens {tokens:?} (row = position):");
    let weights = &model.attention_weights(tokens)?[0][0];
    for (row, values) in weights.to_vec().chunks(LEN).enumerate() {
        let cells: Vec<String> = values.iter().map(|w| format!("{w:.2}")).collect();
        println!("  {row}: {}", cells.join(" "));
    }
    Ok(())
}

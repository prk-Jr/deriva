//! Train a small character-level language model on the opening of the
//! Declaration of Independence, then let it write.
use deriva_attention::{
    Decoding, Transformer, TransformerConfig, Vocabulary, generate, next_token_window,
};
use deriva_nn::{Adam, AdamSettings, NnError, Random};

const CONTEXT: usize = 32;
const STEPS: usize = 800;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// Mean of -ln p over every target of `windows`, where p comes from
/// add-one-smoothed counts of the training text: of single characters
/// (unigram), or of each character after the one before it (bigram).
fn count_baselines(train: &[usize], windows: &Batch, vocab: usize) -> (f64, f64) {
    let mut single = vec![1.0; vocab];
    let mut pair = vec![1.0; vocab * vocab];
    for (i, &id) in train.iter().enumerate() {
        single[id] += 1.0;
        if i > 0 {
            pair[train[i - 1] * vocab + id] += 1.0;
        }
    }
    let total: f64 = single.iter().sum();
    let (mut unigram, mut bigram, mut count) = (0.0, 0.0, 0.0);
    for (tokens, targets) in windows {
        for (&previous, &next) in tokens.iter().zip(targets) {
            let row = &pair[previous * vocab..(previous + 1) * vocab];
            unigram -= (single[next] / total).ln();
            bigram -= (row[next] / row.iter().sum::<f64>()).ln();
            count += 1.0;
        }
    }
    (unigram / count, bigram / count)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt");
    let file = std::fs::read_to_string(path)?;
    let text = file.trim_end(); // the same text whatever newlines end the file
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    let split = ids.len() * 9 / 10;
    let (train, validation) = (&ids[..split], &ids[split..]);
    println!(
        "text: {} characters, {} distinct; train {}, validation {} (the last tenth)",
        ids.len(),
        vocab.len(),
        train.len(),
        validation.len()
    );
    let windows: Batch = (0..(validation.len() - 1) / CONTEXT)
        .map(|i| next_token_window(validation, i * CONTEXT, CONTEXT))
        .collect::<Result<_, NnError>>()?;
    let (unigram, bigram) = count_baselines(train, &windows, vocab.len());
    let uniform = (vocab.len() as f64).ln();
    println!(
        "validation loss of counting: uniform {uniform:.4}, unigram {unigram:.4}, bigram {bigram:.4}"
    );

    let config = TransformerConfig {
        vocab: vocab.len(),
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(1))?;
    let parameters = model.parameters();
    let count: usize = parameters.iter().map(|p| p.value().len()).sum();
    println!("model: 1 block, width 32, 2 heads, MLP 64, context {CONTEXT}; {count} parameters");
    let settings = AdamSettings {
        learning_rate: 0.003,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(parameters, settings)?;
    let mut random = Random::new(2);
    for step in 1..=STEPS {
        let batch: Batch = (0..BATCH)
            .map(|_| next_token_window(train, random.below(train.len() - CONTEXT), CONTEXT))
            .collect::<Result<_, NnError>>()?;
        let loss = model.train_step(&mut adam, &batch, 0)?;
        if step % 100 == 0 {
            let valid = model.mean_loss(&windows, 0)?;
            println!(
                "step {step}: batch loss {loss:.4}, validation loss {valid:.4}, perplexity {:.2}",
                valid.exp()
            );
        }
    }
    let prompt = vocab.encode("He has ")?;
    let greedy = generate(&model, &prompt, 120, CONTEXT, &mut Decoding::Greedy)?;
    println!("greedy: {:?}", vocab.decode(&greedy));
    let mut sampling = Decoding::Sample {
        temperature: 0.8,
        random: Random::new(4),
    };
    let sampled = generate(&model, &prompt, 120, CONTEXT, &mut sampling)?;
    println!(
        "sampled (temperature 0.8, seed 4): {:?}",
        vocab.decode(&sampled)
    );
    Ok(())
}

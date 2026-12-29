//! `train-text` and `generate`: a character-level transformer.

use std::io::Write;
use std::path::Path;

use deriva::prelude::*;

use crate::files::{archive, check_out, data, load, read, write};
use crate::{CliError, Sampling, TextSettings};

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// The characters a text needs: the validation tenth must hold at least one
/// window and its next character.
pub fn characters_needed(context: usize) -> usize {
    10 * (context + 1)
}

/// Trains a one-block transformer on the first nine tenths of the text and
/// reports the loss on the last tenth every 100 steps.
///
/// # Errors
///
/// Errors of the layers and of training.
pub fn train(
    corpus: &Corpus,
    settings: &TextSettings,
    out: &mut dyn Write,
) -> Result<TextModel, CliError> {
    let (ids, vocabulary, context) = (corpus.ids(), corpus.vocabulary(), settings.context);
    let (train, validation) = ids.split_at(ids.len() * 9 / 10);
    writeln!(
        out,
        "text: {} characters, {} distinct; train {}, validation {} (the last tenth)",
        ids.len(),
        vocabulary.len(),
        train.len(),
        validation.len()
    )?;
    let windows: Batch = (0..(validation.len() - 1) / context)
        .map(|i| next_token_window(validation, i * context, context))
        .collect::<Result<_, NnError>>()?;
    let config = TransformerConfig {
        vocab: vocabulary.len(),
        dim: settings.dim,
        heads: settings.heads,
        layers: 1,
        hidden: settings.hidden,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(settings.seed))?;
    let parameters = model.parameters();
    let count: usize = parameters.iter().map(|p| p.value().len()).sum();
    writeln!(
        out,
        "model: 1 block, width {}, {} heads, MLP {}, context {context}; {count} parameters",
        settings.dim, settings.heads, settings.hidden
    )?;
    writeln!(
        out,
        "training: Adam {}, batch {}, {} steps, seed {}",
        settings.learning_rate, settings.batch, settings.steps, settings.seed
    )?;
    let adam_settings = AdamSettings {
        learning_rate: settings.learning_rate,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(parameters, adam_settings)?;
    let mut random = Random::new(settings.seed.wrapping_add(1));
    for step in 1..=settings.steps {
        let batch: Batch = (0..settings.batch)
            .map(|_| next_token_window(train, random.below(train.len() - context), context))
            .collect::<Result<_, NnError>>()?;
        let loss = model.train_step(&mut adam, &batch, 0)?;
        if step % 100 == 0 || step == settings.steps {
            let valid = model.mean_loss(&windows, 0)?;
            writeln!(
                out,
                "step {step}: batch loss {loss:.4}, validation loss {valid:.4}, perplexity {:.2}",
                valid.exp()
            )?;
        }
    }
    TextModel::new(vocabulary.clone(), context, model).map_err(CliError::Model)
}

/// `deriva train-text CORPUS --out MODEL`.
pub fn train_command(
    corpus_path: &Path,
    model_path: &Path,
    settings: &TextSettings,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    check_out(model_path)?;
    let needed = characters_needed(settings.context);
    let corpus = Corpus::from_bytes(&read(corpus_path)?, needed).map_err(data(corpus_path))?;
    let model = train(&corpus, settings, out)?;
    let bytes = model.to_bytes().map_err(archive(model_path))?;
    write(model_path, &bytes)?;
    writeln!(
        out,
        "saved {} ({} bytes)",
        model_path.display(),
        bytes.len()
    )?;
    Ok(())
}

/// `deriva generate MODEL --prompt TEXT`: the prompt and its continuation.
pub fn generate_command(
    model_path: &Path,
    prompt: &str,
    length: usize,
    sampling: Sampling,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(model_path, TextModel::from_bytes)?;
    let ids = model
        .vocabulary()
        .encode(prompt)
        .map_err(CliError::Prompt)?;
    let mut decoding = match sampling {
        Sampling::Greedy => Decoding::Greedy,
        Sampling::Sample { temperature, seed } => Decoding::Sample {
            temperature,
            random: Random::new(seed),
        },
    };
    let tokens = generate(model.model(), &ids, length, model.context(), &mut decoding)?;
    writeln!(out, "{}", model.vocabulary().decode(&tokens))?;
    Ok(())
}

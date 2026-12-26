//! The data file, sampling and generation.

use deriva_attention::{Decoding, Transformer, TransformerConfig, Vocabulary, generate};
use deriva_nn::{NnError, Random};

fn text() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt");
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn the_data_file_has_the_expected_characters() {
    let text = text();
    let text = text.trim_end();
    assert_eq!(text.chars().count(), 5932);
    assert!(text.starts_with("In Congress, July 4, 1776\n"));
    assert!(text.ends_with("or to fall themselves by their Hands."));
    let vocab = Vocabulary::from_text(text);
    assert_eq!(vocab.len(), 60);
    assert_eq!(vocab.decode(&vocab.encode(text).unwrap()), text);
}

fn sample(temperature: f64, seed: u64) -> Decoding {
    Decoding::Sample {
        temperature,
        random: Random::new(seed),
    }
}

#[test]
fn sampling_follows_the_softmax_probabilities() {
    // Scores ln 1, ln 3: probabilities 1/4 and 3/4.
    let scores = [0.0, 3.0_f64.ln()];
    let mut decoding = sample(1.0, 5);
    let draws = 8000;
    let ones = (0..draws)
        .filter(|_| decoding.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.75).abs() < 0.02, "share {share}");
    // Temperature 0.5 squares the odds: 9 to 1.
    let mut sharp = sample(0.5, 6);
    let ones = (0..draws)
        .filter(|_| sharp.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.9).abs() < 0.02, "share {share}");
}

#[test]
fn the_same_seed_draws_the_same_tokens() {
    let scores = [0.1, 0.5, -0.3, 0.2];
    let draw = |seed| {
        let mut decoding = sample(1.0, seed);
        (0..20)
            .map(|_| decoding.choose(&scores).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(9), draw(9));
    assert_ne!(draw(9), draw(10));
}

#[test]
fn bad_temperatures_are_reported() {
    for t in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let error = sample(t, 1).choose(&[0.0, 1.0]).unwrap_err();
        assert!(matches!(error, NnError::InvalidSetting { .. }), "{t}");
    }
}

fn model() -> Transformer {
    let config = TransformerConfig {
        vocab: 5,
        dim: 4,
        heads: 1,
        layers: 1,
        hidden: 8,
        positions: true,
    };
    Transformer::new(config, &mut Random::new(2)).unwrap()
}

#[test]
fn generation_appends_tokens_chosen_from_the_last_position() {
    let model = model();
    let prompt = [1, 2, 3, 4];
    for context in [1, 3] {
        let out = generate(&model, &prompt, 8, context, &mut Decoding::Greedy).unwrap();
        assert_eq!(out.len(), 12);
        assert_eq!(out[..4], prompt);
        // Each new token is the greedy choice for the `context` tokens before it.
        for end in 4_usize..12 {
            let window = &out[end.saturating_sub(context)..end];
            let logits = model.forward(window).unwrap().value();
            let last = logits.select(0, window.len() - 1).unwrap().to_vec();
            assert_eq!(
                Decoding::Greedy.choose(&last),
                Ok(out[end]),
                "context {context}"
            );
        }
    }
}

#[test]
fn generation_needs_a_prompt_and_a_context() {
    let model = model();
    let none = generate(&model, &[], 2, 3, &mut Decoding::Greedy).err();
    assert_eq!(
        none,
        Some(NnError::Zero {
            what: "prompt tokens"
        })
    );
    let blind = generate(&model, &[1], 2, 0, &mut Decoding::Greedy).err();
    assert_eq!(blind, Some(NnError::Zero { what: "context" }));
}

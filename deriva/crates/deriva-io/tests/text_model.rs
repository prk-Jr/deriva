//! The text model file: sizes, context, vocabulary and parameters.

mod support;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary};
use deriva_io::TextModel;
use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::text_model::{activation_count, parameter_count};
use deriva_nn::Random;
use support::{bits, every_prefix_fails};

fn config(vocab: usize) -> TransformerConfig {
    TransformerConfig {
        vocab,
        dim: 8,
        heads: 2,
        layers: 2,
        hidden: 12,
        positions: true,
    }
}

fn model() -> TextModel {
    let vocabulary = Vocabulary::from_text("hello, world");
    let transformer = Transformer::new(config(vocabulary.len()), &mut Random::new(4)).unwrap();
    TextModel::new(vocabulary, 6, transformer).unwrap()
}

#[test]
fn the_parameter_formula_matches_real_models() {
    for (vocab, dim, heads, layers, hidden) in
        [(9, 8, 2, 2, 12), (60, 32, 2, 1, 64), (3, 4, 4, 3, 1)]
    {
        let config = TransformerConfig {
            vocab,
            dim,
            heads,
            layers,
            hidden,
            positions: false,
        };
        let model = Transformer::new(config, &mut Random::new(1)).unwrap();
        let real: usize = model.parameters().iter().map(|p| p.value().len()).sum();
        assert_eq!(parameter_count(&config), Some(real));
    }
    let huge = TransformerConfig {
        dim: usize::MAX / 2,
        ..config(4)
    };
    assert_eq!(parameter_count(&huge), None);
}

#[test]
fn a_reloaded_model_gives_bit_identical_logits() {
    let original = model();
    let bytes = original.to_bytes().unwrap();
    let loaded = TextModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.vocabulary(), original.vocabulary());
    assert_eq!(loaded.context(), 6);
    assert_eq!(loaded.model().config(), original.model().config());
    let tokens = original.vocabulary().encode("hello").unwrap();
    let before = original.model().forward(&tokens).unwrap().value();
    let after = loaded.model().forward(&tokens).unwrap().value();
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
}

#[test]
fn damaged_files_are_refused() {
    let bytes = model().to_bytes().unwrap();
    every_prefix_fails(&bytes, TextModel::from_bytes);
    let mut long = bytes.clone();
    long.push(9);
    assert!(matches!(
        TextModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(1))
    ));
    // Five sizes, then the position flag.
    let flag = 11 + 5 * 4;
    let mut positions = bytes.clone();
    positions[flag] = 2;
    assert_eq!(
        TextModel::from_bytes(&positions).err().unwrap().to_string(),
        "position flag 2; it must be 0 or 1"
    );
    // The vocabulary " ,dehlorw" follows the context: swap two characters.
    let vocabulary = flag + 1 + 4 + 4;
    assert_eq!(&bytes[vocabulary..vocabulary + 9], b" ,dehlorw");
    let mut unsorted = bytes.clone();
    unsorted.swap(vocabulary, vocabulary + 1);
    assert_eq!(
        TextModel::from_bytes(&unsorted).err().unwrap().to_string(),
        "the vocabulary is not sorted or repeats a character"
    );
    let mut repeated = bytes.clone();
    repeated[vocabulary + 1] = b' ';
    assert_eq!(
        TextModel::from_bytes(&repeated).err().unwrap().to_string(),
        "the vocabulary is not sorted or repeats a character"
    );
    let mut heads = bytes.clone();
    heads[11 + 8] = 3; // 3 heads do not divide a width of 8
    assert!(matches!(
        TextModel::from_bytes(&heads),
        Err(ArchiveError::Network(_))
    ));
}

#[test]
fn pieces_that_do_not_fit_are_refused() {
    let transformer = Transformer::new(config(5), &mut Random::new(1)).unwrap();
    let error = TextModel::new(Vocabulary::from_text("abcd"), 6, transformer).err();
    assert_eq!(
        error.unwrap().to_string(),
        "a vocabulary of 4 characters for a model of 5 tokens"
    );
    for context in [0, 4097] {
        let transformer = Transformer::new(config(4), &mut Random::new(1)).unwrap();
        let error = TextModel::new(Vocabulary::from_text("abcd"), context, transformer).err();
        assert_eq!(
            error.unwrap().to_string(),
            format!("a context of {context} tokens; it must be between 1 and 4096")
        );
    }
}

#[test]
fn a_huge_declared_model_is_refused_without_building_it() {
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 4096, 1, 64, 4096] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 8).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    let error = TextModel::from_bytes(&writer.finish()).err().unwrap();
    // The count itself, not a placeholder: no overflow happened.
    assert_eq!(
        error.to_string(),
        "parameter numbers is 6444064772, more than the limit of 4194304"
    );
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 8, 2, 1, 8] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 8).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    assert!(matches!(
        TextModel::from_bytes(&writer.finish()),
        Err(ArchiveError::Truncated)
    ));
}

#[test]
fn a_model_needing_huge_attention_matrices_is_refused() {
    // Few parameters, but 8 heads over a 4,096-token context would hold
    // 8 · 4096² attention weights in every forward pass.
    let config = TransformerConfig {
        heads: 8,
        layers: 1,
        ..config(4)
    };
    assert_eq!(
        activation_count(&config, 4096),
        Some(134_217_728 + 4096 * 44)
    );
    let mut writer = Writer::new(Kind::Text);
    for size in [4, 8, 8, 1, 12] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(1);
    writer.size("context", 4096).unwrap();
    writer.text("the vocabulary", "abcd").unwrap();
    let error = TextModel::from_bytes(&writer.finish()).err().unwrap();
    assert_eq!(
        error.to_string(),
        "numbers in one forward pass is 134397952, more than the limit of 16777216"
    );
    let transformer = Transformer::new(config, &mut Random::new(1)).unwrap();
    let error = TextModel::new(Vocabulary::from_text("abcd"), 4096, transformer).err();
    assert!(matches!(error, Some(ArchiveError::TooLarge { .. })));
    // The Part X model: 2 heads, context 32, width 32, MLP 64.
    let part_ten = TransformerConfig {
        vocab: 60,
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    assert_eq!(activation_count(&part_ten, 32), Some(2 * 1024 + 32 * 192));
}

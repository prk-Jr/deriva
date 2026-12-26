//! The whole model: shapes, causality, the scored positions and training.

use deriva_attention::{Transformer, TransformerConfig, k_back, select_rows};
use deriva_nn::{Adam, AdamSettings, NnError, Random, Sgd, SgdSettings, cross_entropy};

fn config(positions: bool) -> TransformerConfig {
    TransformerConfig {
        vocab: 6,
        dim: 8,
        heads: 2,
        layers: 2,
        hidden: 16,
        positions,
    }
}

fn model() -> Transformer {
    Transformer::new(config(true), &mut Random::new(1)).unwrap()
}

#[test]
fn every_position_gets_one_score_per_token() {
    let model = model();
    assert_eq!(model.forward(&[0, 5, 2, 2]).unwrap().shape(), [4, 6]);
    assert_eq!(model.config(), config(true));
    let weights = model.attention_weights(&[0, 5, 2]).unwrap();
    assert_eq!((weights.len(), weights[0].len()), (2, 2));
    assert_eq!(weights[1][0].shape(), [3, 3]);
    assert_eq!(weights[0][1].get(&[0, 0]).unwrap(), 1.0); // nothing else to see
}

#[test]
fn parameters_are_counted_layer_by_layer() {
    let model = model();
    // Embedding 6 x 8; per block 2 x 16 (norms) + 2 x (3 x 8 x 4 + 4 x 8)
    // (heads) + 8 x 16 + 16 + 16 x 8 + 8 (MLP); final norm 16; output 8 x 6 + 6.
    let block = 32 + 256 + 280;
    let total: usize = model.parameters().iter().map(|p| p.value().len()).sum();
    assert_eq!(total, 48 + 2 * block + 16 + 54);
}

#[test]
fn scores_for_earlier_positions_ignore_later_tokens() {
    let model = model();
    let a = model.forward(&[1, 2, 3, 4]).unwrap().value().to_vec();
    let b = model.forward(&[1, 2, 0, 5]).unwrap().value().to_vec();
    assert_eq!(a[..12], b[..12]);
    assert_ne!(a[12..], b[12..]);
}

#[test]
fn without_position_codes_one_block_cannot_tell_the_order_apart() {
    for positions in [true, false] {
        let one_block = TransformerConfig {
            layers: 1,
            ..config(positions)
        };
        let model = Transformer::new(one_block, &mut Random::new(1)).unwrap();
        // The last position sees the same tokens in both orders.
        let a = model.forward(&[1, 2, 3]).unwrap().value().to_vec();
        let b = model.forward(&[2, 1, 3]).unwrap().value().to_vec();
        let gap = a[12..].iter().zip(&b[12..]).map(|(x, y)| (x - y).abs());
        let gap = gap.fold(0.0, f64::max);
        // Without codes only the order of a sum changes: rounding at most.
        assert_eq!(gap > 1e-3, positions, "positions {positions}, gap {gap}");
        assert!(positions || gap < 1e-12, "gap {gap}");
    }
}

#[test]
fn the_loss_scores_only_positions_from_first_on() {
    let model = model();
    let (tokens, targets) = ([1, 2, 3, 4, 5], [0, 0, 1, 2, 3]);
    let loss = model
        .loss(&tokens, &targets, 2)
        .unwrap()
        .value()
        .item()
        .unwrap();
    let logits = select_rows(&model.forward(&tokens).unwrap(), &[2, 3, 4]).unwrap();
    let expected = cross_entropy(&logits, &[1, 2, 3]).unwrap().value().item();
    assert_eq!(Some(loss), expected);
    let mismatch = model.loss(&tokens, &targets[..4], 0).err();
    let wanted = NnError::LabelCount {
        examples: 5,
        labels: 4,
    };
    assert_eq!(mismatch, Some(wanted));
    assert!(model.loss(&tokens, &targets, 5).is_err());
}

#[test]
fn a_training_step_follows_the_gradient_of_the_mean_loss() {
    let batch = vec![
        (vec![1, 2, 3, 4], vec![0, 1, 2, 3]),
        (vec![4, 4, 0, 1], vec![0, 4, 4, 0]),
    ];
    // Model a: one train_step with plain SGD, learning rate 1.
    let a = model();
    let settings = SgdSettings {
        learning_rate: 1.0,
        ..SgdSettings::default()
    };
    let mut sgd = Sgd::new(a.parameters(), settings).unwrap();
    let mean = a.train_step(&mut sgd, &batch, 1).unwrap();
    // Model b, identical: the gradient of the mean of the two losses.
    let b = model();
    let first = b.loss(&batch[0].0, &batch[0].1, 1).unwrap();
    let second = b.loss(&batch[1].0, &batch[1].1, 1).unwrap();
    let total = first.try_add(&second).unwrap().mul_scalar(0.5);
    assert!((total.value().item().unwrap() - mean).abs() < 1e-15);
    total.backward().unwrap();
    for (pa, pb) in a.parameters().iter().zip(b.parameters()) {
        let stepped = pb.value().try_sub(&pb.grad().unwrap()).unwrap();
        for (x, y) in pa.value().iter().zip(stepped.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
    }
    assert!(a.train_step(&mut sgd, &[], 0).is_err());
}

#[test]
fn a_short_run_learns_the_k_back_task() {
    let config = TransformerConfig {
        vocab: 4,
        dim: 8,
        heads: 1,
        layers: 1,
        hidden: 16,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(1)).unwrap();
    let mut data = Random::new(2);
    let mut batch = |count: usize| -> Vec<_> {
        (0..count)
            .map(|_| k_back(&mut data, 6, 4, 2).unwrap())
            .collect()
    };
    let test = batch(50);
    let before = model.mean_loss(&test, 2).unwrap();
    let settings = AdamSettings {
        learning_rate: 0.02,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), settings).unwrap();
    for _ in 0..150 {
        let examples = batch(8);
        model.train_step(&mut adam, &examples, 2).unwrap();
    }
    let after = model.mean_loss(&test, 2).unwrap();
    // ln 4 = 1.386 is the best possible loss without looking back.
    assert!(after < 0.5, "before {before}, after {after}");
}

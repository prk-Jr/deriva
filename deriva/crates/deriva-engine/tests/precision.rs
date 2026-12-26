//! Simulated formats and the rounding SGD optimizer.

#[path = "../examples/support/precision.rs"]
mod precision;

use deriva_nn::{NnError, Optimizer, Random};
use deriva_tensor::{Tensor, Var};
use precision::{BF16, BF16_TRUNCATED, F16, F32, Policy, SimulatedSgd, Stats};

#[test]
fn f32_rounding_matches_the_hardware_conversion() {
    let mut random = Random::new(32);
    for _ in 0..20_000 {
        // Random bit patterns cover every exponent, sign and fraction.
        let x = f64::from_bits(random.next_u64());
        if !x.is_finite() {
            continue;
        }
        let expected = f64::from(x as f32);
        assert_eq!(F32.round(x).to_bits(), expected.to_bits(), "{x:e}");
    }
    for x in [
        1.0 + 2f64.powi(-24),
        3.4028235677973366e38,
        1e-46,
        -7e-46,
        1.5e-45,
    ] {
        assert_eq!(
            F32.round(x).to_bits(),
            f64::from(x as f32).to_bits(),
            "{x:e}"
        );
    }
}

#[test]
fn bf16_keeps_eight_significant_bits_and_the_f32_range() {
    assert_eq!(BF16.round(1.0 + 2f64.powi(-8)), 1.0); // a tie: to even
    assert_eq!(BF16.round(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
    assert_eq!(BF16.round(1.0 + 2f64.powi(-7)), 1.0 + 2f64.powi(-7));
    assert_eq!(BF16.round(1.01), 1.0078125);
    assert_eq!(BF16.round(-1.01), -1.0078125);
    // 1e-8 stays non-zero in bfloat16 but not in binary16 (Part VII theory).
    assert!(BF16.round(1e-8) > 0.0);
    assert_eq!(F16.round(1e-8), 0.0);
    assert_eq!(BF16.round(BF16.max_finite), BF16.max_finite);
    assert_eq!(BF16.max_finite, (2.0 - 2f64.powi(-7)) * 2f64.powi(127));
    assert_eq!(BF16.round(3.4e38), f64::INFINITY);
}

#[test]
fn truncation_rounds_toward_zero() {
    let x = 1.0 + 255.0 * 2f64.powi(-15); // between grid points 1 and 1 + 2^-7
    assert_eq!(BF16_TRUNCATED.round(x), 1.0);
    assert_eq!(BF16.round(x), 1.0078125);
    assert_eq!(BF16_TRUNCATED.round(-x), -1.0);
    assert_eq!(BF16_TRUNCATED.round(1e39), BF16.max_finite);
    assert_eq!(BF16_TRUNCATED.round(-1e39), -BF16.max_finite);
}

#[test]
fn f16_has_subnormals_and_overflows_at_65520() {
    let smallest = 2f64.powi(-24);
    assert_eq!(F16.round(smallest), smallest);
    assert_eq!(F16.round(0.75 * smallest), smallest);
    assert_eq!(F16.round(0.5 * smallest), 0.0); // a tie: to even, zero
    assert_eq!(F16.round(1.5 * smallest), 2.0 * smallest);
    assert_eq!(F16.round(3.0 * smallest + 0.1 * smallest), 3.0 * smallest);
    assert_eq!(F16.round(2f64.powi(-14)), 2f64.powi(-14));
    assert_eq!(F16.round(1.0 + 2f64.powi(-11)), 1.0);
    assert_eq!(F16.round(1.0 + 2f64.powi(-10)), 1.0 + 2f64.powi(-10));
    assert_eq!(F16.round(65504.0), 65504.0);
    assert_eq!(F16.round(65519.0), 65504.0);
    assert_eq!(F16.round(65520.0), f64::INFINITY);
    assert_eq!(F16.round(-65520.0), f64::NEG_INFINITY);
}

#[test]
fn special_values_pass_through() {
    for format in [F32, BF16, BF16_TRUNCATED, F16] {
        assert!(format.round(f64::NAN).is_nan());
        assert_eq!(format.round(f64::INFINITY), f64::INFINITY);
        assert_eq!(format.round(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(format.round(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(format.round(0.0).to_bits(), 0.0_f64.to_bits());
        // An f64 subnormal is far below every format's smallest value.
        assert_eq!(format.round(5e-324), 0.0);
    }
}

/// One parameter with a fixed gradient: loss = Σ g ⊙ p, so ∂loss/∂p = g.
fn parameter_with_gradient(value: &[f64], gradient: &[f64]) -> Var {
    let p = Var::new(Tensor::vector(value));
    let g = Var::constant(Tensor::vector(gradient));
    p.try_mul(&g).unwrap().sum().backward().unwrap();
    p
}

fn values(p: &Var) -> Vec<f64> {
    p.value().to_vec()
}

#[test]
fn f64_policy_is_plain_sgd() {
    let p = parameter_with_gradient(&[1.0, -2.0, 3.0], &[-0.5, 4.0, 0.0]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 0.25, Policy::F64).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&p), [1.125, -3.0, 3.0]);
    // A zero gradient is neither an update nor a flushed gradient.
    let stats = sgd.stats();
    assert_eq!((stats.updates, stats.unchanged), (2, 0));
    assert_eq!(
        (stats.gradients, stats.flushed, stats.smallest),
        (2, 0, 0.5)
    );
}

#[test]
fn initial_parameters_are_rounded() {
    let p = Var::new(Tensor::vector(&[1.01, 0.1]));
    let policy = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    SimulatedSgd::new(vec![p.clone()], 0.1, policy).unwrap();
    assert_eq!(values(&p), [BF16.round(1.01), BF16.round(0.1)]);
    let big = Var::new(Tensor::vector(&[1e5]));
    let f16 = Policy {
        parameters: Some(F16),
        ..Policy::F64
    };
    let error = SimulatedSgd::new(vec![big], 0.1, f16).err().unwrap();
    assert!(matches!(error, NnError::NotFinite { .. }));
}

#[test]
fn a_small_update_is_lost_without_a_master_copy() {
    // A change of 2^-10 is below half of bf16's spacing 2^-7 at 1.
    let bf16 = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    let p = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 2f64.powi(-10), bf16).unwrap();
    for _ in 0..8 {
        sgd.step().unwrap();
    }
    assert_eq!(values(&p), [1.0]);
    assert_eq!((sgd.stats().updates, sgd.stats().unchanged), (8, 8));

    // With a master copy the eight changes add up to 2^-7: one bf16 step.
    let master = Policy {
        master: true,
        ..bf16
    };
    let q = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![q.clone()], 2f64.powi(-10), master).unwrap();
    let mut seen = Vec::new();
    for _ in 0..8 {
        sgd.step().unwrap();
        seen.push(values(&q)[0]);
    }
    // 1 + 4·2^-10 is a tie and rounds to even (1); from five steps on, the
    // master value is nearer 1 + 2^-7.
    let up = 1.0 + 2f64.powi(-7);
    assert_eq!(seen, [1.0, 1.0, 1.0, 1.0, up, up, up, up]);
    assert_eq!(sgd.stats().unchanged, 7);
}

#[test]
fn truncation_loses_growth_but_not_shrinkage() {
    let truncated = Policy {
        parameters: Some(BF16_TRUNCATED),
        ..Policy::F64
    };
    // A small increase of a positive weight is cut back toward zero ...
    let grow = parameter_with_gradient(&[1.0], &[-1.0]);
    let mut sgd = SimulatedSgd::new(vec![grow.clone()], 2f64.powi(-10), truncated).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&grow), [1.0]);
    // ... but a small decrease falls a whole step (2^-8 just below 1).
    let shrink = parameter_with_gradient(&[1.0], &[1.0]);
    let mut sgd = SimulatedSgd::new(vec![shrink.clone()], 2f64.powi(-10), truncated).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&shrink), [1.0 - 2f64.powi(-8)]);
}

#[test]
fn small_gradients_flush_in_f16_unless_the_loss_is_scaled() {
    let small = 2f64.powi(-26); // below half of f16's smallest value 2^-24
    let unscaled = Policy {
        gradients: Some(F16),
        ..Policy::F64
    };
    let p = parameter_with_gradient(&[1.0, 1.0], &[small, 0.5]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 1.0, unscaled).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&p), [1.0, 0.5]);
    let stats = sgd.stats();
    assert_eq!(
        (stats.gradients, stats.flushed, stats.smallest),
        (2, 1, small)
    );
    // The change was zero, so that entry is not counted as an update.
    assert_eq!((stats.updates, stats.unchanged), (1, 0));

    let scaled = Policy {
        loss_scale: 1024.0,
        ..unscaled
    };
    let q = parameter_with_gradient(&[1.0, 1.0], &[small, 0.5]);
    let mut sgd = SimulatedSgd::new(vec![q.clone()], 1.0, scaled).unwrap();
    sgd.step().unwrap();
    assert_eq!(values(&q), [1.0 - small, 0.5]);
    assert_eq!(sgd.stats().flushed, 0);
}

#[test]
fn overflow_and_missing_gradients_change_nothing() {
    let f16 = Policy {
        gradients: Some(F16),
        loss_scale: 1e6,
        ..Policy::F64
    };
    let fine = parameter_with_gradient(&[1.0], &[1e-9]);
    let big = parameter_with_gradient(&[1.0], &[1.0]); // 1e6 > 65504
    let mut sgd = SimulatedSgd::new(vec![fine.clone(), big.clone()], 0.5, f16).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!((values(&fine), values(&big)), (vec![1.0], vec![1.0]));
    assert_eq!(sgd.stats(), Stats::default());

    let bf16 = Policy {
        parameters: Some(BF16),
        ..Policy::F64
    };
    let edge = parameter_with_gradient(&[3e38], &[-1e38]);
    let mut sgd = SimulatedSgd::new(vec![edge.clone()], 1.0, bf16).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!(values(&edge), [BF16.round(3e38)]);

    let first = parameter_with_gradient(&[1.0], &[1.0]);
    let without = Var::new(Tensor::vector(&[2.0]));
    let mut sgd = SimulatedSgd::new(vec![first.clone(), without], 0.5, Policy::F64).unwrap();
    let error = sgd.step().unwrap_err();
    assert!(matches!(error, NnError::MissingGradient { parameter: 1 }));
    assert_eq!(values(&first), [1.0]);
}

#[test]
fn nan_gradients_are_rejected_before_any_change() {
    let p = parameter_with_gradient(&[1.0, 2.0], &[0.5, f64::NAN]);
    let mut sgd = SimulatedSgd::new(vec![p.clone()], 0.5, Policy::F64).unwrap();
    assert!(matches!(sgd.step(), Err(NnError::NotFinite { .. })));
    assert_eq!(values(&p), [1.0, 2.0]);
}

#[test]
fn rejects_invalid_settings() {
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let p = Var::new(Tensor::vector(&[1.0]));
        assert!(matches!(
            SimulatedSgd::new(vec![p.clone()], bad, Policy::F64),
            Err(NnError::InvalidSetting { .. })
        ));
        let policy = Policy {
            loss_scale: bad,
            ..Policy::F64
        };
        assert!(matches!(
            SimulatedSgd::new(vec![p], 0.1, policy),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}

#[test]
fn stats_start_empty() {
    let stats = Stats::default();
    assert_eq!(
        (
            stats.updates,
            stats.unchanged,
            stats.gradients,
            stats.flushed
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(stats.smallest, f64::INFINITY);
    let sgd = SimulatedSgd::new(vec![], 0.1, Policy::F64).unwrap();
    assert!(sgd.parameters().is_empty());
}

//! The scheduled optimizer: rescaled steps, clipping and its exactness.

use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
use deriva_train::{LrSchedule, Schedule, Scheduled};

const STEPS: usize = 12;

/// A matrix and a vector with irregular starting values.
fn start() -> Vec<Tensor> {
    vec![
        Tensor::from_vec(vec![0.5, -1.0, 2.0, 0.25], &[2, 2]).unwrap(),
        Tensor::vector(&[1.5, -0.75]),
    ]
}

/// The gradient of `sum(W * W) + sum(exp(b))` at the given values.
fn gradient(values: &[Tensor]) -> Vec<Tensor> {
    vec![values[0].mul_scalar(2.0), values[1].exp()]
}

/// Leaves the gradient of the same loss on the parameters.
fn backward(ps: &[Var]) {
    let w = ps[0].try_mul(&ps[0]).unwrap().sum();
    w.try_add(&ps[1].exp().sum()).unwrap().backward().unwrap();
}

fn run(optimizer: &mut dyn Optimizer) -> Vec<Tensor> {
    for _ in 0..STEPS {
        optimizer.zero_grad();
        backward(optimizer.parameters());
        optimizer.step().unwrap();
    }
    optimizer.parameters().iter().map(Var::value).collect()
}

fn vars() -> Vec<Var> {
    start().into_iter().map(Var::new).collect()
}

const SGD: SgdSettings = SgdSettings {
    learning_rate: 0.05,
    momentum: 0.9,
    weight_decay: 0.01,
};

fn adam_settings() -> AdamSettings {
    AdamSettings {
        learning_rate: 0.05,
        ..AdamSettings::default()
    }
}

/// Warmup over 4 steps, then cosine to 0.2 over 6: factors 1/4, 1/2, 3/4,
/// then 1 twice (end of warmup, start of the cosine), then falling to 0.2.
fn schedule() -> LrSchedule {
    LrSchedule::new(
        4,
        Schedule::Cosine {
            total: 6,
            floor: 0.2,
        },
    )
    .unwrap()
}

/// Part IV's SGD written out with the rate `factor(t) * rate` at step t.
fn sgd_by_hand(schedule: &LrSchedule) -> Vec<Tensor> {
    let mut p = start();
    let mut v: Vec<Tensor> = p.iter().map(|t| t.mul_scalar(0.0)).collect();
    for t in 0..STEPS {
        let rate = schedule.factor(t) * SGD.learning_rate;
        for (k, g) in gradient(&p).into_iter().enumerate() {
            let decay = if p[k].rank() >= 2 {
                SGD.weight_decay
            } else {
                0.0
            };
            let direction = g.try_add(&p[k].mul_scalar(decay)).unwrap();
            v[k] = v[k].mul_scalar(SGD.momentum).try_add(&direction).unwrap();
            p[k] = p[k].try_sub(&v[k].mul_scalar(rate)).unwrap();
        }
    }
    p
}

/// Part IV's Adam written out with the rate `factor(t) * rate` at step t.
fn adam_by_hand(schedule: &LrSchedule) -> Vec<Tensor> {
    let s = adam_settings();
    let mut p = start();
    let mut m: Vec<Tensor> = p.iter().map(|t| t.mul_scalar(0.0)).collect();
    let mut q = m.clone();
    let mut powers = (1.0, 1.0);
    for t in 0..STEPS {
        let rate = schedule.factor(t) * s.learning_rate;
        powers = (powers.0 * s.beta1, powers.1 * s.beta2);
        for (k, g) in gradient(&p).into_iter().enumerate() {
            m[k] = m[k]
                .mul_scalar(s.beta1)
                .try_add(&g.mul_scalar(1.0 - s.beta1))
                .unwrap();
            let g2 = g.try_mul(&g).unwrap();
            q[k] = q[k]
                .mul_scalar(s.beta2)
                .try_add(&g2.mul_scalar(1.0 - s.beta2))
                .unwrap();
            let change = m[k]
                .zip_with(&q[k], "adam", |m, q| {
                    rate * (m / (1.0 - powers.0)) / ((q / (1.0 - powers.1)).sqrt() + s.epsilon)
                })
                .unwrap();
            p[k] = p[k].try_sub(&change).unwrap();
        }
    }
    p
}

/// Every element within `tolerance`, measured relative to the element's size
/// when that is above 1 and absolutely below it.
fn close(a: &[Tensor], b: &[Tensor], tolerance: f64) -> f64 {
    let mut worst = 0.0_f64;
    for (x, y) in a
        .iter()
        .flat_map(Tensor::iter)
        .zip(b.iter().flat_map(Tensor::iter))
    {
        let error = (x - y).abs() / x.abs().max(1.0);
        assert!(error <= tolerance, "{x} vs {y}");
        worst = worst.max(error);
    }
    worst
}

#[test]
fn a_constant_schedule_is_bit_identical_to_the_bare_optimizer() {
    let bare = run(&mut Adam::new(vars(), adam_settings()).unwrap());
    let inner = Adam::new(vars(), adam_settings()).unwrap();
    let wrapped = run(&mut Scheduled::new(inner, LrSchedule::constant()));
    assert_eq!(bare, wrapped);
}

#[test]
fn rescaled_sgd_steps_equal_the_scheduled_rate_up_to_rounding() {
    let inner = Sgd::new(vars(), SGD).unwrap();
    let rescaled = run(&mut Scheduled::new(inner, schedule()));
    close(&rescaled, &sgd_by_hand(&schedule()), 1e-13);
}

#[test]
fn rescaled_adam_steps_equal_the_scheduled_rate_up_to_rounding() {
    let inner = Adam::new(vars(), adam_settings()).unwrap();
    let rescaled = run(&mut Scheduled::new(inner, schedule()));
    close(&rescaled, &adam_by_hand(&schedule()), 1e-13);
}

#[test]
fn the_wrapper_counts_steps_and_reports_the_factor_and_norm() {
    let inner = Sgd::new(vars(), SGD).unwrap();
    let mut s = Scheduled::new(inner, schedule())
        .with_clipping(1e9)
        .unwrap();
    assert_eq!((s.steps_taken(), s.last_factor()), (0, None));
    s.zero_grad();
    backward(s.parameters());
    s.step().unwrap();
    assert_eq!(s.steps_taken(), 1);
    assert_eq!(s.last_factor(), Some(0.25));
    let norm = s.last_gradient_norm().unwrap();
    assert!(norm > 0.0);
}

#[test]
fn clipping_happens_before_the_inner_step() {
    // One SGD step without momentum moves p by rate * clipped gradient.
    let settings = SgdSettings {
        learning_rate: 1.0,
        momentum: 0.0,
        weight_decay: 0.0,
    };
    let p = Var::new(Tensor::vector(&[3.0, 4.0]));
    let inner = Sgd::new(vec![p.clone()], settings).unwrap();
    let mut s = Scheduled::new(inner, LrSchedule::constant())
        .with_clipping(1.0)
        .unwrap();
    // Gradient of sum(p * p) / 2 is p itself: norm 5.
    p.try_mul(&p)
        .unwrap()
        .sum()
        .mul_scalar(0.5)
        .backward()
        .unwrap();
    s.step().unwrap();
    assert_eq!(s.last_gradient_norm(), Some(5.0));
    assert_eq!(p.value().to_vec(), [2.4, 3.2]);
}

#[test]
fn a_missing_gradient_changes_nothing() {
    let ps = vars();
    let inner = Sgd::new(ps.clone(), SGD).unwrap();
    let mut s = Scheduled::new(inner, schedule())
        .with_clipping(1.0)
        .unwrap();
    ps[0].try_mul(&ps[0]).unwrap().sum().backward().unwrap();
    let before = ps[0].grad();
    assert_eq!(s.step(), Err(NnError::MissingGradient { parameter: 1 }));
    assert_eq!(ps[0].grad(), before, "the first gradient was not clipped");
    assert_eq!(s.steps_taken(), 0);
}

#[test]
fn invalid_clipping_limits_are_rejected() {
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let inner = Sgd::new(vars(), SGD).unwrap();
        assert!(matches!(
            Scheduled::new(inner, schedule()).with_clipping(limit),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}

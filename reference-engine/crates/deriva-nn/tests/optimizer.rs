//! Optimizers: single steps checked by hand, convergence and errors.

use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn number(v: &Var) -> f64 {
    v.value().item().unwrap()
}

/// Leaves the gradient `g` on a one-element parameter.
fn set_gradient(p: &Var, g: f64) {
    p.zero_grad();
    p.mul_scalar(g).sum().backward().unwrap();
}

fn sgd(p: &Var, learning_rate: f64, momentum: f64, weight_decay: f64) -> Sgd {
    let settings = SgdSettings {
        learning_rate,
        momentum,
        weight_decay,
    };
    Sgd::new(vec![p.clone()], settings).unwrap()
}

#[test]
fn plain_sgd_subtracts_the_scaled_gradient() {
    let p = Var::new(Tensor::scalar(1.0));
    let mut optimizer = sgd(&p, 0.1, 0.0, 0.0);
    for expected in [0.8, 0.6] {
        set_gradient(&p, 2.0);
        optimizer.step().unwrap();
        assert!(close(number(&p), expected));
    }
}

#[test]
fn momentum_remembers_earlier_gradients() {
    let p = Var::new(Tensor::scalar(0.0));
    let mut optimizer = sgd(&p, 0.1, 0.5, 0.0);
    // Velocities: 1, then 0.5 + 1 = 1.5, then 0.75 + 0 = 0.75.
    for (g, expected) in [(1.0, -0.1), (1.0, -0.25), (0.0, -0.325)] {
        set_gradient(&p, g);
        optimizer.step().unwrap();
        assert!(close(number(&p), expected), "{}", number(&p));
    }
}

#[test]
fn weight_decay_shrinks_weights_but_not_biases() {
    let weight = Var::new(Tensor::from_vec(vec![10.0], &[1, 1]).unwrap());
    let bias = Var::new(Tensor::vector(&[10.0]));
    for (p, expected) in [(&weight, 9.5), (&bias, 10.0)] {
        let mut optimizer = sgd(p, 0.1, 0.0, 0.5);
        set_gradient(p, 0.0);
        optimizer.step().unwrap();
        assert!(close(number(p), expected));
    }
}

#[test]
fn adam_takes_its_first_steps_as_the_formulas_say() {
    let p = Var::new(Tensor::scalar(0.0));
    let settings = AdamSettings {
        learning_rate: 0.1,
        beta1: 0.5,
        beta2: 0.75,
        epsilon: 1e-12,
    };
    let mut optimizer = Adam::new(vec![p.clone()], settings).unwrap();
    // Step 1: corrected mean 4, corrected square 16: 0.1 * 4 / 4 = 0.1.
    set_gradient(&p, 4.0);
    optimizer.step().unwrap();
    assert!(close(number(&p), -0.1));
    // Step 2, gradient -1: mean = (0.5*2 - 0.5) / 0.75 = 2/3 and
    // square = (0.75*4 + 0.25) / 0.4375 = 52/7.
    set_gradient(&p, -1.0);
    optimizer.step().unwrap();
    let expected = -0.1 - 0.1 * (2.0 / 3.0) / (52.0_f64 / 7.0).sqrt();
    assert!(close(number(&p), expected));
}

#[test]
fn adams_first_step_does_not_depend_on_the_gradients_size() {
    let first_step = |g: f64| {
        let p = Var::new(Tensor::scalar(0.0));
        let mut optimizer = Adam::new(vec![p.clone()], AdamSettings::default()).unwrap();
        set_gradient(&p, g);
        optimizer.step().unwrap();
        number(&p)
    };
    assert!(close(first_step(1000.0), -0.001));
    assert!(close(first_step(0.01), -0.001));
    assert_eq!(first_step(0.0), 0.0); // epsilon prevents 0 / 0
}

#[test]
fn every_optimizer_finds_the_minimum_of_a_narrow_valley() {
    // L = (x - 1)^2 + 10 (y + 2)^2
    let target = Var::constant(Tensor::vector(&[1.0, -2.0]));
    let scale = Var::constant(Tensor::vector(&[1.0, 10.0]));
    let minimize = |make: &dyn Fn(Var) -> Box<dyn Optimizer>| {
        let p = Var::new(Tensor::vector(&[5.0, 5.0]));
        let mut optimizer = make(p.clone());
        for _ in 0..1000 {
            optimizer.zero_grad();
            let e = p.try_sub(&target).unwrap();
            let loss = e.try_mul(&e).unwrap().try_mul(&scale).unwrap().sum();
            loss.backward().unwrap();
            optimizer.step().unwrap();
        }
        let found = p.value().to_vec();
        assert!((found[0] - 1.0).abs() < 1e-3 && (found[1] + 2.0).abs() < 1e-3);
    };
    minimize(&|p| Box::new(sgd(&p, 0.05, 0.0, 0.0)));
    minimize(&|p| Box::new(sgd(&p, 0.02, 0.9, 0.0)));
    minimize(&|p| {
        let settings = AdamSettings {
            learning_rate: 0.05,
            ..AdamSettings::default()
        };
        Box::new(Adam::new(vec![p], settings).unwrap())
    });
}

#[test]
fn a_missing_gradient_is_an_error_and_changes_nothing() {
    let used = Var::new(Tensor::scalar(1.0));
    let unused = Var::new(Tensor::scalar(1.0));
    let both = vec![used.clone(), unused.clone()];
    let optimizers: [Box<dyn Optimizer>; 2] = [
        Box::new(Sgd::new(both.clone(), SgdSettings::default()).unwrap()),
        Box::new(Adam::new(both, AdamSettings::default()).unwrap()),
    ];
    for mut optimizer in optimizers {
        set_gradient(&used, 1.0);
        let missing = NnError::MissingGradient { parameter: 1 };
        assert_eq!(optimizer.step(), Err(missing));
        assert_eq!((number(&used), number(&unused)), (1.0, 1.0));
    }
}

#[test]
fn stepping_keeps_gradients_and_zero_grad_clears_all() {
    let (a, b) = (Var::new(Tensor::scalar(1.0)), Var::new(Tensor::scalar(1.0)));
    let mut optimizer = Sgd::new(vec![a.clone(), b.clone()], SgdSettings::default()).unwrap();
    set_gradient(&a, 3.0);
    set_gradient(&b, 4.0);
    optimizer.step().unwrap();
    assert!(a.grad().is_some() && b.grad().is_some());
    optimizer.zero_grad();
    assert!(a.grad().is_none() && b.grad().is_none());
}

#[test]
fn a_nan_gradient_gives_a_nan_parameter() {
    let parameters = [0.0, 0.0].map(|x| Var::new(Tensor::scalar(x)));
    let [p, q] = &parameters;
    let adam = Adam::new(vec![q.clone()], AdamSettings::default()).unwrap();
    let optimizers: [(&Var, Box<dyn Optimizer>); 2] =
        [(p, Box::new(sgd(p, 0.1, 0.0, 0.0))), (q, Box::new(adam))];
    for (parameter, mut optimizer) in optimizers {
        set_gradient(parameter, f64::NAN);
        optimizer.step().unwrap();
        assert!(number(parameter).is_nan());
    }
}

#[test]
fn settings_outside_their_range_are_refused() {
    let nan = f64::NAN;
    for (learning_rate, momentum, weight_decay) in [
        (0.0, 0.0, 0.0),
        (-0.1, 0.0, 0.0),
        (nan, 0.0, 0.0),
        (f64::INFINITY, 0.0, 0.0),
        (0.1, -0.1, 0.0),
        (0.1, 1.0, 0.0),
        (0.1, nan, 0.0),
        (0.1, 0.0, -0.1),
        (0.1, 0.0, nan),
    ] {
        let settings = SgdSettings {
            learning_rate,
            momentum,
            weight_decay,
        };
        assert!(Sgd::new(vec![], settings).is_err(), "{settings:?}");
    }
    let good = AdamSettings::default();
    for settings in [
        AdamSettings {
            learning_rate: 0.0,
            ..good
        },
        AdamSettings { beta1: 1.0, ..good },
        AdamSettings { beta2: 1.0, ..good },
        AdamSettings {
            beta2: -0.1,
            ..good
        },
        AdamSettings {
            epsilon: 0.0,
            ..good
        },
        AdamSettings {
            epsilon: nan,
            ..good
        },
    ] {
        assert!(Adam::new(vec![], settings).is_err(), "{settings:?}");
    }
}

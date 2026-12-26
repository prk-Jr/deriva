//! CPU kernel integration, differentiation and training tests.

use std::cell::Cell;
use std::panic::catch_unwind;

use deriva_cpu::matmul::{Method, PARALLEL_FROM, capture_matmul_methods, matmul, matmul_with};
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, evaluate};
use deriva_tensor::{Tensor, TensorError, Var};

fn cpu_backends() -> impl Iterator<Item = CpuBackend> {
    std::iter::once(CpuBackend::Reference).chain(Method::ALL.into_iter().map(CpuBackend::PartV))
}

fn data() -> Dataset {
    Dataset::new(
        Tensor::from_vec(
            vec![-1.2, -0.2, -0.4, 0.7, 0.1, -0.9, 0.4, 1.3, 0.9, -0.8],
            &[5, 2],
        )
        .unwrap(),
        vec![0, 0, 1, 1, 1],
        2,
    )
    .unwrap()
}

fn weight_bits(model: &Model) -> Vec<u64> {
    model
        .parameters()
        .into_iter()
        .flat_map(|p| p.value().to_vec())
        .map(f64::to_bits)
        .collect()
}

fn run(backend: CpuBackend) -> (Vec<(u64, u64, u64)>, Vec<u64>) {
    let mut rng = Random::new(2027);
    let model = Model::new(&[2, 4, 2], HiddenActivation::Tanh, Init::Xavier, &mut rng).unwrap();
    let data = data();
    let mut opt = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let history = fit_with_backend(
        backend,
        &model,
        &mut opt,
        &data,
        &data,
        FitSettings {
            epochs: 5,
            batch_size: 3,
            patience: None,
        },
        &mut rng,
    )
    .unwrap();
    let bits = history
        .iter()
        .map(|e| {
            (
                e.train_loss.to_bits(),
                e.validation.loss.to_bits(),
                e.validation.accuracy.to_bits(),
            )
        })
        .collect();
    (bits, weight_bits(&model))
}

#[test]
fn all_cpu_backends_agree_bitwise_on_fixed_training() {
    let expected = run(CpuBackend::Reference);
    for backend in cpu_backends() {
        assert_eq!(run(backend), expected, "{backend:?}");
    }
}

fn objective(a: &Var, b: &Var) -> Var {
    let weights = Tensor::from_vec(vec![0.7, -0.4, 0.3, 1.1], &[2, 2]).unwrap();
    a.matmul(b)
        .unwrap()
        .try_mul(&Var::constant(weights))
        .unwrap()
        .sum()
}

#[test]
fn both_dispatched_gradients_match_centered_finite_differences() {
    let a_data = vec![0.31, -0.12, 0.7, -0.44, -0.9, 0.2];
    let b_data = vec![0.6, 0.17, -0.2, -0.3, 0.24, 1.2];
    let eps = 1e-6;
    for backend in cpu_backends() {
        Var::with_matmul_kernel(backend.kernel(), || {
            let a = Var::new(Tensor::from_vec(a_data.clone(), &[2, 3]).unwrap());
            let b = Var::new(Tensor::from_vec(b_data.clone(), &[3, 2]).unwrap());
            objective(&a, &b).backward().unwrap();
            for (leaf, values) in [(&a, &a_data), (&b, &b_data)] {
                let analytic = leaf.grad().unwrap();
                let shape = leaf.shape();
                for (i, expected) in analytic.iter().enumerate() {
                    let scalar = |delta: f64| {
                        let mut perturbed = values.clone();
                        perturbed[i] += delta;
                        leaf.set_value(Tensor::from_vec(perturbed, &shape).unwrap())
                            .unwrap();
                        objective(&a, &b).value().item().unwrap()
                    };
                    let centered = (scalar(eps) - scalar(-eps)) / (2.0 * eps);
                    leaf.set_value(Tensor::from_vec(values.clone(), &shape).unwrap())
                        .unwrap();
                    assert!(
                        (centered - expected).abs() < 1e-8,
                        "{backend:?}: {centered} != {expected}"
                    );
                }
            }
        });
    }
}

#[test]
fn nan_in_inputs_and_weights_stays_visible_in_backward() {
    for backend in cpu_backends() {
        for (a, b, a_nan, b_nan) in [(f64::NAN, 2.0, false, true), (2.0, f64::NAN, true, false)] {
            let a = Var::new(Tensor::full(&[1, 1], a).unwrap());
            let b = Var::new(Tensor::full(&[1, 1], b).unwrap());
            let y = Var::with_matmul_kernel(backend.kernel(), || a.matmul(&b).unwrap().sum());
            assert!(y.value().item().unwrap().is_nan());
            y.backward().unwrap();
            assert_eq!(
                a.grad().unwrap().item().unwrap().is_nan(),
                a_nan,
                "{backend:?}"
            );
            assert_eq!(
                b.grad().unwrap().item().unwrap().is_nan(),
                b_nan,
                "{backend:?}"
            );
        }
    }
}

std::thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

fn counted(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    CALLS.set(CALLS.get() + 1);
    a.matmul(b)
}

fn pair() -> (Var, Var) {
    let value = Tensor::full(&[1, 1], 2.0).unwrap();
    (Var::new(value.clone()), Var::new(value))
}

#[test]
fn backward_uses_both_captured_kernel_calls_outside_scope() {
    CALLS.set(0);
    let (a, b) = pair();
    let y = Var::with_matmul_kernel(counted, || a.matmul(&b).unwrap().sum());
    assert_eq!(CALLS.get(), 1);
    a.matmul(&b).unwrap();
    assert_eq!(CALLS.get(), 1);
    y.backward().unwrap();
    assert_eq!(CALLS.get(), 3);
}

#[test]
fn nested_scopes_and_panics_restore_previous_kernel() {
    CALLS.set(0);
    let (a, b) = pair();
    Var::with_matmul_kernel(counted, || {
        let failed =
            catch_unwind(|| Var::with_matmul_kernel(Tensor::matmul, || panic!("test scope")));
        assert!(failed.is_err());
        a.matmul(&b).unwrap();
    });
    a.matmul(&b).unwrap();
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn resumed_fresh_adam_is_different_even_with_same_next_batch() {
    let model = Model::new(
        &[2, 4, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(1),
    )
    .unwrap();
    let data = data();
    let settings = FitSettings {
        epochs: 1,
        batch_size: 5,
        patience: None,
    };
    let mut uninterrupted = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let step = |model: &Model, opt: &mut Adam| {
        fit_with_backend(
            CpuBackend::Reference,
            model,
            opt,
            &data,
            &data,
            settings,
            &mut Random::new(2),
        )
        .unwrap();
    };
    step(&model, &mut uninterrupted);
    let resumed = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
    assert_eq!(weight_bits(&model), weight_bits(&resumed));
    assert_eq!(
        evaluate(&model, &data).unwrap(),
        evaluate(&resumed, &data).unwrap()
    );
    step(&model, &mut uninterrupted);
    let mut fresh = Adam::new(resumed.parameters(), AdamSettings::default()).unwrap();
    step(&resumed, &mut fresh);
    assert_ne!(weight_bits(&model), weight_bits(&resumed));
}

#[test]
fn trainer_installs_and_restores_the_requested_scope() {
    CALLS.set(0);
    let model = Model::new(
        &[2, 2],
        HiddenActivation::Identity,
        Init::Xavier,
        &mut Random::new(2),
    )
    .unwrap();
    let mut optimizer = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let data = data();
    Var::with_matmul_kernel(counted, || {
        fit_with_backend(
            CpuBackend::PartV(Method::ParallelRows),
            &model,
            &mut optimizer,
            &data,
            &data,
            FitSettings {
                epochs: 1,
                batch_size: 3,
                patience: None,
            },
            &mut Random::new(1),
        )
        .unwrap();
        assert_eq!(CALLS.get(), 0);
        let (a, b) = pair();
        a.matmul(&b).unwrap();
        assert_eq!(CALLS.get(), 1);
    });
}

#[test]
fn empty_and_infinite_inputs_match_reference_classification() {
    for backend in cpu_backends() {
        Var::with_matmul_kernel(backend.kernel(), || {
            let a = Var::new(Tensor::zeros(&[0, 3]).unwrap());
            let b = Var::new(Tensor::ones(&[3, 2]).unwrap());
            let y = a.matmul(&b).unwrap().sum();
            assert_eq!(y.value().item().unwrap().to_bits(), 0.0_f64.to_bits());
            y.backward().unwrap();
            assert_eq!(a.grad().unwrap().shape(), &[0, 3]);
            assert_eq!(b.grad().unwrap(), Tensor::zeros(&[3, 2]).unwrap());

            for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
                let zero = Var::new(Tensor::zeros(&[1, 1]).unwrap());
                let at_infinity = Var::new(Tensor::full(&[1, 1], infinity).unwrap());
                let y = zero.matmul(&at_infinity).unwrap().sum();
                assert!(y.value().item().unwrap().is_nan());
                y.backward().unwrap();
                assert_eq!(zero.grad().unwrap().item().unwrap(), infinity);
                assert_eq!(
                    at_infinity.grad().unwrap().item().unwrap().to_bits(),
                    0.0_f64.to_bits()
                );
            }
        });
    }
}

#[test]
fn trainer_calls_the_requested_cpu_method_for_each_product() {
    let data = Dataset::new(
        Tensor::from_vec(
            vec![0.2, 0.5, -0.4, 1.3, 0.7, 0.2, 2.0, 1.0, 0.9, 1.7],
            &[5, 2],
        )
        .unwrap(),
        vec![0, 1, 2, 1, 0],
        3,
    )
    .unwrap();
    for backend in cpu_backends() {
        let model = Model::new(
            &[2, 3],
            HiddenActivation::Identity,
            Init::Xavier,
            &mut Random::new(7),
        )
        .unwrap();
        let mut optimizer = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
        let (history, methods) = capture_matmul_methods(|| {
            fit_with_backend(
                backend,
                &model,
                &mut optimizer,
                &data,
                &data,
                FitSettings {
                    epochs: 1,
                    batch_size: 5,
                    patience: None,
                },
                &mut Random::new(9),
            )
        });
        assert_eq!(history.unwrap().len(), 1);
        let expected = match backend {
            CpuBackend::Reference => Vec::new(),
            CpuBackend::PartV(method) => vec![method; 4],
        };
        assert_eq!(methods, expected, "requested backend {backend:?}");
    }
}

#[test]
fn matmul_trace_is_nested_and_restored_on_unwind() {
    let value = Tensor::ones(&[1, 1]).unwrap();
    let call = |method| matmul_with(method, &value, &value).unwrap();
    let (_, outer) = capture_matmul_methods(|| {
        call(Method::Rows);
        let (_, inner) = capture_matmul_methods(|| call(Method::Packed));
        assert_eq!(inner, [Method::Packed]);
        let failed = catch_unwind(|| {
            capture_matmul_methods(|| {
                call(Method::Textbook);
                panic!("test trace restoration");
            });
        });
        assert!(failed.is_err());
        call(Method::ParallelRows);
    });
    assert_eq!(outer, [Method::Rows, Method::ParallelRows]);
    call(Method::Blocked);
    assert!(capture_matmul_methods(|| {}).1.is_empty());
    // A call that fails on its shapes is still recorded.
    let a = Tensor::zeros(&[2, 3]).unwrap();
    let (result, methods) = capture_matmul_methods(|| matmul_with(Method::Blocked, &a, &a));
    assert!(result.is_err());
    assert_eq!(methods, [Method::Blocked]);
}

#[test]
fn automatic_matmul_switches_to_parallel_at_the_threshold() {
    // 64 x 64 times 64 x 64 is exactly PARALLEL_FROM multiply-adds.
    assert_eq!(64 * 64 * 64, PARALLEL_FROM);
    let small = (
        Tensor::zeros(&[2, 3]).unwrap(),
        Tensor::zeros(&[3, 4]).unwrap(),
    );
    let (_, methods) = capture_matmul_methods(|| matmul(&small.0, &small.1).unwrap());
    assert_eq!(methods, [Method::Packed]);
    let square = Tensor::zeros(&[64, 64]).unwrap();
    let (_, methods) = capture_matmul_methods(|| matmul(&square, &square).unwrap());
    assert_eq!(methods, [Method::ParallelPacked]);
}

//! The joint gradient norm and clipping it.

use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};
use deriva_train::{clip_gradient_norm, gradient_norm};

/// A parameter whose gradient is exactly `grad`.
fn with_gradient(grad: &[f64]) -> Var {
    let p = Var::new(Tensor::zeros(&[grad.len()]).unwrap());
    p.set_grad(Tensor::vector(grad)).unwrap();
    p
}

#[test]
fn the_norm_covers_every_parameter_as_one_vector() {
    let ps = [with_gradient(&[3.0]), with_gradient(&[0.0, 4.0])];
    assert_eq!(gradient_norm(&ps), Ok(5.0));
    assert_eq!(gradient_norm(&[with_gradient(&[0.0])]), Ok(0.0));
}

#[test]
fn clipping_keeps_the_direction_and_sets_the_length() {
    let ps = [with_gradient(&[3.0]), with_gradient(&[4.0])];
    assert_eq!(clip_gradient_norm(&ps, 1.0), Ok(5.0));
    assert_eq!(ps[0].grad().unwrap().to_vec(), [0.6]);
    assert_eq!(ps[1].grad().unwrap().to_vec(), [0.8]);
}

#[test]
fn a_norm_between_the_limit_and_twice_it_is_clipped_too() {
    let ps = [with_gradient(&[0.9]), with_gradient(&[1.2])];
    assert_eq!(clip_gradient_norm(&ps, 1.0), Ok(1.5));
    let g = [
        ps[0].grad().unwrap().to_vec()[0],
        ps[1].grad().unwrap().to_vec()[0],
    ];
    assert!(
        (g[0] - 0.6).abs() < 1e-15 && (g[1] - 0.8).abs() < 1e-15,
        "{g:?}"
    );
    // The new norm is the limit up to rounding, not necessarily exactly.
    assert!((gradient_norm(&ps).unwrap() - 1.0).abs() < 1e-15);
}

#[test]
fn extreme_limits_never_silently_zero_finite_gradients() {
    // norm / max_norm would overflow to infinity here.
    let p = with_gradient(&[3e300, 4e300]);
    clip_gradient_norm(std::slice::from_ref(&p), 1e-10).unwrap();
    let g = p.grad().unwrap().to_vec();
    assert!(
        (g[0] - 6e-11).abs() < 1e-24 && (g[1] - 8e-11).abs() < 1e-24,
        "{g:?}"
    );
    // The smallest positive limit: the results are tiny but not zero.
    let q = with_gradient(&[3.0, 4.0]);
    clip_gradient_norm(std::slice::from_ref(&q), f64::from_bits(1)).unwrap();
    assert!(q.grad().unwrap().iter().all(|x| x > 0.0));
}

#[test]
fn gradients_within_the_limit_are_untouched_bit_for_bit() {
    let g = [0.1, -0.2, 0.3];
    let p = with_gradient(&g);
    let norm = clip_gradient_norm(std::slice::from_ref(&p), 1.0).unwrap();
    assert!(norm < 1.0);
    assert_eq!(p.grad().unwrap().to_vec(), g);
}

#[test]
fn huge_finite_gradients_do_not_overflow() {
    let p = with_gradient(&[3e200, 4e200]);
    let norm = gradient_norm(std::slice::from_ref(&p)).unwrap();
    assert!((norm - 5e200).abs() <= 5e200 * 1e-15);
    clip_gradient_norm(std::slice::from_ref(&p), 1.0).unwrap();
    let g = p.grad().unwrap().to_vec();
    assert!((g[0] - 0.6).abs() < 1e-15 && (g[1] - 0.8).abs() < 1e-15);
}

#[test]
fn a_norm_too_large_to_store_is_an_error_not_zero_gradients() {
    let p = with_gradient(&[f64::MAX, f64::MAX]);
    assert_eq!(
        clip_gradient_norm(std::slice::from_ref(&p), 1.0),
        Err(NnError::NotFinite {
            what: "the gradient norm"
        })
    );
    assert_eq!(p.grad().unwrap().to_vec(), [f64::MAX, f64::MAX]);
}

#[test]
fn nan_or_infinite_gradients_are_errors_and_change_nothing() {
    for bad in [f64::NAN, f64::INFINITY] {
        let ps = [with_gradient(&[1.0]), with_gradient(&[bad])];
        assert_eq!(
            clip_gradient_norm(&ps, 1.0),
            Err(NnError::NotFinite { what: "a gradient" })
        );
        assert_eq!(ps[0].grad().unwrap().to_vec(), [1.0]);
    }
}

#[test]
fn a_missing_gradient_or_a_bad_limit_is_reported() {
    let ps = [
        with_gradient(&[1.0]),
        Var::new(Tensor::zeros(&[1]).unwrap()),
    ];
    assert_eq!(
        gradient_norm(&ps),
        Err(NnError::MissingGradient { parameter: 1 })
    );
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            clip_gradient_norm(&ps[..1], limit),
            Err(NnError::InvalidSetting { .. })
        ));
    }
}

//! Behaviour of the graph: accumulation, constants, leaves and errors.

use deriva_tensor::{Tensor, TensorError, Var};

fn scalar(x: f64) -> Var {
    Var::new(Tensor::scalar(x))
}

#[test]
fn a_variable_used_twice_receives_both_contributions() {
    // d = a*b + a, the running example of Part II: dd/da = b + 1.
    let (a, b) = (scalar(2.0), scalar(3.0));
    let d = a.try_mul(&b).unwrap().try_add(&a).unwrap();
    d.backward().unwrap();
    assert_eq!(d.value().item(), Some(8.0));
    assert_eq!(a.grad().unwrap().item(), Some(4.0));
    assert_eq!(b.grad().unwrap().item(), Some(2.0));
}

#[test]
fn a_diamond_is_not_counted_twice() {
    // y = x + x; z = y * y = 4x^2, so dz/dx = 8x.
    let x = scalar(3.0);
    let y = x.try_add(&x).unwrap();
    y.try_mul(&y).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(24.0));
}

#[test]
fn gradients_accumulate_across_passes_until_cleared() {
    let x = Var::new(Tensor::vector(&[1.0, 2.0]));
    let loss = x.mul_scalar(3.0).sum();
    loss.backward().unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [6.0, 6.0]);
    x.zero_grad();
    assert_eq!(x.grad(), None);
}

#[test]
fn a_broadcast_operand_gets_a_gradient_of_its_own_shape() {
    let x = Var::constant(Tensor::ones(&[4, 3]).unwrap());
    let bias = Var::new(Tensor::zeros(&[3]).unwrap());
    x.try_add(&bias).unwrap().sum().backward().unwrap();
    assert_eq!(bias.grad().unwrap(), Tensor::vector(&[4.0; 3]));
    assert_eq!(x.grad(), None);
}

#[test]
fn detach_stops_the_gradient() {
    let x = scalar(3.0);
    x.try_mul(&x.detach()).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(3.0));
}

#[test]
fn an_old_graph_keeps_the_values_it_was_computed_with() {
    let x = scalar(3.0);
    let y = x.try_mul(&x).unwrap();
    x.set_value(Tensor::scalar(100.0)).unwrap();
    y.backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(6.0));
}

#[test]
fn stored_gradients_are_contiguous() {
    let x = Var::new(Tensor::ones(&[2, 3]).unwrap());
    x.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), Some(&[1.0; 6][..]));
}

#[test]
fn misuse_is_reported() {
    let x = Var::new(Tensor::ones(&[2]).unwrap());
    let y = x.exp();
    assert_eq!(
        y.backward(),
        Err(TensorError::NonScalarBackward { shape: vec![2] })
    );
    assert_eq!(
        y.set_value(Tensor::zeros(&[2]).unwrap()),
        Err(TensorError::NotALeaf)
    );
    assert!(x.set_value(Tensor::scalar(1.0)).is_err());
    let t = Tensor::vector(&[1.0, 2.0, 3.0, 6.0]);
    assert_eq!(
        Var::new(t.clone()).mean().unwrap().value().item(),
        t.mean().ok()
    );
    assert!(Var::new(Tensor::vector(&[])).mean().is_err());
}

#[test]
fn backward_on_a_constant_does_nothing() {
    let c = Var::constant(Tensor::scalar(1.0));
    let y = c.exp();
    y.backward().unwrap();
    assert!(!y.requires_grad());
    assert_eq!((c.grad(), y.grad()), (None, None));
}

#[test]
fn relu_has_slope_zero_at_zero() {
    let x = Var::new(Tensor::vector(&[-1.0, 0.0, 2.0]));
    x.relu().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.0, 0.0, 1.0]);
}

#[test]
fn relu_does_not_hide_nan_in_the_backward_pass() {
    // A NaN input, also when its value has the sign bit set.
    let x = Var::new(Tensor::vector(&[f64::NAN, -f64::NAN, 1.0, -1.0]));
    x.relu().sum().backward().unwrap();
    let grad = x.grad().unwrap().to_vec();
    assert!(grad[0].is_nan() && grad[1].is_nan(), "{grad:?}");
    assert_eq!(grad[2..], [1.0, 0.0]);

    // A NaN gradient arriving from a later operation, on both branches.
    let x = Var::new(Tensor::vector(&[-1.0, 1.0]));
    let nan = Var::constant(Tensor::scalar(f64::NAN));
    let y = x.relu().try_mul(&nan).unwrap();
    y.sum().backward().unwrap();
    assert!(x.grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn ln_does_not_hide_its_domain_in_the_backward_pass() {
    // ln is NaN for a negative input; g / x alone would give the finite -1 at -1.
    // At 0, ln is -inf and its slope +inf, which already shows the problem.
    let x = Var::new(Tensor::vector(&[-1.0, 0.0, 0.5, 2.0]));
    let y = x.ln();
    assert!(y.value().to_vec()[0].is_nan());
    y.sum().backward().unwrap();
    let grad = x.grad().unwrap().to_vec();
    assert!(grad[0].is_nan(), "{grad:?}");
    assert_eq!(grad[1..], [f64::INFINITY, 2.0, 0.5]);
    // -0.0 is the same point as 0.0, so it gets the same slope.
    let x = Var::new(Tensor::vector(&[-0.0, 0.0]));
    x.ln().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [f64::INFINITY, f64::INFINITY]);
}

#[test]
fn a_linear_layer_can_be_fitted_by_gradient_descent() {
    // Targets come from y = 2 x0 - x1 + 0.5, so the minimum loss is zero.
    let xs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let x = Var::constant(Tensor::from_vec(xs.to_vec(), &[4, 2]).unwrap());
    let ys = vec![0.5, 2.5, -0.5, 1.5];
    let y = Var::constant(Tensor::from_vec(ys, &[4, 1]).unwrap());
    let w = Var::new(Tensor::zeros(&[2, 1]).unwrap());
    let b = Var::new(Tensor::zeros(&[1]).unwrap());
    for _ in 0..500 {
        let error = x.matmul(&w).unwrap().try_add(&b).unwrap().try_sub(&y);
        let error = error.unwrap();
        error
            .try_mul(&error)
            .unwrap()
            .mean()
            .unwrap()
            .backward()
            .unwrap();
        for p in [&w, &b] {
            let step = p.grad().unwrap().mul_scalar(0.3);
            p.set_value(&p.value() - &step).unwrap();
            p.zero_grad();
        }
    }
    let close = |found: f64, wanted: f64| (found - wanted).abs() < 1e-9;
    let w = w.value().to_vec();
    assert!(close(w[0], 2.0) && close(w[1], -1.0), "w = {w:?}");
    assert!(close(b.value().item().unwrap(), 0.5));
}

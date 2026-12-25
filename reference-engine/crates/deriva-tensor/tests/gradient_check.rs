//! Every gradient rule compared with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_tensor::{Tensor, TensorError, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

type Function = fn(&[Var]) -> Result<Var, TensorError>;

/// Turns any result into a scalar, weighting each element differently so that
/// gradients in the wrong position or order cannot cancel out.
fn weighted_sum(y: &Var) -> Result<Var, TensorError> {
    let weights = Tensor::arange(y.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&y.shape())?;
    Ok(y.try_mul(&Var::constant(weights))?.sum())
}

fn loss(f: Function, inputs: &[Tensor]) -> Result<Var, TensorError> {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars)?)
}

/// Checks every element of every input's gradient.
fn check(name: &str, f: Function, inputs: &[Tensor]) {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars).unwrap())
        .unwrap()
        .backward()
        .unwrap();

    for (which, input) in inputs.iter().enumerate() {
        let grad = vars[which].grad().expect("every input affects the loss");
        assert_eq!(grad.shape(), input.shape(), "{name}: input {which}");
        let grad = grad.to_vec();
        let values = input.to_vec();
        for (position, &computed) in grad.iter().enumerate() {
            let loss_at = |x: f64| {
                let mut changed = values.clone();
                changed[position] = x;
                let mut all = inputs.to_vec();
                all[which] = Tensor::from_vec(changed, input.shape()).unwrap();
                loss(f, &all).unwrap().value().item().unwrap()
            };
            let estimate = central_difference(loss_at, values[position], H).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: input {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// A tensor of positive, irregular values away from every kink and pole.
fn positive(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| 0.4 + (i * 7 % 11) as f64 * 0.17);
    Tensor::from_vec(values.collect(), shape).unwrap()
}

/// The same with alternating signs.
fn mixed(shape: &[usize]) -> Tensor {
    let values = positive(shape).to_vec();
    let signed = values
        .iter()
        .enumerate()
        .map(|(i, x)| if i % 2 == 0 { *x } else { -x });
    Tensor::from_vec(signed.collect(), shape).unwrap()
}

#[test]
fn binary_operations_with_every_kind_of_broadcast() {
    let operations: [(&str, Function); 4] = [
        ("add", |v| v[0].try_add(&v[1])),
        ("sub", |v| v[0].try_sub(&v[1])),
        ("mul", |v| v[0].try_mul(&v[1])),
        ("div", |v| v[0].try_div(&v[1])),
    ];
    let shapes: [(&[usize], &[usize]); 7] = [
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[3]),
        (&[3], &[2, 3]),
        (&[2, 1], &[1, 3]),
        (&[2, 3], &[]),
        (&[], &[2, 3]),
        (&[2, 1, 3], &[4, 1]),
    ];
    for (name, f) in operations {
        for (a, b) in shapes {
            check(&format!("{name} {a:?} {b:?}"), f, &[mixed(a), positive(b)]);
        }
    }
}

#[test]
fn unary_operations() {
    check("exp", |v| Ok(v[0].exp()), &[mixed(&[2, 3])]);
    check("ln", |v| Ok(v[0].ln()), &[positive(&[2, 3])]);
    check("tanh", |v| Ok(v[0].tanh()), &[mixed(&[2, 3])]);
    check("relu", |v| Ok(v[0].relu()), &[mixed(&[2, 3])]);
    check("negate", |v| Ok(v[0].negate()), &[mixed(&[2, 3])]);
    check("add_scalar", |v| Ok(v[0].add_scalar(2.5)), &[mixed(&[3])]);
    check("mul_scalar", |v| Ok(v[0].mul_scalar(-1.5)), &[mixed(&[3])]);
    // A gradient check compares the backward pass with the same forward function,
    // so a wrong forward value would pass it. Pin one value exactly.
    let x = Var::new(Tensor::vector(&[2.0, -3.0]));
    assert_eq!(x.negate().value().to_vec(), [-2.0, 3.0]);
}

#[test]
fn matrix_multiplication() {
    for (m, k, n) in [(2, 3, 4), (1, 3, 1), (3, 1, 2), (2, 2, 2)] {
        check(
            &format!("matmul {m} {k} {n}"),
            |v| v[0].matmul(&v[1]),
            &[mixed(&[m, k]), mixed(&[k, n])],
        );
    }
}

#[test]
fn reductions() {
    check("sum", |v| Ok(v[0].sum()), &[mixed(&[2, 3])]);
    check("mean", |v| v[0].mean(), &[mixed(&[2, 3])]);
    let axes: [(&str, Function); 6] = [
        ("axis 0", |v| v[0].sum_axis(0, false)),
        ("axis 1", |v| v[0].sum_axis(1, false)),
        ("axis 2", |v| v[0].sum_axis(2, false)),
        ("axis 0 kept", |v| v[0].sum_axis(0, true)),
        ("axis 1 kept", |v| v[0].sum_axis(1, true)),
        ("axis 2 kept", |v| v[0].sum_axis(2, true)),
    ];
    for (name, f) in axes {
        check(name, f, &[mixed(&[2, 3, 4])]);
    }
}

#[test]
fn shape_operations() {
    check("reshape", |v| v[0].reshape(&[3, 2]), &[mixed(&[2, 3])]);
    check("transpose", |v| v[0].transpose(0, 2), &[mixed(&[2, 3, 4])]);
    check(
        "reshape of a transpose",
        |v| v[0].transpose(0, 1)?.reshape(&[6]),
        &[mixed(&[2, 3])],
    );
}

#[test]
fn inputs_that_are_views() {
    let view = mixed(&[3, 2]).transpose(0, 1).unwrap();
    check("view", |v| v[0].matmul(&v[1]), &[view, mixed(&[3, 2])]);
}

#[test]
fn a_two_layer_network_with_softmax_and_cross_entropy() {
    let network: Function = |v| {
        let hidden = v[0].matmul(&v[1])?.try_add(&v[2])?.tanh();
        let logits = hidden.matmul(&v[3])?;
        let exp = logits.exp();
        let probabilities = exp.try_div(&exp.sum_axis(1, true)?)?;
        Ok(probabilities.ln().negate())
    };
    check(
        "network",
        network,
        &[mixed(&[3, 2]), mixed(&[2, 4]), mixed(&[4]), mixed(&[4, 3])],
    );
}

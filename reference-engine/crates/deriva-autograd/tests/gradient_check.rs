//! Compares backward-pass gradients with Part I's finite differences.
//!
//! Theory: docs/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation.md

use deriva_autograd::Value;
use deriva_core::central_difference;

/// Differentiates `f` with respect to each input by both methods and compares.
fn check(name: &str, f: impl Fn(&[Value]) -> Value, point: &[f64]) {
    let leaves: Vec<Value> = point.iter().map(|&x| Value::new(x)).collect();
    f(&leaves).backward();

    for (index, leaf) in leaves.iter().enumerate() {
        let along_one_input = |x: f64| {
            let moved: Vec<Value> = point
                .iter()
                .enumerate()
                .map(|(i, &p)| Value::new(if i == index { x } else { p }))
                .collect();
            f(&moved).data()
        };
        let numerical = central_difference(along_one_input, point[index], 1e-5).unwrap();
        let automatic = leaf.grad();
        // f64::max ignores NaN, but a NaN gradient still fails: it makes `error`
        // NaN, and `NaN < 1e-8` is false.
        let scale = automatic.abs().max(numerical.abs()).max(1.0);
        let error = (automatic - numerical).abs() / scale;
        assert!(
            error < 1e-8,
            "{name}, input {index}: automatic {automatic}, numerical {numerical}"
        );
    }
}

#[test]
fn addition_and_multiplication() {
    check("a + b", |v| &v[0] + &v[1], &[2.0, 3.0]);
    check("a * b", |v| &v[0] * &v[1], &[2.0, 3.0]);
}

#[test]
fn shared_inputs_accumulate() {
    check("(a * b) + a", |v| &v[0] * &v[1] + &v[0], &[2.0, 3.0]);
    check("a * a * a", |v| &v[0] * &v[0] * &v[0], &[-1.5]);
}

#[test]
fn several_paths_of_different_lengths() {
    let f = |v: &[Value]| {
        let n = &v[0] * &v[1];
        let m = &n + &v[2];
        &n * &m + &v[0]
    };
    check("n = a*b, n * (n + c) + a", f, &[0.5, -2.0, 1.25]);
}

#[test]
fn subtraction_division_and_negation() {
    check("a - b", |v| &v[0] - &v[1], &[2.0, 3.0]);
    check("a / b", |v| &v[0] / &v[1], &[2.0, -3.0]);
    check("-a", |v| -&v[0], &[2.0]);
    check("1 / (a - 2b)", |v| 1.0 / (&v[0] - 2.0 * &v[1]), &[1.0, 3.0]);
}

#[test]
fn powers() {
    check("a^3", |v| v[0].pow(3.0), &[-1.5]);
    check("a^0.5", |v| v[0].pow(0.5), &[2.0]);
    check("a^-2", |v| v[0].pow(-2.0), &[1.5]);
    check("a^0", |v| v[0].pow(0.0), &[1.5]);
}

#[test]
fn exponential_logarithm_and_tanh() {
    for x in [0.25, 1.0, 2.0] {
        check("exp", |v| v[0].exp(), &[x]);
        check("log", |v| v[0].log(), &[x]);
        check("tanh", |v| v[0].tanh(), &[x]);
    }
}

#[test]
fn relu_away_from_its_corner() {
    check("relu on", |v| v[0].relu(), &[1.5]);
    check("relu off", |v| v[0].relu(), &[-1.5]);
}

#[test]
fn every_operation_in_one_expression() {
    let f = |v: &[Value]| {
        let (a, b, c) = (&v[0], &v[1], &v[2]);
        let top = (a * b - c).tanh() + (-a).exp();
        let bottom = c.pow(2.0) + b.relu() + 1.0;
        (&top / &bottom + 3.0).log() * a
    };
    check("mixed", f, &[0.7, 1.3, -0.4]);
}

#[test]
fn at_the_corner_of_relu_the_two_methods_disagree() {
    let x = Value::new(0.0);
    x.relu().backward();
    assert_eq!(x.grad(), 0.0); // our convention
    let numerical = central_difference(|x| if x <= 0.0 { 0.0 } else { x }, 0.0, 1e-5).unwrap();
    assert_eq!(numerical, 0.5); // the average of the two one-sided slopes
}

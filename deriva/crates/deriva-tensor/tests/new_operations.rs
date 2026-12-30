//! The four operations of Part XII: sqrt, maximum, max_axis and gather.
//! Finite differences away from corners; exact values at the corners.

use deriva_core::central_difference;
use deriva_tensor::{Tensor, TensorError, Var};

const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

type Function = fn(&[Var]) -> Result<Var, TensorError>;

/// Weights every element differently, so misplaced gradients cannot cancel.
fn weighted_sum(y: &Var) -> Result<Var, TensorError> {
    let weights = Tensor::arange(y.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&y.shape())?;
    Ok(y.try_mul(&Var::constant(weights))?.sum())
}

fn loss_value(f: Function, inputs: &[Tensor]) -> f64 {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    let loss = weighted_sum(&f(&vars).unwrap()).unwrap();
    loss.value().item().unwrap()
}

/// Compares every element of every input's gradient with a central difference.
fn check(name: &str, f: Function, inputs: &[Tensor]) {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    for (which, input) in inputs.iter().enumerate() {
        let grad = vars[which].grad().expect("every input affects the loss");
        assert_eq!(grad.shape(), input.shape(), "{name}: input {which}");
        let values = input.to_vec();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let at = |x: f64| {
                let mut changed = values.clone();
                changed[position] = x;
                let mut all = inputs.to_vec();
                all[which] = Tensor::from_vec(changed, input.shape()).unwrap();
                loss_value(f, &all)
            };
            let estimate = central_difference(at, values[position], H).unwrap();
            assert!(
                (computed - estimate).abs() < TOLERANCE * estimate.abs().max(1.0),
                "{name}: input {which}, element {position}: {computed} vs {estimate}"
            );
        }
    }
}

/// Distinct values at least 0.17 apart, so no maximum is tied within `H`.
fn distinct(shape: &[usize], start: f64) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| start + (i * 7 % 11) as f64 * 0.17 + i as f64 * 0.01);
    Tensor::from_vec(values.collect(), shape).unwrap()
}

fn gradient_of(x: &Var, y: &Var) -> Vec<f64> {
    weighted_sum(y).unwrap().backward().unwrap();
    x.grad().unwrap().to_vec()
}

#[test]
fn sqrt_matches_finite_differences() {
    check("sqrt", |v| Ok(v[0].sqrt()), &[distinct(&[2, 3], 0.3)]);
}

#[test]
fn maximum_matches_finite_differences_with_broadcasting() {
    let a = distinct(&[2, 3], 0.2);
    let b = Tensor::vector(&[0.9, 1.05, 2.0]);
    check("maximum", |v| v[0].maximum(&v[1]), &[a, b]);
}

#[test]
fn max_axis_matches_finite_differences_on_both_axes() {
    let x = distinct(&[3, 4], -1.0);
    check(
        "max_axis 0",
        |v| v[0].max_axis(0, false),
        std::slice::from_ref(&x),
    );
    check("max_axis 1", |v| v[0].max_axis(1, true), &[x]);
}

#[test]
fn gather_matches_finite_differences_with_repeated_indices() {
    let x = distinct(&[4, 3], 0.1);
    check(
        "gather rows",
        |v| v[0].gather(0, &[3, 1, 3, 3]),
        std::slice::from_ref(&x),
    );
    check("gather columns", |v| v[0].gather(1, &[2, 0]), &[x]);
}

#[test]
fn sqrt_slope_at_zero_is_infinite_for_both_zeros_and_nan_for_a_zero_gradient() {
    let x = Var::new(Tensor::vector(&[0.0, -0.0, 4.0]));
    let y = x.sqrt();
    y.sum().backward().unwrap();
    assert_eq!(
        x.grad().unwrap().to_vec(),
        [f64::INFINITY, f64::INFINITY, 0.25]
    );

    let z = Var::new(Tensor::vector(&[0.0]));
    z.sqrt().mul_scalar(0.0).sum().backward().unwrap();
    assert!(
        z.grad().unwrap().item().unwrap().is_nan(),
        "0 times infinity"
    );
}

#[test]
fn sqrt_of_a_negative_number_or_nan_gives_nan_value_and_gradient() {
    let x = Var::new(Tensor::vector(&[-1.0, f64::NAN]));
    let y = x.sqrt();
    assert!(y.value().iter().all(f64::is_nan));
    y.sum().backward().unwrap();
    assert!(x.grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn maximum_splits_a_tie_in_half_and_keeps_nan_visible() {
    let a = Var::new(Tensor::vector(&[1.0, 3.0, 2.0, f64::NAN]));
    let b = Var::new(Tensor::vector(&[2.0, 3.0, 1.0, 0.0]));
    let m = a.maximum(&b).unwrap();
    assert_eq!(m.value().get(&[1]), Ok(3.0));
    assert!(m.value().get(&[3]).unwrap().is_nan());
    m.sum().backward().unwrap();
    let (ga, gb) = (a.grad().unwrap().to_vec(), b.grad().unwrap().to_vec());
    assert_eq!(ga[..3], [0.0, 0.5, 1.0]);
    assert_eq!(gb[..3], [1.0, 0.5, 0.0]);
    assert!(ga[3].is_nan() && gb[3].is_nan());
}

#[test]
fn max_axis_shares_the_gradient_among_tied_maxima() {
    let x = Var::new(Tensor::from_vec(vec![4.0, 1.0, 4.0, 4.0, 2.0, 7.0], &[2, 3]).unwrap());
    let m = x.max_axis(1, false).unwrap();
    assert_eq!(m.value().to_vec(), [4.0, 7.0]);
    m.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.5, 0.0, 0.5, 0.0, 0.0, 1.0]);

    let lanes = Var::new(Tensor::from_vec(vec![3.0; 4], &[1, 4]).unwrap());
    lanes.max_axis(1, true).unwrap().sum().backward().unwrap();
    assert_eq!(lanes.grad().unwrap().to_vec(), [0.25; 4]);
}

#[test]
fn max_axis_with_nan_spoils_the_whole_lane_and_handles_infinities() {
    let x = Var::new(
        Tensor::from_vec(
            vec![
                1.0,
                f64::NAN,
                2.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
            ],
            &[3, 2],
        )
        .unwrap(),
    );
    let m = x.max_axis(1, false).unwrap();
    let values = m.value().to_vec();
    assert!(values[0].is_nan());
    assert_eq!(values[1..], [2.0, f64::INFINITY]);
    m.sum().backward().unwrap();
    let g = x.grad().unwrap().to_vec();
    assert!(g[0].is_nan() && g[1].is_nan(), "the whole NaN lane");
    assert_eq!(g[2..], [1.0, 0.0, 0.0, 1.0]);

    let lane = Var::new(Tensor::from_vec(vec![f64::NEG_INFINITY; 2], &[1, 2]).unwrap());
    lane.max_axis(1, false).unwrap().sum().backward().unwrap();
    assert_eq!(lane.grad().unwrap().to_vec(), [0.5, 0.5]);
}

#[test]
fn max_axis_rejects_an_empty_axis() {
    let x = Var::new(Tensor::zeros(&[2, 0]).unwrap());
    assert_eq!(
        x.max_axis(1, false).err(),
        Some(TensorError::EmptyReduction { op: "max" })
    );
}

#[test]
fn gather_accumulates_repeated_indices_and_leaves_unused_rows_at_zero() {
    let table = Var::new(Tensor::from_vec((0..8).map(f64::from).collect(), &[4, 2]).unwrap());
    let rows = table.gather(0, &[2, 0, 2]).unwrap();
    assert_eq!(rows.value().to_vec(), [4.0, 5.0, 0.0, 1.0, 4.0, 5.0]);
    let g = gradient_of(&table, &rows);
    // Weights 0.5, 1.0 | 1.5, 2.0 | 2.5, 3.0 for the three chosen rows.
    assert_eq!(g, [1.5, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
}

#[test]
fn gather_does_not_spread_a_nan_from_an_unchosen_row() {
    let table = Tensor::from_vec(vec![1.0, 2.0, f64::NAN, 4.0], &[2, 2]).unwrap();
    let chosen = Var::constant(table.clone()).gather(0, &[0, 0]).unwrap();
    assert_eq!(chosen.value().to_vec(), [1.0, 2.0, 1.0, 2.0]);
    // The one-hot product touches every row, and 0 * NaN is NaN.
    let one_hot = Var::constant(Tensor::from_vec(vec![1.0, 0.0, 1.0, 0.0], &[2, 2]).unwrap());
    let product = one_hot
        .matmul(&Var::constant(table))
        .unwrap()
        .value()
        .to_vec();
    assert!(product[0].is_nan() && product[2].is_nan());
    assert_eq!([product[1], product[3]], [2.0, 2.0]);
}

#[test]
fn gather_picks_the_same_numbers_as_a_one_hot_product() {
    let logits = Tensor::from_vec(vec![0.5, -1.25, 2.0, 3.0, 0.0, -0.5], &[2, 3]).unwrap();
    let labels = [2, 0];
    let flat = Var::new(logits.clone());
    let picked = flat
        .reshape(&[6])
        .unwrap()
        .gather(0, &[labels[0], 3 + labels[1]])
        .unwrap()
        .sum();
    let one_hot = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0], &[2, 3]).unwrap();
    let product = Var::new(logits);
    let masked = product.try_mul(&Var::constant(one_hot)).unwrap().sum();
    assert_eq!(picked.value().item(), masked.value().item());
    picked.backward().unwrap();
    masked.backward().unwrap();
    assert_eq!(flat.grad(), product.grad());
}

#[test]
fn set_grad_replaces_a_gradient_of_the_same_shape_only() {
    let x = Var::new(Tensor::vector(&[3.0, 4.0]));
    x.try_mul(&x).unwrap().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [6.0, 8.0]);
    x.set_grad(Tensor::vector(&[0.6, 0.8])).unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.6, 0.8]);
    assert!(matches!(
        x.set_grad(Tensor::vector(&[1.0])),
        Err(TensorError::ShapeMismatch { op: "set_grad", .. })
    ));
    assert_eq!(x.grad().unwrap().to_vec(), [0.6, 0.8]);
}

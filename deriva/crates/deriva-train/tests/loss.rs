//! The gather-based cross-entropy against Part IV's one-hot version.

use deriva_core::central_difference;
use deriva_nn::{NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use deriva_train::cross_entropy;

fn logits(rows: usize, classes: usize, seed: u64) -> Tensor {
    let mut random = Random::new(seed);
    let values = (0..rows * classes).map(|_| 3.0 * random.normal()).collect();
    Tensor::from_vec(values, &[rows, classes]).unwrap()
}

fn loss_and_gradient(
    f: fn(&Var, &[usize]) -> Result<Var, NnError>,
    x: &Tensor,
    labels: &[usize],
) -> (f64, Tensor) {
    let v = Var::new(x.clone());
    let loss = f(&v, labels).unwrap();
    loss.backward().unwrap();
    (loss.value().item().unwrap(), v.grad().unwrap())
}

#[test]
fn values_agree_to_rounding_and_gradients_exactly() {
    let x = logits(8, 5, 1);
    let labels = [0, 4, 2, 2, 1, 3, 0, 4];
    let (a, ga) = loss_and_gradient(cross_entropy, &x, &labels);
    let (b, gb) = loss_and_gradient(deriva_nn::cross_entropy, &x, &labels);
    // Different summation orders: equal up to a few units in the last place.
    assert!((a - b).abs() <= 4.0 * f64::EPSILON * a.abs(), "{a} vs {b}");
    // -1/B lands on the same entries either way, then the same log_softmax.
    assert_eq!(ga, gb);
}

#[test]
fn gradient_matches_finite_differences() {
    let x = logits(3, 4, 2);
    let labels = [3, 0, 1];
    let (_, grad) = loss_and_gradient(cross_entropy, &x, &labels);
    let values = x.to_vec();
    for (i, &computed) in grad.to_vec().iter().enumerate() {
        let at = |t: f64| {
            let mut changed = values.clone();
            changed[i] = t;
            let v = Var::new(Tensor::from_vec(changed, &[3, 4]).unwrap());
            cross_entropy(&v, &labels).unwrap().value().item().unwrap()
        };
        let estimate = central_difference(at, values[i], 1e-5).unwrap();
        assert!(
            (computed - estimate).abs() < 1e-8,
            "{i}: {computed} vs {estimate}"
        );
    }
}

#[test]
fn errors_match_part_iv_in_the_same_order() {
    let x = Var::new(logits(2, 3, 3));
    // `[3]` has both a wrong count and an out-of-range label, so it
    // fixes which check comes first.
    let cases: [&[usize]; 4] = [&[0], &[3], &[0, 3], &[]];
    for labels in cases {
        assert_eq!(
            cross_entropy(&x, labels).err(),
            deriva_nn::cross_entropy(&x, labels).err(),
            "labels {labels:?}"
        );
    }
    let empty = Var::new(Tensor::zeros(&[0, 3]).unwrap());
    assert_eq!(
        cross_entropy(&empty, &[]).err(),
        Some(NnError::Zero { what: "examples" })
    );
    let vector = Var::new(Tensor::vector(&[1.0, 2.0]));
    assert_eq!(
        cross_entropy(&vector, &[0]).err(),
        Some(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: 1
        }))
    );
    let infinite = Var::new(Tensor::from_vec(vec![f64::INFINITY, 0.0], &[1, 2]).unwrap());
    assert!(matches!(
        cross_entropy(&infinite, &[0]),
        Err(NnError::NotFinite { .. })
    ));
}

#[test]
fn a_max_kept_in_the_graph_gives_the_same_gradient_up_to_rounding() {
    let x = logits(4, 6, 4);
    let labels = [5, 1, 1, 0];
    let (_, detached) = loss_and_gradient(cross_entropy, &x, &labels);
    let v = Var::new(x);
    let largest = v.max_axis(1, true).unwrap();
    let shifted = v.try_sub(&largest).unwrap();
    let log_total = shifted.exp().sum_axis(1, true).unwrap().ln();
    let log_p = shifted.try_sub(&log_total).unwrap();
    let positions: Vec<usize> = labels.iter().enumerate().map(|(r, &c)| r * 6 + c).collect();
    let loss = log_p.reshape(&[24]).unwrap().gather(0, &positions).unwrap();
    loss.sum().mul_scalar(-0.25).backward().unwrap();
    for (a, b) in v.grad().unwrap().iter().zip(detached.iter()) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
}

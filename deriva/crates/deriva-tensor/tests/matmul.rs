//! Algebraic laws of matrix multiplication on many generated matrices.

mod support;

use deriva_tensor::Tensor;
use support::Random;

/// The definition, one element at a time.
fn by_definition(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let mut values = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let row = a.select(0, i).unwrap();
            let column = b.select(1, j).unwrap();
            assert_eq!((row.len(), column.len()), (k, k));
            values.push((&row * &column).sum());
        }
    }
    Tensor::from_vec(values, &[m, n]).unwrap()
}

fn for_many(seed: u64, mut check: impl FnMut([usize; 4], &mut Random)) {
    let mut random = Random(seed);
    for _ in 0..200 {
        let sizes = [(); 4].map(|()| random.size(5));
        check(sizes, &mut random);
    }
}

fn t(a: &Tensor) -> Tensor {
    a.transpose(0, 1).unwrap()
}

#[test]
fn agrees_with_the_definition() {
    for_many(21, |[m, k, n, _], random| {
        let (a, b) = (random.tensor(&[m, k]), random.tensor(&[k, n]));
        assert_eq!(a.matmul(&b).unwrap(), by_definition(&a, &b));
    });
}

#[test]
fn accepts_transposed_and_broadcast_views() {
    for_many(22, |[m, k, n, _], random| {
        let a = t(&random.tensor(&[k, m]));
        let b = random.tensor(&[n]).broadcast_to(&[k, n]).unwrap();
        assert_eq!(a.matmul(&b).unwrap(), by_definition(&a, &b));
    });
}

#[test]
fn is_associative() {
    for_many(23, |[m, k, n, p], random| {
        let a = random.tensor(&[m, k]);
        let b = random.tensor(&[k, n]);
        let c = random.tensor(&[n, p]);
        let left = a.matmul(&b).unwrap().matmul(&c).unwrap();
        let right = a.matmul(&b.matmul(&c).unwrap()).unwrap();
        assert_eq!(left, right);
    });
}

#[test]
fn the_transpose_of_a_product_reverses_the_factors() {
    for_many(24, |[m, k, n, _], random| {
        let (a, b) = (random.tensor(&[m, k]), random.tensor(&[k, n]));
        let left = t(&a.matmul(&b).unwrap());
        assert_eq!(left, t(&b).matmul(&t(&a)).unwrap());
    });
}

#[test]
fn the_identity_changes_nothing() {
    for_many(25, |[m, n, _, _], random| {
        let a = random.tensor(&[m, n]);
        let mut values = vec![0.0; n * n];
        values.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        let identity = Tensor::from_vec(values, &[n, n]).unwrap();
        assert_eq!(a.matmul(&identity).unwrap(), a);
    });
}

#[test]
fn does_not_commute() {
    let a = Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], &[2, 2]).unwrap();
    assert_ne!(a.matmul(&t(&a)).unwrap(), t(&a).matmul(&a).unwrap());
}

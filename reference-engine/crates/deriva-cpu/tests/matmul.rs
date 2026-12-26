//! Every method must reproduce deriva-tensor's product, bit for bit.

mod support;

use deriva_cpu::matmul::{KC, MC, Method, PARALLEL_FROM, matmul, matmul_with};
use deriva_cpu::packing::{MR, NR};
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

fn every_method(a: &Tensor, b: &Tensor) {
    let expected = a.matmul(b).unwrap();
    for method in Method::ALL {
        assert_same(&matmul_with(method, a, b).unwrap(), &expected);
    }
    assert_same(&matmul(a, b).unwrap(), &expected);
}

#[test]
fn all_methods_agree_around_every_kernel_boundary() {
    let mut random = Random(31);
    for m in [1, MR - 1, MR, MR + 1, 2 * MR + 3] {
        for n in [1, NR - 1, NR, NR + 1, 2 * NR + 5] {
            for k in [1, 2, 9] {
                every_method(&random.tensor(&[m, k]), &random.tensor(&[k, n]));
            }
        }
    }
}

#[test]
fn all_methods_agree_around_every_block_boundary() {
    let mut random = Random(32);
    for (m, k, n) in [
        (MC - 1, KC, 9),
        (MC, KC + 1, MC),
        (MC + 1, KC - 1, MC + 1),
        (2 * MC + 5, 2 * KC + 3, 2 * MC + 7),
    ] {
        every_method(&random.tensor(&[m, k]), &random.tensor(&[k, n]));
    }
}

#[test]
fn parallel_methods_do_not_depend_on_the_pool() {
    let mut random = Random(33);
    let a = random.tensor(&[3 * MC + 1, KC + 7]);
    let b = random.tensor(&[KC + 7, 45]);
    let expected = matmul_with(Method::Rows, &a, &b).unwrap();
    for threads in [1, 2, 3, 4, 8] {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(|| {
            for method in [Method::ParallelRows, Method::ParallelPacked] {
                assert_same(&matmul_with(method, &a, &b).unwrap(), &expected);
            }
        });
    }
}

#[test]
fn views_are_accepted() {
    let mut random = Random(34);
    let a = random.tensor(&[20, 70]).transpose(0, 1).unwrap();
    let b = random.tensor(&[30]).broadcast_to(&[20, 30]).unwrap();
    every_method(&a, &b);
}

#[test]
fn both_sides_of_the_threshold_agree() {
    let mut random = Random(35);
    for n in [63, 64] {
        assert_eq!(n * n * n < PARALLEL_FROM, n == 63);
        every_method(&random.tensor(&[n, n]), &random.tensor(&[n, n]));
    }
}

#[test]
fn zero_sized_matrices_follow_the_definition() {
    for (m, k, n) in [(2, 0, 3), (0, 2, 3), (2, 3, 0), (0, 0, 0)] {
        every_method(
            &Tensor::zeros(&[m, k]).unwrap(),
            &Tensor::zeros(&[k, n]).unwrap(),
        );
    }
}

#[test]
fn wrong_shapes_are_errors_for_every_method() {
    let a = Tensor::zeros(&[2, 3]).unwrap();
    let wrong = Err(TensorError::ShapeMismatch {
        op: "matmul",
        left: vec![2, 3],
        right: vec![2, 3],
    });
    assert_eq!(matmul(&a, &a), wrong);
    for method in Method::ALL {
        assert_eq!(matmul_with(method, &a, &a), wrong);
        assert!(matmul_with(method, &a, &Tensor::arange(3)).is_err());
        assert!(matmul_with(method, &Tensor::scalar(1.0), &a).is_err());
    }
    let tall = Tensor::zeros(&[usize::MAX, 0]).unwrap();
    let wide = Tensor::zeros(&[0, 2]).unwrap();
    assert!(matches!(
        matmul(&tall, &wide),
        Err(TensorError::SizeOverflow { .. })
    ));
    // m * n fits in usize, but m * n f64s would not fit in memory.
    let tall = Tensor::zeros(&[usize::MAX / 8, 0]).unwrap();
    let wide = Tensor::zeros(&[0, 1]).unwrap();
    assert!(matches!(
        matmul(&tall, &wide),
        Err(TensorError::SizeOverflow { .. })
    ));
    for method in Method::ALL {
        assert!(matches!(
            matmul_with(method, &tall, &wide),
            Err(TensorError::SizeOverflow { .. })
        ));
    }
}

#[test]
fn nan_is_hidden_neither_by_zeros_nor_by_packing() {
    let (m, k, n) = (MR + 1, 5, NR + 1);
    let zeros = Tensor::zeros(&[k, n]).unwrap();
    for at in 0..m * k {
        let mut values = vec![1.0; m * k];
        values[at] = f64::NAN;
        let a = Tensor::from_vec(values, &[m, k]).unwrap();
        every_method(&a, &zeros);
        for method in Method::ALL {
            let c = matmul_with(method, &a, &zeros).unwrap();
            let nans = c.iter().filter(|x| x.is_nan()).count();
            assert_eq!(nans, n, "{method:?}: one whole row is NaN");
        }
    }
    // The padding of a strip is zero; infinity times it must not leak out.
    let infinite = Tensor::full(&[m, k], f64::INFINITY).unwrap();
    every_method(&infinite, &Tensor::ones(&[k, n]).unwrap());
}

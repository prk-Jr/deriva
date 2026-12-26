//! Parallel element-wise results must equal the sequential ones, bit for bit.

mod support;

use std::collections::HashSet;
use std::num::NonZero;
use std::sync::Mutex;
use std::thread;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::parallel::{self, PARALLEL_FROM};
use deriva_cpu::{scoped, sequential};
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const THREADS: [usize; 5] = [1, 2, 3, 4, 8];

fn sizes() -> [usize; 6] {
    let p = PARALLEL_FROM;
    [0, 1, CHUNK + 1, p - 1, p, 2 * p + 3 * CHUNK + 7]
}

/// Runs `work` inside Rayon pools of several sizes.
fn in_pools(work: impl Fn() + Sync) {
    for threads in THREADS {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(&work);
    }
}

#[test]
fn map_equals_the_reference_in_every_pool() {
    let mut random = Random(11);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let expected = sequential::map(&t, |x| x.tanh() * x.exp());
        in_pools(|| assert_same(&parallel::map(&t, |x| x.tanh() * x.exp()), &expected));
    }
}

#[test]
fn zip_equals_the_reference_in_every_pool() {
    let mut random = Random(12);
    let f = |x: f64, y: f64| x / (y - 0.3);
    for n in sizes() {
        let (a, b) = (random.tensor(&[n]), random.tensor(&[n]));
        let expected = sequential::zip_with(&a, &b, "f", f).unwrap();
        in_pools(|| assert_same(&parallel::zip_with(&a, &b, "f", f).unwrap(), &expected));
    }
}

#[test]
fn slices_of_any_chunk_length_are_covered() {
    let mut random = Random(13);
    let (a, b) = (random.values(1000), random.values(1000));
    for chunk in [1, 7, 999, 1000, 5000] {
        let mut out = vec![0.0; 1000];
        parallel::map_into(&mut out, &a, chunk, |x| x * 3.0);
        assert!(out.iter().zip(&a).all(|(&o, &x)| o == x * 3.0));
        parallel::zip_into(&mut out, &a, &b, chunk, |x, y| x - y);
        assert!((0..1000).all(|i| out[i] == a[i] - b[i]));
    }
}

#[test]
fn scoped_threads_equal_the_reference() {
    let t = Random(14).tensor(&[3, 2 * CHUNK + 1]);
    let view = t.transpose(0, 1).unwrap();
    let expected = sequential::map(&view, f64::tanh);
    for threads in THREADS {
        let threads = NonZero::new(threads).unwrap();
        assert_same(&scoped::map(&view, threads, f64::tanh), &expected);
    }
}

#[test]
fn views_and_broadcasts_equal_the_reference() {
    let mut random = Random(15);
    let t = random.tensor(&[400, 300]).transpose(0, 1).unwrap();
    let row = random.tensor(&[400]);
    assert!(t.len() >= PARALLEL_FROM);
    let expected = sequential::zip_with(&t, &row, "sub", |x, y| x - y).unwrap();
    let actual = parallel::zip_with(&t, &row, "sub", |x, y| x - y).unwrap();
    assert_same(&actual, &expected);
    assert_same(&parallel::map(&t, f64::exp), &sequential::map(&t, f64::exp));
    assert!(matches!(
        parallel::zip_with(&t, &Tensor::arange(3), "sub", |x, _| x),
        Err(TensorError::ShapeMismatch { op: "sub", .. })
    ));
}

#[test]
fn nan_stays_where_it_is() {
    let n = PARALLEL_FROM + 5;
    for at in [0, CHUNK - 1, CHUNK, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        let one = Tensor::ones(&[n]).unwrap();
        let mapped = parallel::map(&t, |x| x * 2.0);
        let left = parallel::zip_with(&t, &one, "add", |x, y| x + y).unwrap();
        let right = parallel::zip_with(&one, &t, "add", |x, y| x + y).unwrap();
        for result in [mapped, left, right] {
            let nans: Vec<usize> = (0..n)
                .filter(|&i| result.get(&[i]).unwrap().is_nan())
                .collect();
            assert_eq!(nans, [at]);
        }
    }
}

/// The threads that ran `f` for a tensor of `n` elements.
fn workers(n: usize) -> HashSet<thread::ThreadId> {
    let seen = Mutex::new(HashSet::new());
    parallel::map(&Tensor::arange(n), |x| {
        seen.lock().unwrap().insert(thread::current().id());
        x
    });
    seen.into_inner().unwrap()
}

#[test]
fn small_tensors_stay_on_the_calling_thread() {
    let here = HashSet::from([thread::current().id()]);
    assert_eq!(workers(PARALLEL_FROM - 1), here);
    // From the threshold on, the pool's threads do the work.
    assert!(!workers(PARALLEL_FROM).contains(&thread::current().id()));
}

#[test]
fn a_panic_in_a_task_reaches_the_caller() {
    let result = std::panic::catch_unwind(|| {
        parallel::map(&Tensor::arange(PARALLEL_FROM), |x| {
            assert!(x != 5000.0);
            x
        })
    });
    assert!(result.is_err());
}

#[test]
#[should_panic(expected = "map_into: lengths differ")]
fn map_into_rejects_different_lengths() {
    parallel::map_into(&mut [0.0], &[1.0, 2.0], 1, |x| x);
}

#[test]
#[should_panic(expected = "zip_into: lengths differ")]
fn zip_into_rejects_a_long_left_input() {
    parallel::zip_into(&mut [0.0], &[1.0, 2.0], &[1.0], 1, |x, _| x);
}

#[test]
#[should_panic(expected = "zip_into: lengths differ")]
fn zip_into_rejects_a_long_right_input() {
    parallel::zip_into(&mut [0.0], &[1.0], &[1.0, 2.0], 1, |x, _| x);
}

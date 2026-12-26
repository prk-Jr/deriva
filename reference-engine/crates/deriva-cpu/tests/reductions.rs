//! Parallel reductions must not depend on the number of threads.

mod support;

use std::collections::HashSet;

use deriva_cpu::layout::CHUNK;
use deriva_cpu::parallel::PARALLEL_FROM;
use deriva_cpu::{kernels, reductions, sequential};
use deriva_tensor::summation::naive_sum;
use deriva_tensor::{Tensor, TensorError};
use support::{Random, assert_same};

const THREADS: [usize; 6] = [1, 2, 3, 4, 7, 8];

fn sizes() -> [usize; 6] {
    let p = PARALLEL_FROM;
    [1, CHUNK, p - 1, p, p + 1, 5 * p + 3 * CHUNK + 11]
}

fn in_pools(work: impl Fn() + Sync) {
    for threads in THREADS {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().unwrap().install(&work);
    }
}

#[test]
fn sums_and_means_have_the_same_bits_in_every_pool() {
    let mut random = Random(21);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let sum = sequential::sum(&t).to_bits();
        let mean = sequential::mean(&t).unwrap().to_bits();
        in_pools(|| {
            assert_eq!(reductions::sum(&t).to_bits(), sum);
            assert_eq!(reductions::mean(&t).unwrap().to_bits(), mean);
        });
    }
}

#[test]
fn repeated_runs_in_one_pool_give_one_result() {
    let t = Random(22).tensor(&[8 * PARALLEL_FROM + 1]);
    let results: HashSet<u64> = (0..200).map(|_| reductions::sum(&t).to_bits()).collect();
    assert_eq!(results.len(), 1);
}

/// Adds each of `parts` equal pieces from left to right, then the results.
fn sum_in_parts(values: &[f64], parts: usize) -> f64 {
    let piece = values.len().div_ceil(parts);
    let partials: Vec<f64> = values.chunks(piece).map(naive_sum).collect();
    naive_sum(&partials)
}

#[test]
fn the_data_of_these_tests_does_expose_the_grouping() {
    // If every grouping gave the same bits, the tests above would prove nothing.
    let values = Random(21).values(5 * PARALLEL_FROM);
    let results: HashSet<u64> = THREADS
        .map(|parts| sum_in_parts(&values, parts).to_bits())
        .into();
    assert!(results.len() >= 4, "{} distinct sums", results.len());
}

#[test]
fn maxima_equal_the_reference_in_every_pool() {
    let mut random = Random(23);
    for n in sizes() {
        let t = random.tensor(&[n]);
        let expected = sequential::max(&t).unwrap().to_bits();
        in_pools(|| assert_eq!(reductions::max(&t).unwrap().to_bits(), expected));
    }
    let negative = Tensor::full(&[PARALLEL_FROM], -2.0).unwrap();
    assert_eq!(reductions::max(&negative), Ok(-2.0));
}

#[test]
fn axis_sums_equal_the_reference_in_every_pool() {
    let t = Random(24).tensor(&[40, 50, 60]);
    for view in [t.clone(), t.permute(&[2, 0, 1]).unwrap()] {
        for axis in 0..3 {
            let expected = sequential::sum_axis(&view, axis).unwrap();
            in_pools(|| assert_same(&reductions::sum_axis(&view, axis).unwrap(), &expected));
        }
    }
}

#[test]
fn axis_sums_with_lanes_longer_and_shorter_than_a_chunk() {
    let long = Random(25).tensor(&[2 * PARALLEL_FROM, 3]);
    for axis in 0..2 {
        let expected = sequential::sum_axis(&long, axis).unwrap();
        in_pools(|| assert_same(&reductions::sum_axis(&long, axis).unwrap(), &expected));
    }
}

#[test]
fn sums_of_views_equal_the_reference() {
    let t = Random(26).tensor(&[300, 400]).transpose(0, 1).unwrap();
    assert_eq!(reductions::sum(&t).to_bits(), sequential::sum(&t).to_bits());
    assert_eq!(reductions::max(&t), sequential::max(&t));
}

#[test]
fn nan_survives_in_every_chunk() {
    let n = PARALLEL_FROM + 2 * CHUNK + 3;
    for at in [0, CHUNK - 1, CHUNK, n / 2, n - 1] {
        let mut values = vec![1.0; n];
        values[at] = f64::NAN;
        let t = Tensor::vector(&values);
        in_pools(|| {
            assert!(reductions::sum(&t).is_nan());
            assert!(reductions::mean(&t).unwrap().is_nan());
            assert!(reductions::max(&t).unwrap().is_nan());
            assert!(
                reductions::sum_axis(&t, 0)
                    .unwrap()
                    .item()
                    .unwrap()
                    .is_nan()
            );
        });
    }
}

#[test]
fn unusual_shapes_and_bad_axes_behave_like_the_reference() {
    for shape in [vec![2, 0], vec![0, 2], vec![4]] {
        let t = Tensor::ones(&shape).unwrap();
        assert_eq!(reductions::sum(&t), sequential::sum(&t));
        assert_eq!(reductions::mean(&t), sequential::mean(&t));
        assert_eq!(reductions::max(&t), sequential::max(&t));
        for axis in 0..=shape.len() {
            assert_eq!(
                reductions::sum_axis(&t, axis),
                sequential::sum_axis(&t, axis)
            );
        }
    }
    let large = Tensor::arange(PARALLEL_FROM);
    assert_eq!(
        reductions::sum_axis(&large, 1),
        Err(TensorError::AxisOutOfRange { axis: 1, rank: 1 })
    );
    let wide = Tensor::zeros(&[0, usize::MAX / 8]).unwrap();
    assert!(matches!(
        reductions::sum_axis(&wide, 0),
        Err(TensorError::SizeOverflow { .. })
    ));
}

#[test]
fn infinities_of_both_signs_give_nan_not_a_number_by_luck() {
    let mut values = vec![1.0; PARALLEL_FROM];
    values[0] = f64::INFINITY;
    values[PARALLEL_FROM - 1] = f64::NEG_INFINITY;
    let t = Tensor::vector(&values);
    assert!(reductions::sum(&t).is_nan());
    assert_eq!(reductions::max(&t), Ok(f64::INFINITY));
    assert_eq!(kernels::max_of(&values), f64::INFINITY);
}

#[test]
fn signed_zero_maximum_keeps_first_tie_across_chunks() {
    let mut values = vec![-1.0; PARALLEL_FROM + 7];
    values[CHUNK - 1] = -0.0;
    values[CHUNK] = 0.0;
    let t = Tensor::vector(&values);
    for threads in [1, 2, 3, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| assert_eq!(reductions::max(&t).unwrap().to_bits(), (-0.0f64).to_bits()));
    }
}

#[test]
fn outer_partial_tree_is_pairwise_not_left_fold() {
    // Sixty-four chunk partials expose the outer pairwise split.
    let mut values = vec![0.0; 64 * CHUNK];
    values[0] = 1e16;
    values[31 * CHUNK] = 1.0;
    values[32 * CHUNK] = -1e16;
    values[63 * CHUNK] = 1.0;
    let t = Tensor::vector(&values);
    assert_eq!(sequential::sum(&t), 0.0);
    in_pools(|| assert_eq!(reductions::sum(&t).to_bits(), 0.0f64.to_bits()));
}

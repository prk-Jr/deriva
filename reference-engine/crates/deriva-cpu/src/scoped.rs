//! Parallel element-wise operations on standard-library threads.

use std::num::NonZero;
use std::thread;

use deriva_tensor::Tensor;

use crate::kernels;
use crate::layout::{elements, rebuild};

/// Applies `f` to every element, using up to `threads` new threads.
///
/// Uses at most `threads` contiguous pieces, each with ceil(len / threads)
/// elements except a shorter final piece. The threads end before return.
///
/// # Panics
///
/// If `f` panics or a thread cannot be started.
pub fn map<F>(t: &Tensor, threads: NonZero<usize>, f: F) -> Tensor
where
    F: Fn(f64) -> f64 + Sync,
{
    let t = t.to_contiguous();
    let input = elements(&t);
    let mut out = vec![0.0; input.len()];
    // `chunks` rejects a length of 0, which an empty tensor would give.
    let piece = input.len().div_ceil(threads.get()).max(1);
    thread::scope(|scope| {
        for (out, input) in out.chunks_mut(piece).zip(input.chunks(piece)) {
            let f = &f;
            scope.spawn(move || kernels::map_into(out, input, f));
        }
    });
    rebuild(out, &t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn threads(n: usize) -> NonZero<usize> {
        NonZero::new(n).unwrap()
    }

    #[test]
    fn every_element_is_written_for_any_number_of_threads() {
        for n in 0..20 {
            let t = Tensor::arange(n);
            for count in [1, 2, 3, 8, 30] {
                assert_eq!(map(&t, threads(count), |x| x + 1.0), t.map(|x| x + 1.0));
            }
        }
    }

    #[test]
    fn ceiling_partition_uses_at_most_the_requested_workers() {
        for n in [5, 7, 10] {
            let seen = std::sync::Mutex::new(std::collections::HashSet::new());
            map(&Tensor::arange(n), threads(4), |x| {
                seen.lock().unwrap().insert(thread::current().id());
                x
            });
            let actual = seen.into_inner().unwrap().len();
            assert_eq!(actual, n.div_ceil(n.div_ceil(4)));
            assert!(actual <= 4);
        }
    }

    #[test]
    fn the_work_is_split_over_the_requested_threads() {
        let seen = std::sync::Mutex::new(std::collections::HashSet::new());
        map(&Tensor::arange(8), threads(4), |x| {
            seen.lock().unwrap().insert(thread::current().id());
            x
        });
        assert_eq!(seen.into_inner().unwrap().len(), 4);
    }

    #[test]
    #[should_panic(expected = "a scoped thread panicked")]
    fn a_panic_in_a_thread_reaches_the_caller() {
        map(&Tensor::arange(8), threads(2), |x| {
            assert!(x < 7.0, "seven");
            x
        });
    }
}

//! Observe the built-in selector and compare the two candidate kernels.

use std::hint::black_box;
use std::time::{Duration, Instant};

use deriva_cpu::matmul::{Method, capture_matmul_methods, matmul, matmul_with};
use deriva_tensor::Tensor;

const TRIALS: usize = 9;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    m: usize,
    k: usize,
    n: usize,
    expected: Method,
}

const CASES: [Case; 4] = [
    Case {
        name: "small",
        m: 16,
        k: 16,
        n: 16,
        expected: Method::Packed,
    },
    Case {
        name: "threshold",
        m: 64,
        k: 64,
        n: 64,
        expected: Method::ParallelPacked,
    },
    Case {
        name: "many-rows",
        m: 128,
        k: 64,
        n: 64,
        expected: Method::ParallelPacked,
    },
    Case {
        name: "few-rows",
        m: 16,
        k: 512,
        n: 64,
        expected: Method::ParallelPacked,
    },
];

impl Case {
    fn inputs(self) -> (Tensor, Tensor) {
        let make = |rows, columns, offset| {
            let values = (0..rows * columns)
                .map(|i| (((i * 7 + offset) % 17) as f64 - 8.0) / 13.0)
                .collect();
            Tensor::from_vec(values, &[rows, columns]).unwrap()
        };
        (make(self.m, self.k, 0), make(self.k, self.n, 3))
    }
}

fn verify(case: Case, a: &Tensor, b: &Tensor) -> Method {
    let (automatic, methods) = capture_matmul_methods(|| matmul(a, b));
    assert_eq!(
        methods,
        [case.expected],
        "unexpected selector at {}",
        case.name
    );
    let reference = a.matmul(b).unwrap();
    let candidates = [
        automatic.unwrap(),
        matmul_with(Method::Packed, a, b).unwrap(),
        matmul_with(Method::ParallelPacked, a, b).unwrap(),
    ];
    for result in candidates {
        assert_eq!(result.shape(), reference.shape());
        assert!(
            result.iter().zip(reference.iter()).all(|(actual, wanted)| {
                actual.is_finite() && actual.to_bits() == wanted.to_bits()
            }),
            "CPU reference mismatch at {}",
            case.name,
        );
    }
    methods[0]
}

fn order(trial: usize) -> [Method; 2] {
    if trial % 2 == 0 {
        [Method::Packed, Method::ParallelPacked]
    } else {
        [Method::ParallelPacked, Method::Packed]
    }
}

fn elapsed(method: Method, a: &Tensor, b: &Tensor) -> Duration {
    let start = Instant::now();
    let result = black_box(matmul_with(method, black_box(a), black_box(b)).unwrap());
    let interval = start.elapsed();
    drop(result);
    interval
}

fn median(samples: &mut [Duration; TRIALS]) -> Duration {
    samples.sort_unstable();
    samples[TRIALS / 2]
}

fn select(packed: Duration, parallel_packed: Duration) -> Method {
    if parallel_packed < packed {
        Method::ParallelPacked
    } else {
        Method::Packed
    }
}

fn measure(case: Case, a: &Tensor, b: &Tensor) {
    for method in order(0) {
        elapsed(method, a, b);
    }
    let mut packed = [Duration::ZERO; TRIALS];
    let mut parallel = [Duration::ZERO; TRIALS];
    for trial in 0..TRIALS {
        for method in order(trial) {
            let took = elapsed(method, a, b);
            match method {
                Method::Packed => packed[trial] = took,
                Method::ParallelPacked => parallel[trial] = took,
                _ => unreachable!("only the two candidates are measured"),
            }
        }
    }
    for trial in 0..TRIALS {
        println!(
            "sample,{},{},{:?},{},{}",
            case.name,
            trial + 1,
            order(trial)[0],
            packed[trial].as_nanos(),
            parallel[trial].as_nanos(),
        );
    }
    let packed = median(&mut packed);
    let parallel = median(&mut parallel);
    println!(
        "choice,{},{},{},{:?}",
        case.name,
        packed.as_nanos(),
        parallel.as_nanos(),
        select(packed, parallel),
    );
}

fn main() {
    let argument = std::env::args().nth(1);
    assert!(matches!(argument.as_deref(), None | Some("--measure")));
    for case in CASES {
        let (a, b) = case.inputs();
        let chosen = verify(case, &a, &b);
        println!(
            "{} {}×{}×{} work={} automatic={chosen:?} reference bits match",
            case.name,
            case.m,
            case.k,
            case.n,
            case.m * case.k * case.n,
        );
        if argument.is_some() {
            measure(case, &a, &b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn micros(value: u64) -> Duration {
        Duration::from_micros(value)
    }

    #[test]
    fn median_ignores_peak_outlier_and_input_order() {
        let mut samples = [90, 2, 5, 1, 4, 7, 6, 3, 8].map(micros);
        assert_eq!(median(&mut samples), micros(5));
    }

    #[test]
    fn selects_lower_median_and_prefers_packed_on_a_tie() {
        assert_eq!(select(micros(7), micros(5)), Method::ParallelPacked);
        assert_eq!(select(micros(5), micros(7)), Method::Packed);
        assert_eq!(select(micros(5), micros(5)), Method::Packed);
    }

    #[test]
    fn trials_alternate_the_first_candidate() {
        assert_eq!(order(0), [Method::Packed, Method::ParallelPacked]);
        assert_eq!(order(1), [Method::ParallelPacked, Method::Packed]);
    }

    #[test]
    fn automatic_choices_and_all_candidates_match_on_fixed_cases() {
        for case in CASES {
            let (a, b) = case.inputs();
            assert_eq!(verify(case, &a, &b), case.expected);
        }
    }
}

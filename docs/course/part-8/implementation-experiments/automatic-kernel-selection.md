---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
  - text: Reproducible Measurements
    link: /course/part-8/research-foundations/reproducible-measurements
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
companions:
  - text: Graph Compilation
    link: /course/part-8/advanced-theory/graph-compilation
---

# Automatic Kernel Selection

<script setup>
import { withBase } from 'vitepress'
</script>

<LessonMeta />

## Learning objective {#cpu-selection-objective}

Test whether a size heuristic predicts the lower measured median of two CPU matrix multiplication methods on a fixed set of shapes. Separate correct dispatch, correct arithmetic and measured performance.

## Question and hypothesis {#cpu-selection-question}

The Part V selector chooses `Packed` below $64^3$ estimated scalar products and `ParallelPacked` at or above the threshold. For a product of shapes $[m,k]$ and $[k,n]$ it estimates work as $mkn$. Does the rule pick a method with the lower measured median for every shape?

**Hypothesis.** Two cases with equal estimated work can show different stability in their measured winners. At the same count, a shape with multiple output row blocks should favor the parallel method more consistently than a shape with one row block. The threshold counts operations. It contains no information about how the rows can be divided. [Part V row ownership](/course/part-5/implementation/04-optimized-matrix-multiplication) · [Kernel selection](/course/part-7/theory/06-kernel-selection#training-performance)

## Method {#cpu-selection-method}

Use the cumulative workspace through Part VII, including its method capture hook. The reference stays Part III's `f64` matrix product. Construct each pair from a fixed repeating sequence of fractional values. Observe which method the default selector actually calls, then check the default and both candidates against reference shape and bit patterns on the same finite tensors.

The small and threshold cases exercise either side of the boundary. The many-row and few-row cases each have 524,288 logical products. That count excludes any work on padding. `ParallelPacked` parallelizes the output row blocks within each depth pass. Its `par_chunks_mut(MC * n)` makes one block per 64 rows, including a final partial block. The depth loop runs 256 inner-dimension entries at a time. It completes each pass before starting the next, preserving each output's addition order. Trace the two loops in [Optimized Matrix Multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication).

| Case | Output rows | Depth passes | Independent row-block tasks per pass |
| --- | ---: | ---: | ---: |
| Small | 16 | 1 | 1 |
| Threshold | 64 | 1 | 1 |
| Many rows | 128 | 1 | 2 |
| Few rows | 16 | 2 | 1 |

The automatic rule picks `ParallelPacked` at the threshold even though its single row block offers no concurrent row work. The few-row case's two depth passes also run in sequence. Only the many-row case offers two independent row blocks at once, even with four workers available.

For measurements, allocate inputs before timing and run correctness checks before warm-up. Warm each candidate once after verification. In each process measure nine pairs, alternating which candidate runs first. Each interval covers one explicit `matmul_with` call, including validation, packing, allocation and result availability. Drop the result after reading the timer. Keep printing and comparisons outside the interval. Choose the smaller median of the nine samples, with ties assigned to `Packed`. The experiment reports that calibration decision. The library selector keeps its existing policy.

## Complete example {#cpu-selection-example}

Add this file to the learner's Part V crate. It needs only the current workspace crates and standard library.

| Primitive or library | Why this file uses it |
| --- | --- |
| `Case`, `Clone`, `Copy` and a fixed array | Keep the shape, case name and expected selector together. The small copyable records move into helpers without sharing mutable benchmark state. |
| Range, modulo and `collect` into `Tensor::from_vec` | Generate the same values and element order on each run. The constructor checks the declared shape. |
| `capture_matmul_methods`, `matmul` and `matmul_with` | Observe the library's actual choice. Call each candidate explicitly using the same tensors and time the chosen candidate's whole operation. |
| `Tensor::matmul`, `zip`, `is_finite` and `to_bits` | Use the sequential reference, establish shape equality before zipping, and check finite results and bit patterns including the sign of zero. |
| `Instant`, `Duration`, `black_box` and `drop` | Measure host elapsed time. The optimization barrier makes discarding the inputs or result less attractive to the compiler. Keep disposal outside the interval. [Host timing primitives](/course/part-6/theory/10-gpu-profiling#timing-rust) |
| Fixed duration arrays, `sort_unstable` and alternating order | Compare nine pairs per shape without making a timing array grow inside the measured region. Sort copies of durations after recording sample order. Alternate which method runs first. |
| `args().nth(1)`, `as_deref` and `matches!` | Make timing explicit behind one option and reject an unsupported option without a new argument parser. |
| `#[cfg(test)]`, `assert_eq!` and integer microsecond fixtures | Test ranking, tie behavior, trial order and threshold observations without asserting variable wall times. |

Recreating the threshold in this example would test the copied condition even if the library routed elsewhere. Looking only at the first interval would confound candidate choice with startup and noise. Measuring only square matrices would miss the equal-work comparison across different row availability. [Backend observation](/course/part-7/implementation/06-integrated-training-engine#observe-part-v-calls)

::: code-group

```rust [crates/deriva-cpu/examples/automatic_kernel_selection.rs]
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
```

:::

## Verify the fixed cases {#cpu-selection-verify}

```bash
cargo test -p deriva-cpu --example automatic_kernel_selection
cargo run --quiet -p deriva-cpu --example automatic_kernel_selection
```

The four tests check the default choices and numerical results, the ranking rule, the median and the alternating order.

::: code-group

```text [Output of: cargo run --quiet -p deriva-cpu --example automatic_kernel_selection]
small 16×16×16 work=4096 automatic=Packed reference bits match
threshold 64×64×64 work=262144 automatic=ParallelPacked reference bits match
many-rows 128×64×64 work=524288 automatic=ParallelPacked reference bits match
few-rows 16×512×64 work=524288 automatic=ParallelPacked reference bits match
```

:::

## Record time separately {#cpu-selection-measure}

```bash
cargo build --release -p deriva-cpu --example automatic_kernel_selection
for repetition in 1 2 3; do
  RAYON_NUM_THREADS=4 ./target/release/examples/automatic_kernel_selection --measure > "kernel-selection-$repetition.txt"
done
```

If you have set `CARGO_TARGET_DIR`, the program is under that directory instead of `./target`.

Each file mixes three kinds of line, so it is saved as text rather than CSV: the summary line for each case, comma-separated `sample` rows (case, trial, first method, Packed ns, ParallelPacked ns) and one `choice` row per case (case, Packed median ns, ParallelPacked median ns, selected method). To get one CSV schema, filter by the first field, for example `grep '^sample,' kernel-selection-1.txt`.

Recorded on Apple M3 with macOS 26.6.2, Rust 1.99.1 and four Rayon workers. The recorded output includes 27 paired samples per case. The middle columns pool all samples and show the median and range in microseconds. The final column reproduces the program's choice from each process using its own unrounded median. <a :href="withBase('/measurements/part-8-kernel-selection.txt')">Read the full recorded output.</a>

| Case | Automatic method | Packed μs, median (range) | ParallelPacked μs, median (range) | Measured choices by process |
| --- | --- | ---: | ---: | --- |
| small | Packed | 0.958 (0.916–1.000) | 0.958 (0.916–1.042) | ParallelPacked, Packed, Packed |
| threshold | ParallelPacked | 33.125 (24.125–68.458) | 25.667 (24.167–68.708) | Packed, ParallelPacked, Packed |
| many-rows | ParallelPacked | 53.333 (50.125–100.834) | 40.208 (36.458–156.959) | ParallelPacked, ParallelPacked, ParallelPacked |
| few-rows | ParallelPacked | 54.833 (52.500–109.167) | 55.042 (52.916–107.083) | ParallelPacked, ParallelPacked, Packed |

The automatic rule picked `ParallelPacked` for both equal-work shapes. The many-row case favored it in all three processes and had two blocks available for concurrency. The threshold and few-row cases changed winners with only one runnable row block at a time. Those differences include the parallel path's hand-off and job setup costs and ordinary timing variation, without any opportunity to divide a pass across rows. Pooled medians and per-process choices summarize different sets of intervals. These measurements cannot isolate the hand-off cost from other differences, such as scratch reuse or machine state.

## Threats to validity {#cpu-selection-threats}

- Smaller durations can differ by only a few timer ticks. Many ranges overlap. This experiment provides observed choices and spread, with no statistical significance claim.
- The matched-work shapes also differ in inner dimension and operand sizes. The comparison does not isolate a causal effect of the row count.
- The candidate order alternates within a case. The case order stays fixed, so cache history, frequency and thermal changes can still affect later cases.
- The measurement covers two packed kernels on one CPU. Other shapes, strategies or machines could change the ranking. Finding a winner here also excludes the time and storage that an actual online calibration policy would need.

A next run can rotate the case order and change the worker count while preserving the fixture generator. Define the comparison before measuring. Keep every interval and report any contradiction.

## Completion criteria {#cpu-selection-completion}

- [ ] I can distinguish the observed default choice, the correctness result and the measured choice.
- [ ] I can reproduce the correctly verified shape and timing inputs.
- [ ] I can explain which changes would make a timing difference easier to attribute.

## Next {#cpu-selection-next}

Continue to [Capstone: Iris Classifier](/course/part-8/implementation-experiments/iris-capstone) to run the whole engine on a real dataset.
